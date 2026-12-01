#!/bin/bash
set -euo pipefail

VERSION=${EASYICU_VERSION:-}
EASYICU_VERSION=0.1.8
VERSION=${VERSION:-$EASYICU_VERSION}

say() { printf '%s\n' "$*"; }
die() { say "$*" >&2; exit 1; }
source_install='https://github.com/shen-lab-icu/EASYICU/blob/main/docs/installation.md#source-builds-and-verification'
unsupported() { die "Apple Silicon macOS required. / 需要 Apple Silicon Mac。源码安装 / Source install: $source_install"; }
[[ $(uname -s) == Darwin ]] || unsupported
[[ $(uname -m) == arm64 || $(sysctl -n hw.optional.arm64 2>/dev/null) == 1 ]] || unsupported
release_version='^[0-9]+\.[0-9]+\.[0-9]+$'
[[ $VERSION =~ $release_version ]] || die 'Invalid release version. / 发行版本号无效。'

check_running() {
    if pgrep -ixq 'EasyICU|easyicu-desktop'; then
        die 'Quit EasyICU before installing. / 请先退出 EasyICU。'
    elif [[ $? != 1 ]]; then
        die 'Cannot check whether EasyICU is running. / 无法检查 EasyICU 是否在运行。'
    fi
}

exchange_apps() {
    # Darwin renamex_np with RENAME_SWAP exchanges two directory entries atomically.
    ruby -rfiddle/import -e '
      extend Fiddle::Importer
      dlload Fiddle::Handle::DEFAULT
      extern "int renamex_np(const char *, const char *, unsigned int)"
      abort SystemCallError.new("renamex_np", Fiddle.last_error).message unless renamex_np(*ARGV, 2).zero?
    ' -- "$stage" "$app"
}

check_running
install_dir=${EASYICU_INSTALL_DIR:-/Applications}
if [[ -z ${EASYICU_INSTALL_DIR:-} && ! -w $install_dir ]]; then
    install_dir=$HOME/Applications
fi
mkdir -p -- "$install_dir" || die 'Cannot create the install directory. / 无法创建安装目录。'
install_dir=$(cd -- "$install_dir" && pwd -P)
app=$install_dir/EasyICU.app
stage=$app.new
pending=$app.install-pending
tmp= mounted=

# Keep the advisory lock on fd 9 until the shell exits, even on interruption.
exec 9<"$install_dir"
ruby -e 'exit(File.for_fd(9).flock(File::LOCK_EX | File::LOCK_NB) ? 0 : 1)' ||
    die 'Cannot lock the install directory. / 无法锁定安装目录。'

discard_pending() {
    # Preserve any trailing newline in the target for the exact comparison.
    [[ -L $pending && $(readlink -n "$pending" && printf .) == "${stage##*/}." ]] &&
        rm -rf -- "$stage" && rm -- "$pending"
}

# A published bundle has already passed quarantine cleanup. In either phase,
# the pending marker owns only the disposable entry at the staging path.
if [[ -e $pending || -L $pending ]]; then
    discard_pending || die 'Cannot recover the pending install. / 无法恢复未完成的安装。'
fi

cleanup() {
    local rc=$?
    if [[ -e $pending || -L $pending ]]; then
        discard_pending || rc=1
    fi
    if [[ -n $mounted ]] && ! hdiutil detach "$mounted" >/dev/null; then
        say "Could not detach / 无法卸载: $mounted" >&2
        rc=1
    else
        [[ -z $tmp ]] || rm -rf -- "$tmp" || rc=1
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
if [[ -e $app || -L $app ]]; then
    installed=$(defaults read "$app/Contents/Info" CFBundleShortVersionString 2>/dev/null) || installed=
    [[ -d $app && ! -L $app && $installed =~ $release_version ]] ||
        die 'Cannot read the existing EasyICU version. / 无法读取已安装的 EasyICU 版本。'
    if [[ $installed == "$VERSION" ]]; then
        say "EasyICU $VERSION is already installed. / 已安装 EasyICU $VERSION。"
        exit 0
    fi
    if awk -F . -v version="$VERSION" 'BEGIN { split(version, want, ".") }
        { for (i = 1; i <= 3; i++) if ($i + 0 != want[i] + 0) exit !($i + 0 > want[i] + 0); exit 1 }' <<< "$installed"; then
        die 'A newer EasyICU is installed. / 已安装较新版本的 EasyICU。'
    fi
fi
[[ ! -e $stage && ! -L $stage ]] || die 'A staged app already exists. / 暂存应用已存在。'

base=${EASYICU_RELEASE_BASE:-https://github.com/shen-lab-icu/EASYICU/releases/download/v${VERSION}}
dmg=EasyICU_${VERSION}_aarch64.dmg
tmp=$(mktemp -d "${TMPDIR:-/private/var/tmp}/easyicu-install.XXXXXXXX")
if ! curl -fL --retry 3 -o "$tmp/$dmg" "${base%/}/$dmg" ||
   ! curl -fL --retry 3 -o "$tmp/SHA256SUMS.txt" "${base%/}/SHA256SUMS.txt"; then
    die 'Release download failed. / 发行文件下载失败。'
fi
expected=$(awk -v name="$dmg" '$2 == name || $2 == "*" name { hash = $1; matches++ }
    END { if (matches != 1) exit 1; print tolower(hash) }' "$tmp/SHA256SUMS.txt") || expected=
[[ $expected =~ ^[0-9a-f]{64}$ ]] || die 'Missing or invalid DMG checksum. / DMG 校验值缺失或无效。'
actual=$(shasum -a 256 "$tmp/$dmg")
[[ ${actual%% *} == "$expected" ]] || die 'DMG checksum mismatch. / DMG 校验失败。'

mount=$tmp/mount
mkdir -- "$mount"
if ! disks=$(hdiutil attach -nobrowse -readonly -mountpoint "$mount" "$tmp/$dmg"); then
    disks=$(hdiutil attach -nobrowse -readonly "$tmp/$dmg") || die 'Cannot mount the DMG. / 无法挂载 DMG。'
    mount=$(awk -F '\t' 'NF >= 3 && $NF ~ /^\// { print $NF; exit }' <<< "$disks")
fi
mounted=$(awk '$1 ~ /^\/dev\/disk[0-9]+$/ { print $1; exit }' <<< "$disks")
mounted=${mounted:-$mount}
[[ -n $mount && -d $mount/EasyICU.app ]] || die 'EasyICU.app is missing from the DMG. / DMG 中没有 EasyICU.app。'
ln -s -- "${stage##*/}" "$pending" || die 'Cannot record the pending install. / 无法记录未完成的安装。'
ditto "$mount/EasyICU.app" "$stage" || die 'App copy failed. / 复制应用失败。'
if ! xattr -drs com.apple.quarantine "$stage" &&
   { ! attrs=$(xattr -rs "$stage") || grep -Eq '(^|: )com\.apple\.quarantine$' <<< "$attrs"; }; then
    die 'Cannot clear app quarantine. / 无法移除应用的隔离属性。'
fi
check_running
if [[ -e $app ]]; then
    exchange_apps || die 'Atomic upgrade failed. / 原子替换失败。'
else
    mv -- "$stage" "$app" || die 'App installation failed. / 安装应用失败。'
fi

printf 'Open / 打开: open -a %q  (Unsigned clinician preview / 未签名的临床预览版)\n' "$app"
