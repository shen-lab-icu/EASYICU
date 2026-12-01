#!/bin/bash
set -euo pipefail

say() { printf '%s\n' "$*"; }
die() { say "$*" >&2; exit 1; }
usage='Usage: install_macos.sh [--version vX.Y.Z] [--prerelease] [--dry-run]'
release_version='(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)'
tag= prerelease=false dry_run=false
while (( $# )); do
    case $1 in
        --version)
            [[ -z $tag && ${2:-} =~ ^v$release_version$ ]] || die "Invalid or repeated --version. $usage"
            tag=$2
            shift
            ;;
        --prerelease)
            [[ $prerelease == false ]] || die "Repeated --prerelease. $usage"
            prerelease=true
            ;;
        --dry-run)
            [[ $dry_run == false ]] || die "Repeated --dry-run. $usage"
            dry_run=true
            ;;
        *) die "Unknown option. $usage" ;;
    esac
    shift
done
if [[ -z $tag && -n ${EASYICU_VERSION:-} ]]; then
    tag=v$EASYICU_VERSION
    [[ $tag =~ ^v$release_version$ ]] || die 'Invalid EASYICU_VERSION.'
fi

source_install='https://github.com/shen-lab-icu/EASYICU/blob/main/docs/installation.md#source-builds-and-verification'
unsupported() { die "An Apple Silicon or Intel Mac is required. Source install: $source_install"; }
[[ $(uname -s) == Darwin ]] || unsupported
arch=$(uname -m)
if [[ $arch == x86_64 ]]; then
    translated=$(sysctl -n sysctl.proc_translated 2>/dev/null) || translated=0
    case $translated in
        1) arch=arm64 ;;
        0) ;;
        *) die 'Cannot determine whether the shell is running under Rosetta.' ;;
    esac
fi
# Actions archives these as EasyICU-macos-arm64 and EasyICU-macos-x64.
case $arch in
    arm64) asset_arch=aarch64 ;;
    x86_64) asset_arch=x86_64 ;;
    *) unsupported ;;
esac

install_dir=${EASYICU_INSTALL_DIR:-/Applications}
if [[ -z ${EASYICU_INSTALL_DIR:-} && ! -w $install_dir ]]; then
    install_dir=$HOME/Applications
    say '/Applications is not writable. Using ~/Applications.'
fi
if [[ $prerelease == true ]]; then
    selection='latest pre-release'
    endpoint='?per_page=100'
else
    selection='latest stable release'
    endpoint=/latest
fi
if [[ $dry_run == true ]]; then
    planned_version=${tag#v}
    say "Dry run: select ${tag:-the $selection} and download EasyICU_${planned_version:-<version>}_${asset_arch}.dmg and SHA256SUMS.txt."
    say "Verify SHA-256, mount read-only, install $install_dir/EasyICU.app if needed, clear its quarantine, and detach."
    exit 0
fi

if [[ -z $tag ]]; then
    api=https://api.github.com/repos/shen-lab-icu/EASYICU/releases
    tag=$(curl -fsSL --retry 3 "$api$endpoint" | ruby -rjson -e '
      begin
        payload = JSON.parse(STDIN.read)
      rescue JSON::ParserError
        exit 1
      end
      preview = ARGV[0] == "true"
      releases = preview ? payload : [payload]
      exit 1 unless releases.is_a?(Array)
      tag_pattern = Regexp.new(ARGV[1])
      release = releases.find do |entry|
        entry.is_a?(Hash) && entry["draft"] == false && entry["prerelease"] == preview &&
          entry["tag_name"].is_a?(String) && entry["tag_name"].match?(tag_pattern)
      end
      exit 1 unless release
      puts release.fetch("tag_name")
    ' -- "$prerelease" "\Av$release_version\z") ||
        die "Cannot find the $selection. Use --prerelease for previews or --version vX.Y.Z for a specific tag."
fi
version=${tag#v}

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

mkdir -p -- "$install_dir" || die 'Cannot create the install directory. / 无法创建安装目录。'
install_dir=$(cd -- "$install_dir" && pwd -P)
app=$install_dir/EasyICU.app
stage=$app.new
pending=$app.install-pending
tmp= mount= mounted=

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
    if [[ -n $mounted ]] && ! hdiutil detach "$mounted" >/dev/null 2>&1 &&
       ! hdiutil detach "$mounted" -force >/dev/null 2>&1 && ! rmdir -- "$mount" 2>/dev/null; then
        die 'Cannot detach the DMG. / 无法卸载 DMG。'
    fi
    [[ -z $tmp ]] || rm -rf -- "$tmp" || rc=1
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM
if [[ -e $app || -L $app ]]; then
    if ! [[ -d $app && ! -L $app ]] ||
       ! installed=$(defaults read "$app/Contents/Info" CFBundleShortVersionString 2>/dev/null) ||
       ! [[ $installed =~ ^$release_version$ ]]; then
        die 'Cannot read the existing EasyICU version. / 无法读取已安装的 EasyICU 版本。'
    fi
    if [[ $installed == "$version" ]]; then
        say "EasyICU $version is already installed. / 已安装 EasyICU $version。"
        exit 0
    fi
    if awk -F . -v version="$version" 'BEGIN { split(version, want, ".") }
        { for (i = 1; i <= 3; i++) {
            if (length($i) != length(want[i])) exit !(length($i) > length(want[i]))
            if ("v" $i != "v" want[i]) exit !("v" $i > "v" want[i])
        } exit 1 }' <<< "$installed"; then
        die 'A newer EasyICU is installed. / 已安装较新版本的 EasyICU。'
    fi
fi
[[ ! -e $stage && ! -L $stage ]] || die 'A staged app already exists. / 暂存应用已存在。'
check_running

base=${EASYICU_RELEASE_BASE:-https://github.com/shen-lab-icu/EASYICU/releases/download/$tag}
dmg=EasyICU_${version}_${asset_arch}.dmg
tmp=$(mktemp -d "${TMPDIR:-/private/var/tmp}/easyicu-install.XXXXXXXX")
if ! curl -fL --retry 3 -o "$tmp/$dmg" "${base%/}/$dmg"; then
    die "Cannot download $dmg. Check whether release $tag provides a DMG for $arch."
fi
curl -fL --retry 3 -o "$tmp/SHA256SUMS.txt" "${base%/}/SHA256SUMS.txt" ||
    die 'Cannot download SHA256SUMS.txt. / 无法下载 SHA256SUMS.txt。'
expected=$(awk -v name="$dmg" '{ sub(/\r$/, "") }
    $2 == name || $2 == "*" name { if (NF == 2) hash = $1; matches++ }
    END { if (matches != 1) exit 1; print tolower(hash) }' "$tmp/SHA256SUMS.txt") || expected=
[[ $expected =~ ^[0-9a-f]{64}$ ]] || die 'Missing or invalid DMG checksum. / DMG 校验值缺失或无效。'
actual=$(shasum -a 256 "$tmp/$dmg") || die 'Cannot compute the DMG checksum.'
[[ ${actual%% *} == "$expected" ]] || die 'DMG checksum mismatch. / DMG 校验失败。'

mount=$tmp/mount
mkdir -- "$mount"
mounted=$mount
disks=$(hdiutil attach -nobrowse -readonly -mountpoint "$mount" "$tmp/$dmg") ||
    die 'Cannot mount the DMG. / 无法挂载 DMG。'
mounted=$(awk '$1 ~ /^\/dev\/disk[0-9]+$/ { print $1; exit }' <<< "$disks")
mounted=${mounted:-$mount}
[[ -d $mount/EasyICU.app && ! -L $mount/EasyICU.app ]] || die 'EasyICU.app is missing from the DMG. / DMG 中没有 EasyICU.app。'
if ! bundled_version=$(defaults read "$mount/EasyICU.app/Contents/Info" CFBundleShortVersionString 2>/dev/null) ||
   [[ $bundled_version != "$version" ]]; then
    die "The DMG does not contain EasyICU $version."
fi
ln -s -- "${stage##*/}" "$pending" || die 'Cannot record the pending install. / 无法记录未完成的安装。'
ditto "$mount/EasyICU.app" "$stage" || die 'App copy failed. / 复制应用失败。'
# Clear quarantine on the copied bundle before publishing it. -s protects symlink targets.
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

printf 'Open / 打开: open -a %q\n' "$app"
