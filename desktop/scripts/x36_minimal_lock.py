"""X36 one-off (fix branch only): add the updater crates to Cargo.lock without moving any existing pin.

Plain `cargo update --workspace` picks the newest tauri-plugin-updater, which needs a newer tauri and
bumps ~120 locked crates. This searches, per new plugin, for the newest release whose resolution keeps
every (name, version) already in the lock, then writes that lock with the manifest's own "2" requirements.
"""

import json
import pathlib
import re
import subprocess
import sys
import tomllib
import urllib.request

ROOT = pathlib.Path("desktop/src-tauri")
MAN = ROOT / "Cargo.toml"
LOCK = ROOT / "Cargo.lock"
OUT = pathlib.Path(sys.argv[1])
TARGETS = ("tauri-plugin-updater", "tauri-plugin-process")
MAX_TRIALS = 40

before_lock = LOCK.read_text()
man0 = MAN.read_text()


def pkgs(text):
    return {(p["name"], p["version"]) for p in tomllib.loads(text)["package"]}


BASE = pkgs(before_lock)


def versions(name):
    url = f"https://index.crates.io/{name[:2]}/{name[2:4]}/{name}"
    rows = [json.loads(line) for line in urllib.request.urlopen(url, timeout=60).read().decode().splitlines()]
    vs = [r["vers"] for r in rows if not r.get("yanked") and "-" not in r["vers"] and "+" not in r["vers"]]
    return sorted(vs, key=lambda v: tuple(int(x) for x in v.split(".")), reverse=True)


def set_req(text, name, req):
    pat = re.compile(rf'^{re.escape(name)} = "[^"]*"$', re.M)
    assert len(pat.findall(text)) == 1, name
    return pat.sub(f'{name} = "{req}"', text)


def drop(text, name):
    return re.sub(rf'^{re.escape(name)} = "[^"]*"\n', "", text, flags=re.M)


def trial(man):
    MAN.write_text(man)
    LOCK.write_text(before_lock)
    r = subprocess.run(["cargo", "update", "--workspace"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        return None, r.stderr.strip().splitlines()[-1:] if r.stderr else []
    return sorted(BASE - pkgs(LOCK.read_text())), []


report = {"base_packages": len(BASE), "search": {}}
chosen = {}
for target in TARGETS:
    other = [t for t in TARGETS if t != target][0]
    log = []
    for v in versions(target)[:MAX_TRIALS]:
        lost, err = trial(set_req(drop(man0, other), target, f"={v}"))
        log.append({"version": v, "lost": None if lost is None else len(lost), "error": err})
        print(target, v, "resolve-fail" if lost is None else f"lost={len(lost)}", flush=True)
        if lost == []:
            chosen[target] = v
            break
    report["search"][target] = log
    if target not in chosen:
        report["result"] = f"NO_VERSION_{target}"
        (OUT / "report.json").write_text(json.dumps(report, indent=1))
        MAN.write_text(man0)
        LOCK.write_text(before_lock)
        sys.exit(f"no {target} release keeps every existing pin")

man = man0
for t, v in chosen.items():
    man = set_req(man, t, f"={v}")
lost, err = trial(man)
report["combined_lost"] = lost
MAN.write_text(man0)  # restore the manifest's own "2" requirements; the lock carries the exact versions
if lost != []:
    report["result"] = "COMBINED_FAIL"
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    LOCK.write_text(before_lock)
    sys.exit(f"combined resolution moved pins: {lost or err}")
after = pkgs(LOCK.read_text())
report["chosen"] = chosen
report["added"] = sorted(after - BASE)
locked = subprocess.run(
    ["cargo", "metadata", "--locked", "--format-version", "1"], cwd=ROOT, capture_output=True, text=True
)
report["metadata_locked_rc"] = locked.returncode
report["result"] = "OK" if locked.returncode == 0 else "LOCKED_METADATA_FAIL"
(OUT / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps({k: report[k] for k in ("chosen", "result", "metadata_locked_rc")}), "added", len(report["added"]))
sys.exit(0 if report["result"] == "OK" else 1)
