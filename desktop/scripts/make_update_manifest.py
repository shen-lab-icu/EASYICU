"""Create the Tauri updater index from versioned release assets and their signatures."""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_desktop_artifact import release_name  # noqa: E402

RELEASES = "https://github.com/shen-lab-icu/EASYICU/releases/download"
VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
UPDATERS = {
    ".app.tar.gz": ("darwin-aarch64", "aarch64"),
    ".exe": ("windows-x86_64", "x64-setup"),
}


def tag_version(tag: str) -> str:
    if not re.fullmatch(f"v{VERSION}", tag):
        raise ValueError("expected a vMAJOR.MINOR.PATCH tag")
    return tag[1:]


def release_platforms(release_dir: Path, tag: str) -> dict:
    version = tag_version(tag)
    platforms = {}
    for signature in sorted(release_dir.glob("*.sig")):
        asset = signature.with_suffix("")
        suffix = next((suffix for suffix in UPDATERS if asset.name.endswith(suffix)), None)
        if suffix is None:
            raise ValueError(f"unexpected updater signature: {signature.name}")
        platform, artifact_target = UPDATERS[suffix]
        stem = asset.name.removesuffix(suffix)
        match = re.fullmatch(rf".+_({VERSION})_{artifact_target}", stem)
        if match is None or match[1] != version:
            raise ValueError(f"asset version does not match {tag}: {asset.name}")
        if asset.name != release_name(asset.name):
            raise ValueError(f"noncanonical release asset name: {asset.name}")
        if platform in platforms or not asset.is_file():
            raise ValueError(f"unexpected, duplicate or missing updater asset: {asset.name}")
        contents = signature.read_text(encoding="utf-8").strip()
        if not contents:
            raise ValueError(f"empty signature: {signature.name}")
        platforms[platform] = {"signature": contents, "url": f"{RELEASES}/{tag}/{asset.name}"}
    for suffix in UPDATERS:
        for asset in release_dir.glob(f"*{suffix}"):
            if not (release_dir / f"{asset.name}.sig").is_file():
                raise ValueError(f"missing signature for {asset.name}")
    if not platforms:
        raise ValueError("no updater artifacts")
    return platforms


def make_manifest(release_dir: Path, tag: str, notes: str = "") -> Path:
    manifest = {
        "version": tag_version(tag),
        "notes": notes,
        "pub_date": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "platforms": release_platforms(release_dir, tag),
    }
    target = release_dir / "latest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_dir", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    try:
        print(make_manifest(args.release_dir, args.tag, args.notes))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
