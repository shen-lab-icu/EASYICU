"""Bind a desktop installer artifact to its source commit before acceptance or release."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Each platform's installer file and the build target its receipt must name.
PLATFORMS = {
    "windows": ("*.exe", "x86_64-pc-windows-msvc"),
    "macos": ("*.dmg", "aarch64-apple-darwin"),
}


def verify_installer(root: Path, source_commit: str, platform: str = "windows") -> tuple[Path, str]:
    pattern, target = PLATFORMS[platform]
    installers = sorted(root.rglob(pattern))
    receipts = sorted(root.rglob("build-inputs.json"))
    if len(installers) != 1 or len(receipts) != 1:
        raise ValueError(f"{platform}_artifact_ambiguous_or_missing")
    receipt = json.loads(receipts[0].read_text(encoding="utf-8"))
    if (receipt.get("source_commit") != source_commit or receipt.get("source_dirty") is not False
            or receipt.get("target") != target):
        raise ValueError(f"{platform}_artifact_source_mismatch")
    installer = installers[0].resolve()
    with installer.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if receipt.get("installer") != {"name": installer.name, "sha256": digest}:
        raise ValueError(f"{platform}_artifact_digest_mismatch")
    return installer, digest


def release_name(name: str) -> str:
    """The asset name GitHub keeps as uploaded.

    GitHub rewrites other characters (a space becomes "."), and SHA256SUMS
    must name the file a downloader actually gets.
    """
    return re.sub(r"[^A-Za-z0-9._-]+", ".", name).strip(".")


def _record_checksum(release_dir: Path, name: str, digest: str) -> None:
    """Add one line to SHA256SUMS.txt, keeping the other platforms' lines."""
    sums = release_dir / "SHA256SUMS.txt"
    entries = {}
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            recorded, _, recorded_name = line.partition("  ")
            if recorded_name:
                entries[recorded_name] = recorded
    entries[name] = digest
    sums.write_bytes("".join(f"{entries[key]}  {key}\n" for key in sorted(entries)).encode("utf-8"))


def _verify_signatures(release_dir: Path, pubkey: str) -> None:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        print("signature not checked (cryptography unavailable)")
        return

    _, encoded_key = base64.b64decode(pubkey, validate=True).splitlines()
    key = base64.b64decode(encoded_key, validate=True)
    if len(key) != 42 or key[:2] != b"Ed":
        raise ValueError("invalid minisign public key")
    verifier = Ed25519PublicKey.from_public_bytes(key[10:])

    for signature in sorted(release_dir.glob("*.sig")):
        asset = signature.with_suffix("")
        _, encoded_sig, comment, encoded_global = base64.b64decode(
            signature.read_bytes().strip(), validate=True
        ).splitlines()
        packet = base64.b64decode(encoded_sig, validate=True)
        trusted_prefix = b"trusted comment: "
        if (
            len(packet) != 74
            or packet[2:10] != key[2:10]
            or packet[:2] not in (b"Ed", b"ED")
            or not comment.startswith(trusted_prefix)
        ):
            raise ValueError(f"invalid minisign packet: {signature.name}")

        try:
            verifier.verify(
                base64.b64decode(encoded_global, validate=True),
                packet[10:] + comment[len(trusted_prefix):],
            )
            if packet[:2] == b"ED":
                with asset.open("rb") as handle:
                    payload = hashlib.file_digest(handle, "blake2b").digest()
            else:
                payload = asset.read_bytes()
            verifier.verify(packet[10:], payload)
        except InvalidSignature as exc:
            raise ValueError(f"invalid updater signature: {asset.name}") from exc
    print("updater signatures verified")


def verify_updates(release_dir: Path, tag: str, config: Path) -> None:
    from make_update_manifest import release_platforms, tag_version

    manifest_path = release_dir / "latest.json"
    if not (
        manifest_path.exists()
        or any(release_dir.glob("*.sig"))
        or any(release_dir.glob("*.app.tar.gz"))
    ):
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != tag_version(tag):
        raise ValueError("latest.json version does not match the release tag")
    if manifest.get("platforms") != release_platforms(release_dir, tag):
        raise ValueError("latest.json platforms do not match release assets and signatures")
    pubkey = json.loads(config.read_text(encoding="utf-8"))["plugins"]["updater"]["pubkey"]
    _verify_signatures(release_dir, pubkey)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=sorted([*PLATFORMS, "updates"]))
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--source-commit")
    parser.add_argument("--release-dir", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    if args.platform == "updates":
        if not args.tag:
            parser.error("updates requires --tag")
        config = Path(__file__).resolve().parents[1] / "src-tauri" / "tauri.conf.json"
        try:
            verify_updates(args.artifact_dir, args.tag, config)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        return 0
    if not args.source_commit:
        parser.error("--source-commit is required for installer verification")
    installer, digest = verify_installer(args.artifact_dir, args.source_commit, args.platform)
    if args.release_dir is not None:
        args.release_dir.mkdir(parents=True, exist_ok=True)
        target = args.release_dir / release_name(installer.name)
        shutil.copy2(installer, target)
        _record_checksum(args.release_dir, target.name, digest)
        installer = target.resolve()
    print(installer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
