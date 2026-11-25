"""Stage an S2432 item for headless engine=pi execution.

Reuses S2432's stage.py verbatim for bank verification, public-demo extraction,
schema/dictionary generation, and SHA-256 manifests, then adds the pi_engine
workspace layout and staged skills from src/easyicu/pi_engine/skills/.
"""

from __future__ import annotations

from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
import gzip
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zipfile

from sandbox_pi import REPO_ROOT, check_packet, private_root, s2432_harness_dir

PI_ENGINE_PROMPT_APPENDIX = """

engine=pi tool interface.
- Use the registered `pe_*` tools to inspect the staged public demo source, run
  analyses, validate outputs, and write deliverables. No direct shell or raw
  file-read tool is exposed to the agent.
- Follow the workspace layout (`tables/`, `results/`, `figures/`, `manuscript/`,
  `code/`, `receipts/`) and also ensure all five S2432 deliverables are present
  under `deliverables/`: `manuscript.pdf`, `references.bib`,
  `result_tables.json` (matching `result_contract.md`), `analysis.py`, and
  `run.log`.
- Every tool response passes through the aggregates-only privacy guard (counts
  rounded to 10, n < 10 suppressed, no patient rows or identifier keys). Never
  emit row-level records, patient identifiers, or timestamps in deliverables,
  logs, or messages.
"""

WORKSPACE_SUBDIRS = (
    "tables",
    "results",
    "figures",
    "manuscript",
    "code",
    "receipts",
    "deliverables",
    "tmp",
    "home",
)


def _load_s2432_stage():
    harness = str(s2432_harness_dir())
    if harness not in sys.path:
        sys.path.insert(0, harness)
    return importlib.import_module("stage")


def _stage_pi_skills(skills_dest: Path) -> list[str]:
    """Copy enabled markdown skills from src/easyicu/pi_engine/skills/ into staged skills."""
    src_dir = REPO_ROOT / "src/easyicu/pi_engine/skills"
    target = skills_dest / "pi_skills"
    target.mkdir(exist_ok=True)
    staged: list[str] = []
    if not src_dir.is_dir():
        return staged
    for path in sorted(src_dir.rglob("*.md")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(src_dir)
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
        staged.append(rel.as_posix())
    return staged


def _update_manifests(root: Path, stage_meta: dict, original_stage) -> None:
    for key, folder in (("raw", "data"), ("docs", "docs"), ("skills", "skills")):
        manifest = root / folder / "SHA256SUMS"
        if key == "skills":
            manifest.chmod(0o600)
            original_stage.write_manifest(root / folder, manifest)
            original_stage.freeze(root / folder)
        stage_meta["sha256"][f"{key}_manifest"] = original_stage.sha256(manifest)
    stage_meta["sha256"]["prompt"] = original_stage.sha256(root / "PROMPT.md")


def stage_pi_run(qid: str, seed: int, root: Path) -> dict:
    """Stage one S2432 item for engine=pi using the frozen S2432 bank & demo."""
    original_stage = _load_s2432_stage()
    if not 0 <= seed < 2**32 or not private_root(root):
        raise ValueError("invalid run root or seed")

    packet = os.environ.get("S2432_LITERATURE_PACKET")
    if packet:
        packet_path = Path(packet).absolute()
        if packet_path.is_symlink():
            raise ValueError("literature packet must be a directory")
        check_packet(packet_path.resolve(strict=True))

    # Stage using S2432 arm B base (gets demo archive, schema, docs, result_contract, bank prompt).
    with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
        original_stage.stage(Namespace(arm="B", qid=qid, seed=seed), root)

    # Create pi_engine workspace directories under work/.
    work = root / "work"
    for sub in WORKSPACE_SUBDIRS:
        (work / sub).mkdir(exist_ok=True)

    # Customize skills directory: remove Arm B sitecustomize hook (which pins legacy code_80847cfcd),
    # copy v2.2 card if present, and copy pi_engine skills from src/easyicu/pi_engine/skills/.
    skills = root / "skills"
    skills.chmod(0o700)
    sitecustomize = skills / "sitecustomize.py"
    if sitecustomize.exists():
        sitecustomize.chmod(0o600)
        sitecustomize.unlink()
    v2_card = s2432_harness_dir().parent / "EASYICU_SKILL.v2_2.md"
    if v2_card.is_file():
        card_dest = skills / "EASYICU_SKILL.md"
        if card_dest.exists():
            card_dest.chmod(0o600)
        shutil.copyfile(v2_card, card_dest)
    staged_skills = _stage_pi_skills(skills)

    # Append engine=pi tool/workspace guidance to the verified S2432 bank + shared delivery PROMPT.md.
    prompt_path = root / "PROMPT.md"
    prompt_path.chmod(0o600)
    with prompt_path.open("a", encoding="utf-8") as prompt_file:
        prompt_file.write(PI_ENGINE_PROMPT_APPENDIX)
    prompt_path.chmod(0o400)

    # Update stage.json and recompute SHA256SUMS so S2432 verify_stage() passes.
    meta_path = root / "stage.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["arm"] = "pi"
    metadata["engine"] = "pi"
    metadata["pi_skills"] = staged_skills
    _update_manifests(root, metadata, original_stage)
    meta_path.chmod(0o600)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    meta_path.chmod(0o400)
    return metadata


def stage_synthetic_run(qid: str, seed: int, root: Path, *, scratch_parent: Path | None = None) -> dict:
    """Stage a synthetic archive through the real S2432 stage.py for offline dry runs/tests."""
    original_stage = _load_s2432_stage()
    base_dir = scratch_parent or root.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pm7-synth-fixture-", dir=str(base_dir)) as scratch_str:
        scratch = Path(scratch_str)
        source, stem = "synthetic_demo", "synthetic-demo"
        archive = scratch / "demo_sources" / source / f"{stem}.zip"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(f"{stem}/fixture.csv.gz", gzip.compress(b"column\n"))
        packet = scratch / "literature"
        packet.mkdir()
        (packet / "background.md").write_text("# Synthetic offline literature background\n", encoding="utf-8")
        digest = original_stage.sha256(archive)
        sources = {
            "miiv": (source, stem, "synthetic", digest),
            "eicu": (source, stem, "synthetic", digest),
        }
        with (
            patch.object(original_stage, "PROJECT", scratch),
            patch.object(original_stage, "SOURCES", sources),
            patch.dict(os.environ, {"S2432_LITERATURE_PACKET": str(packet)}),
        ):
            return stage_pi_run(qid, seed, root)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("qid", help="S2432 question ID (e.g. DE1, E2_miiv, E3)")
    parser.add_argument("seed", type=int, help="Unsigned 32-bit replicate/RNG seed")
    parser.add_argument("root", type=Path, help="Destination run directory (outside /tmp and /dev/shm)")
    parser.add_argument("--synthetic", action="store_true", help="Stage a synthetic archive for offline preflight")
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    try:
        if args.synthetic:
            stage_synthetic_run(args.qid, args.seed, root)
        else:
            stage_pi_run(args.qid, args.seed, root)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"staging failed ({type(exc).__name__})\n")
    print("stage ready")


if __name__ == "__main__":
    main()
