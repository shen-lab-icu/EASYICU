"""Stage an engine=pi S2432 run directory by wrapping S2432 stage.py."""
from __future__ import annotations
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
import gzip
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import DEFAULT, patch
import zipfile
from easyicu.pi_engine.config import skill_files
from easyicu.research_agent.contracts.product_files import DeliveryRequest, delivery_requests
from sandbox_pi import REPO_ROOT, check_packet, import_s2432, private_root, s2432_harness_dir

PI_ENGINE_PROMPT_APPENDIX = "\n\nEngine=pi workspace rules: use only registered pe_* tools; write manuscript/manuscript.pdf, manuscript/references.bib, results/result_tables.json, and code/*.py with aggregate-only counts (>=10, rounded to 10).\n"
REQUESTED_DELIVERABLES_FILE = "requested_deliverables.json"
WORKSPACE_SUBDIRS = ("tables", "results", "figures", "manuscript", "code", "receipts", "deliverables", "tmp", "home")


def stage_pi_skills(root: Path, skills_dir: Path | None = None) -> list[str]:
    source = REPO_ROOT / "src/easyicu/pi_engine/skills" if skills_dir is None else skills_dir
    target = root / "skills/pi_skills"
    target.mkdir()
    staged = []
    for path in skill_files(skills_dir):
        relative = path.relative_to(source)
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / relative)
        staged.append(relative.as_posix())
    rules = source.parent / "rules" if skills_dir is None else source / "rules"
    shutil.copytree(rules, target / "rules")
    return staged


def write_requested_deliverables(root: Path, prompt: str) -> None:
    """Write keys-only {include, exclude} beside PROMPT.md from the user request (workspace rules stripped); none -> no file."""
    asked = delivery_requests(prompt.removesuffix(PI_ENGINE_PROMPT_APPENDIX))
    keys = {name: [k for k, v in asked.items() if v is verdict] for name, verdict in (("include", DeliveryRequest.REQUESTED), ("exclude", DeliveryRequest.NOT_REQUESTED))}
    if keys["include"] or keys["exclude"]:
        (path := root / REQUESTED_DELIVERABLES_FILE).write_text(json.dumps(keys), encoding="utf-8")
        path.chmod(0o400)


def stage_pi_run(qid: str, seed: int, root: Path, *, arm: str = "pi") -> dict:
    s2432_stage = import_s2432("stage")
    if not 0 <= seed < 2**32 or not private_root(root):
        raise ValueError("invalid run root or seed")
    if packet := os.environ.get("S2432_LITERATURE_PACKET"):
        if (p := Path(packet).absolute()).is_symlink():
            raise ValueError("literature packet must be a directory")
        check_packet(p.resolve(strict=True))
    with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
        s2432_stage.stage(Namespace(arm="B", qid=qid, seed=seed), root)
    for sub in WORKSPACE_SUBDIRS:
        (root / "work" / sub).mkdir(exist_ok=True)
    (skills := root / "skills").chmod(0o700)
    if (sc := skills / "sitecustomize.py").exists():
        sc.chmod(0o600)
        sc.unlink()
    if (v2_card := s2432_harness_dir().parent / "EASYICU_SKILL.v2_2.md").is_file():
        if (dst := skills / "EASYICU_SKILL.md").exists():
            dst.chmod(0o600)
        shutil.copyfile(v2_card, dst)
    staged_skills = stage_pi_skills(root)
    prompt_path, meta_path = root / "PROMPT.md", root / "stage.json"
    prompt_path.chmod(0o600)
    prompt_path.write_text(prompt_path.read_text(encoding="utf-8") + PI_ENGINE_PROMPT_APPENDIX, encoding="utf-8")
    prompt_path.chmod(0o400)
    write_requested_deliverables(root, prompt_path.read_text(encoding="utf-8"))
    meta = {**json.loads(meta_path.read_text(encoding="utf-8")), "arm": arm, "engine": "pi", "pi_skills": staged_skills}
    for key, folder in (("raw", "data"), ("docs", "docs"), ("skills", "skills")):
        manifest = root / folder / "SHA256SUMS"
        if key == "skills":
            manifest.chmod(0o600)
            s2432_stage.write_manifest(root / folder, manifest)
            s2432_stage.freeze(root / folder)
        meta["sha256"][f"{key}_manifest"] = s2432_stage.sha256(manifest)
    meta["sha256"]["prompt"] = s2432_stage.sha256(prompt_path)
    meta_path.chmod(0o600)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta_path.chmod(0o400)
    return meta


SYNTHETIC_QUESTIONS = {"DE1": "Synthetic check: compare ICU mortality by first-day SOFA."}
STAGE_FILES = ("SKILL.md", "result_contract.md", "skill_b/EASYICU_SKILL.md")
STAGE_FILES += ("skill_b/easyicu_datalayer.py", "skill_b/sitecustomize.py")


def synthetic_harness(scratch: Path) -> Path:
    """Stage-time harness copy with a synthetic question bank; the evaluation bank is never opened."""
    source, harness = s2432_harness_dir(), scratch / "harness"
    (harness / "skill_b").mkdir(parents=True)
    for name in STAGE_FILES:
        shutil.copyfile(source / name, harness / name)
    protocol = "**B instruction text**\n> Synthetic offline staging run.\n"
    (scratch / "BASELINE_ARMS_S2432.md").write_text(protocol, encoding="utf-8")
    delivery = {"zh": "（合成数据）", "en": "(synthetic data)"}
    join = "\n\n".join
    items = [dict(id=k, db="miiv", bank_question=q, question=join((q, *delivery.values()))) for k, q in SYNTHETIC_QUESTIONS.items()]
    bank = json.dumps({"items": items, "shared_delivery": delivery})
    (harness / "questions_baseline_demo.json").write_text(bank, encoding="utf-8")
    return harness


def stage_synthetic_run(qid: str, seed: int, root: Path, *, arm: str = "pi", scratch_parent: Path | None = None) -> dict:
    def refuse_eval(f, *_, h=f"{s2432_harness_dir()}/", **__):  # LB-29: fail closed
        p = os.path.realpath("/" if isinstance(f, int) else os.fsdecode(f)) + "/"
        if any(x in p for x in (h, "eval_design_s2432", "baseline_s2432", "build_ref")):
            raise ValueError("synthetic_stage_eval_path")
        return DEFAULT

    s2432_stage, base_dir = import_s2432("stage"), scratch_parent or root.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="pm7-synth-fixture-", dir=str(base_dir)) as scratch_str:
        scratch, source, stem = Path(scratch_str), "synthetic_demo", "synthetic-demo"
        archive = scratch / "demo_sources" / source / f"{stem}.zip"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr(f"{stem}/fixture.csv.gz", gzip.compress(b"column\n"))
        packet = scratch / "literature"
        packet.mkdir()
        (packet / "background.md").write_text("# Synthetic offline literature background\n", encoding="utf-8")
        digest = s2432_stage.sha256(archive)
        sources = {"miiv": (source, stem, "synthetic", digest), "eicu": (source, stem, "synthetic", digest)}
        harness = synthetic_harness(scratch)
        with patch("io.open", side_effect=refuse_eval, wraps=open), patch("builtins.open", side_effect=refuse_eval, wraps=open), patch("os.open", side_effect=refuse_eval, wraps=os.open), patch.object(s2432_stage, "HERE", harness), patch.object(s2432_stage, "PROJECT", scratch), patch.object(s2432_stage, "SOURCES", sources), patch.dict(os.environ, {"S2432_LITERATURE_PACKET": str(packet)}):
            return stage_pi_run(qid, seed, root, arm=arm)


def main() -> None:
    p = ArgumentParser(description=__doc__)
    for name, kw in (("qid", {}), ("seed", {"type": int}), ("root", {"type": Path}), ("--arm", {"default": "pi"}), ("--synthetic", {"action": "store_true"})):
        p.add_argument(name, **kw)
    args = p.parse_args()
    os.umask(0o077)
    try:
        (stage_synthetic_run if args.synthetic else stage_pi_run)(args.qid, args.seed, args.root.resolve(), arm=args.arm)
    except (OSError, ValueError) as exc:
        p.exit(1, f"staging failed ({type(exc).__name__})\n")
    print("stage ready")


if __name__ == "__main__":
    main()
