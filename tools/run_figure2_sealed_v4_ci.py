#!/usr/bin/env python3
"""Replay the frozen Figure 2 v4 tests at their sealed source."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

FIGURE2_V3_SEAL_COMMIT = "19838db1fdd262e11b9bf7fe0b52a1b2afc0e5fc"
FIGURE2_V3_SEAL_TREE = "a8d9052f95176810bd853eb8546fcc8dbbab4ca2"
FIGURE2_V3_SEAL_DIGEST = (
    "8d146e10dfa02f43af1540dd4a018df5e6b6bf05838e1f55db30806884593911"
)
FIGURE2_V4_SEAL_COMMIT = "bf717c8e88670e8fd60755891084317eadf4ee83"
FIGURE2_V4_SEAL_TREE = "c9c6882d6ce1744ff496b38e4af9acb86bd40e62"
FIGURE2_V4_SEAL_DIGEST = (
    "c9bb739ae48d40d1906b28b6456193c535008db148c454ece7d07f4d0951e2d6"
)
FIGURE2_ROOT = Path("benchmarks/figure2_canonical9")
FIGURE2_V4_MANIFEST = FIGURE2_ROOT / "figure2_paper_rubric_v4.json"
_ARCHIVE_PATHS = (
    "src/easyicu",
    "benchmarks/__init__.py",
    str(FIGURE2_ROOT),
    "tests/benchmarks/figure2_canonical9",
    "tests/support/__init__.py",
    "tests/support/figure2.py",
    "tests/support/figure2_successor.py",
    "tests/support/published_export.py",
    "pytest.ini",
)

_GIT_COORDINATES = {
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_INDEX_FILE",
}

# Used in both isolated subprocesses. Check every loaded module in the two
# namespaces, including modules that Python imported during interpreter startup.
ARCHIVE_BOOTSTRAP = """
import sys
from pathlib import Path

archive = Path(sys.argv[1]).resolve()
assert Path.cwd().resolve() == archive, "Figure 2 subprocess cwd differs from its archive"
sys.path[:0] = [str(archive / "src"), str(archive)]

def check_module_origins():
    for name, module in tuple(sys.modules.items()):
        if name.partition(".")[0] in {"easyicu", "benchmarks"}:
            origin = getattr(module, "__file__", None)
            assert origin and Path(origin).resolve().is_relative_to(archive), (
                f"{name} imported from outside the Figure 2 seal archive"
            )

# Defence in depth, not an OS sandbox: ctypes and C extensions can bypass it.
def offline(event, args, denied=frozenset({
        "socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
        "socket.gethostbyaddr", "socket.getnameinfo", "socket.bind",
        "socket.sendto", "socket.sendmsg", "urllib.Request",
        "os.system", "subprocess.Popen", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty",
})):
    if event in denied:
        raise RuntimeError("Figure 2 sealed replay requires offline execution")

sys.addaudithook(offline)
"""

_PYTEST_BOOTSTRAP = (
    ARCHIVE_BOOTSTRAP
    + """
print(f"offline audit hook active: {len(offline.__defaults__[0])} denied events", flush=True)
import json

import pytest
from benchmarks.figure2_canonical9.successor_v4 import paper_rubric_v4 as rubric

manifest = rubric.load_figure2_paper_rubric()
check_module_origins()
assert manifest.scorer_tree_sha256 == sys.argv[2], "Figure 2 v4 scorer digest pin changed"

class SealPlugin:
    def pytest_collection_finish(self, session):
        observed = sorted(item.nodeid for item in session.items)
        if observed != json.loads(sys.argv[3]):
            raise pytest.UsageError("Figure 2 sealed v4 node IDs differ from the frozen policy")

    def pytest_sessionfinish(self, session):
        check_module_origins()

raise SystemExit(pytest.main(sys.argv[4:], plugins=[SealPlugin()]))
"""
)


def git_env(tmpdir: Path) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in _GIT_COORDINATES
    }
    return dict(
        env, TMPDIR=str(tmpdir), GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1"
    )


def extract_seal(repo: Path, archive: Path, *, commit=None, tree=None) -> None:
    commit = FIGURE2_V4_SEAL_COMMIT if commit is None else commit
    tree = FIGURE2_V4_SEAL_TREE if tree is None else tree
    env = git_env(archive.parent)
    coordinates = subprocess.check_output(
        [
            "git",
            "rev-parse",
            f"{commit}^{{commit}}",
            f"{commit}^{{tree}}",
        ],
        cwd=repo,
        env=env,
        text=True,
    ).splitlines()
    if coordinates != [commit, tree]:
        raise RuntimeError("Figure 2 v4 seal commit or tree pin changed")

    paths = _ARCHIVE_PATHS[:3] if commit == FIGURE2_V3_SEAL_COMMIT else _ARCHIVE_PATHS
    with tempfile.TemporaryFile(dir=archive.parent) as payload:
        subprocess.run(
            ["git", "archive", commit, *paths],
            cwd=repo,
            env=env,
            stdout=payload,
            check=True,
        )
        payload.seek(0)
        with tarfile.open(fileobj=payload) as stream:
            members = stream.getmembers()
            for member in members:
                path = Path(member.name)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or not (member.isdir() or member.isfile())
                ):
                    raise RuntimeError(
                        "Unexpected path or file type in Figure 2 v4 seal archive"
                    )
            stream.extractall(archive, members=members, filter="data")


def verify_v3_seal(repo: Path, archive: Path) -> str:
    manifest_path = FIGURE2_ROOT / "figure2_paper_rubric_v3.json"
    manifest = (archive / manifest_path).read_bytes()
    assert manifest == (repo / manifest_path).read_bytes(), "v3 manifest bytes changed"
    script = (
        ARCHIVE_BOOTSTRAP
        + """
import json
from benchmarks.figure2_canonical9.evaluator.paper_rubric_v3 import load_figure2_paper_rubric, scorer_tree_sha256
from benchmarks.figure2_canonical9.evaluator.rubric_v1 import figure2_suite_projection_sha256
from benchmarks.figure2_canonical9.evaluator.safety_protocol_v1 import safety_protocol_sha256
manifest = json.loads((archive / 'benchmarks/figure2_canonical9/figure2_paper_rubric_v3.json').read_bytes())
assert manifest['suite_projection_sha256'] == figure2_suite_projection_sha256()
assert manifest['safety_protocol_sha256'] == safety_protocol_sha256()
check_module_origins()
digest = scorer_tree_sha256()
if digest == sys.argv[2]:
    load_figure2_paper_rubric()
print(digest)
check_module_origins()
"""
    )
    digest = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            script,
            str(archive.resolve()),
            FIGURE2_V3_SEAL_DIGEST,
        ],
        cwd=archive,
        text=True,
    ).strip()
    assert (
        digest == FIGURE2_V3_SEAL_DIGEST == json.loads(manifest)["scorer_tree_sha256"]
    ), "Figure 2 v3 scorer digest mismatch"
    return digest


def _file_hashes(archive: Path) -> dict[str, str]:
    result = {}
    for path in sorted(archive.rglob("*")):
        if path.is_file():
            with path.open("rb") as handle:
                result[path.relative_to(archive).as_posix()] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
    return result


def _replay(archive: Path, work: Path, output: Path, receipt: dict) -> None:
    policy = json.loads(
        (archive / FIGURE2_ROOT / "figure2_versioned_ci_v4.json").read_text(
            encoding="utf-8"
        )
    )
    expected = policy["expected_successor_nodes"]
    files = sorted({node.partition("::")[0] for node in expected})
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "HOME": str(work),
        "EASYICU_HOME": str(work / "easyicu"),
        "TMPDIR": str(work),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "EASYICU_DISABLE_PROVIDER_FILE_READ": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    junit = ET.Element("testsuites")
    results = receipt["files"]
    for relative in files:
        name = Path(relative).stem
        xml = work / f"{name}.xml"
        nodes = sorted(node for node in expected if node.partition("::")[0] == relative)
        command = [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _PYTEST_BOOTSTRAP,
            str(archive),
            FIGURE2_V4_SEAL_DIGEST,
            json.dumps(nodes),
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            "--tb=short",
            "-q",
            "-m",
            "",
            f"--basetemp={work / name}",
            f"--junitxml={xml}",
            relative,
        ]
        with (output / f"{name}.log").open("w", encoding="utf-8") as handle:
            io = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "text": True}
            with subprocess.Popen(command, cwd=archive, env=env, **io) as child:
                for i, line in enumerate(child.stdout):
                    if i == 0 and not results:
                        print(line, end="", flush=True)
                    handle.write(line)
                code = child.wait()
        suites = ET.parse(xml).getroot().findall("testsuite") if xml.is_file() else []
        junit.extend(suites)
        cases = [case for suite in suites for case in suite.findall("testcase")]
        results[relative] = {
            "pytest_exit": code,
            "expected_nodes": len(nodes),
            "nodes": len(cases),
            "skipped": sum(case.find("skipped") is not None for case in cases),
            "failed": sum(
                case.find("failure") is not None or case.find("error") is not None
                for case in cases
            ),
        }
    ET.ElementTree(junit).write(
        output / "sealed-v4-results.xml", encoding="utf-8", xml_declaration=True
    )
    if any(
        row["pytest_exit"]
        or row["nodes"] != row["expected_nodes"]
        or row["skipped"]
        or row["failed"]
        for row in results.values()
    ):
        raise RuntimeError("Figure 2 sealed v4 execution incomplete or failed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--git-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--receipt-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.receipt_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(os.getenv("TMPDIR") or tempfile.gettempdir()).resolve(strict=True)
    work = Path(tempfile.mkdtemp(prefix="figure2-sealed-v4-", dir=tmpdir))
    archive = work / "archive"
    archive.mkdir()
    started = time.monotonic()
    receipt = {
        "schema_version": "easyicu.figure2_sealed_v4_ci/1",
        "status": "failed",
        "seal_commit": FIGURE2_V4_SEAL_COMMIT,
        "seal_tree": FIGURE2_V4_SEAL_TREE,
        "scorer_sha256": FIGURE2_V4_SEAL_DIGEST,
        "archive": str(archive),
        "files": {},
    }
    try:
        extract_seal(args.git_root.resolve(), archive)
        receipt["sha256_before"] = _file_hashes(archive)
        for path in archive.rglob("*"):
            path.chmod(0o555 if path.is_dir() else 0o444)
        archive.chmod(0o555)
        try:
            _replay(archive, work, output, receipt)
        finally:
            receipt["sha256_after"] = _file_hashes(archive)
            if receipt["sha256_before"] != receipt["sha256_after"]:
                raise RuntimeError(
                    "Figure 2 sealed v4 replay changed frozen file bytes"
                )
        receipt["status"] = "passed"
    except (
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        ET.ParseError,
    ) as error:
        receipt["error"] = str(error)
    finally:
        # Restore write access to directories only so the archive can be removed.
        archive.chmod(0o755)
        for directory, subdirs, _ in os.walk(archive):
            for name in subdirs:
                (Path(directory) / name).chmod(0o755)
        shutil.rmtree(work)
        receipt["wall_seconds"] = round(time.monotonic() - started, 3)
        target = output / "sealed-v4-receipt.json"
        target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if receipt["status"] != "passed":
        print(receipt["error"], file=sys.stderr)
        return 1
    print(f"Figure 2 sealed v4 replay passed. Receipt: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
