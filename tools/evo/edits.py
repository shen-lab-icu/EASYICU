import os
import re
from functools import partial
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from subprocess import run
from typing import Protocol

# fmt: off
UNITS = {"skills": ".md", "rules": ".json"}
PROTECTED_KEYS = {"threshold", "thresholds", "value", "values", "concept", "concepts", "unit", "units"}
NUMBER = rb"(?<![\w.])[+-]?\d*\.?\d+(?:[eE][+-]?\d+)?(?!\w|\.\d)"
CITATIONS = rb"\b(10\.\d{4,9}/|[a-z][a-z0-9+.-]*://|www\.|PM(?:ID|CID)\b|PMC\d+\b|et\s+al\.|RX\d+|HO\d+)"
canonical = partial(dumps, sort_keys=True, separators=(",", ":"), allow_nan=False)

class EditRefused(RuntimeError): ...
class IntegrityError(RuntimeError): ...
def _gate(ok, reason, error=EditRefused):
    if not ok:
        raise error(reason) from None

def _git(root, *args, patch=None):
    env = {"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    _gate(args[0] == "init" or (root / ".git").is_dir() and not (root / ".git").is_symlink(), "path")
    for role in ("AUTHOR", "COMMITTER"):
        env.update({f"GIT_{role}_NAME": "EVO Harness", f"GIT_{role}_EMAIL": "evo@example.invalid"})
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "--git-dir=.git", "--work-tree=.", *args]
    result = run(cmd, cwd=root, env=env, input=patch, capture_output=True, umask=0o022)
    _gate(result.returncode == 0, "git")
    return result.stdout.strip()

def _name(content):
    front = re.match(rb"---\r?\n(.*?)^---[ \t]*\r?$", content, re.M | re.S)
    names = re.findall(rb"^name:[ \t]*([^\r\n]*)", front[1], re.M) if front else []
    return tuple(os.fsdecode(name.strip()).strip("'\"") for name in names)
def inventory(root: Path) -> list[dict[str, str]]:
    result = []
    _gate(root.is_dir() and root.resolve() == root.absolute(), "root", IntegrityError)
    for folder, suffix in UNITS.items():
        _gate(not (root / folder).is_symlink(), "path", IntegrityError)
        for path in sorted((root / folder).glob("*" + suffix)):
            _gate(path.is_file() and not path.is_symlink(), "path", IntegrityError)
            content = path.read_bytes()
            name = _name(content) if folder == "skills" else ()
            kind = "skill" if folder == "skills" else "validator"
            result.append(dict(path=f"{folder}/{path.name}", unit_id=next(iter(name), path.stem),
                               kind=kind, sha256=sha256(content).hexdigest()))
    return result

class Applier(Protocol):
    def manifest(self, root: Path) -> dict[str, str]:
        return {entry["path"]: entry["sha256"] for entry in inventory(root)}
    def verify(self, root: Path, signed: dict[str, str]) -> None:
        try:
            _gate(self.manifest(root) == signed, "manifest", IntegrityError)
        except OSError:
            raise IntegrityError("read") from None
    def changed_units(self, root: Path, diff: str) -> set[str]: ...
    def apply(self, root: Path, diff: str, message: str) -> str: ...
    def revert(self, root: Path, commit: str) -> str: ...

def _locked(value, key=None):
    if key in PROTECTED_KEYS or type(value) in (int, float):
        return canonical(value)
    if isinstance(value, list):
        value = dict(enumerate(value))
    if isinstance(value, dict):
        return {k: lock for k, v in value.items() if (lock := _locked(v, k))}
def _check(path, old, new):
    if path.suffix == ".md":
        return _gate(_name(old) == _name(new), "kind")
    before, after = loads(old), loads(new)
    identity = {"rule_id", "validator", "kind"}
    _gate(after.keys() <= identity | {"data", "sha256_of_data"}, "kind")
    for key in identity:
        _gate(isinstance(after[key], str) and before[key] == after[key], "kind")
    kind, data = after["kind"], canonical(after["data"])
    _gate(kind in {"required_statements", "paraphrase_set", "threshold"}, "kind")
    digest = sha256(data.encode()).hexdigest()
    _gate(after.get("sha256_of_data", digest) == digest, "kind")
    _gate(kind != "threshold" or canonical(before["data"]) == data, "kind")
    _gate(_locked(before) == _locked(after), "literal")

class GitApplier(Applier):
    def __init__(self, allowlist: set[str]):
        self.allowlist = set(allowlist)

    def _patch(self, root, patch):
        stats = _git(root, "apply", "--numstat", "--summary", "-z", patch=patch)
        match = re.fullmatch(rb"\d+\t\d+\t([^\0]+)\0", stats)
        _gate(match and b"\0" not in patch, "patch")
        header, _, hunks = patch.partition(b"\n@@ ")
        paths = [b"a/" + match[1], b"b/" + match[1]]
        markers = rb"^(?:diff --git|---|\+\+\+) ([^\t\n]+)"
        _gate(re.findall(markers, header, re.M) in (paths, [b" ".join(paths), *paths]), "path")
        rel = Path(os.fsdecode(match[1]))
        _gate(len(rel.parts) == 2 and rel.suffix == UNITS.get(rel.parts[0]), "path")
        path = root / rel
        _gate(not any(part.is_symlink() for part in (path, *path.absolute().parents)), "path")
        _gate(rel.as_posix() in self.allowlist, "allowlist")
        _git(root, "apply", "--check", "--index", patch=patch)
        return path, b"\n".join(re.findall(rb"^\+(.*)", hunks, re.M))

    def changed_units(self, root: Path, diff: str) -> set[str]:
        path, _ = self._patch(root, diff.encode())
        name = _name(path.read_bytes()) if path.suffix == ".md" else ()
        return {next(iter(name), path.stem)}

    def apply(self, root: Path, diff: str, message: str) -> str:
        patch = diff.encode()
        path, added = self._patch(root, patch)
        old = path.read_bytes()
        _gate(not re.search(CITATIONS, added, re.I), "literal")
        _gate(set(re.findall(NUMBER, added)) <= set(re.findall(NUMBER, old)), "literal")
        try:
            _git(root, "apply", patch=patch)
            _check(path, old, path.read_bytes())
            rel = path.relative_to(root).as_posix()
            _git(root, "commit", "--only", "--allow-empty-message", "-m", message, "--", rel)
        except Exception as error:
            path.write_bytes(old)
            _gate(isinstance(error, EditRefused), "kind")
            raise
        return _git(root, "rev-parse", "HEAD").decode()

    def revert(self, root: Path, commit: str) -> str:
        _gate(root.resolve() == root.absolute(), "path")
        _git(root, "read-tree", "--reset", "-u", "--", commit)
        _git(root, "clean", "-ffdx")
        if _git(root, "diff", "--cached", "--raw", "--no-renames"):
            _git(root, "commit", "-m", f"Restore {commit}")
        return _git(root, "rev-parse", "HEAD").decode()

def init_root(skills_src: Path, rules_src: Path | None, dest: Path) -> str:
    _gate(dest.resolve() == dest.absolute(), "destination")
    if dest.exists():
        _gate(dest.is_dir() and not any(dest.iterdir()), "destination")
    dest.mkdir(parents=True, exist_ok=True)
    for source, (folder, suffix) in zip((skills_src, rules_src), UNITS.items()):
        for path in source.glob("*" + suffix) if source is not None else ():
            if path.is_file() and not path.is_symlink():
                target = dest / folder / path.name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(path.read_bytes())
                target.chmod(0o644)
    _git(dest, "init", "--template=")
    _git(dest, "add", "--force", ".")
    _git(dest, "commit", "--allow-empty", "-m", "Initialize EVO skills root")
    return _git(dest, "rev-parse", "HEAD").decode()
