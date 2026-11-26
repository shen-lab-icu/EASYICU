import os
import re
from functools import partial
from hashlib import sha256
from json import dumps, loads
from pathlib import Path
from subprocess import run

from .locks import EditRefused as EditRefused
from .locks import IntegrityError, _gate, lock_catalog
from .locks import load_evolve_manifest as load_evolve_manifest

UNITS = {"skills": ".md", "rules": ".json"}
PROTECTED_KEYS = {"threshold", "value", "concept", "unit"}
UNITS_RX = r"(?:mmHg|cmH2O|mmol|µmol|μmol|mcg|µg|μg|mg|kg|ng|g|mL|dL|L|mEq|IU|bpm|sec|min|h|hr|s|d)"
NUMBER = re.compile(
    rf"(?<!\w)(?:[≥≤<>][ \t]*)?([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)"
    rf"(?:[ \t]*({UNITS_RX}(?:/{UNITS_RX})*|[%×]))?(?!\w|\.\d)",
    re.I,
)
CITATIONS = re.compile(
    rb"https?://|10\.\d+/|\bPMC(?:ID)?\s*:?\s*\d+|\bPMID\s*:?\s*\d+"
    rb"|(?<![a-z0-9])(?:RX|HO)\d+|\b(?:EVX|R1)[-_]?[a-z0-9]+\b|\bet\s+al\b",
    re.I,
)
canonical = partial(dumps, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _git(root, *args, patch=None):
    repo = root / ".git"
    _gate(args[0] == "init" or (repo.is_dir() and not repo.is_symlink()), "git")
    env = dict(
        PATH=os.environ.get("PATH", os.defpath),
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )
    for role in ("GIT_AUTHOR", "GIT_COMMITTER"):
        env[f"{role}_NAME"] = "EVO Harness"
        env[f"{role}_EMAIL"] = "evo@example.invalid"
    options = ("-c", "core.hooksPath=/dev/null", "--git-dir=.git", "--work-tree=.")
    cmd = ["git", *options, *args]
    res = run(cmd, cwd=root, env=env, input=patch, capture_output=True, umask=0o022)
    _gate(res.returncode == 0, "git")
    return res.stdout.strip()


def _names(content):
    front = re.match(rb"---\r?\n(.*?)^---[ \t]*\r?$", content, re.M | re.S)
    names = re.findall(rb"^name:[ \t]*([^\r\n]*)", front[1], re.M) if front else ()
    return tuple(os.fsdecode(name.strip()).strip("'\"") for name in names)


def _unit_id(path, content=None):
    if path.suffix != ".md":
        return path.stem
    names = _names(path.read_bytes() if content is None else content)
    return next(iter(names), path.stem)


def inventory(root: Path) -> list[dict]:
    _gate(root.is_dir() and root.resolve() == root.absolute(), "path", IntegrityError)
    entries = []
    for folder, suffix in (*UNITS.items(), (".", ".md")):
        _gate(not (root / folder).is_symlink(), "path", IntegrityError)
        pattern = "easyicu-*.md" if folder == "." else f"*{suffix}"
        for path in sorted((root / folder).glob(pattern)):
            _gate(path.is_file() and not path.is_symlink(), "path", IntegrityError)
            data = path.read_bytes()
            entry = {
                "path": path.relative_to(root).as_posix(),
                "unit_id": _unit_id(path, data),
                "kind": "skill" if suffix == ".md" else "validator",
                "sha256": sha256(data).hexdigest(),
            }
            entries.append(entry)
    return entries


def _locked(value, key=None):
    protected = isinstance(key, str) and key.removesuffix("s") in PROTECTED_KEYS
    if protected or type(value) in (int, float):
        return canonical(value)
    if isinstance(value, list):
        value = dict(enumerate(value))
    if isinstance(value, dict):
        return {k: lock for k, v in value.items() if (lock := _locked(v, k))}


def _unique_keys(pairs):
    data = dict(pairs)
    _gate(len(data) == len(pairs), "kind")
    return data


def _check(path, old, new):
    if path.suffix == ".md":
        return _gate(_names(old) == _names(new), "kind")
    before, after = (
        loads(content, object_pairs_hook=_unique_keys) for content in (old, new)
    )
    identity = {"rule_id", "validator", "kind"}
    _gate(set(after) <= identity | {"data", "sha256_of_data"}, "kind")
    for key in identity:
        _gate(isinstance(after[key], str) and after[key] == before[key], "kind")
    kind, data = after["kind"], canonical(after["data"])
    _gate(kind in {"required_statements", "paraphrase_set", "threshold"}, "kind")
    digest = sha256(data.encode()).hexdigest()
    _gate("sha256_of_data" not in before or "sha256_of_data" in after, "kind")
    _gate(after.get("sha256_of_data", digest) == digest, "kind")
    _gate(kind != "threshold" or data == canonical(before["data"]), "kind")
    _gate(_locked(before) == _locked(after), "literal")


class GitApplier:
    def __init__(self, allowlist, *, catalog: tuple[Path, int] | None = None):
        self.allowlist = set(allowlist)
        self.catalog = catalog

    def manifest(self, root: Path) -> dict[str, str]:
        signed = {row["path"]: row["sha256"] for row in inventory(root)}
        lock_catalog(self.catalog, signed)
        return signed

    def verify(self, root: Path, signed: dict[str, str]) -> None:
        try:
            _gate(self.manifest(root) == signed, "manifest mismatch", IntegrityError)
        except OSError as error:
            raise IntegrityError("inventory unreadable") from error

    def _patch(self, root, patch):
        stats = _git(root, "apply", "--numstat", "--summary", "-z", patch=patch)
        match = re.fullmatch(rb"\d+\t\d+\t([^\0]+)\0", stats)
        _gate(match and b"\0" not in patch, "patch")
        header, hunks = re.split(rb"\r?\n@@ ", patch, maxsplit=1)
        paths = [b"a/" + match[1], b"b/" + match[1]]
        tags = re.findall(rb"^(?:diff --git|---|\+\+\+) ([^\t\r\n]+)", header, re.M)
        _gate(tags in (paths, [b" ".join(paths), *paths]), "path")
        rel = Path(os.fsdecode(match[1]))
        root_skill = len(rel.parts) == 1 and rel.match("easyicu-*.md")
        _gate(root_skill or UNITS.get(rel.parent.as_posix()) == rel.suffix, "path")
        path = root / rel
        ancestry = (path, *path.absolute().parents)
        _gate(not any(part.is_symlink() for part in ancestry), "path")
        _gate(rel.as_posix() in self.allowlist, "allowlist")
        _git(root, "apply", "--check", "--index", patch=patch)
        return path, hunks

    def changed_units(self, root: Path, diff: str) -> set[str]:
        path, _ = self._patch(root, diff.encode())
        return {_unit_id(path)}

    def apply(self, root: Path, diff: str, message: str) -> str:
        patch = diff.encode()
        path, hunks = self._patch(root, patch)
        _gate(not _git(root, "status", "--porcelain"), "git")
        old = path.read_bytes()
        added = b"\n".join(re.findall(rb"^\+(.*)$", hunks, re.M))
        rule_id = rb'"rule_id"\s*:\s*"%s"' % re.escape(path.stem.encode())
        if path.suffix == ".json" and re.search(rb"(?m)^-\s*" + rule_id, hunks):
            added = re.sub(rule_id, b"", added, count=1)
        _gate(not CITATIONS.search(added), "literal")
        old_tokens = NUMBER.findall(old.decode().casefold())
        new_tokens = NUMBER.findall(added.decode().casefold())
        _gate(set(new_tokens) <= set(old_tokens), "literal")
        rel = path.relative_to(root).as_posix()
        committed = False
        try:
            _git(root, "apply", patch=patch)
            _check(path, old, path.read_bytes())
            _git(root, "commit", "--allow-empty-message", "-m", message, "--", rel)
            committed = True
        except (ValueError, KeyError, TypeError):
            raise EditRefused("kind") from None
        finally:
            if not committed:
                if _git(root, "diff", "--cached", "--name-only", "--", rel):
                    _git(root, "restore", "--source=HEAD", "--staged", "--", rel)
                _git(root, "checkout-index", "--force", "--", rel)
        return _git(root, "rev-parse", "HEAD").decode()

    def revert(self, root: Path, commit: str) -> str:
        _gate(root.resolve() == root.absolute(), "path")
        _git(root, "read-tree", "--reset", "-u", "--", commit)
        _git(root, "clean", "-ffdx")
        if _git(root, "diff", "--cached", "--raw"):
            _git(root, "commit", "-m", f"Restore {commit}")
        return _git(root, "rev-parse", "HEAD").decode()


def init_root(skills_src: Path, rules_src: Path | None, dest: Path) -> str:
    _gate(dest.resolve() == dest.absolute(), "path")
    if dest.exists():
        _gate(dest.is_dir() and not any(dest.iterdir()), "nonempty root")
    dest.mkdir(parents=True, exist_ok=True)
    for source, (folder, suffix) in zip((skills_src, rules_src), UNITS.items()):
        for path in source.glob(f"*{suffix}") if source else ():
            if path.is_file() and not path.is_symlink():
                target = dest / folder / path.name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(path.read_bytes())
                target.chmod(0o644)
    _git(dest, "init", "--template=")
    _git(dest, "add", "--force", ".")
    _git(dest, "commit", "--allow-empty", "-m", "Initialize EVO skills root")
    return _git(dest, "rev-parse", "HEAD").decode()
