"""Report job eligibility for this repo's workflow definitions after successful prerequisites."""

import fnmatch
import json
import re
import sys
from pathlib import Path

import yaml

DEV = "refs/heads/codex/dev9-expansion-20260917"
MAIN = "refs/heads/main"
CASES = (("push", DEV), ("push", "refs/heads/other"), ("pull_request", "refs/pull/1/merge"),
         ("push", "refs/tags/v0"), ("schedule", MAIN), ("workflow_dispatch", DEV))

def trigger(events, event, ref):
    if event not in events or event not in ("push", "pull_request"):
        return "yes" if event in events else ""
    rules = events[event] or {}
    if event == "push" and {"tags", "branches"} & rules.keys():
        _, kind, name = ref.split("/", 2)
        patterns = rules.get("tags" if kind == "tags" else "branches", [])
        if not any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
            return ""
    return "path" if not ref.startswith("refs/tags/") and rules.get("paths") and "**" not in rules["paths"] else "yes"

def guard(expression, event, ref, head=""):
    values = {"event_name": event, "ref": ref, "event.workflow_run.head_branch": head,
              "event.workflow_run.conclusion": "success"}
    expression = expression.strip().removeprefix("${{").removesuffix("}}")
    expression = expression.replace("github.event.workflow_run.head_repository.full_name == github.repository", "1")
    expression = re.sub(r"startsWith\(github.ref, '([^']*)'\)", lambda m: str(int(ref.startswith(m[1]))), expression)
    expression = re.sub(r"github\.([\w.]+) (==|!=) '([^']*)'",
                        lambda m: str(int((values[m[1]] == m[3]) == (m[2] == "=="))), expression)
    while match := re.search(r"\(([^()]*)\)", expression):
        expression = expression[:match.start()] + str(int(guard(match[1], event, ref))) + expression[match.end():]
    if not re.fullmatch(r"[01\s&|]+", expression):
        raise ValueError("Unsupported job condition")
    return any(all(term.strip() == "1" for term in part.split("&&")) for part in expression.split("||"))

def routes(file, on, workflows, event, ref):
    if direct := trigger(on, event, ref):
        yield direct, event, ref, ""
    listener = on.get("workflow_run") or {}
    head = ref.split("/", 2)[2]
    for upstream in workflows.values():
        if not trigger(upstream[True], event, ref):
            continue
        if "workflow_call" in on:
            for job in upstream["jobs"].values():
                if job.get("uses") == f"./.github/workflows/{file}" and guard(job.get("if", "1"), event, ref):
                    yield "call", event, ref, ""
        if upstream.get("name") in listener.get("workflows", []) and head in listener.get("branches", [head]):
            yield "run", "workflow_run", MAIN, head

def cell(job, label, event, ref, head=""):
    if not guard(job.get("if", "1"), event, ref, head):
        return ""
    matrix = job.get("strategy", {}).get("matrix", {})
    versions = matrix.get("python-version", [])
    if isinstance(versions, str):
        condition, choices = versions.rsplit(" && fromJSON", 1)
        versions = json.loads(re.findall(r"'(\[.*?\])'", choices)[not guard(condition, event, ref)])
    shards = f"×{len(matrix['shard'])}" if "shard" in matrix else ""
    return f"{label}:{'/'.join(map(str, versions))}{shards}" if versions else label

if __name__ == "__main__":
    try:
        workflows = {p.name: yaml.safe_load(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.yml"))}
        print("| Workflow · jobs | Dev9 | Other | PR | v* tag | Nightly | Dispatch |\n|---|---|---|---|---|---|---|")
        for file, workflow in workflows.items():
            active = [list(routes(file, workflow[True], workflows, *case)) for case in CASES]
            groups = {}
            for name, job in workflow["jobs"].items():
                row = tuple("+".join(filter(None, (cell(job, *route) for route in events))) or "—" for events in active)
                groups.setdefault(row, []).append(name)
            for row, jobs in groups.items():
                print("| " + " | ".join((f"{file} · {', '.join(jobs)}", *row)) + " |")
    except Exception as error:
        sys.exit(type(error).__name__)
