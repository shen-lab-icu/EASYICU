"""Synthetic state seeder for EasyICU web UI sweep (zero real patient data)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SYNTHETIC_DBS = (
    "zhejiang_eicu",
    "mimic_iv_demo",
    "synthetic_long_database_identifier_40chr",
)
LONG_PROJECT_TITLES = (
    "Synthetic ICU Research Project With Long Title Exceeding Eighty Characters For UI",
    "合成重症临床研究项目超长中文标题超过八十个字符用于界面布局溢出截断与多数据库芯片重叠巡检测试项目完整名称占位文本确保长度达到八十字符以上以验证窄屏与默认桌面视图表现",
)


def validate_private_dir(path: Path | str | None, *, label: str = "path") -> Path:
    if path is None or not str(path).strip():
        raise ValueError(f"{label} must be a non-empty path")
    raw = Path(str(path).strip()).expanduser()
    if raw.is_symlink() or (raw.exists() and raw.is_fifo()):
        raise ValueError(f"{label} must not be a symlink or FIFO")
    res = raw.resolve()
    real_home = (Path.home() / ".easyicu").resolve()
    for bad in (Path("/tmp"), Path("/dev/shm"), real_home):
        if res == bad or bad in res.parents:
            raise ValueError(f"{label} must not live under {bad}")
    return res


def validate_loopback_url(base_url: str | None) -> str:
    text = (base_url or "").strip().rstrip("/")
    p = urllib.parse.urlparse(text)
    ok = p.scheme == "http" and p.hostname in ("127.0.0.1", "localhost")
    if not (ok and p.port and p.username is None and p.password is None):
        raise ValueError("base_url must target loopback http://127.0.0.1:<port>")
    return text


def http_json(
    url: str, method: str = "GET", body: dict[str, Any] | None = None
) -> tuple[int, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, {"status": exc.code}


def _seed_pi_sessions(
    url: str, home: Path, pid: str, title: str, n: int = 32
) -> dict[str, Any]:
    init_body = {"project_id": pid, "title": title, "confirm_initialization": True}
    st, init = http_json(f"{url}/api/copilot/pi/projects/initialize", "POST", init_body)
    if st != 200 or not isinstance(init, dict) or not init.get("study_context_id"):
        raise RuntimeError(f"Failed to initialize synthetic project ({st})")
    sc_id = str(init["study_context_id"])
    sdir = home / ".easyicu" / "pi-agent" / "sessions"
    sdir.mkdir(parents=True, exist_ok=True)
    sessions: list[dict[str, Any]] = []
    for i in range(max(30, int(n))):
        sid, ts = f"pi_synth_{i:02d}", f"2026-11-30T01:{i % 60:02d}:00Z"
        sf = sdir / f"{sid}.jsonl"
        u = {"role": "user", "content": [{"type": "text", "text": f"Q{i}"}]}
        a = {"role": "assistant", "content": [{"type": "text", "text": f"A{i}"}]}
        rows = (
            {"type": "session", "id": sid, "timestamp": ts},
            {"type": "message", "id": f"m{i}u", "message": u},
            {"type": "message", "id": f"m{i}a", "message": a},
        )
        sf.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        en_t = f"Synthetic Conversation {i:02d} — Long Title Exceeding Eighty Characters For Guided Rail Overflow Check"
        zh_t = f"合成重症临床研究对话 {i:02d} — 超长中文标题超过八十个字符用于验证导航栏溢出截断与滚动条布局巡检完整占位文本确保长度满足八十字符以上要求"
        row: dict[str, Any] = {"schema_version": "easyicu.pi-copilot-session/2"}
        row.update(session_id=sid, project_id=pid, pi_session_id=sid)
        row.update(pi_session_file=str(sf), title=zh_t if i % 2 else en_t)
        row.update(agent_mode="research", language="zh" if i % 2 else "en")
        row.update(thinking_level="medium", binding={"study_context_id": sc_id})
        row.update(last_turn_status="done", last_message_job_id=f"job_{i:02d}")
        row.update(created_at=ts, updated_at=ts, conversation_updated_at=ts)
        sessions.append(row)
    store = home / ".easyicu" / "pi_copilot_sessions.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    pl: dict[str, Any] = {"schema_version": "easyicu.pi-copilot-store/2"}
    pl.update(updated_at="2026-11-30T01:59:00Z", sessions=sessions)
    store.write_text(json.dumps(pl, indent=2, ensure_ascii=False), encoding="utf-8")
    _, listed = http_json(f"{url}/api/copilot/pi/sessions?project_id={pid}&limit=100")
    n_l = len((listed or {}).get("sessions") or []) if isinstance(listed, dict) else 0
    return {
        "study_context_id": sc_id,
        "seeded_conversations": len(sessions),
        "listed": n_l,
    }


def seed_workspace(
    base_url: str, home_dir: Path | str, *, n_conversations: int = 32
) -> dict[str, Any]:
    url = validate_loopback_url(base_url)
    home = validate_private_dir(home_dir, label="home_dir")
    d_r = home / "synthetic_data_root_long_path_segment_for_settings_layout"
    p_r = home / "synthetic_projects_root_long_path_segment_for_settings_layout"
    d_r.mkdir(parents=True, exist_ok=True)
    p_r.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"ai_enabled": True, "data_mode": "demo"}
    cfg.update(data_dir=str(d_r), project_dir=str(p_r))
    st_set, _ = http_json(f"{url}/api/settings", "POST", cfg)
    reg_dbs: list[str] = []
    for db_id in SYNTHETIC_DBS:
        ddir = home / "synthetic_exports" / db_id
        ddir.mkdir(parents=True, exist_ok=True)
        (ddir / "sofa.csv").write_text("stay_id,charttime,sofa\n1,0,2\n2,0,3\n")
        (ddir / "crea.csv").write_text("stay_id,charttime,crea\n1,0,1.1\n2,0,1.4\n")
        body = {"path": str(ddir), "label": db_id}
        if http_json(f"{url}/api/workspaces/register", "POST", body)[0] == 200:
            reg_dbs.append(db_id)
    projs: list[dict[str, str]] = []
    for i, title in enumerate(LONG_PROJECT_TITLES):
        pdir = p_r / f"synth_project_{i:02d}"
        pdir.mkdir(parents=True, exist_ok=True)
        req = {"title": title, "project_dir": str(pdir)}
        st, body = http_json(f"{url}/api/guided/drafts", "POST", req)
        draft = body.get("draft") if st == 200 and isinstance(body, dict) else {}
        if isinstance(draft, dict) and draft.get("id"):
            projs.append({"id": str(draft["id"]), "title": title})
    if not projs:
        raise RuntimeError("Failed to seed synthetic guided draft projects")
    primary = projs[-1]
    pi = _seed_pi_sessions(url, home, primary["id"], primary["title"], n_conversations)
    out: dict[str, Any] = {"settings_status": st_set, "registered_dbs": reg_dbs}
    out.update(projects=projs, primary_project_id=primary["id"], **pi)
    return out
