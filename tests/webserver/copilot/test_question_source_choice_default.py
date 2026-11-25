"""Registered-source choices use export metadata and require explicit confirmation."""

from types import SimpleNamespace

import pytest

from easyicu.webserver import sources, study_contexts
from easyicu.webserver.pi_copilot import service as owner
from easyicu.webserver.pi_copilot.contracts import PiCopilotError, PiSessionRecord
from tools.walk.conversations import ConversationWalk

QUESTION = "Use the registered MIMIC-IV data for a study of specimen timing."
PROJECT = "synthetic-project"
SESSION = "pi_synthetic_choice"


def export(name, *, generated="2026-08-05T10:30:00", stays=120, **fields):
    return {**{
        "id": f"src_{name}", "path": f"/synthetic/{name}", "label": "MIMIC-IV",
        "ok": True, "database": "miiv", "version": "3.1", "generated": generated,
        "summary": {"stays": stays}, "modules": ["specimen", "cohort"],
        "concepts": ["specimen_marker"],
    }, **fields}


def offer(*rows, study=None):
    return owner.registered_sources_named_in_question({"sources": rows}, QUESTION, study=study)


def test_registry_planning_read_carries_choice_facts(tmp_path, monkeypatch):
    member = tmp_path / "specimen.csv"
    member.touch()
    (tmp_path / "easyicu_export_manifest.json").write_text(
        '{"database":"miiv","version":"3.1","exported_at":"2026-08-05T11:30:00",'
        '"cohort_report":{"selected":120},"files":'
        '[{"file":"specimen.csv","module":"specimen","concept_ids":["specimen_marker"]}]}'
    )
    row = sources._source_from_path(str(tmp_path), "MIMIC-IV", planning_metadata_only=True)
    assert row.get("generated") == "2026-08-05T11:30:00" and row.get("summary", {}).get("stays") == 120
    assert row.get("version") == "3.1" and row.get("concepts") == ["specimen_marker"]
    (tmp_path / "easyicu_export_manifest.json").write_text(
        '{"database":"miiv","files":[{"file":"specimen.csv","module":"specimen"}]}',
    )
    monkeypatch.setattr(sources, "_read_raw", lambda: {"sources": [row]})
    [restored] = sources.load_registry(planning_metadata_only=True, registered_only=True)["sources"]
    assert restored["generated"] == row["generated"] and restored["summary"]["stays"] == row["summary"]["stays"]


def test_same_label_exports_keep_distinct_registered_facts():
    first = export("first")
    second = export("second", generated="2026-08-05T11:30:00", stays=None)
    result = offer(first, second)
    by_path = {row.export_path_tail: row for row in result.choices}
    assert by_path["first"].generated_time != by_path["second"].generated_time
    assert by_path["first"].reference_release == "3.1" and by_path["first"].stays == 120
    assert by_path["first"].module_count == len(first["modules"])
    assert by_path["second"].stays is None and by_path["second"].short_id


def test_default_requires_coverage_then_uses_recency_project_and_cohort():
    old = export("old", generated="2026-08-01", stays=900)
    incomplete = export("incomplete", generated="2026-08-06", modules=["cohort"])
    uncovered = export("uncovered", generated="2026-08-06", concepts=["other_marker"])
    larger = export("larger", stays=300)
    current = export("current", stays=200)
    study = {
        "data_source": {"path": current["path"]}, "modules": ["specimen"],
        "execution_concepts": {"primary_exposure": "specimen_marker"},
    }
    rows = (old, incomplete, uncovered, larger, current)
    default = offer(*rows, study=study).default
    assert default.recommended_option_id == default.confirm_action == current["id"]
    assert default.recommendation_reason == "most_recent_complete_export"
    assert offer(*reversed(rows), study=study).default == default
    assert offer(*rows, study={**study, "data_source": {"path": old["path"]}}).default.recommended_option_id == larger["id"]
    assert offer(incomplete, uncovered, study=study).default.recommendation_reason == "coverage_unverified"


def test_dedup_merges_only_proven_identical_exports():
    same_content = {"content_digest": "a" * 64}
    first = export("first", **same_content)
    clone = export("clone", **same_content)
    original = export("original", manifest_sha256="b" * 64)
    alias = export("alias", path="/synthetic/./original", manifest_sha256="b" * 64)
    distinct = export("distinct", manifest_sha256=original["manifest_sha256"])
    result = offer(first, clone, original, alias, distinct, study={"data_source": {"path": clone["path"]}})
    assert {row.source_id for row in result.choices} == {clone["id"], distinct["id"], alias["id"]}
    deduped = offer(first, clone)
    assert len(deduped.choices) == 1 and deduped.default is not None


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", tmp_path / "studies.json")
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    rows = [
        export("recommended", generated="2026-08-06"),
        export("secondary", generated="2026-08-05"),
    ]
    monkeypatch.setattr(sources, "load_registry", lambda **kwargs: {"sources": rows})
    study = study_contexts.upsert_context({"id": "synthetic-study"})
    copilot = owner.PiCopilotService(store_path=tmp_path / "sessions.json")
    copilot.project_store.bind(PROJECT, study["id"])
    record = PiSessionRecord(
        session_id=SESSION, project_id=PROJECT, external_llm_opt_in=True,
        credentialed_data_in_history=False, binding=copilot._binding_for_context(study),
        data_source_authorization=copilot._new_session_data_authorization(study, agent_mode="research"),
    )
    copilot._save_record(record)
    yield copilot, record, study, rows
    copilot.close()


def test_typed_default_binds_only_on_confirmation_and_records_system(session, monkeypatch):
    copilot, record, study, rows = session
    for row in rows:
        row["content_digest"] = "c" * 64
    assert copilot._resolve_question_data_source(record, QUESTION) is False
    deduped = copilot._get_record(SESSION).data_source_authorization
    assert deduped.status == "pending" and len(deduped.question_source_choices) == 1
    for row in rows:
        del row["content_digest"]
    assert copilot._resolve_question_data_source(record, QUESTION) is False
    pending = copilot._get_record(SESSION).data_source_authorization
    assert pending.status == "pending" and pending.question_source_default is not None
    assert not study_contexts.get_context(study["id"])["data_source"]

    def confirm(row, digest, revision=study["revision"]):
        return copilot.authorize_data_source(
            SESSION, project_id=PROJECT, action="use_registered_source",
            database=row["database"], source_id=row["id"], confirm_recommended_default=True,
            expected_revision=revision, offer_sha256=digest,
        )

    from easyicu.webserver.pi_copilot import registered_source_offer as binding_owner

    def bind(context, params, *, load_context, project_workflow, source_registry):
        selected = next(row for row in source_registry["sources"] if row["id"] == params["bind_source_id"])
        before = load_context(None)
        updated = study_contexts.upsert_context({
            "id": before["id"], "data_source": {
                key: selected[key] for key in ("path", "label", "database")
            },
        })
        project_workflow(context, study_override=updated)
        assert not context.user_message and not context.user_turns
        return {"status": "ok"}

    monkeypatch.setattr(binding_owner.study_context_update, "update_study_context", bind)
    default = pending.question_source_default
    with pytest.raises(PiCopilotError, match="current recommended"):
        confirm(rows[1], default.card_sha256)
    with pytest.raises(PiCopilotError, match="current recommended"):
        confirm(rows[0], "0" * 64)
    with pytest.raises(PiCopilotError, match="current recommended"):
        confirm(rows[0], default.card_sha256, study["revision"] + 1)
    assert not study_contexts.get_context(study["id"])["data_source"]

    from easyicu.webserver.routes import pi_copilot as source_route

    monkeypatch.setattr(source_route, "get_pi_copilot_service", lambda: copilot)
    response = source_route.post_pi_copilot_data_source_authorization(
        SESSION, source_route.PiDataSourceAuthorizationRequest(
            project_id=PROJECT, action="use_registered_source", database=rows[0]["database"],
            source_id=rows[0]["id"], expected_revision=study["revision"],
            offer_sha256=default.card_sha256, confirm_recommended_default=True,
        ),
    )
    result = response["session"]["data_source_authorization"]
    assert result["status"] == "confirmed" and result.get("confirmation_source") == "system"
    assert result["question_source_default"]["recommended_option_id"] == rows[0]["id"]
    assert study_contexts.get_context(study["id"])["data_source"]["path"] == rows[0]["path"]
    assert not copilot.replay_store.question_wording_context(session_id=SESSION, project_id=PROJECT)["user_turns"]


def test_driver_posts_the_typed_default_as_system():
    default = offer(export("recent"), export("older", generated="2026-08-01")).default
    session = {"binding": {"study_revision": 3}, "data_source_authorization": {
        "status": "pending", "question_source_default": default.model_dump(),
    }}
    submitted = []

    class Driver(ConversationWalk):
        options = SimpleNamespace(approve_test_runs=True)

        def source(self):
            return {"id": default.recommended_option_id, "database": "miiv"}

        def _session_request(self, key, method, suffix, body):
            assert method == "POST" and suffix == "data-source-authorization"
            submitted.append(body)
            return {"session": {"data_source_authorization": {"status": "confirmed", "confirmation_source": "system"}}}

    driver = Driver()
    assert driver._confirm_source_forward_default("synthetic", session)
    assert submitted[0]["confirm_recommended_default"] is True
    assert submitted[0]["offer_sha256"] == default.card_sha256
    driver.options = SimpleNamespace(approve_test_runs=False)
    assert not driver._confirm_source_forward_default("synthetic", session)
    assert submitted == [submitted[0]]
