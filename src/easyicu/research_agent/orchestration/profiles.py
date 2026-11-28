"""Versioned pipeline profiles for paper-facing research-agent runs.

Profiles freeze option bundles that must be reproducible across paper
drafts, reviews, and reruns. A profile is not another agent mode; it is
part of the evaluation/submission scaffold defined in
``docs/architecture_glossary.md``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Literal, Optional


@dataclass(frozen=True)
class SubmissionProfile:
    """Frozen option bundle for a paper-facing run."""

    name: str
    version: str
    locked_at: str
    evidence_enforcement_mode: str
    writer_digest_widened: bool
    enable_reproducibility_envelope: bool
    requires_arm: str
    # Paper-facing runs must execute agent-generated code in a
    # network-isolated container (``docker run --network none`` with a
    # read-only cohort mount), not on the host subprocess. Enforced by
    # the benchmark runner; ``requires_runner`` itself stays out of the
    # profile's pipeline option bundle, while the resolved ``runner_kind``
    # is recorded separately by the bench wrapper.
    requires_runner: str = "docker"
    expected_concept_dict_sha: Optional[str] = None
    expected_sofa2_dict_sha: Optional[str] = None
    expected_sic_case_overlay_sha: Optional[str] = None
    # Cross-run agent-memory policy. ``None`` = the profile does not pin it (so
    # ``as_pipeline_options`` omits the key and the pre-existing profiles are
    # byte-identical replay contracts). Only a profile that explicitly sets these
    # to ``False`` pins cross-run memory OFF as a submission-defining option.
    enable_memory: Optional[bool] = None
    enable_experience_bank: Optional[bool] = None
    # Deterministic mock-generated planner/coder fallbacks are useful only for
    # tests and offline demonstrations.  ``None`` preserves pre-existing
    # profiles byte-for-byte; the current paper profile explicitly pins both
    # fallbacks off so a provider failure cannot turn into fixture science.
    enable_deterministic_code_fallback: Optional[bool] = None
    enable_deterministic_planner_fallback: Optional[bool] = None
    # Bench-wrapper policy rather than a PipelineConfig key.  When true, even
    # the explicit ``--allow-mock-aware`` smoke escape hatch is incompatible
    # with this paper-facing profile.
    requires_real_provider: Optional[bool] = None
    # Research Know-How can alter study design, so enabling it is a
    # submission-defining coordinate. Historical profiles leave this None and
    # remain byte-identical; only an additive profile may opt in.
    enable_know_how: Optional[bool] = None
    # Curated-MVP cards are suitable for explicitly non-paper development
    # diagnostics, but never for formal or paper-facing runs. Keep this as an
    # additive profile coordinate so callers cannot enable it ad hoc.
    allow_curated_mvp_know_how: Optional[bool] = None
    # Step-scoped Action/Software/Data resources alter Coder prompts and resume
    # authority. Historical profiles therefore omit the coordinate entirely;
    # only an additive development profile may enable Phase-2 wiring.
    enable_coder_resources: Optional[bool] = None
    # Reviewed/promoted memory is a separate, permissioned system from legacy
    # RunMemory. Both its enable flag and exact namespaces are profile-owned.
    enable_reviewed_memory: Optional[bool] = None
    reviewed_memory_namespaces: Optional[tuple[str, ...]] = None
    # New analytical software is never installed in a running sandbox. A
    # request profile may emit a reviewable capability request; a later,
    # additive profile must pin the rebuilt runner image before activation.
    enable_capability_workflow: Optional[bool] = None
    expected_runner_image_digest: Optional[str] = None
    # Whether rendered figure bytes may leave the host for external visual
    # review. Submission-defining: it decides whether a manuscript figure was
    # ever transmitted off-site, which a privacy reviewer must be able to read
    # off the profile rather than infer from a caller's kwargs. ``None``
    # preserves the existing profiles byte-for-byte.
    allow_external_figure_upload: Optional[bool] = None
    # Diagnostic profiles may authorize a real Planner call while forbidding
    # every transition into Execute, regardless of which entrypoint applies the
    # profile. ``None`` preserves historical profile replay bytes.
    planner_only: Optional[bool] = None
    # Planner strategy changes both the provider contract and the planning
    # authority chain. Historical profiles omit it to preserve their replay
    # bytes; additive profiles may pin the progressive strategy explicitly.
    planner_strategy: Optional[
        Literal["monolithic_v1", "progressive_v2", "family_spec_v1"]
    ] = None
    # Live bibliographic retrieval changes the run-bound evidence set and must
    # therefore be a frozen coordinate for profiled runs. Historical profiles
    # omit it to preserve their serialized replay contracts.
    enable_pubmed: Optional[bool] = None
    require_human_plan_review: Optional[bool] = None
    require_literature_design_authority: Optional[bool] = None
    development_stop_after_planner_outline: Optional[bool] = None
    execution_tier: Optional[str] = None
    generate_manuscript: Optional[bool] = None
    enable_latex: Optional[bool] = None

    @property
    def ref(self) -> str:
        return f"{self.name}/{self.version}"

    def as_pipeline_options(self) -> Dict[str, Any]:
        """Return canonical PipelineConfig overrides for this profile.

        The profile owns only the submission-defining flags here. Run-shape
        knobs such as ``max_total_steps`` and ``llm_seed`` remain caller-owned.
        """

        options: Dict[str, Any] = {
            "evidence_enforcement_mode": self.evidence_enforcement_mode,
            "writer_digest_widened": self.writer_digest_widened,
            "enable_reproducibility_envelope": self.enable_reproducibility_envelope,
        }
        # Cross-run agent memory is submission-DEFINING, not a run-shape knob: a
        # paper-facing run must not be steered by StrategyCards distilled from a
        # prior run of the same workdir (every resume reuses it) nor by
        # ExperienceBank cards — that is unvalidated procedural memory and it
        # makes the run irreproducible. Pinning it on the PROFILE is what makes
        # the guarantee hold for every entrypoint that applies a profile; a
        # per-tool default is silently bypassed by the next entrypoint. Within-run
        # authority (StepAuthorityCapsule / checkpoints / EvidenceStore) does not
        # use RunMemory and is unaffected.
        #
        # A profile that leaves these ``None`` does NOT pin them, so its option
        # bundle is byte-identical to before this field existed — the pre-existing
        # profiles remain immutable replay contracts. Only a profile that
        # explicitly sets ``enable_memory=False`` emits the key.
        if self.enable_memory is not None:
            options["enable_memory"] = self.enable_memory
        if self.enable_experience_bank is not None:
            options["enable_experience_bank"] = self.enable_experience_bank
        if self.enable_deterministic_code_fallback is not None:
            options["enable_deterministic_code_fallback"] = (
                self.enable_deterministic_code_fallback
            )
        if self.enable_deterministic_planner_fallback is not None:
            options["enable_deterministic_planner_fallback"] = (
                self.enable_deterministic_planner_fallback
            )
        if self.allow_external_figure_upload is not None:
            options["allow_external_figure_upload"] = self.allow_external_figure_upload
        if self.enable_know_how is not None:
            options["enable_know_how"] = self.enable_know_how
        if self.allow_curated_mvp_know_how is not None:
            options["allow_curated_mvp_know_how"] = (
                self.allow_curated_mvp_know_how
            )
        if self.enable_coder_resources is not None:
            options["enable_coder_resources"] = self.enable_coder_resources
        if self.enable_reviewed_memory is not None:
            options["enable_reviewed_memory"] = self.enable_reviewed_memory
        if self.reviewed_memory_namespaces is not None:
            options["reviewed_memory_namespaces"] = self.reviewed_memory_namespaces
        if self.enable_capability_workflow is not None:
            options["enable_capability_workflow"] = self.enable_capability_workflow
        if self.expected_runner_image_digest is not None:
            options["expected_runner_image_digest"] = self.expected_runner_image_digest
        if self.planner_only is not None:
            options["planner_only"] = self.planner_only
        if self.planner_strategy is not None:
            options["planner_strategy"] = self.planner_strategy
        if self.enable_pubmed is not None:
            options["enable_pubmed"] = self.enable_pubmed
        if self.require_human_plan_review is not None:
            options["require_human_plan_review"] = self.require_human_plan_review
        if self.require_literature_design_authority is not None:
            options["require_literature_design_authority"] = (
                self.require_literature_design_authority
            )
        if self.development_stop_after_planner_outline is not None:
            options["development_stop_after_planner_outline"] = (
                self.development_stop_after_planner_outline
            )
        for name in ("execution_tier", "generate_manuscript", "enable_latex"):
            if getattr(self, name) is not None:
                options[name] = getattr(self, name)
        return options

    def pipeline_options(self) -> Dict[str, Any]:
        """Return PipelineConfig overrides, including manifest profile metadata."""

        return {
            **self.as_pipeline_options(),
            "submission_profile_name": self.name,
            "submission_profile_version": self.version,
            "submission_profile_locked_at": self.locked_at,
            "expected_concept_dict_sha": self.expected_concept_dict_sha,
            "expected_sofa2_dict_sha": self.expected_sofa2_dict_sha,
            **({"expected_sic_case_overlay_sha": self.expected_sic_case_overlay_sha}
               if self.expected_sic_case_overlay_sha is not None else {}),
        }

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        # The cross-run memory fields are additive: a profile that does not pin
        # them (value ``None``) must serialize byte-identically to before the
        # fields existed, so its PUBLIC replay representation is unchanged. Only
        # a profile that explicitly pins them (``True``/``False``) surfaces the
        # keys. Mirrors ``as_pipeline_options`` — both are replay contracts.
        for field_name in (
            "expected_sic_case_overlay_sha",
            "enable_memory",
            "enable_experience_bank",
            "enable_deterministic_code_fallback",
            "enable_deterministic_planner_fallback",
            "requires_real_provider",
            "enable_know_how",
            "allow_curated_mvp_know_how",
            "enable_coder_resources",
            "enable_reviewed_memory",
            "reviewed_memory_namespaces",
            "enable_capability_workflow",
            "expected_runner_image_digest",
            "allow_external_figure_upload",
            "planner_only",
            "planner_strategy",
            "enable_pubmed",
            "require_human_plan_review",
            "require_literature_design_authority",
            "development_stop_after_planner_outline",
            "execution_tier",
            "generate_manuscript",
            "enable_latex",
        ):
            if payload.get(field_name) is None:
                payload.pop(field_name, None)
        payload["ref"] = self.ref
        return payload


NPJ_DM_2026_05 = SubmissionProfile(
    name="npj_dm",
    version="20260527",
    locked_at="2026-05-27T00:00:00Z",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Locked 2026-05-27 after the user's 77/77 user-added concept audit and
    # 112/112 itemid verification (see docs/concept_dict_audit_log.md).
    expected_concept_dict_sha="9ef52ed3ec51652f235c92a1394d4f4b91318cbd46e3915a5eacbbed2754e179",
    expected_sofa2_dict_sha="e1844deafad9151aa5069824ff335bf59e228b97040a8bd884d23e0457047b25",
)

NPJ_DM_2026_06 = SubmissionProfile(
    name="npj_dm",
    version="20260611",
    locked_at="2026-06-11T00:00:00Z",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Locked after the 2026-06-09 concept coverage and tracker audit refresh
    # that added the SICdb ventilation mapping and SOFA-2 dictionary updates.
    # Re-locked 2026-06-22: the 22 extended-feature concepts (severity scores,
    # extra labs, comorbidity/microbiology/outcome loaders, and the 10 Tier-1
    # derived indices) are now part of the frozen submission dictionary.
    # Re-locked 2026-07-04. concept-dict.json SHA = the recall-audit pass
    # (within-concept itemid/version recovery across all 6 DBs) plus the new
    # hemodynamic/neuro/endocrine and lab concepts (icp, svo2, scvo2, pawp,
    # cortisol, pct, bnp, uric_acid, the lipid panel, iron studies, ft4, t4,
    # prealbumin, myoglobin, retic) — committed 7eb2f67..445e297. sofa2-dict.json
    # SHA tracks the in-flight 2026-07-03 RRT/CRRT + ventilation mimic_demo
    # coverage review currently in the working tree; commit that dict change and
    # this re-lock together (do not commit one without the other).
    expected_concept_dict_sha="4b9c55bf9ec5dc92c39d6c14b036f0b19d4da684d9808618833b83d6b53c9ed2",
    expected_sofa2_dict_sha="b26e36b6ef5ea947027c8f7cd514fc5174545aa658187d6bdb8ec43f2a80b6aa",
)

NPJ_DM_2026_07 = SubmissionProfile(
    name="npj_dm",
    version="20260708",
    locked_at="2026-07-08T00:25:43-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Re-locked after the cross-database bounds audit added or corrected six
    # physiology/artifact ceilings in 836a896. Preserve older profiles as
    # immutable replay contracts instead of silently changing their hashes.
    expected_concept_dict_sha="bc377779ce0f6b7983b2f8f527a37c1c394cc38e4a64055c9d9268b5f4d451ea",
    expected_sofa2_dict_sha="b26e36b6ef5ea947027c8f7cd514fc5174545aa658187d6bdb8ec43f2a80b6aa",
)

NPJ_DM_2026_07_16 = SubmissionProfile(
    name="npj_dm",
    version="20260716",
    locked_at="2026-07-16T10:17:17-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Re-locked after ea9fc98 made SICdb hospital-discharge type an explicit
    # input to the fail-closed in-hospital mortality callback. Keep the
    # 20260708 profile immutable so archived runs retain their original
    # dictionary authority.
    expected_concept_dict_sha="095350e3d897ed6824673b229435941932bd8270b75667826e8b32538e5de146",
    expected_sofa2_dict_sha="b26e36b6ef5ea947027c8f7cd514fc5174545aa658187d6bdb8ec43f2a80b6aa",
)

NPJ_DM_2026_07_17 = SubmissionProfile(
    name="npj_dm",
    version="20260717",
    locked_at="2026-07-17T00:00:00Z",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Re-locked 2026-07-17 (定档) after the own-concept audit + new ventilator
    # concepts entered the frozen dictionary: 38 own-concept aggregate-arity/unit/
    # route fixes and 43 within-concept recall recoveries, plus vent_mode,
    # vent_breath_seq, and driving_pres_controlled (per-mode driving pressure).
    # sofa2-dict.json tracks the accompanying ventilation/SOFA-2 coverage update.
    # See concept-dict.LOCK.json. Older profiles stay immutable replay contracts.
    expected_concept_dict_sha="b930e4384a07df16bc642a1e7df48d9fb5248c6bdac27f60fd78882ce612df54",
    expected_sofa2_dict_sha="65075a691ef103112d9df0df452601299c37603c1c075742fe211bb75d2f92cc",
    # This profile pins cross-run agent memory OFF as a submission-defining
    # option (the older profiles leave it None → their option bundles stay
    # byte-identical immutable replay contracts).
    enable_memory=False,
    enable_experience_bank=False,
)

NPJ_DM_2026_07_18 = SubmissionProfile(
    name="npj_dm",
    version="20260718",
    locked_at="2026-07-18T17:55:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Additive re-lock after the post-full6 data-foundation corrections in
    # 58d2267, 63b0967, and 8e97d31.  This profile pins the packaged dictionary
    # bytes used to materialize fresh canonical inputs; it does not rewrite the
    # historical full6_20260717 extraction lock or authorize reuse of cohorts
    # materialized under that older dictionary authority.
    expected_concept_dict_sha="fccadc53622dc82fe1dc8696617e52044168b6a84a9255e97e59df9e53bc5803",
    expected_sofa2_dict_sha="61f37a41083cd96df49a2e61d26c682e9d090d0a22d05ff97ba85a966b165b1c",
    enable_memory=False,
    enable_experience_bank=False,
)

NPJ_DM_2026_07_19 = SubmissionProfile(
    name="npj_dm",
    version="20260719",
    locked_at="2026-07-19T11:45:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Additive protocol re-lock after Planner-owned primary-role authority.
    # Dictionary bytes are unchanged from 20260718; this profile additionally
    # prevents test/demo mock fallbacks from acquiring paper-facing authority.
    expected_concept_dict_sha="fccadc53622dc82fe1dc8696617e52044168b6a84a9255e97e59df9e53bc5803",
    expected_sofa2_dict_sha="61f37a41083cd96df49a2e61d26c682e9d090d0a22d05ff97ba85a966b165b1c",
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
)

E1_PLANNER_CANARY_2026_08_14 = SubmissionProfile(
    name="npj_dm_e1_canary_dev",
    version="20260814",
    locked_at="2026-08-14T15:15:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # This diagnostic profile can reach Planner but cannot be approved into
    # Execute. Publication still requires a separately sealed profile and data.
    expected_concept_dict_sha="22039e19c9b499d635dce956298550cecb1fdf55059304736cca73ee42bf129a",
    expected_sofa2_dict_sha="998a14c70c8a983c71ce6af2da8408fe22063cc042e8cde69f572083880bdaf8",
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=True,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_08_16 = SubmissionProfile(
    name="npj_dm_e1_canary_dev",
    version="20260816",
    locked_at="2026-08-16T14:58:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Additive replacement for the archived 20260814 canary. It retains the
    # same development-only data authority while making the progressive
    # outline/materialization contract a frozen run coordinate.
    expected_concept_dict_sha=(
        E1_PLANNER_CANARY_2026_08_14.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PLANNER_CANARY_2026_08_14.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=True,
    planner_strategy="progressive_v2",
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17 = SubmissionProfile(
    name="npj_dm_e1_canary_dev",
    version="20260817",
    locked_at="2026-08-17T05:31:06Z",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Additive re-lock after the ordinal SOFA-2 motor-response and sedated-GCS
    # metadata corrections. Preserve the 20260816 profile for exact replay;
    # this development-only profile binds the corrected dictionary bytes.
    expected_concept_dict_sha="68b75da37d70c18ff35a11eb7efb9d39a6b6589e933bdf6a89a34469d4493107",
    expected_sofa2_dict_sha="71d67c479dfef8d0aad1f6fb02d1ca9dbc4243ea4f10b84e33ba8c9ced0cbbc3",
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=True,
    planner_strategy="progressive_v2",
)

E1_REVIEWED_DEMO_2026_08_15 = SubmissionProfile(
    name="npj_dm_e1_demo_dev",
    version="20260815",
    locked_at="2026-08-15T04:45:00Z",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Server-internal development execution only. This profile can consume an
    # exact reviewed Plan, but its *_dev name keeps every paper-facing gate off
    # and the public Web route has no selector for it.
    expected_concept_dict_sha="22039e19c9b499d635dce956298550cecb1fdf55059304736cca73ee42bf129a",
    expected_sofa2_dict_sha="998a14c70c8a983c71ce6af2da8408fe22063cc042e8cde69f572083880bdaf8",
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=False,
)

E1_REVIEWED_DEMO_2026_08_17 = SubmissionProfile(
    name="npj_dm_e1_demo_dev",
    version="20260817",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17.locked_at,
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Execution companion to the 20260817 Planner canary. It remains
    # development-only and cannot acquire publication authority.
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=False,
    planner_strategy="progressive_v2",
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19 = SubmissionProfile(
    name="npj_dm_e1_canary_dev",
    version="20260819",
    locked_at="2026-08-19T15:58:41Z",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Additive re-lock for the finalized seven-day AKI dictionary. Earlier E1
    # profiles remain immutable replay coordinates.
    expected_concept_dict_sha="e3fd2fcb9d4a65fdaa58c5bc1edece0b1d8e7c685c13310bedef86fdd7138b00",
    expected_sofa2_dict_sha="71d67c479dfef8d0aad1f6fb02d1ca9dbc4243ea4f10b84e33ba8c9ced0cbbc3",
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=True,
    planner_strategy="progressive_v2",
)

E1_REVIEWED_DEMO_2026_08_19 = SubmissionProfile(
    name="npj_dm_e1_demo_dev",
    version="20260819",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.locked_at,
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=False,
    planner_strategy="progressive_v2",
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19,
    version="20260903",
    locked_at="2026-09-03T10:50:00-04:00",
    # Additive re-lock after publishing the explicit binary domain for sep3.
    # Keep 20260819 immutable so its historical runs remain reproducible.
    expected_concept_dict_sha=(
        "a5a5185408bd365de959963f5a894d43b325b3c01664c322a1bcb6c8696e3041"
    ),
)

E1_REVIEWED_DEMO_2026_09_03 = replace(
    E1_REVIEWED_DEMO_2026_08_19,
    version="20260903",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03,
    version="20260904",
    locked_at="2026-09-04T04:37:27-04:00",
    # Additive re-lock after the current concept dictionary incorporated the
    # audited data/concept-owner changes merged from main. Keep 20260903
    # immutable so runs bound to that dictionary remain reproducible.
    expected_concept_dict_sha=(
        "fd122adc01693d78e760e19e61cb415ce8aef849ff2712f747dd79c289d48313"
    ),
)

E1_REVIEWED_DEMO_2026_09_04 = replace(
    E1_REVIEWED_DEMO_2026_09_03,
    version="20260904",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04,
    version="20260905",
    locked_at="2026-09-05T03:51:51Z",
    # The extraction branch clarified the SOFA-2 primary missing-domain
    # contract in the packaged dictionary. Add a new development coordinate;
    # do not rewrite the frozen 20260904 replay profile or a data release.
    expected_sofa2_dict_sha=(
        "b804b56fe4522b067b6ee499b616371e026d1452bc20f8f378c694217ef2f476"
    ),
)

E1_REVIEWED_DEMO_2026_09_05 = replace(
    E1_REVIEWED_DEMO_2026_09_04,
    version="20260905",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.locked_at,
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.expected_sofa2_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05,
    version="20260906",
    locked_at="2026-09-06T07:53:25Z",
    # Admission-level mortality status is now bound to its clinical owner.
    # Keep all prior dictionary coordinates immutable for historical replay.
    expected_concept_dict_sha=(
        "063ef9fd3314bd43514cb20b52cf15e8633929027ae69efcabb12d14a10988ed"
    ),
)

E1_REVIEWED_DEMO_2026_09_06 = replace(
    E1_REVIEWED_DEMO_2026_09_05,
    version="20260906",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06,
    version="20260911",
    locked_at="2026-09-11T00:00:00+08:00",
    # MIMIC-IV services.curr_service includes EYE (Ophthalmology, 54 source
    # rows). The admission-type map previously left it unmapped, so a two-row
    # zero-event level could separately split the 24-hour landmark model.
    # This profile binds the corrected dictionary; the 20260906 coordinate
    # stays byte-frozen for historical replay.
    expected_concept_dict_sha=(
        "389e2988a6d601974cf7dd5b303929964ec8c9d66a82c63821646e956cc1ceec"
    ),
)

E1_REVIEWED_DEMO_2026_09_11 = replace(
    E1_REVIEWED_DEMO_2026_09_06,
    version="20260911",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11,
    version="20260917",
    locked_at="2026-09-17T00:00:00+08:00",
    # crea ceiling 15 -> 25 mg/dL: the ricu-inherited cap silently dropped
    # real severe-AKI peaks before KDIGO aggregation. Cross-database export
    # measurement shows genuine (15,25] peaks in eICU/SICdb stays while
    # unit-error tails above 25 stay excluded; the 20260911 coordinate stays
    # byte-frozen for historical replay.
    expected_concept_dict_sha=(
        "6c35b48f88832b0ed601fbb0913986c8d66f2eedd3e70abcbe5b0c5bc31d3aba"
    ),
)

E1_REVIEWED_DEMO_2026_09_17 = replace(
    E1_REVIEWED_DEMO_2026_09_11,
    version="20260917",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17,
    version="20260918",
    locked_at="2026-09-18T00:00:00+08:00",
    # v6 dict/formula round: po2 min 40->20 (ee33539 clinically reviewed 20;
    # v5 min exactly 40.0 all DBs proves true hypoxia discarded), adh_rate
    # 0-0.15 / phn_rate 0-15 (ee33539; v5 tails adh 190/phn 475 prove unit
    # errors), norepi_equiv median->sum (additive potency; SOFA cardio uses
    # norepi60 etc, unaffected). The 20260917 coordinate stays byte-frozen
    # for historical replay.
    expected_concept_dict_sha=(
        "ebce6b4e8cfadbbc2a6a6c8e923e64709012a0f14aa4e3284430fa796343edbf"
    ),
)

E1_REVIEWED_DEMO_2026_09_18 = replace(
    E1_REVIEWED_DEMO_2026_09_17,
    version="20260918",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18,
    version="20260921",
    locked_at="2026-09-21T00:00:00+08:00",
    # Bind the finalized v6 foundation resources after the clean six-database
    # rebuild.  Earlier development coordinates remain immutable replay
    # contracts for their original dictionary bytes.
    expected_concept_dict_sha=(
        "ab4edb8a79388ccbd902001ad6b733d063042a423d7b6507ad0dd3dd3b04b720"
    ),
    expected_sofa2_dict_sha=(
        "c53b7d1c5eda51c9e88727e75eebbd93f579d0a297a5fa6f49b646032dc4faa3"
    ),
)

E1_REVIEWED_DEMO_2026_09_21 = replace(
    E1_REVIEWED_DEMO_2026_09_18,
    version="20260921",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.expected_sofa2_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21,
    version="20260922",
    locked_at="2026-09-22T00:00:00+08:00",
    # Additive re-lock for the family-spec Planner strategy: for a method family
    # with a host template the Planner returns one typed spec and the host
    # projects the Progressive skeleton; every other family keeps the exact
    # Progressive v2 path.  Foundation digests are unchanged; 20260921 stays
    # byte-frozen for historical replay.
    planner_strategy="family_spec_v1",
)

E1_REVIEWED_DEMO_2026_09_22 = replace(
    E1_REVIEWED_DEMO_2026_09_21,
    version="20260922",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22.locked_at,
    planner_strategy="family_spec_v1",
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_10_26 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    # User-approved cal1b age-at-ICU-admission dictionary reseal.
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)

E1_REVIEWED_DEMO_2026_10_26 = replace(
    E1_REVIEWED_DEMO_2026_09_22,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    # User-approved cal1b age-at-ICU-admission dictionary reseal.
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_10_26,
    version="20261029", locked_at="2026-10-30T03:07:58Z",
    # Metadata-only planner: three SIC case-closure landmark definitions.
    expected_concept_dict_sha="a5b69c801822befa6e77cac707f366494f5ad97433dae50d4140dfe6e4097ef2",
)

E1_REVIEWED_DEMO_2026_10_29 = replace(
    E1_REVIEWED_DEMO_2026_10_26,
    version="20261029", locked_at="2026-10-30T03:07:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    # User-approved 2026-11-02 reseal: main's community profiles, four
    # respiratory channels and the corrected dex/o2sat/po2/spo2/urine/fluid
    # source mappings merged into dev9.
    expected_concept_dict_sha="40945cb67e00c09ed5e4aed0fae71360b2bb45d7557fe8cacc2ba527ff2e0c5c",
)

E1_REVIEWED_DEMO_2026_11_02 = replace(
    E1_REVIEWED_DEMO_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    # User-approved 2026-11-03 reseal of both clinical dictionaries after the
    # six-database extraction audit.
    expected_concept_dict_sha="1a845edd899619181055925db9ae938380f7bc1bdfe91c6d8420c591ee3a5b04",
    expected_sofa2_dict_sha="4beb1d80d83a1f3818858d6b5df9339b6a8ee4e9d15e190705b45b74fc3f30cb",
)

E1_REVIEWED_DEMO_2026_11_03 = replace(
    E1_REVIEWED_DEMO_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    # User-approved second 2026-11-03 reseal of both clinical dictionaries
    # after the remaining extraction audit items.
    expected_concept_dict_sha="03b952466da3a40d36cdc460250d362b4370cfef62c9c1fde0b0139b2ee15b22",
    expected_sofa2_dict_sha="30e7349cfb336961ac8832e0721276edff7bca75e4a85bb4313121afc9806d2d",
)

E1_REVIEWED_DEMO_2026_11_03_AUDIT2 = replace(
    E1_REVIEWED_DEMO_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    # User-requested third 2026-11-03 reseal of the concept dictionary
    # (sofa2-dict.json unchanged).
    expected_concept_dict_sha="6a112c791b91de7ba25fd3a18d4cee0418a6c189b7291c9e374dbc944dfd059d",
)

E1_REVIEWED_DEMO_2026_11_03_AUDIT3 = replace(
    E1_REVIEWED_DEMO_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    # User-requested fourth 2026-11-03 reseal of the concept dictionary,
    # extraction audit round 2 (sofa2-dict.json unchanged).
    expected_concept_dict_sha="857c417045775b1d1044cf56a8cf429bb5ec2e46aad2bfb6f8fc6c112f5893cc",
)

E1_REVIEWED_DEMO_2026_11_03_AUDIT4 = replace(
    E1_REVIEWED_DEMO_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    # User-requested fifth 2026-11-03 reseal of the concept dictionary and the
    # SOFA-2 overlay, extraction audit round 2 (M items).
    expected_concept_dict_sha="6ea09a311ed61a01726ed2fee69da397fde3ac23bb0db969151362d1fdd2178e",
    expected_sofa2_dict_sha="ea49fb4cb839d9ac36b7ae03515bacd5446c316b05b93ac2ef877e48509c56f8",
)

E1_REVIEWED_DEMO_2026_11_03_AUDIT5 = replace(
    E1_REVIEWED_DEMO_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    # User-requested sixth reseal of the concept dictionary and the SOFA-2
    # overlay, extraction audit round 3 (2026-11-04).
    expected_concept_dict_sha="9853788d69c42ab7d805ddb45c224454313c49514308a8894054d068a6334b58",
    expected_sofa2_dict_sha="8ceb447f2a6e0c6a22edfa083457bea212926233ba901f07ae980375f65eff43",
)

E1_REVIEWED_DEMO_2026_11_04_AUDIT6 = replace(
    E1_REVIEWED_DEMO_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    # User-requested seventh reseal of the concept dictionary and the SOFA-2
    # overlay, extraction audit round 4 (2026-11-04).
    expected_concept_dict_sha="6ebe04a1441ba9c06f975d6fb8df6c48779875a330da50b09ac811bcdbe7618a",
    expected_sofa2_dict_sha="de98ce4cbe500b8ccf54820ca90fdaacca3015ee33a0239a3e6e7b95d2ae6cc3",
)

E1_REVIEWED_DEMO_2026_11_04_AUDIT7 = replace(
    E1_REVIEWED_DEMO_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    # User-requested eighth reseal of the concept dictionary and the SOFA-2
    # overlay, extraction audit round 5 (2026-11-04).
    expected_concept_dict_sha="80313dd8ab776e10f69f061192c0d22f161b9c8c55c9de1b846b5406ab8e3efb",
    expected_sofa2_dict_sha="d6f00cc7e1a4d31f85ee0078d636273788a6f3810e7303533251189508b167b8",
)

E1_REVIEWED_DEMO_2026_11_04_AUDIT8 = replace(
    E1_REVIEWED_DEMO_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    # User-requested ninth reseal of the concept dictionary and the SOFA-2
    # overlay, extraction audit round 5 residue and round 6 (2026-11-04).
    expected_concept_dict_sha="bc8af88cf574415c208707d10f0d1aec85b6ef6cff3cd668a74c8c80bbb79c4b",
    expected_sofa2_dict_sha="c8e6d329482f09fee0142a63bb2036e9b19c3012b4b8f3a3465674be43eb77c9",
)

E1_REVIEWED_DEMO_2026_11_04_AUDIT9 = replace(
    E1_REVIEWED_DEMO_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    # Tenth reseal under the same round-5 consent: landed-code reviews of
    # ri5/r6m/r6v/rr5 and auditor round-7 disclosures (2026-11-04).
    expected_concept_dict_sha="af77530b216dc53e600c400bb3711b941bb3ed346b09235a80d186ad7d37d220",
    expected_sofa2_dict_sha="c8e6d329482f09fee0142a63bb2036e9b19c3012b4b8f3a3465674be43eb77c9",
)

E1_REVIEWED_DEMO_2026_11_04_AUDIT10 = replace(
    E1_REVIEWED_DEMO_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    # Eleventh reseal under the same round-5 consent: auditor round-7 fixes
    # (RRT 582 replay, MIIV prescriptions, CareVue stops, cai_ph74, comments).
    expected_concept_dict_sha="53e00e365c1912504c0b049bfea3de13f5a4c20daf9f626742a99045d17c051f",
    expected_sofa2_dict_sha="a3f64f28dbf704a6d4822376a6778620eff455f1e703ee9081e51c85a750b118",
)

E1_REVIEWED_DEMO_2026_11_05_AUDIT11 = replace(
    E1_REVIEWED_DEMO_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    # v0.1.0 re-release: bind the installed dictionaries so research launches pass the
    # strict dictionary gate (S732)
    expected_concept_dict_sha="cba28bf1bce980395a7db43b8280fa7e71385072bdfa74181b3304aa6eca06c4",
    expected_sofa2_dict_sha="a3f64f28dbf704a6d4822376a6778620eff455f1e703ee9081e51c85a750b118",
)

E1_REVIEWED_DEMO_2026_11_12_AUDIT12 = replace(
    E1_REVIEWED_DEMO_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    # thirteenth reseal: S907 + TB1 + nativevent + haemo_native + fluid_events
    expected_concept_dict_sha="d96618449f127e142784c87f53251109cb6c2efb7cf0f5a2346d66988661ba38",
    expected_sofa2_dict_sha="a3f64f28dbf704a6d4822376a6778620eff455f1e703ee9081e51c85a750b118",
)

E1_REVIEWED_DEMO_2026_11_16_AUDIT13 = replace(
    E1_REVIEWED_DEMO_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    # fourteenth reseal: B1 sofa_resp + MIMIC microbiology + KDIGO pre-ICU creatinine +
    # Sepsis-3 options + S732TW active-time dose rates
    expected_concept_dict_sha="a8c46f348d67871d921882966e585aa45b09a244d6588304e06992a8f049ba81",
    expected_sofa2_dict_sha="a0d1c96da76cb64bef07b96c268497d3506ef116cde0f2700aa8ab11aeceadcf",
)

E1_REVIEWED_DEMO_2026_11_17_AUDIT14 = replace(
    E1_REVIEWED_DEMO_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    # fifteenth reseal: opt-in fio2_set and C565 renal history (r15)
    expected_concept_dict_sha="2aeb1be7b2a56b4654a5770f8fa63bc06172493c8028eba3f4cffed117c9d0cd",
    expected_sofa2_dict_sha="a0d1c96da76cb64bef07b96c268497d3506ef116cde0f2700aa8ab11aeceadcf",
)

E1_REVIEWED_DEMO_2026_11_18_AUDIT15 = replace(
    E1_REVIEWED_DEMO_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
)


_AUDIT16_COORDINATES = {
    "version": "20261126-audit16",
    "locked_at": "2026-11-26T00:00:00Z",
    "expected_concept_dict_sha": "44dd6380c5658fe0b9b51082bf504fdb70426e57135703ca239b921e86521cc4",
}
E1_PROGRESSIVE_PLANNER_CANARY_2026_11_26_AUDIT16 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15, **_AUDIT16_COORDINATES
)
E1_REVIEWED_DEMO_2026_11_26_AUDIT16 = replace(
    E1_REVIEWED_DEMO_2026_11_18_AUDIT15, **_AUDIT16_COORDINATES
)

E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    # S732 INT18B FXC r3
    expected_concept_dict_sha="a8fb8d7e2a7b01b922e89185bac31164cfa57c2c32c74526ad93cbe066363e05",
    expected_sofa2_dict_sha="ce24383cdf17b66db9aaf9239fd1972a69be25e5a372fe7578e4f42b92858caa",
)

E1_REVIEWED_DEMO_2026_11_27_AUDIT17 = replace(
    E1_REVIEWED_DEMO_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
)

CURRENT_E1_PLANNER_CANARY_DEV_PROFILE_REF = (
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.ref
)
CURRENT_E1_REVIEWED_DEMO_DEV_PROFILE_REF = E1_REVIEWED_DEMO_2026_11_27_AUDIT17.ref
CURRENT_WEB_E1_PLANNER_CANARY_DEV_PROFILE_REF = E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.ref
CURRENT_WEB_E1_REVIEWED_DEMO_DEV_PROFILE_REF = E1_REVIEWED_DEMO_2026_10_29.ref

# Web Copilot may request live prior-art retrieval only after an explicit turn
# grant. Keep that evidence-changing option out of the default E1 profiles and
# bind it to additive coordinates selected only for the authorized request.
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24 = SubmissionProfile(
    name="npj_dm_e1_canary_live_pubmed_dev",
    version="20260824",
    locked_at="2026-08-24T00:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=True,
    planner_strategy="progressive_v2",
    enable_pubmed=True,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_08_24 = SubmissionProfile(
    name="npj_dm_e1_demo_live_pubmed_dev",
    version="20260824",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24.locked_at,
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    planner_only=False,
    planner_strategy="progressive_v2",
    enable_pubmed=True,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_03 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24,
    version="20260903",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.expected_concept_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_03 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_08_24,
    version="20260903",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_04 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_03,
    version="20260904",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.expected_concept_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_04 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_03,
    version="20260904",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_05 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_04,
    version="20260905",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.locked_at,
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.expected_sofa2_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_05 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_04,
    version="20260905",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.locked_at,
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.expected_sofa2_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_06 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_05,
    version="20260906",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.expected_concept_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_06 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_05,
    version="20260906",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_11 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_06,
    version="20260911",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.expected_concept_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_11 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_06,
    version="20260911",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_17 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_11,
    version="20260917",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.locked_at,
    # Same crea 15 -> 25 re-lock as the 20260917 canary pair; the 20260911
    # live-pubmed coordinate stays byte-frozen for historical replay.
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.expected_concept_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_17 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_11,
    version="20260917",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_18 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_17,
    version="20260918",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.locked_at,
    # Same v6 re-lock as the 20260918 canary pair; the 20260917
    # live-pubmed coordinate stays byte-frozen for historical replay.
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.expected_concept_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_18 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_17,
    version="20260918",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.expected_concept_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_21 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_18,
    version="20260921",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.locked_at,
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.expected_sofa2_dict_sha
    ),
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_21 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_18,
    version="20260921",
    locked_at=E1_REVIEWED_DEMO_2026_09_21.locked_at,
    expected_concept_dict_sha=(
        E1_REVIEWED_DEMO_2026_09_21.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_REVIEWED_DEMO_2026_09_21.expected_sofa2_dict_sha
    ),
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_22 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_21,
    version="20260922",
    locked_at=E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22.locked_at,
    planner_strategy="family_spec_v1",
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_22 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_21,
    version="20260922",
    locked_at=E1_REVIEWED_DEMO_2026_09_22.locked_at,
    planner_strategy="family_spec_v1",
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_26 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_22,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    # User-approved cal1b age-at-ICU-admission dictionary reseal.
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_26 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_22,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    # User-approved cal1b age-at-ICU-admission dictionary reseal.
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_29 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_26,
    version="20261029", locked_at="2026-10-30T03:07:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.expected_concept_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_29 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_26,
    version="20261029", locked_at="2026-10-30T03:07:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_02 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_02 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT2 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT2 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT3 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT3 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT4 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT4 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT5 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT5 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT6 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT6 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT7 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT7 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT8 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT8 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT9 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT9 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT10 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT10 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_05_AUDIT11 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_05_AUDIT11 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_12_AUDIT12 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_12_AUDIT12 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_16_AUDIT13 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_16_AUDIT13 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_17_AUDIT14 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_17_AUDIT14 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_18_AUDIT15 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_18_AUDIT15 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
)


E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_26_AUDIT16 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_18_AUDIT15,
    **_AUDIT16_COORDINATES,
)
E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_26_AUDIT16 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_18_AUDIT15, **_AUDIT16_COORDINATES
)

E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_27_AUDIT17 = replace(
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
)

E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_27_AUDIT17 = replace(
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
)

CURRENT_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF = (
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_27_AUDIT17.ref
)
CURRENT_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF = (
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_27_AUDIT17.ref
)
CURRENT_WEB_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_29.ref
CURRENT_WEB_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF = E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_29.ref

DEV9_AI_REVIEWED_DEMO_2026_08_22 = SubmissionProfile(
    name="npj_dm_dev9_demo_dev",
    version="20260822",
    locked_at="2026-08-22T00:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Development-only E1-H3 execution coordinate. It permits exact
    # curated-MVP Know-How cards for AI-assisted engineering review while the
    # *_dev profile name and --development-diagnostic path deny paper authority.
    expected_concept_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=True,
    allow_curated_mvp_know_how=True,
    planner_only=False,
    planner_strategy="progressive_v2",
)

DEV9_AI_REVIEWED_DEMO_2026_08_24 = SubmissionProfile(
    name="npj_dm_dev9_demo_dev",
    version="20260824",
    locked_at="2026-08-24T00:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    # Additive replacement for the archived 20260822 Dev9 coordinate. It keeps
    # every execution/provider/scientific setting unchanged and only makes live
    # PubMed retrieval an explicit, replayable preplan authority.
    expected_concept_dict_sha=(
        DEV9_AI_REVIEWED_DEMO_2026_08_22.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        DEV9_AI_REVIEWED_DEMO_2026_08_22.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=True,
    allow_curated_mvp_know_how=True,
    planner_only=False,
    planner_strategy="progressive_v2",
    enable_pubmed=True,
)

CURRENT_DEV9_AI_REVIEWED_DEMO_PROFILE_REF = DEV9_AI_REVIEWED_DEMO_2026_08_24.ref

QUALIFICATION12_LITERATURE_DESIGN_2026_08_25 = SubmissionProfile(
    name="npj_dm_qualification12_design_dev",
    version="20260825",
    locked_at="2026-08-25T00:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=(
        DEV9_AI_REVIEWED_DEMO_2026_08_24.expected_concept_dict_sha
    ),
    expected_sofa2_dict_sha=(
        DEV9_AI_REVIEWED_DEMO_2026_08_24.expected_sofa2_dict_sha
    ),
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=True,
    allow_curated_mvp_know_how=True,
    planner_only=False,
    planner_strategy="progressive_v2",
    enable_pubmed=True,
    require_human_plan_review=True,
    require_literature_design_authority=True,
)

CURRENT_QUALIFICATION12_LITERATURE_DESIGN_PROFILE_REF = (
    QUALIFICATION12_LITERATURE_DESIGN_2026_08_25.ref
)

QUALIFICATION12_LITERATURE_DESIGN_CANARY_2026_08_25 = replace(
    QUALIFICATION12_LITERATURE_DESIGN_2026_08_25,
    name="npj_dm_qualification12_design_canary_dev",
    locked_at="2026-08-25T12:00:00-04:00",
    planner_only=True,
    # The canary consumes the reviewed, digest-bound seed pack. Repeating a
    # live search here could introduce comparison sources without full-text
    # cards and would test retrieval drift instead of literature-to-design use.
    enable_pubmed=False,
)

QUALIFICATION12_LITERATURE_DESIGN_OUTLINE_CANARY_2026_08_25 = replace(
    QUALIFICATION12_LITERATURE_DESIGN_CANARY_2026_08_25,
    name="npj_dm_qualification12_design_outline_canary_dev",
    locked_at="2026-08-25T15:30:00-04:00",
    development_stop_after_planner_outline=True,
)

CURRENT_QUALIFICATION12_LITERATURE_DESIGN_CANARY_PROFILE_REF = (
    QUALIFICATION12_LITERATURE_DESIGN_OUTLINE_CANARY_2026_08_25.ref
)

NPJ_DM_2026_07_21_KNOW_HOW = SubmissionProfile(
    name="npj_dm_know_how_dev",
    version="20260721",
    locked_at="2026-07-21T12:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=NPJ_DM_2026_07_19.expected_concept_dict_sha,
    expected_sofa2_dict_sha=NPJ_DM_2026_07_19.expected_sofa2_dict_sha,
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=True,
)

NPJ_DM_2026_07_22_FRAMEWORK_V2_DEV = SubmissionProfile(
    name="npj_dm_framework_v2_dev",
    version="20260722",
    locked_at="2026-07-22T06:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=NPJ_DM_2026_07_19.expected_concept_dict_sha,
    expected_sofa2_dict_sha=NPJ_DM_2026_07_19.expected_sofa2_dict_sha,
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=False,
    enable_coder_resources=True,
)

NPJ_DM_2026_07_22_FRAMEWORK_V2_MEMORY_DEV = SubmissionProfile(
    name="npj_dm_framework_v2_memory_dev",
    version="20260722",
    locked_at="2026-07-22T08:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=NPJ_DM_2026_07_19.expected_concept_dict_sha,
    expected_sofa2_dict_sha=NPJ_DM_2026_07_19.expected_sofa2_dict_sha,
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=False,
    enable_coder_resources=True,
    enable_reviewed_memory=True,
    reviewed_memory_namespaces=(
        "reviewed_knowledge/framework_v2",
        "promoted_lessons/1.0.0",
    ),
)

NPJ_DM_2026_07_22_FRAMEWORK_V2_CAPABILITY_DEV = SubmissionProfile(
    name="npj_dm_framework_v2_capability_dev",
    version="20260722",
    locked_at="2026-07-22T10:00:00-04:00",
    evidence_enforcement_mode="strict",
    writer_digest_widened=True,
    enable_reproducibility_envelope=True,
    requires_arm="aware",
    requires_runner="docker",
    expected_concept_dict_sha=NPJ_DM_2026_07_19.expected_concept_dict_sha,
    expected_sofa2_dict_sha=NPJ_DM_2026_07_19.expected_sofa2_dict_sha,
    enable_memory=False,
    enable_experience_bank=False,
    enable_deterministic_code_fallback=False,
    enable_deterministic_planner_fallback=False,
    requires_real_provider=True,
    enable_know_how=False,
    enable_coder_resources=True,
    enable_reviewed_memory=True,
    reviewed_memory_namespaces=(
        "reviewed_knowledge/framework_v2",
        "promoted_lessons/1.0.0",
    ),
    enable_capability_workflow=True,
)

DEFAULT_SUBMISSION_PROFILE_REF = NPJ_DM_2026_07_19.ref
DESKTOP_FIRST_RESULT = replace(
    E1_REVIEWED_DEMO_2026_09_22,
    name="desktop_first_result_dev", version="20261023",
    locked_at="2026-10-23T00:00:00Z", requires_runner="host",
    execution_tier="first_result", generate_manuscript=False, enable_latex=False,
    planner_only=False, require_human_plan_review=True,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(
    DESKTOP_FIRST_RESULT,
    name="desktop_first_result_live_pubmed_dev", enable_pubmed=True,
)
PUBLIC_DEMO_ACCEPTANCE = replace(
    DESKTOP_FIRST_RESULT,
    name="public_demo_acceptance_dev", version="20261025",
    locked_at="2026-10-25T00:00:00Z", requires_real_provider=False,
)
DESKTOP_FIRST_RESULT_2026_10_23 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(
    DESKTOP_FIRST_RESULT_2026_10_23,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)
WEB_DESKTOP_FIRST_RESULT_2026_10_29 = replace(
    DESKTOP_FIRST_RESULT, version="20261029", locked_at="2026-10-30T03:07:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.expected_concept_dict_sha,
)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_29 = replace(
    DESKTOP_FIRST_RESULT_LIVE_PUBMED, version="20261029", locked_at="2026-10-30T03:07:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.expected_concept_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_23 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_23,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)
PUBLIC_DEMO_ACCEPTANCE_2026_10_25 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(
    PUBLIC_DEMO_ACCEPTANCE_2026_10_25,
    version="20261026", locked_at="2026-10-26T00:00:00Z",
    expected_concept_dict_sha="44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
)
DESKTOP_FIRST_RESULT_2026_10_26 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(
    DESKTOP_FIRST_RESULT_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_26 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_10_26 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(
    PUBLIC_DEMO_ACCEPTANCE_2026_10_26,
    version="20261102", locked_at="2026-11-02T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
)
# The 2026-11-03 reseal moves the desktop and acceptance profiles; the
# 20261102 ones stay registered as history.
DESKTOP_FIRST_RESULT_2026_11_02 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_02 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_02 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_02,
    version="20261103", locked_at="2026-11-03T00:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
)
# The second 2026-11-03 reseal moves them again; 20261103 stays history.
DESKTOP_FIRST_RESULT_2026_11_03 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_03 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_03,
    version="20261103-audit2", locked_at="2026-11-03T18:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
)
# The third 2026-11-03 reseal moves them again; 20261103-audit2 stays history.
DESKTOP_FIRST_RESULT_2026_11_03_AUDIT2 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT2 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT2 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT2,
    version="20261103-audit3", locked_at="2026-11-03T22:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
)

# Additive development profiles bind the restored v6 base and the distinct SIC
# overlay. Historical profiles and their serialized identities stay unchanged.
_SIC_OVERLAY_PROFILE_COORDINATES = {
    "version": "20261030-sic-overlay-v1",
    "locked_at": "2026-10-30T14:38:00Z",
    "expected_concept_dict_sha": "44381216a749d146841200f028a6c58d5fe72b2e83b6039469c26707d5bcc532",
    "expected_sic_case_overlay_sha": "fa3106b181e1c624a268aeb6d393b78abd4a630c9bbd8c25f552c789a06c9c9b",
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29, **_SIC_OVERLAY_PROFILE_COORDINATES)
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_2026_10_29, **_SIC_OVERLAY_PROFILE_COORDINATES)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_29, **_SIC_OVERLAY_PROFILE_COORDINATES)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_29, **_SIC_OVERLAY_PROFILE_COORDINATES)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_2026_10_29, **_SIC_OVERLAY_PROFILE_COORDINATES)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_29, **_SIC_OVERLAY_PROFILE_COORDINATES)

# The 2026-11-02 reseal moves the overlay profiles to the merged dictionary;
# the 20261030 overlay profiles stay registered as history.
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES,
    "version": "20261102-sic-overlay-v2",
    "locked_at": "2026-11-02T00:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.expected_concept_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_10_30 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_10_30, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_10_30 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_10_30, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_10_30 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_10_30, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_10_30 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_10_30, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_10_30 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_10_30, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_10_30 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_10_30, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02)
# The 2026-11-03 reseal moves the overlay profiles again; 20261102 stays history.
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_02,
    "version": "20261103-sic-overlay-v3",
    "locked_at": "2026-11-03T00:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_02 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_02, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_02 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_02, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_02 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_02, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_02 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_02, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_02 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_02, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_02 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_02, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03)
# The second 2026-11-03 reseal moves the overlay profiles again.
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03,
    "version": "20261103-sic-overlay-v4",
    "locked_at": "2026-11-03T18:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2)
# The third 2026-11-03 reseal moves the overlay profiles again.
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT2,
    "version": "20261103-sic-overlay-v5",
    "locked_at": "2026-11-03T22:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.expected_concept_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT2 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT2, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT2 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT2, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT2 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT2, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3)
# The fourth 2026-11-03 reseal (audit round 2) moves them again;
# 20261103-audit3 stays history.
DESKTOP_FIRST_RESULT_2026_11_03_AUDIT3 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT3 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT3 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT3,
    version="20261103-audit4", locked_at="2026-11-04T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT3,
    "version": "20261103-sic-overlay-v6",
    "locked_at": "2026-11-04T02:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.expected_concept_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT3 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT3, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT3 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT3, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT3 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT3, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4)
# The fifth 2026-11-03 reseal (audit round 2, M items; concept-dict and
# sofa2-dict) moves them again; 20261103-audit4 stays history.
DESKTOP_FIRST_RESULT_2026_11_03_AUDIT4 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT4 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT4 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT4,
    version="20261103-audit5", locked_at="2026-11-04T06:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT4,
    "version": "20261103-sic-overlay-v7",
    "locked_at": "2026-11-04T06:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT4 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT4, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT4 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT4, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT4 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT4, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5)
# The sixth reseal (2026-11-04 audit round 3; concept-dict and sofa2-dict)
# moves them again; 20261103-audit5 stays history.
DESKTOP_FIRST_RESULT_2026_11_03_AUDIT5 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT5 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT5 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT5,
    version="20261104-audit6", locked_at="2026-11-04T09:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_03_AUDIT5,
    "version": "20261104-sic-overlay-v8",
    "locked_at": "2026-11-04T09:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT5 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT5, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT5 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT5, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT5 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT5, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6)
# The seventh reseal (2026-11-04 audit round 4; concept-dict and sofa2-dict)
# moves them again; 20261104-audit6 stays history.
DESKTOP_FIRST_RESULT_2026_11_04_AUDIT6 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT6 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT6 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT6,
    version="20261104-audit7", locked_at="2026-11-04T11:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT6,
    "version": "20261104-sic-overlay-v9",
    "locked_at": "2026-11-04T11:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT6 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT6, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT6 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT6, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT6 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT6, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7)
# The eighth reseal (2026-11-04 audit round 5; concept-dict and sofa2-dict)
# moves them again; 20261104-audit7 stays history.
DESKTOP_FIRST_RESULT_2026_11_04_AUDIT7 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT7 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT7 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT7,
    version="20261104-audit8", locked_at="2026-11-04T20:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT7,
    "version": "20261104-sic-overlay-v10",
    "locked_at": "2026-11-04T20:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT7 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT7, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT7 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT7, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT7 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT7, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8)
# The ninth reseal (2026-11-04 audit round 5 residue and round 6; concept-dict and sofa2-dict)
# moves them again; 20261104-audit8 stays history.
DESKTOP_FIRST_RESULT_2026_11_04_AUDIT8 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT8 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT8 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT8,
    version="20261104-audit9", locked_at="2026-11-05T02:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT8,
    "version": "20261104-sic-overlay-v11",
    "locked_at": "2026-11-05T02:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT8 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT8, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT8 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT8, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT8 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT8, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9)
# The tenth reseal (2026-11-04 landed-code reviews and round-7 disclosures; concept-dict)
# moves them again; 20261104-audit9 stays history.
DESKTOP_FIRST_RESULT_2026_11_04_AUDIT9 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT9 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT9 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT9,
    version="20261104-audit10", locked_at="2026-11-05T05:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT9,
    "version": "20261104-sic-overlay-v12",
    "locked_at": "2026-11-05T05:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT9 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT9, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT9 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT9, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT9 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT9, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10)
# The eleventh reseal (2026-11-05 auditor round-7 fixes; concept-dict and sofa2-dict)
# moves them again; 20261104-audit10 stays history.
DESKTOP_FIRST_RESULT_2026_11_04_AUDIT10 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT10 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT10 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT10,
    version="20261105-audit11", locked_at="2026-11-05T14:00:00Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_04_AUDIT10,
    "version": "20261105-sic-overlay-v13",
    "locked_at": "2026-11-05T14:00:00Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT10 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT10, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT10 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT10, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT10 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT10, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11)
# Reseal 20261112-audit12: v0.1.0 re-release: bind the installed dictionaries so research launches pass the strict dictionary gate (S732)
# moves the current names; 2026_11_05_AUDIT11 stays history.
DESKTOP_FIRST_RESULT_2026_11_05_AUDIT11 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_05_AUDIT11 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_05_AUDIT11 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_05_AUDIT11,
    version="20261112-audit12", locked_at="2026-11-12T06:12:13Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_05_AUDIT11,
    "version": "20261112-sic-overlay-v14",
    "locked_at": "2026-11-12T06:12:13Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_05_AUDIT11 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_05_AUDIT11, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_05_AUDIT11 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_05_AUDIT11, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_05_AUDIT11 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_05_AUDIT11, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12)
# Reseal 20261116-audit13: thirteenth reseal: S907 + TB1 + nativevent + haemo_native + fluid_events
# moves the current names; 2026_11_12_AUDIT12 stays history.
DESKTOP_FIRST_RESULT_2026_11_12_AUDIT12 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_12_AUDIT12 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_12_AUDIT12 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_12_AUDIT12,
    version="20261116-audit13", locked_at="2026-11-16T16:28:20Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_12_AUDIT12,
    "version": "20261116-sic-overlay-v15",
    "locked_at": "2026-11-16T16:28:20Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_12_AUDIT12 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_12_AUDIT12, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_12_AUDIT12 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_12_AUDIT12, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_12_AUDIT12 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_12_AUDIT12, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13)
# Reseal 20261117-audit14: fourteenth reseal: B1 sofa_resp + MIMIC microbiology + KDIGO pre-ICU creatinine + Sepsis-3 options + S732TW active-time dose rates
# moves the current names; 2026_11_16_AUDIT13 stays history.
DESKTOP_FIRST_RESULT_2026_11_16_AUDIT13 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_16_AUDIT13 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_16_AUDIT13 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_16_AUDIT13,
    version="20261117-audit14", locked_at="2026-11-17T04:58:23Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_16_AUDIT13,
    "version": "20261117-sic-overlay-v16",
    "locked_at": "2026-11-17T04:58:23Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_16_AUDIT13 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_16_AUDIT13, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_16_AUDIT13 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_16_AUDIT13, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_16_AUDIT13 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_16_AUDIT13, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14)
# Reseal 20261118-audit15: fifteenth reseal: opt-in fio2_set and C565 renal history (r15)
# moves the current names; 2026_11_17_AUDIT14 stays history.
DESKTOP_FIRST_RESULT_2026_11_17_AUDIT14 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_17_AUDIT14 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_17_AUDIT14 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_17_AUDIT14,
    version="20261118-audit15", locked_at="2026-11-18T01:41:58Z",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_17_AUDIT14,
    "version": "20261118-sic-overlay-v17",
    "locked_at": "2026-11-18T01:41:58Z",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_17_AUDIT14 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_17_AUDIT14, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_17_AUDIT14 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_17_AUDIT14, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_17_AUDIT14 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_17_AUDIT14, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15)
PUBLIC_DEMO_ACCEPTANCE_2026_11_18_AUDIT15 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(
    PUBLIC_DEMO_ACCEPTANCE_2026_11_18_AUDIT15,
    version="20261119-desktop-m1", locked_at="2026-11-19T00:00:00Z",
    expected_sic_case_overlay_sha=WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY.expected_sic_case_overlay_sha,
)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_18_AUDIT15)


_DESKTOP_PROFILES_AUDIT15 = (
    DESKTOP_FIRST_RESULT,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED,
)
(
    DESKTOP_FIRST_RESULT,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED,
) = (
    replace(profile, **_AUDIT16_COORDINATES)
    for profile in _DESKTOP_PROFILES_AUDIT15
)

_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_26_AUDIT16 = {
    **_AUDIT16_COORDINATES,
    "version": "20261126-sic-overlay-v18",
}
_SIC_OVERLAY_PROFILES_AUDIT15 = (
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY,
    E1_REVIEWED_DEMO_SIC_OVERLAY,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY,
)
(
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY,
    E1_REVIEWED_DEMO_SIC_OVERLAY,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY,
) = (
    replace(profile, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_26_AUDIT16)
    for profile in _SIC_OVERLAY_PROFILES_AUDIT15
)

PUBLIC_DEMO_ACCEPTANCE_2026_11_19_DESKTOP_M1 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(
    PUBLIC_DEMO_ACCEPTANCE_2026_11_19_DESKTOP_M1,
    **_AUDIT16_COORDINATES,
)
# Reseal 20261127-audit17: S732 INT18B FXC r3
# moves the current names; 2026_11_26_AUDIT16 stays history.
DESKTOP_FIRST_RESULT_2026_11_26_AUDIT16 = DESKTOP_FIRST_RESULT
DESKTOP_FIRST_RESULT = replace(DESKTOP_FIRST_RESULT_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
)
DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_26_AUDIT16 = DESKTOP_FIRST_RESULT_LIVE_PUBMED
DESKTOP_FIRST_RESULT_LIVE_PUBMED = replace(DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
)
PUBLIC_DEMO_ACCEPTANCE_2026_11_26_AUDIT16 = PUBLIC_DEMO_ACCEPTANCE
PUBLIC_DEMO_ACCEPTANCE = replace(PUBLIC_DEMO_ACCEPTANCE_2026_11_26_AUDIT16,
    version="20261127-audit17", locked_at="2026-11-27",
    expected_concept_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    expected_sofa2_dict_sha=E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
)
_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17 = {
    **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_26_AUDIT16,
    "version": "20261127-sic-overlay-v19",
    "locked_at": "2026-11-27",
    "expected_concept_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_concept_dict_sha,
    "expected_sofa2_dict_sha": E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.expected_sofa2_dict_sha,
}
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_26_AUDIT16 = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_26_AUDIT16, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17)
E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_26_AUDIT16 = E1_REVIEWED_DEMO_SIC_OVERLAY
E1_REVIEWED_DEMO_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_26_AUDIT16, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17)
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16 = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY
E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY = replace(E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17)
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16 = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY
E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY = replace(E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17)
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_26_AUDIT16 = WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_26_AUDIT16, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17)
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16 = WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY
WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY = replace(WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16, **_SIC_OVERLAY_PROFILE_COORDINATES_2026_11_27_AUDIT17)
CURRENT_WEB_E1_PLANNER_CANARY_DEV_PROFILE_REF = E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY.ref
CURRENT_WEB_E1_REVIEWED_DEMO_DEV_PROFILE_REF = E1_REVIEWED_DEMO_SIC_OVERLAY.ref
CURRENT_WEB_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF = E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY.ref
CURRENT_WEB_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF = E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY.ref

SUBMISSION_PROFILE_REGISTRY: Dict[str, SubmissionProfile] = {
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_27_AUDIT17,
    E1_REVIEWED_DEMO_2026_11_27_AUDIT17.ref: E1_REVIEWED_DEMO_2026_11_27_AUDIT17,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_27_AUDIT17.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_27_AUDIT17,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_27_AUDIT17.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_27_AUDIT17,
    DESKTOP_FIRST_RESULT_2026_11_26_AUDIT16.ref: DESKTOP_FIRST_RESULT_2026_11_26_AUDIT16,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_26_AUDIT16.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_26_AUDIT16,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_26_AUDIT16.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_26_AUDIT16,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_26_AUDIT16.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_26_AUDIT16,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_26_AUDIT16.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_26_AUDIT16,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_26_AUDIT16.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_26_AUDIT16,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_26_AUDIT16,
    **{
        profile.ref: profile
        for profile in (
            E1_PROGRESSIVE_PLANNER_CANARY_2026_11_26_AUDIT16,
            E1_REVIEWED_DEMO_2026_11_26_AUDIT16,
            E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_26_AUDIT16,
            E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_26_AUDIT16,
            *_DESKTOP_PROFILES_AUDIT15,
            *_SIC_OVERLAY_PROFILES_AUDIT15,
            PUBLIC_DEMO_ACCEPTANCE_2026_11_19_DESKTOP_M1,
        )
    },
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT3,
    E1_REVIEWED_DEMO_2026_11_03_AUDIT3.ref: E1_REVIEWED_DEMO_2026_11_03_AUDIT3,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT3.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT3,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT3.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT3,
    DESKTOP_FIRST_RESULT_2026_11_03_AUDIT2.ref: DESKTOP_FIRST_RESULT_2026_11_03_AUDIT2,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT2.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT2,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT2.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT2,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT2.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT2,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT2.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT2,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT2.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT2,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT2,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_18_AUDIT15,
    E1_REVIEWED_DEMO_2026_11_18_AUDIT15.ref: E1_REVIEWED_DEMO_2026_11_18_AUDIT15,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_18_AUDIT15.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_18_AUDIT15,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_18_AUDIT15.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_18_AUDIT15,
    DESKTOP_FIRST_RESULT_2026_11_17_AUDIT14.ref: DESKTOP_FIRST_RESULT_2026_11_17_AUDIT14,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_17_AUDIT14.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_17_AUDIT14,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_17_AUDIT14.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_17_AUDIT14,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_17_AUDIT14.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_17_AUDIT14,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_17_AUDIT14.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_17_AUDIT14,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_17_AUDIT14.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_17_AUDIT14,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_17_AUDIT14,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_17_AUDIT14,
    E1_REVIEWED_DEMO_2026_11_17_AUDIT14.ref: E1_REVIEWED_DEMO_2026_11_17_AUDIT14,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_17_AUDIT14.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_17_AUDIT14,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_17_AUDIT14.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_17_AUDIT14,
    DESKTOP_FIRST_RESULT_2026_11_16_AUDIT13.ref: DESKTOP_FIRST_RESULT_2026_11_16_AUDIT13,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_16_AUDIT13.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_16_AUDIT13,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_16_AUDIT13.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_16_AUDIT13,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_16_AUDIT13.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_16_AUDIT13,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_16_AUDIT13.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_16_AUDIT13,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_16_AUDIT13.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_16_AUDIT13,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_16_AUDIT13,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_16_AUDIT13,
    E1_REVIEWED_DEMO_2026_11_16_AUDIT13.ref: E1_REVIEWED_DEMO_2026_11_16_AUDIT13,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_16_AUDIT13.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_16_AUDIT13,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_16_AUDIT13.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_16_AUDIT13,
    DESKTOP_FIRST_RESULT_2026_11_12_AUDIT12.ref: DESKTOP_FIRST_RESULT_2026_11_12_AUDIT12,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_12_AUDIT12.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_12_AUDIT12,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_12_AUDIT12.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_12_AUDIT12,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_12_AUDIT12.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_12_AUDIT12,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_12_AUDIT12.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_12_AUDIT12,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_12_AUDIT12.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_12_AUDIT12,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_12_AUDIT12,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_12_AUDIT12,
    E1_REVIEWED_DEMO_2026_11_12_AUDIT12.ref: E1_REVIEWED_DEMO_2026_11_12_AUDIT12,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_12_AUDIT12.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_12_AUDIT12,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_12_AUDIT12.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_12_AUDIT12,
    DESKTOP_FIRST_RESULT_2026_11_05_AUDIT11.ref: DESKTOP_FIRST_RESULT_2026_11_05_AUDIT11,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_05_AUDIT11.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_05_AUDIT11,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_05_AUDIT11.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_05_AUDIT11,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_05_AUDIT11.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_05_AUDIT11,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_05_AUDIT11.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_05_AUDIT11,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_05_AUDIT11.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_05_AUDIT11,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_05_AUDIT11,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_05_AUDIT11,
    E1_REVIEWED_DEMO_2026_11_05_AUDIT11.ref: E1_REVIEWED_DEMO_2026_11_05_AUDIT11,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_05_AUDIT11.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_05_AUDIT11,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_05_AUDIT11.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_05_AUDIT11,
    DESKTOP_FIRST_RESULT_2026_11_04_AUDIT10.ref: DESKTOP_FIRST_RESULT_2026_11_04_AUDIT10,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT10.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT10,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT10.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT10,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT10.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT10,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT10.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT10,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT10.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT10,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT10,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT10,
    E1_REVIEWED_DEMO_2026_11_04_AUDIT10.ref: E1_REVIEWED_DEMO_2026_11_04_AUDIT10,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT10.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT10,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT10.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT10,
    DESKTOP_FIRST_RESULT_2026_11_04_AUDIT9.ref: DESKTOP_FIRST_RESULT_2026_11_04_AUDIT9,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT9.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT9,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT9.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT9,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT9.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT9,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT9.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT9,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT9.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT9,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT9,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT9,
    E1_REVIEWED_DEMO_2026_11_04_AUDIT9.ref: E1_REVIEWED_DEMO_2026_11_04_AUDIT9,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT9.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT9,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT9.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT9,
    DESKTOP_FIRST_RESULT_2026_11_04_AUDIT8.ref: DESKTOP_FIRST_RESULT_2026_11_04_AUDIT8,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT8.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT8,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT8.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT8,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT8.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT8,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT8.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT8,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT8.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT8,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT8,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT8,
    E1_REVIEWED_DEMO_2026_11_04_AUDIT8.ref: E1_REVIEWED_DEMO_2026_11_04_AUDIT8,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT8.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT8,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT8.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT8,
    DESKTOP_FIRST_RESULT_2026_11_04_AUDIT7.ref: DESKTOP_FIRST_RESULT_2026_11_04_AUDIT7,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT7.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT7,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT7.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT7,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT7.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT7,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT7.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT7,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT7.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT7,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT7,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT7,
    E1_REVIEWED_DEMO_2026_11_04_AUDIT7.ref: E1_REVIEWED_DEMO_2026_11_04_AUDIT7,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT7.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT7,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT7.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT7,
    DESKTOP_FIRST_RESULT_2026_11_04_AUDIT6.ref: DESKTOP_FIRST_RESULT_2026_11_04_AUDIT6,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT6.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_04_AUDIT6,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT6.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_04_AUDIT6,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT6.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_04_AUDIT6,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT6.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_04_AUDIT6,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT6.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_04_AUDIT6,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_04_AUDIT6,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_04_AUDIT6,
    E1_REVIEWED_DEMO_2026_11_04_AUDIT6.ref: E1_REVIEWED_DEMO_2026_11_04_AUDIT6,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT6.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_04_AUDIT6,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT6.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_04_AUDIT6,
    DESKTOP_FIRST_RESULT_2026_11_03_AUDIT5.ref: DESKTOP_FIRST_RESULT_2026_11_03_AUDIT5,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT5.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT5,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT5.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT5,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT5.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT5,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT5.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT5,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT5.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT5,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT5,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT5,
    E1_REVIEWED_DEMO_2026_11_03_AUDIT5.ref: E1_REVIEWED_DEMO_2026_11_03_AUDIT5,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT5.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT5,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT5.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT5,
    DESKTOP_FIRST_RESULT_2026_11_03_AUDIT4.ref: DESKTOP_FIRST_RESULT_2026_11_03_AUDIT4,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT4.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT4,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT4.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT4,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT4.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT4,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT4.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT4,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT4.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT4,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT4,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT4,
    E1_REVIEWED_DEMO_2026_11_03_AUDIT4.ref: E1_REVIEWED_DEMO_2026_11_03_AUDIT4,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT4.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT4,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT4.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT4,
    DESKTOP_FIRST_RESULT_2026_11_03_AUDIT3.ref: DESKTOP_FIRST_RESULT_2026_11_03_AUDIT3,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT3.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03_AUDIT3,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT3.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_03_AUDIT3,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT3.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03_AUDIT3,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT3.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03_AUDIT3,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT3.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03_AUDIT3,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03_AUDIT3,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03_AUDIT2,
    E1_REVIEWED_DEMO_2026_11_03_AUDIT2.ref: E1_REVIEWED_DEMO_2026_11_03_AUDIT2,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT2.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03_AUDIT2,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT2.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03_AUDIT2,
    DESKTOP_FIRST_RESULT_2026_11_03.ref: DESKTOP_FIRST_RESULT_2026_11_03,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_03,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_03.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_03,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_03,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_03,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_03,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_03,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_03,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_03,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_03,
    E1_REVIEWED_DEMO_2026_11_03.ref: E1_REVIEWED_DEMO_2026_11_03,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_03,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_03,
    DESKTOP_FIRST_RESULT_2026_11_02.ref: DESKTOP_FIRST_RESULT_2026_11_02,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_02.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_11_02,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_02.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_02,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_02.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_11_02,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_02.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_11_02,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_02.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_11_02,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_02.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_11_02,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_02.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_11_02,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_02.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_11_02,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_10_30.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY_2026_10_30,
    E1_REVIEWED_DEMO_SIC_OVERLAY_2026_10_30.ref: E1_REVIEWED_DEMO_SIC_OVERLAY_2026_10_30,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_10_30.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY_2026_10_30,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_10_30.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY_2026_10_30,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_10_30.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY_2026_10_30,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_10_30.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY_2026_10_30,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_11_02,
    E1_REVIEWED_DEMO_2026_11_02.ref: E1_REVIEWED_DEMO_2026_11_02,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_02.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_11_02,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_02.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_11_02,
    DESKTOP_FIRST_RESULT_2026_10_26.ref: DESKTOP_FIRST_RESULT_2026_10_26,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_26.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_26,
    PUBLIC_DEMO_ACCEPTANCE_2026_10_26.ref: PUBLIC_DEMO_ACCEPTANCE_2026_10_26,
    WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY.ref: WEB_DESKTOP_FIRST_RESULT_SIC_OVERLAY,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_SIC_OVERLAY,
    E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY.ref: E1_PROGRESSIVE_PLANNER_CANARY_SIC_OVERLAY,
    E1_REVIEWED_DEMO_SIC_OVERLAY.ref: E1_REVIEWED_DEMO_SIC_OVERLAY,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_SIC_OVERLAY,
    E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_SIC_OVERLAY,
    WEB_DESKTOP_FIRST_RESULT_2026_10_29.ref: WEB_DESKTOP_FIRST_RESULT_2026_10_29,
    WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_29.ref: WEB_DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_29,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_10_29,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_29.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_29,
    E1_REVIEWED_DEMO_2026_10_29.ref: E1_REVIEWED_DEMO_2026_10_29,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_29.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_29,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_10_26.ref: E1_PROGRESSIVE_PLANNER_CANARY_2026_10_26,
    E1_REVIEWED_DEMO_2026_10_26.ref: E1_REVIEWED_DEMO_2026_10_26,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_26.ref: E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_10_26,
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_26.ref: E1_REVIEWED_DEMO_LIVE_PUBMED_2026_10_26,
    DESKTOP_FIRST_RESULT_2026_10_23.ref: DESKTOP_FIRST_RESULT_2026_10_23,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_23.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED_2026_10_23,
    PUBLIC_DEMO_ACCEPTANCE_2026_10_25.ref: PUBLIC_DEMO_ACCEPTANCE_2026_10_25,
    PUBLIC_DEMO_ACCEPTANCE_2026_11_18_AUDIT15.ref: PUBLIC_DEMO_ACCEPTANCE_2026_11_18_AUDIT15,
    PUBLIC_DEMO_ACCEPTANCE.ref: PUBLIC_DEMO_ACCEPTANCE,
    DESKTOP_FIRST_RESULT.ref: DESKTOP_FIRST_RESULT,
    DESKTOP_FIRST_RESULT_LIVE_PUBMED.ref: DESKTOP_FIRST_RESULT_LIVE_PUBMED,
    NPJ_DM_2026_05.ref: NPJ_DM_2026_05,
    NPJ_DM_2026_06.ref: NPJ_DM_2026_06,
    NPJ_DM_2026_07.ref: NPJ_DM_2026_07,
    NPJ_DM_2026_07_16.ref: NPJ_DM_2026_07_16,
    NPJ_DM_2026_07_17.ref: NPJ_DM_2026_07_17,
    NPJ_DM_2026_07_18.ref: NPJ_DM_2026_07_18,
    NPJ_DM_2026_07_19.ref: NPJ_DM_2026_07_19,
    E1_PLANNER_CANARY_2026_08_14.ref: E1_PLANNER_CANARY_2026_08_14,
    E1_PROGRESSIVE_PLANNER_CANARY_2026_08_16.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_16
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22
    ),
    E1_REVIEWED_DEMO_2026_08_15.ref: E1_REVIEWED_DEMO_2026_08_15,
    E1_REVIEWED_DEMO_2026_08_17.ref: E1_REVIEWED_DEMO_2026_08_17,
    E1_REVIEWED_DEMO_2026_08_19.ref: E1_REVIEWED_DEMO_2026_08_19,
    E1_REVIEWED_DEMO_2026_09_03.ref: E1_REVIEWED_DEMO_2026_09_03,
    E1_REVIEWED_DEMO_2026_09_04.ref: E1_REVIEWED_DEMO_2026_09_04,
    E1_REVIEWED_DEMO_2026_09_05.ref: E1_REVIEWED_DEMO_2026_09_05,
    E1_REVIEWED_DEMO_2026_09_06.ref: E1_REVIEWED_DEMO_2026_09_06,
    E1_REVIEWED_DEMO_2026_09_11.ref: E1_REVIEWED_DEMO_2026_09_11,
    E1_REVIEWED_DEMO_2026_09_17.ref: E1_REVIEWED_DEMO_2026_09_17,
    E1_REVIEWED_DEMO_2026_09_18.ref: E1_REVIEWED_DEMO_2026_09_18,
    E1_REVIEWED_DEMO_2026_09_21.ref: E1_REVIEWED_DEMO_2026_09_21,
    E1_REVIEWED_DEMO_2026_09_22.ref: E1_REVIEWED_DEMO_2026_09_22,
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_08_24.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_08_24
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_03.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_03
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_03.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_03
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_04.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_04
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_04.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_04
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_05.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_05
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_05.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_05
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_06.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_06
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_06.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_06
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_11.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_11
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_17.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_17
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_18.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_18
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_21.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_21
    ),
    E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_22.ref: (
        E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_22
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_11.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_11
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_17.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_17
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_18.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_18
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_21.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_21
    ),
    E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_22.ref: (
        E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_22
    ),
    DEV9_AI_REVIEWED_DEMO_2026_08_22.ref: DEV9_AI_REVIEWED_DEMO_2026_08_22,
    DEV9_AI_REVIEWED_DEMO_2026_08_24.ref: DEV9_AI_REVIEWED_DEMO_2026_08_24,
    QUALIFICATION12_LITERATURE_DESIGN_2026_08_25.ref: (
        QUALIFICATION12_LITERATURE_DESIGN_2026_08_25
    ),
    QUALIFICATION12_LITERATURE_DESIGN_CANARY_2026_08_25.ref: (
        QUALIFICATION12_LITERATURE_DESIGN_CANARY_2026_08_25
    ),
    QUALIFICATION12_LITERATURE_DESIGN_OUTLINE_CANARY_2026_08_25.ref: (
        QUALIFICATION12_LITERATURE_DESIGN_OUTLINE_CANARY_2026_08_25
    ),
    NPJ_DM_2026_07_21_KNOW_HOW.ref: NPJ_DM_2026_07_21_KNOW_HOW,
    NPJ_DM_2026_07_22_FRAMEWORK_V2_DEV.ref: (NPJ_DM_2026_07_22_FRAMEWORK_V2_DEV),
    NPJ_DM_2026_07_22_FRAMEWORK_V2_MEMORY_DEV.ref: (
        NPJ_DM_2026_07_22_FRAMEWORK_V2_MEMORY_DEV
    ),
    NPJ_DM_2026_07_22_FRAMEWORK_V2_CAPABILITY_DEV.ref: (
        NPJ_DM_2026_07_22_FRAMEWORK_V2_CAPABILITY_DEV
    ),
}


def get_submission_profile(ref: Optional[str] = None) -> SubmissionProfile:
    """Return a registered submission profile by ``name/version`` ref."""

    key = ref or DEFAULT_SUBMISSION_PROFILE_REF
    try:
        return SUBMISSION_PROFILE_REGISTRY[key]
    except KeyError as exc:
        known = ", ".join(sorted(SUBMISSION_PROFILE_REGISTRY))
        raise ValueError(
            f"Unknown submission profile {key!r}; choose from: {known}"
        ) from exc


def is_paper_facing_profile(name: Optional[str]) -> bool:
    """Return whether a profile name makes paper-facing claims.

    The registry holds two families under the same ``npj_dm`` stem: the frozen
    submission profiles, and additive ``*_dev`` profiles that exist to exercise
    in-flight wiring. Gates that must not be relaxable — provenance
    completeness, reviewer authentication, execution resource floors — key off
    this rather than off "a profile name was supplied at all", which would
    hold development runs to submission rules, or off an allow-list of exact
    refs, which silently exempts every profile added later.
    """

    return bool(name) and not str(name).endswith("_dev")


def require_profile_know_how_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
) -> None:
    """Keep the study-design-affecting Know-How flag profile-owned."""
    if name is None:
        return
    ref = f"{name}/{version}"
    expected = bool(get_submission_profile(ref).enable_know_how)
    if bool(enabled) != expected:
        raise ValueError(
            "Research Know-How changes study design and must match an additive "
            f"submission profile coordinate; profile {ref!r} pins "
            f"enable_know_how={expected}"
        )


def require_profile_curated_know_how_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
) -> None:
    """Keep development-only curated-card access profile-owned."""

    if name is None:
        if enabled:
            raise ValueError(
                "curated-MVP Know-How requires an additive development profile"
            )
        return
    ref = f"{name}/{version}"
    profile = get_submission_profile(ref)
    expected = bool(profile.allow_curated_mvp_know_how)
    if bool(enabled) != expected:
        raise ValueError(
            "curated-MVP Know-How access must match the submission profile; "
            f"profile {ref!r} pins allow_curated_mvp_know_how={expected}"
        )
    if expected and (is_paper_facing_profile(name) or not profile.enable_know_how):
        raise ValueError(
            "curated-MVP Know-How is restricted to development-only profiles "
            "that enable Research Know-How"
        )


def require_profile_coder_resource_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
) -> None:
    """Keep Coder resource selection profile-owned and replay-safe."""
    if name is None:
        if enabled:
            raise ValueError("Coder resources require an additive submission profile")
        return
    ref = f"{name}/{version}"
    expected = bool(get_submission_profile(ref).enable_coder_resources)
    if bool(enabled) != expected:
        raise ValueError(
            "Coder resource selection changes prompt and resume authority and must "
            f"match the submission profile; profile {ref!r} pins "
            f"enable_coder_resources={expected}"
        )


def require_profile_reviewed_memory_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
    namespaces: tuple[str, ...],
) -> None:
    """Keep reviewed-memory reads profile-owned and replay-safe."""

    if name is None:
        if enabled or namespaces:
            raise ValueError("Reviewed memory requires an additive submission profile")
        return
    ref = f"{name}/{version}"
    profile = get_submission_profile(ref)
    expected_enabled = bool(profile.enable_reviewed_memory)
    expected_namespaces = tuple(profile.reviewed_memory_namespaces or ())
    if bool(enabled) != expected_enabled or namespaces != expected_namespaces:
        raise ValueError(
            "Reviewed-memory consumption changes Coder and resume authority and "
            f"must match the submission profile; profile {ref!r} pins "
            f"enable_reviewed_memory={expected_enabled}, "
            f"reviewed_memory_namespaces={expected_namespaces!r}"
        )


def require_profile_capability_workflow_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
    expected_runner_image_digest: Optional[str],
) -> None:
    """Keep capability requests/activations on additive profiles."""

    if name is None:
        if enabled or expected_runner_image_digest is not None:
            raise ValueError("Capability workflow requires an additive profile")
        return
    ref = f"{name}/{version}"
    profile = get_submission_profile(ref)
    expected_enabled = bool(profile.enable_capability_workflow)
    expected_digest = profile.expected_runner_image_digest
    if enabled != expected_enabled or expected_runner_image_digest != expected_digest:
        raise ValueError(
            "Capability workflow changes runtime authority and must match the "
            f"submission profile; profile {ref!r} pins "
            f"enable_capability_workflow={expected_enabled}, "
            f"expected_runner_image_digest={expected_digest!r}"
        )


def require_profile_planner_strategy(
    *,
    name: Optional[str],
    version: Optional[str],
    planner_strategy: str,
) -> None:
    """Reject callers that override a profile-owned Planner contract."""

    if name is None:
        return
    ref = f"{name}/{version}"
    expected = get_submission_profile(ref).planner_strategy
    if expected is not None and planner_strategy != expected:
        raise ValueError(
            "Planner strategy changes provider and plan authority and must "
            f"match the submission profile; profile {ref!r} pins "
            f"planner_strategy={expected!r}"
        )


def require_profile_pubmed_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
) -> None:
    """Keep live bibliographic retrieval profile-owned and replay-safe."""

    if name is None:
        return
    ref = f"{name}/{version}"
    expected = bool(get_submission_profile(ref).enable_pubmed)
    if bool(enabled) != expected:
        raise ValueError(
            "Live PubMed retrieval changes run-bound literature evidence and "
            f"must match the submission profile; profile {ref!r} pins "
            f"enable_pubmed={expected}"
        )


def require_profile_literature_design_authority_setting(
    *,
    name: Optional[str],
    version: Optional[str],
    enabled: bool,
) -> None:
    """Keep the strict literature-to-design gate profile-owned."""

    if name is None:
        return
    ref = f"{name}/{version}"
    expected = bool(get_submission_profile(ref).require_literature_design_authority)
    if bool(enabled) != expected:
        raise ValueError(
            "Literature-to-design authority changes planning and Provider call "
            f"eligibility and must match the submission profile; profile {ref!r} "
            f"pins require_literature_design_authority={expected}"
        )


__all__ = [
    "SubmissionProfile",
    "NPJ_DM_2026_05",
    "NPJ_DM_2026_06",
    "NPJ_DM_2026_07",
    "NPJ_DM_2026_07_16",
    "NPJ_DM_2026_07_17",
    "NPJ_DM_2026_07_18",
    "NPJ_DM_2026_07_19",
    "E1_PLANNER_CANARY_2026_08_14",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_08_16",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_08_17",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_08_19",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_03",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_04",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_05",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_06",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_11",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_17",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_18",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_21",
    "E1_PROGRESSIVE_PLANNER_CANARY_2026_09_22",
    "E1_REVIEWED_DEMO_2026_08_15",
    "E1_REVIEWED_DEMO_2026_08_17",
    "E1_REVIEWED_DEMO_2026_08_19",
    "E1_REVIEWED_DEMO_2026_09_03",
    "E1_REVIEWED_DEMO_2026_09_04",
    "E1_REVIEWED_DEMO_2026_09_05",
    "E1_REVIEWED_DEMO_2026_09_06",
    "E1_REVIEWED_DEMO_2026_09_11",
    "E1_REVIEWED_DEMO_2026_09_17",
    "E1_REVIEWED_DEMO_2026_09_18",
    "E1_REVIEWED_DEMO_2026_09_21",
    "E1_REVIEWED_DEMO_2026_09_22",
    "CURRENT_E1_PLANNER_CANARY_DEV_PROFILE_REF",
    "CURRENT_E1_REVIEWED_DEMO_DEV_PROFILE_REF",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_08_24",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_08_24",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_03",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_03",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_04",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_04",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_05",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_05",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_06",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_06",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_11",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_17",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_18",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_21",
    "E1_PROGRESSIVE_PLANNER_CANARY_LIVE_PUBMED_2026_09_22",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_11",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_17",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_18",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_21",
    "E1_REVIEWED_DEMO_LIVE_PUBMED_2026_09_22",
    "CURRENT_E1_PLANNER_CANARY_LIVE_PUBMED_DEV_PROFILE_REF",
    "CURRENT_E1_REVIEWED_DEMO_LIVE_PUBMED_DEV_PROFILE_REF",
    "DEV9_AI_REVIEWED_DEMO_2026_08_22",
    "DEV9_AI_REVIEWED_DEMO_2026_08_24",
    "CURRENT_DEV9_AI_REVIEWED_DEMO_PROFILE_REF",
    "QUALIFICATION12_LITERATURE_DESIGN_2026_08_25",
    "CURRENT_QUALIFICATION12_LITERATURE_DESIGN_PROFILE_REF",
    "QUALIFICATION12_LITERATURE_DESIGN_CANARY_2026_08_25",
    "QUALIFICATION12_LITERATURE_DESIGN_OUTLINE_CANARY_2026_08_25",
    "CURRENT_QUALIFICATION12_LITERATURE_DESIGN_CANARY_PROFILE_REF",
    "NPJ_DM_2026_07_21_KNOW_HOW",
    "NPJ_DM_2026_07_22_FRAMEWORK_V2_DEV",
    "NPJ_DM_2026_07_22_FRAMEWORK_V2_MEMORY_DEV",
    "NPJ_DM_2026_07_22_FRAMEWORK_V2_CAPABILITY_DEV",
    "DEFAULT_SUBMISSION_PROFILE_REF",
    "SUBMISSION_PROFILE_REGISTRY",
    "get_submission_profile",
    "is_paper_facing_profile",
    "require_profile_know_how_setting",
    "require_profile_coder_resource_setting",
    "require_profile_reviewed_memory_setting",
    "require_profile_capability_workflow_setting",
    "require_profile_planner_strategy",
    "require_profile_pubmed_setting",
    "require_profile_literature_design_authority_setting",
]
