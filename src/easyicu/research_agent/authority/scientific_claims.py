"""Typed, host-derived authority for qualitative scientific claims.

Evidence citations prove where an artefact came from.  They do not prove that
arbitrary prose accurately describes that artefact.  This module owns the
small public contract that closes that gap for reviewed association and
descriptive claims: a deterministic executor emits machine-readable fields,
the host derives a claim from those fields, and the Writer may select only the
resulting claim reference.  Neither an execution script nor the Writer can
author the scientific sentence.
"""

from __future__ import annotations

from decimal import Decimal
import json
import math
import re
from typing import Literal, Mapping, Sequence
from ..contracts.exposure_outcome_distribution import PatientWeightedIntervalAssumptions

from .numeric_claim_identity import contrast_exposure_coordinate
from .reported_numbers import ReportedNumber
from .continuous_survival_scientific_claims import (
    continuous_survival_reporting_requests_claims,
)
from .survival_scientific_claims import survival_reporting_requests_claims
from .target_trial_claim_terms import TargetTrialClaimTerms
from .target_trial_scientific_claims import (
    TARGET_TRIAL_CLAIM_SCHEMA_VERSION,
    target_trial_reporting_requests_claims,
)
from .prespecified_rule_outcomes import (
    RULE_OUTCOME_CLAIM_SCHEMA_VERSION,
    RULE_OUTCOMES_KEY,
    PrespecifiedRuleOutcome,
    derive_rule_outcome_claim_payloads,
)
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)


def _coordinate_parts(coordinate: str) -> list[tuple[str, str]] | None:
    """Split ``x=1 versus x=0`` into (key, JSON level) pairs; None for other text."""

    parts: list[tuple[str, str]] = []
    remaining = coordinate
    while remaining:
        key, separator, value = remaining.partition("=")
        if not separator:
            return None
        try:
            _level, end = json.JSONDecoder().raw_decode(value)
        except ValueError:
            return None
        parts.append((key, value[:end]))
        tail = value[end:]
        if not tail:
            return parts
        if not tail.startswith(" versus "):
            return None
        remaining = tail[len(" versus "):]
    return None


def _level_label(key: str, level: str, labels: Mapping[str, str]) -> str | None:
    label = labels.get(f"{key}={level}")
    decoded = json.loads(level)
    if label is None and isinstance(decoded, str):
        label = labels.get(f"{key}={decoded}")
    return label


# A variable key that may be named inside a host phrase coordinate.
_PHRASE_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*")


def _reader_coordinate(
    coordinate: str, labels: Mapping[str, str] | None = None
) -> str:
    """Space variable keys without changing JSON levels or contrast order.

    This is typography, not clinical translation. In particular, a category
    value can itself contain underscores, equals signs, or ``versus``; only
    the variable key may be re-spaced. Old non-JSON coordinates are retained
    verbatim rather than guessing their group identity.

    ``labels`` are reader names that the reporting layer built from the plan
    and the sealed research context; this module never invents one.  A
    labelled variable reads by its name.  A contrast within one labelled
    variable keeps its levels in order ("<name> 3 versus 0"), and levels the
    plan names read by those names.  Anything unlabelled keeps the
    coordinate form.
    """

    if "=" not in coordinate:
        if labels and coordinate in labels:
            return labels[coordinate]
        if labels:
            # A host phrase names its variable inside ("<key> at 5 versus 2
            # mmHg", "a 1 mmHg increase in <key>"); only a whole labelled key
            # is replaced, so the levels, unit, and contrast order stay.
            keys = sorted(
                (key for key in labels if _PHRASE_KEY_RE.fullmatch(key)),
                key=len, reverse=True,
            )
            if keys:
                pattern = r"(?<![\w])(" + "|".join(map(re.escape, keys)) + r")(?![\w])"
                coordinate = re.sub(pattern, lambda match: labels[match.group(1)], coordinate)
        return coordinate.replace("_", " ")
    parts = _coordinate_parts(coordinate)
    if parts is None:
        return coordinate
    if labels:
        level_labels = [_level_label(key, level, labels) for key, level in parts]
        if all(level_labels):
            return " versus ".join(str(label) for label in level_labels)
        key = parts[0][0]
        if key in labels and all(part_key == key for part_key, _level in parts):
            return f"{labels[key]} " + " versus ".join(level for _key, level in parts)
    return " versus ".join(f"{key.replace('_', ' ')}={level}" for key, level in parts)


def _sentence_initial(text: str) -> str:
    """Capitalize an opening lower-case word; a mixed-case term (pH, eGFR) stays."""

    first = text.split(" ", 1)[0]
    return text[:1].upper() + text[1:] if first == first.lower() else text


def _unambiguous_labels(
    labels: Mapping[str, str] | None, terms: Sequence[str]
) -> Mapping[str, str] | None:
    """Keep reader labels only when the terms of one claim stay distinct.

    Two variables may share a source description (an outcome and its event
    time).  A sentence that would name two of its terms alike reads every
    term by its key instead.
    """

    if not labels:
        return None
    distinct = set(terms)
    rendered = {_reader_coordinate(term, labels).casefold() for term in distinct}
    return labels if len(rendered) == len(distinct) else None


# An analysis-set key that names an engineering rule is not a population a
# reader recognises.  Its projection is the plain analysis set, the wording the
# manuscript quality audit prescribes for the same phrase.
_READER_ANALYSIS_SET_POPULATIONS = {
    "the bound typed cohort": "the analysis cohort",
    "rows with observed exposure in the bound typed cohort": (
        "rows with observed exposure in the analysis cohort"
    ),
    "the source aware analysis set": "the analysis set",
    # Legacy absolute-risk receipts use this key for the primary model's
    # actual rows, including primary fits that retained missing categories.
    "the primary model complete-case records": (
        "the primary model's analysis sample"
    ),
    "the bound analysis records with an observed outcome": (
        "the analysis records with an observed outcome"
    ),
}


def _reader_population(population: str) -> str:
    reader = _reader_coordinate(population)
    for rule, plain in _READER_ANALYSIS_SET_POPULATIONS.items():
        if reader.casefold().startswith(rule):
            return plain + reader[len(rule):]
    return reader


def _reader_decimals(value: float, minimum: int) -> str:
    """Round to ``minimum`` decimals, keeping two significant figures below that.

    The places are fixed, not trimmed, so a point and its interval read at one
    precision.  The numeric binder matches a displayed value within half its
    last place, so the precision also keeps close values of one evidence
    record apart.
    """

    if value == 0 or not math.isfinite(value):
        return f"{value:.{minimum}f}"
    places = max(minimum, 1 - math.floor(math.log10(abs(value))))
    return f"{value:.{places}f}"


def _reader_ratio(value: float) -> str:
    """Ratios and coefficients carry three decimals."""

    return _reader_decimals(value, 3)


def _reader_percent(value: float) -> str:
    """Percentages and percentage points carry two decimals."""

    return _reader_decimals(value, 2)


def _reader_series(terms: Sequence[str]) -> str:
    """Join terms as a reader list: "a", "a and b", "a, b, and c"."""

    items = [str(term) for term in terms]
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


# The absolute-risk adapter states a counts-only frequency in this exact form
# (absolute_risk_scientific_claims); the reader sentence restates its counts.
_COUNTS_ONLY_FREQUENCY_RE = re.compile(
    r"observed outcome frequency was (?P<percent>\d+(?:\.\d+)?)% "
    r"\((?P<events>\d+) events among (?P<n>\d+) records; counts only, "
    r"no confidence interval\)"
)
# The distribution adapter's counts-only form (descriptive_scientific_claims).
_COUNTS_ONLY_ABSOLUTE_RISK_RE = re.compile(
    r"observed absolute risk was (?P<events>\d+)/(?P<n>\d+) "
    r"\((?P<percent>\d+(?:\.\d+)?) percent; counts only, no confidence interval\)"
)


class ScientificClaimDraft(BaseModel):
    """One machine-readable scientific claim derived by the host."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[
        "easyicu.scientific_claim/1", "easyicu.scientific_claim/2",
        "easyicu.scientific_claim/3", "easyicu.scientific_claim/4",
        "easyicu.scientific_claim/5",
    ] = "easyicu.scientific_claim/1"
    claim_id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    claim_type: Literal[
        "association",
        "descriptive_absolute_risk",
        "descriptive_risk_difference",
        "prespecified_rule_outcome",
        "target_trial_estimate",
    ]
    exposure: str
    outcome: str
    direction: Literal[
        "positive",
        "negative",
        "no_clear_association",
        "descriptive_only",
    ]
    estimand: str
    population: str
    analysis_role: Literal[
        "primary", "secondary", "sensitivity", "exploratory", "auxiliary"
    ]
    status: Literal["supported"]
    adjusted_for: list[str] = Field(default_factory=list)
    point_estimate: float | None = None
    interval_lower: float | None = None
    interval_upper: float | None = None
    confidence_level: float | None = Field(default=None, gt=0.5, lt=1.0)
    interval_method: Literal[
        "wilson",
        "patient_cluster_robust_wald",
        "patient_weighted_hoeffding",
        "linear_probability_wald",
        "bootstrap_percentile",
    ] | None = None
    effect_scale: Literal["percent", "percentage_points", "ratio"] | None = None
    patient_weighted_interval_assumptions: PatientWeightedIntervalAssumptions | None = Field(
        default=None, exclude_if=lambda value: value is None,
    )
    rule_outcome: PrespecifiedRuleOutcome | None = None
    #: What a target trial estimate estimates; its words are the template's
    #: (``target_trial_claim_terms``), never this claim's free text.
    target_trial_terms: TargetTrialClaimTerms | None = None

    @model_serializer(mode="wrap")
    def _preserve_legacy_payload(self, handler):
        payload = handler(self)
        if self.schema_version not in {
            "easyicu.scientific_claim/3", TARGET_TRIAL_CLAIM_SCHEMA_VERSION
        }:
            # Old evidence seals include the exact /1 or /2 payload. New
            # optional fields must not change those persisted bytes on replay.
            for field in ("confidence_level", "interval_method", "effect_scale"):
                payload.pop(field, None)
        if self.schema_version != RULE_OUTCOME_CLAIM_SCHEMA_VERSION:
            payload.pop("rule_outcome", None)
        if self.schema_version != TARGET_TRIAL_CLAIM_SCHEMA_VERSION:
            payload.pop("target_trial_terms", None)
        return payload

    @field_validator("exposure", "outcome", "estimand", "population")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        normalized = " ".join(str(value or "").split())
        if not normalized:
            raise ValueError("scientific claim fields must be non-empty")
        return normalized

    @field_validator("adjusted_for")
    @classmethod
    def _unique_adjustment_terms(cls, values: list[str]) -> list[str]:
        normalized = [" ".join(str(value or "").split()) for value in values]
        if any(not value for value in normalized) or len(set(normalized)) != len(
            normalized
        ):
            raise ValueError(
                "scientific claim adjusted_for must contain unique non-empty terms"
            )
        return normalized

    @model_validator(mode="after")
    def _claim_kind_matches_its_ceiling(self) -> "ScientificClaimDraft":
        interval_metadata = (
            self.confidence_level, self.interval_method, self.effect_scale
        )
        rule_claim = self.schema_version == RULE_OUTCOME_CLAIM_SCHEMA_VERSION
        if rule_claim != (self.claim_type == "prespecified_rule_outcome") or (
            rule_claim != (self.rule_outcome is not None)
        ):
            raise ValueError(
                "prespecified rule outcomes require scientific_claim/4 and its typed outcome"
            )
        if rule_claim:
            # The typed outcome is the whole result; nothing numeric or
            # inferential sits beside it.
            if (
                self.direction != "descriptive_only"
                or self.adjusted_for
                or any(value is not None for value in interval_metadata)
                or any(
                    value is not None
                    for value in (
                        self.point_estimate, self.interval_lower, self.interval_upper,
                    )
                )
            ):
                raise ValueError(
                    "a prespecified rule outcome carries no estimate, interval or adjustment"
                )
            return self
        trial_claim = self.schema_version == TARGET_TRIAL_CLAIM_SCHEMA_VERSION
        if trial_claim != (self.claim_type == "target_trial_estimate") or (
            trial_claim != (self.target_trial_terms is not None)
        ):
            raise ValueError(
                "target trial estimates require scientific_claim/5 and their typed terms"
            )
        if trial_claim:
            self._check_target_trial_estimate()
            return self
        if self.schema_version == "easyicu.scientific_claim/3":
            if any(value is None for value in interval_metadata):
                raise ValueError("scientific_claim/3 requires complete interval semantics")
            if self.point_estimate is None:
                raise ValueError("scientific_claim/3 requires a numeric interval")
        elif any(value is not None for value in interval_metadata):
            raise ValueError("structured interval semantics require scientific_claim/3")
        numeric_values = (
            self.point_estimate,
            self.interval_lower,
            self.interval_upper,
        )
        if any(value is not None for value in numeric_values):
            if any(value is None for value in numeric_values):
                raise ValueError(
                    "scientific claim numeric estimate and interval must be complete"
                )
            point, lower, upper = (float(value) for value in numeric_values)
            if not all(math.isfinite(value) for value in (point, lower, upper)):
                raise ValueError("scientific claim numeric values must be finite")
            if lower > point or point > upper:
                raise ValueError(
                    "scientific claim interval must contain its point estimate"
                )
        if self.claim_type == "association":
            if self.schema_version != "easyicu.scientific_claim/1":
                raise ValueError("association claims require scientific_claim/1")
            if self.direction == "descriptive_only":
                raise ValueError("association claims require an association direction")
            if self.analysis_role == "auxiliary":
                raise ValueError("association claims cannot use the auxiliary role")
            return self
        if self.schema_version not in {
            "easyicu.scientific_claim/2", "easyicu.scientific_claim/3"
        }:
            raise ValueError("descriptive claims require scientific_claim/2 or /3")
        if self.direction != "descriptive_only" or self.adjusted_for:
            raise ValueError(
                "descriptive claims must be descriptive_only and cannot claim adjustment"
            )
        if self.schema_version == "easyicu.scientific_claim/3":
            absolute = self.claim_type == "descriptive_absolute_risk"
            expected_scale = "percent" if absolute else "percentage_points"
            allowed_methods = (
                {"wilson", "patient_cluster_robust_wald", "patient_weighted_hoeffding"}
                if absolute else {"linear_probability_wald"}
            )
            if self.effect_scale != expected_scale or self.interval_method not in allowed_methods:
                raise ValueError("scientific claim interval method or effect scale contradicts its kind")
            if absolute and not 0 <= self.interval_lower <= self.interval_upper <= 100:
                raise ValueError("absolute risk interval must remain within 0 to 100 percent")
            if (self.interval_method == "patient_weighted_hoeffding") != (
                self.patient_weighted_interval_assumptions is not None
            ):
                raise ValueError("patient-weight claim requires its explicit conditional target and assumptions")
        return self

    def _check_target_trial_estimate(self) -> None:
        """An emulated trial's estimate: complete, on its scale, read by its interval."""

        terms = self.target_trial_terms
        assert terms is not None
        values = (self.point_estimate, self.interval_lower, self.interval_upper)
        if (
            any(value is None for value in values)
            or self.confidence_level is None
            or self.interval_method != "bootstrap_percentile"
            or self.effect_scale != terms.effect_scale
        ):
            raise ValueError(
                "a target trial estimate states its value, its bootstrap percentile "
                "interval and its scale"
            )
        point, lower, upper = (float(value) for value in values)
        if not all(math.isfinite(value) for value in values) or not lower <= point <= upper:
            raise ValueError("a target trial interval must contain its finite estimate")
        if self.analysis_role not in {"primary", "sensitivity"}:
            raise ValueError("a target trial estimate is primary or a sensitivity analysis")
        if terms.measure == "strategy_risk":
            if self.direction != "descriptive_only" or not 0.0 <= lower <= upper <= 100.0:
                raise ValueError(
                    "a strategy's risk is a percentage and states no direction"
                )
            return
        null = 1.0 if terms.measure == "risk_ratio" else 0.0
        if terms.measure == "risk_ratio" and lower <= 0.0:
            raise ValueError("a risk ratio interval is positive")
        expected = (
            "positive"
            if lower > null
            else "negative"
            if upper < null
            else "no_clear_association"
        )
        if self.direction != expected:
            raise ValueError("a target trial contrast's direction follows its interval")

    def _target_trial_sentence(self, *, reader: bool) -> str:
        terms = self.target_trial_terms
        assert terms is not None
        assert self.point_estimate is not None
        assert self.interval_lower is not None
        assert self.interval_upper is not None
        assert self.confidence_level is not None
        if reader:
            number = _reader_ratio if terms.measure == "risk_ratio" else _reader_percent
        else:
            number = lambda value: f"{value:.6g}"  # noqa: E731
        return terms.result_sentence(
            point=number(self.point_estimate),
            low=number(self.interval_lower),
            high=number(self.interval_upper),
            confidence=f"{100.0 * self.confidence_level:g}",
        )


class ScientificClaim(ScientificClaimDraft):
    """A validated draft bound by the host to one step and evidence record."""

    step_id: str
    evidence_id: str

    @field_validator("step_id", "evidence_id")
    @classmethod
    def _non_empty_authority_coordinate(cls, value: str) -> str:
        normalized = str(value or "").strip()
        if not normalized:
            raise ValueError("scientific claim authority coordinates must be non-empty")
        return normalized

    @property
    def claim_ref(self) -> str:
        return f"{self.step_id}.{self.claim_id}"

    @property
    def placeholder(self) -> str:
        return "{claim:" + self.claim_ref + "}"

    def render_text(self) -> str:
        """Render the only manuscript sentence authorized by this contract."""

        if self.rule_outcome is not None:
            return (
                f"{self.rule_outcome.result_sentence()[:-1]} (prespecified rule "
                f"outcome; analysis role: {self.analysis_role})."
            )
        if self.target_trial_terms is not None:
            return (
                f"{self._target_trial_sentence(reader=False)[:-1]} (target trial "
                f"estimate; analysis role: {self.analysis_role})."
            )
        if self.claim_type != "association":
            return (
                f"In {self.population}, the {self.estimand} for {self.outcome} at "
                f"{self.exposure}; this is a descriptive, unadjusted, noncausal "
                f"estimate (analysis role: {self.analysis_role})."
            )
        if self.direction == "positive":
            relation = "was positively associated with"
        elif self.direction == "negative":
            relation = "was negatively associated with"
        else:
            relation = "showed no clear association with"
        adjustment = ""
        if self.adjusted_for:
            adjustment = "After adjustment for " + ", ".join(self.adjusted_for) + ", "
        estimate_text = f"estimand: {self.estimand}"
        if self.point_estimate is not None:
            estimate_text = (
                f"{self.estimand}, {self.point_estimate:.6g}; 95% CI, "
                f"{self.interval_lower:.6g} to {self.interval_upper:.6g}"
            )
        return (
            f"{adjustment}{self.exposure} {relation} {self.outcome} in "
            f"{self.population} ({estimate_text}; analysis role: "
            f"{self.analysis_role})."
        )

    def render_reader_text(
        self,
        *,
        include_estimate: bool = True,
        labels: Mapping[str, str] | None = None,
    ) -> str:
        """Render the same claim as publication-scale reader-facing prose.

        ``render_text`` remains the exact machine-authority representation used
        to validate Writer claim tokens.  This projection deliberately omits
        runtime roles and analysis-set identifiers. Descriptive statements
        retain the exposure levels, outcome, and contrast order with variable
        keys re-spaced for readers, without inventing clinical translations.
        The projection retains the claim type, direction, estimate, interval, and causal
        ceiling.  The immutable claim object and its evidence coordinates are
        unchanged.  Numbers use one fixed precision per kind: ratios and
        coefficients three decimals, percentages two, each with at least two
        significant figures.

        ``labels`` name the claim's variables for readers (see
        ``_reader_coordinate``).  Every caller that renders a claim and every
        caller that checks the rendered sentence must pass the same labels.
        """

        if self.rule_outcome is not None:
            # The rule's own typed fields carry the whole sentence; it names
            # no study variable, so reader labels do not apply.
            if include_estimate:
                return self.rule_outcome.result_sentence()
            return self.rule_outcome.conclusion_sentence()

        if self.target_trial_terms is not None:
            # The template names the strategies and the outcome in the trial's
            # own reader words, so plan labels do not apply.
            if include_estimate:
                return self._target_trial_sentence(reader=True)
            return self.target_trial_terms.conclusion_sentence(self.direction)

        labels = _unambiguous_labels(
            labels, [self.exposure, self.outcome, *self.adjusted_for]
        )

        if self.claim_type == "descriptive_absolute_risk":
            group = _reader_coordinate(self.exposure, labels)
            outcome = _reader_coordinate(self.outcome, labels)
            conditional_note = (
                " The confidence interval targets the expected stay proportion "
                "conditional on the observed patient weights and assumes "
                "independent patient clusters."
                if self.interval_method == "patient_weighted_hoeffding" else ""
            )
            if not include_estimate:
                return (
                    f"These findings describe {outcome} in the {group} group within "
                    f"{_reader_population(self.population)}; interpretation is "
                    "descriptive and unadjusted and does not establish a causal effect."
                    + conditional_note
                )
            counts = (
                _COUNTS_ONLY_FREQUENCY_RE.fullmatch(self.estimand)
                if self.point_estimate is None
                else None
            )
            if counts is not None:
                # Name the source statistic so numeric binding distinguishes
                # this frequency from the same outcome's missingness fraction.
                return (
                    f"The observed frequency (absolute risk) of {outcome} was "
                    f"{_reader_percent(float(counts['percent']))}% "
                    f"({int(counts['events']):,} of {int(counts['n']):,} records) in "
                    f"{_reader_population(self.population)}; this was a "
                    "descriptive, unadjusted, noncausal frequency."
                )
            if (
                self.point_estimate is None
                and "counts only, no confidence interval" in self.estimand
            ):
                return (
                    f"In the {group} group, for {outcome}, the {self.estimand}; this was "
                    "a descriptive, unadjusted, noncausal estimate."
                )
            point, lower, upper, confidence = self._reader_interval()
            assert lower is not None
            assert upper is not None
            return (
                f"The observed absolute risk of {outcome} in the {group} group was "
                f"{_reader_percent(point)}% ({confidence:g}% CI, "
                f"{_reader_percent(lower)}% to "
                f"{_reader_percent(upper)}%); this was a "
                "descriptive, unadjusted, noncausal estimate."
                + conditional_note
            )
        if self.claim_type == "descriptive_risk_difference":
            contrast = _reader_coordinate(self.exposure, labels)
            outcome = _reader_coordinate(self.outcome, labels)
            if not include_estimate:
                return (
                    f"The comparison of {outcome} for {contrast} within "
                    f"{_reader_population(self.population)} describes an unadjusted "
                    "risk difference and does not establish a causal effect."
                )
            point, lower, upper, confidence = self._reader_interval()
            assert lower is not None
            assert upper is not None
            return (
                f"The prespecified unadjusted risk difference for {outcome} "
                f"({contrast}; comparison minus reference) "
                f"was {_reader_percent(point)} percentage points "
                f"({confidence:g}% CI, {_reader_percent(lower)} to "
                f"{_reader_percent(upper)}); this was a "
                "descriptive, unadjusted, noncausal contrast."
            )

        if self.direction == "positive":
            relation = "was positively associated with"
        elif self.direction == "negative":
            relation = "was negatively associated with"
        else:
            relation = "showed no clear association with"
        # A conclusion keeps the estimand, which can carry the claim's scope
        # ("this point contrast only", "days 0 to 7 after the landmark"), but
        # not as a parenthetical: "(adjusted hazard ratio)" reads as an
        # estimate whose value was lost.
        estimate_text = f", as estimated by the {self.estimand}"
        if include_estimate and self.point_estimate is not None:
            assert self.interval_lower is not None
            assert self.interval_upper is not None
            estimate_text = (
                f" ({self.estimand}, {_reader_ratio(self.point_estimate)}; "
                f"95% CI, {_reader_ratio(self.interval_lower)} to "
                f"{_reader_ratio(self.interval_upper)})"
            )
        model_prefix = (
            "After adjustment for "
            + _reader_series([
                _reader_coordinate(term, labels) for term in self.adjusted_for
            ])
            + ", " if self.adjusted_for else ""
        )
        subject = _reader_coordinate(self.exposure, labels)
        if labels and not model_prefix:
            subject = _sentence_initial(subject)
        return (
            f"{model_prefix}{subject} {relation} "
            f"{_reader_coordinate(self.outcome, labels)} in "
            f"{_reader_population(self.population)}{estimate_text}."
        )

    def reported_numbers(self) -> tuple[ReportedNumber, ...] | None:
        """The result numbers this claim states, each in its typed unit.

        A counts-only absolute risk states its events and denominator as
        counts and their recorded percent, in either estimand form its
        adapters issue.  ``None`` means this claim's numbers are not typed
        here, so no other sentence can be shown to state them.
        """

        if (
            self.claim_type != "descriptive_absolute_risk"
            or self.rule_outcome is not None
            or self.point_estimate is not None
        ):
            return None
        frequency = _COUNTS_ONLY_FREQUENCY_RE.fullmatch(self.estimand)
        recorded = frequency or _COUNTS_ONLY_ABSOLUTE_RISK_RE.fullmatch(self.estimand)
        if recorded is None:
            return None
        # Each adapter drops the trailing zeros of the percent it records, so
        # its precision is the adapter's: six significant figures in the
        # frequency form, six decimals in the distribution form.
        percent = Decimal(recorded["percent"])
        places = 5 - percent.adjusted() if frequency is not None and percent else 6
        return (
            ReportedNumber.displayed(recorded["events"], "count"),
            ReportedNumber.displayed(recorded["n"], "count"),
            ReportedNumber.recorded(recorded["percent"], "percent", places=places),
        )

    def _reader_interval(self) -> tuple[float, float, float, float]:
        if self.schema_version != "easyicu.scientific_claim/3":
            raise ValueError(
                "descriptive interval projection requires structured confidence "
                "authority; reload the claim from its registered summary"
            )
        assert self.point_estimate is not None
        assert self.interval_lower is not None
        assert self.interval_upper is not None
        assert self.confidence_level is not None
        return (
            self.point_estimate, self.interval_lower, self.interval_upper,
            100.0 * self.confidence_level,
        )


def scientific_claim_compilation_requested(summary: object) -> bool:
    """Return whether a summary belongs to a supported host compiler."""

    if not isinstance(summary, dict):
        return False
    if "scientific_claims" in summary:
        raise ValueError(
            "scientific_claims are host-derived and must not be supplied by a runner"
        )
    if "reportable_model_contrasts" in summary:
        return True
    if RULE_OUTCOMES_KEY in summary:
        # A signed owner's formal rule outcome; it may sit beside any other
        # envelope in the same summary.
        return True
    if survival_reporting_requests_claims(summary):
        # The signed survival suite opts in with its versioned envelope; an
        # older envelope stays readable and claims nothing.
        return True
    if continuous_survival_reporting_requests_claims(summary):
        return True
    if target_trial_reporting_requests_claims(summary):
        return True
    interpretation_class = str(summary.get("interpretation_class") or "").strip()
    if interpretation_class == "adjusted_association":
        return True
    if interpretation_class == "prespecified_sensitivity":
        # A binary sensitivity refit opts in through its versioned reporting
        # envelope; an older refit without one stays readable and claims nothing.
        return "reportable_sensitivity_results" in summary
    if interpretation_class == "ordered_stratified_secondary":
        # The ordered trend opts in with its adjusted per-level envelope; an
        # older crude-tests-only summary stays readable and claims nothing.
        from .ordered_trend_scientific_claims import (
            ordered_trend_reporting_requests_claims,
        )

        return ordered_trend_reporting_requests_claims(summary)
    if interpretation_class == "absolute_risk_context":
        # Legacy summaries without the versioned reporting envelope remain
        # readable; they cannot acquire scientific authority from a label.
        return "reportable_descriptive_results" in summary
    if interpretation_class != "exposure_outcome_distribution":
        return False
    # Historical auxiliary distribution summaries did not carry qualitative
    # claim authority.  They remain readable.  A new summary that declares the
    # descriptive ceiling or estimate envelope opts into this compiler and is
    # therefore rejected if the rest of that envelope is incomplete.
    return bool(
        "descriptive_estimates" in summary
        or str(summary.get("interpretation_ceiling") or "").strip()
    )


def derive_scientific_claim_drafts(
    summary: object, *, legacy_descriptive: bool = False
) -> list[ScientificClaimDraft]:
    """Derive claims from one reviewed deterministic result-summary schema.

    This compiler intentionally recognizes only the host-owned adjusted-
    association executor contract.  An LLM-authored ``scientific_claims`` key
    is rejected instead of becoming self-issued authority.  Unsupported result
    shapes simply expose no qualitative claim to the Writer and therefore fail
    closed if the Writer tries to assert one.
    """

    if not scientific_claim_compilation_requested(summary):
        return []
    assert isinstance(summary, dict)

    if RULE_OUTCOMES_KEY in summary:
        rule_drafts = [
            ScientificClaimDraft.model_validate(payload)
            for payload in derive_rule_outcome_claim_payloads(summary)
        ]
        others = {key: value for key, value in summary.items() if key != RULE_OUTCOMES_KEY}
        return [
            *rule_drafts,
            *derive_scientific_claim_drafts(others, legacy_descriptive=legacy_descriptive),
        ]

    if "reportable_model_contrasts" in summary:
        from .model_contrast_scientific_claims import derive_model_contrast_claim_payloads

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_model_contrast_claim_payloads(summary)]

    if survival_reporting_requests_claims(summary):
        from .survival_scientific_claims import derive_survival_claim_payloads

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_survival_claim_payloads(summary)]

    if continuous_survival_reporting_requests_claims(summary):
        from .continuous_survival_scientific_claims import (
            derive_continuous_survival_claim_payloads,
        )

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_continuous_survival_claim_payloads(summary)]

    if target_trial_reporting_requests_claims(summary):
        from .target_trial_scientific_claims import derive_target_trial_claim_payloads

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_target_trial_claim_payloads(summary)]

    if summary.get("interpretation_class") == "prespecified_sensitivity":
        from .sensitivity_scientific_claims import derive_sensitivity_claim_payloads

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_sensitivity_claim_payloads(summary)]

    if summary.get("interpretation_class") == "ordered_stratified_secondary":
        from .ordered_trend_scientific_claims import derive_ordered_trend_claim_payloads

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_ordered_trend_claim_payloads(summary)]

    if summary.get("interpretation_class") == "absolute_risk_context":
        from .absolute_risk_scientific_claims import derive_absolute_risk_claim_payloads

        return [ScientificClaimDraft.model_validate(payload)
                for payload in derive_absolute_risk_claim_payloads(summary)]

    if str(summary.get("interpretation_class") or "").strip() == (
        "exposure_outcome_distribution"
    ):
        from .descriptive_scientific_claims import derive_descriptive_claim_payloads

        return [
            ScientificClaimDraft.model_validate(payload)
            for payload in derive_descriptive_claim_payloads(
                summary, legacy=legacy_descriptive
            )
        ]

    def _required_adjusted_text(field: str) -> str:
        value = " ".join(str(summary.get(field) or "").split())
        if not value:
            raise ValueError(
                f"scientific_claims cannot be derived without {field!r}"
            )
        return value

    effect_scale = _required_adjusted_text("effect_scale").lower()
    if effect_scale == "odds_ratio":
        null_value = 1.0
        estimand = "adjusted odds ratio"
    elif effect_scale == "risk_ratio":
        # The modified-Poisson owner's declared risk ratio, never an OR.
        null_value = 1.0
        estimand = "adjusted risk ratio"
    elif effect_scale == "coefficient":
        null_value = 0.0
        estimand = "adjusted linear-regression coefficient"
    else:
        raise ValueError(
            "scientific_claims adjusted-association effect scale is unsupported"
        )
    interval = summary.get("primary_estimate_interval")
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError(
            "scientific_claims require a two-value primary_estimate_interval"
        )
    try:
        low, high = (float(interval[0]), float(interval[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "scientific_claims primary_estimate_interval must be numeric"
        ) from exc
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError(
            "scientific_claims primary_estimate_interval must be finite and ordered"
        )
    raw_point = summary.get("primary_estimate", summary.get("adjusted_effect"))
    point: float | None = None
    if raw_point is not None:
        try:
            point = float(raw_point)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "scientific_claims primary estimate must be numeric"
            ) from exc
        if not math.isfinite(point) or point < low or point > high:
            raise ValueError(
                "scientific_claims primary estimate must be finite and inside its interval"
            )
    if low > null_value:
        direction = "positive"
    elif high < null_value:
        direction = "negative"
    else:
        direction = "no_clear_association"

    role = _required_adjusted_text("analysis_role").lower()
    if role not in {"primary", "secondary", "sensitivity", "exploratory"}:
        raise ValueError(
            "scientific_claims adjusted-association analysis_role is unsupported"
        )
    analysis_set = _required_adjusted_text("analysis_set").replace("_", " ")
    covariates = summary.get("adjustment_covariates", summary.get("covariates", []))
    if not isinstance(covariates, list):
        raise ValueError("scientific_claims adjustment covariates must be a list")
    exposure = _required_adjusted_text("exposure")
    # An exposure with several non-reference levels has one estimate per
    # contrast; the claim names the one its estimate reports.
    contrast = summary.get("primary_contrast")
    if contrast is not None:
        if not isinstance(contrast, dict):
            raise ValueError("scientific_claims primary_contrast must be an object")
        level = " ".join(str(contrast.get("exposure_level") or "").split())
        reference = " ".join(str(contrast.get("reference_level") or "").split())
        if not level or not reference or level == reference:
            raise ValueError(
                "scientific_claims primary_contrast must name two distinct levels"
            )
        exposure = contrast_exposure_coordinate(exposure, level, reference)

    return [
        ScientificClaimDraft(
            claim_id="adjusted_association",
            claim_type="association",
            exposure=exposure,
            outcome=_required_adjusted_text("outcome"),
            direction=direction,
            estimand=estimand,
            population=f"the {analysis_set} analysis set",
            analysis_role=role,
            status="supported",
            adjusted_for=[str(value) for value in covariates],
            point_estimate=point,
            interval_lower=low if point is not None else None,
            interval_upper=high if point is not None else None,
        )
    ]


def bind_scientific_claim_drafts(
    raw_claims: object,
    *,
    step_id: str,
    evidence_id: str,
) -> list[ScientificClaim]:
    """Validate a step-summary claim list and bind host-owned coordinates."""

    if raw_claims is None:
        return []
    if not isinstance(raw_claims, list):
        raise ValueError("scientific_claims must be a list")
    claims: list[ScientificClaim] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_claims):
        if not isinstance(raw, dict):
            raise ValueError(f"scientific_claims[{index}] must be an object")
        try:
            draft = ScientificClaimDraft.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"scientific_claims[{index}] is invalid: {exc}") from exc
        if draft.claim_id in seen:
            raise ValueError(
                f"scientific_claims contains duplicate claim_id {draft.claim_id!r}"
            )
        seen.add(draft.claim_id)
        claims.append(
            ScientificClaim(
                **draft.model_dump(),
                step_id=step_id,
                evidence_id=evidence_id,
            )
        )
    return claims


__all__ = [
    "ScientificClaim",
    "ScientificClaimDraft",
    "bind_scientific_claim_drafts",
    "derive_scientific_claim_drafts",
    "scientific_claim_compilation_requested",
]
