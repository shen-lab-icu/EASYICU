"""Declared value kind of a concept: numeric, logical or text.

The kind comes from the concept dictionary (class, numeric bounds, unit) or,
for an undeclared recipe, from the recipe's documented output type. It never
comes from the values a batch happens to hold: a sampled decision ("most of
the first rows parse as numbers") let the stays sharing a batch decide
whether a stay's hour was a median, a logical any or a first row.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from .errors import ConceptError

ValueKind = Literal["numeric", "logical", "text"]

_CLASS_KINDS: dict[str, ValueKind] = {
    "num_cncpt": "numeric",
    "unt_cncpt": "numeric",
    "lgl_cncpt": "logical",
    "fct_cncpt": "text",
    "chr_cncpt": "text",
}

#: Output type of each unbounded recipe whose dictionary entry declares no
#: unit. The sealed dictionary does not carry it; each entry is the type its
#: callback publishes (exported Arrow type on the demos where exported).
_RECIPE_KINDS: dict[str, ValueKind] = {
    "acute_rrt_input": "logical",
    "avpu": "text",
    "delirium_tx": "logical",
    "delirium_tx_evidence": "text",
    "driving_pres": "numeric",
    "gcs": "numeric",
    "kdigo_aki": "numeric",
    "kdigo_creat": "numeric",
    "kdigo_creatinine_input": "numeric",
    "kdigo_uo": "numeric",
    "kdigo_urine_input": "numeric",
    "mews": "numeric",
    "news": "numeric",
    "pafi": "numeric",
    "qsofa": "numeric",
    "safi": "numeric",
    "sep3": "logical",
    "sep3_sofa2": "logical",
    "sirs": "numeric",
    "sofa": "numeric",
    "sofa2": "numeric",
    "sofa2_cardio": "numeric",
    "sofa2_cns": "numeric",
    "sofa2_cns_ascertainment": "text",
    "sofa2_cns_delirium_tx_ascertainment": "text",
    "sofa2_cns_proxy_sensitivity": "numeric",
    "sofa2_coag": "numeric",
    "sofa2_liver": "numeric",
    "sofa2_renal": "numeric",
    "sofa2_resp": "numeric",
    "sofa_cardio": "numeric",
    "sofa_cns": "numeric",
    "sofa_coag": "numeric",
    "sofa_liver": "numeric",
    "sofa_renal": "numeric",
    "sofa_resp": "numeric",
    "supp_o2": "logical",
    "susp_inf": "logical",
    "uo_12h": "numeric",
    "uo_24h": "numeric",
    "uo_6h": "numeric",
    "urine24": "numeric",
    "vaso_ind": "logical",
    "vent_ind": "logical",
}


class ConceptValueKindUndeclared(ConceptError):
    """The declaration does not settle a concept's value kind.

    Raised for a declaration that names no kind, and for a classless,
    unbounded concept (numeric only by default) whose values do not parse:
    such a concept must declare its class rather than lose its text.
    """

    def __init__(self, *, concept_id: str, database: str, class_name: object, detail: str = "") -> None:
        self.concept_id = str(concept_id)
        self.database = str(database)
        self.class_name = class_name
        self.detail = detail
        super().__init__(
            f"concept {self.concept_id!r} on {self.database!r}: "
            + (detail or (
                f"its declaration (class {class_name!r}, no numeric bounds, no unit, "
                "no recipe output type) does not say whether it is numeric, logical "
                "or text"
            ))
            + ". Refusing to decide from the batch's values; declare class "
            "(num_cncpt, lgl_cncpt, fct_cncpt or chr_cncpt)."
        )

    def __reduce__(self):  # crosses process boundaries with its fields
        return (_rebuild_undeclared, (self.concept_id, self.database, self.class_name, self.detail))


def _rebuild_undeclared(concept_id, database, class_name, detail):
    return ConceptValueKindUndeclared(
        concept_id=concept_id, database=database, class_name=class_name, detail=detail
    )


def _units(definition) -> list[str]:
    units = getattr(definition, "units", None)
    if units is None:
        return []
    return [str(unit).strip().lower() for unit in (units if isinstance(units, (list, tuple)) else [units])]


def implicitly_numeric(definition) -> bool:
    """True for a classless, unbounded concept: numeric only by default."""

    declared = definition.class_name
    return not declared and definition.minimum is None and definition.maximum is None


def declared_value_kind(definition, *, database: str) -> ValueKind:
    """Numeric, logical or text from the declaration of ``definition``.

    Numeric bounds declare a number whatever the class. No class is ricu's
    default ``num_cncpt``. A recipe takes its kind from a declared unit
    ('boolean' is logical, any other unit numeric) or its documented output.
    A class list must agree on one kind.
    """

    if definition.minimum is not None or definition.maximum is not None:
        return "numeric"
    declared = definition.class_name
    classes = [str(name) for name in declared] if isinstance(declared, (list, tuple)) else [declared or "num_cncpt"]
    if classes == ["rec_cncpt"]:
        units = _units(definition)
        if units:
            return "logical" if units == ["boolean"] else "numeric"
        kind = _RECIPE_KINDS.get(definition.name)
        if kind is None:
            raise ConceptValueKindUndeclared(concept_id=definition.name, database=database, class_name=declared)
        return kind
    kinds = {_CLASS_KINDS.get(name) for name in classes}
    if len(kinds) != 1 or None in kinds:
        raise ConceptValueKindUndeclared(concept_id=definition.name, database=database, class_name=declared)
    return kinds.pop()


def coerce_declared_values(values: pd.Series, kind: ValueKind, *, refuse_text_for=None) -> pd.Series:
    """Give a value column its declared type; a text column stays as it is.

    Numeric cells parse with ``pd.to_numeric`` (the parser of the sampled
    route). Logical cells keep a boolean, read a number as nonzero, and lose
    anything else. Unparseable cells of a declared numeric concept (a class or
    numeric bounds) are missing values. ``refuse_text_for=(definition,
    database)`` marks a concept that is numeric only by default: a value that
    does not parse raises instead of becoming missing.
    """

    if kind == "text":
        return values
    if kind == "numeric":
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            return values
        parsed = pd.to_numeric(values, errors="coerce")
        if refuse_text_for is not None:
            unparsed = int((parsed.isna() & values.notna()).sum())
            if unparsed:
                definition, database = refuse_text_for
                raise ConceptValueKindUndeclared(
                    concept_id=definition.name, database=database, class_name=definition.class_name,
                    detail=(
                        f"{unparsed} value(s) do not parse as numbers, and the concept is "
                        "numeric only by default (no class, no numeric bounds)"
                    ),
                )
        return parsed
    if pd.api.types.is_bool_dtype(values):
        return values
    flags = values.map(lambda value: isinstance(value, (bool, np.bool_)))
    numbers = pd.to_numeric(values.where(~flags), errors="coerce")
    out = pd.Series(pd.NA, index=values.index, dtype="boolean")
    out[flags] = values[flags].astype(bool)
    out[numbers.notna()] = numbers[numbers.notna()].ne(0)
    return out


def default_aggregate(kind: ValueKind, *, nullable_status: bool) -> str:
    """ricu's default hourly aggregate for a value kind."""

    if kind == "numeric":
        return "median"
    if kind == "logical":
        return "max" if nullable_status else "any"
    return "first"


# ---------------------------------------------------------------------------
# First parse of raw source values (B-IMPLICIT-GATE, D23V-RAW-EARLY)
# ---------------------------------------------------------------------------

from contextlib import contextmanager  # noqa: E402
from contextvars import ContextVar  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Callable, Iterator, Optional  # noqa: E402


@dataclass(frozen=True)
class SourceParseContext:
    """The source and the effective declaration of the values a callback parses.

    ``definition`` is the resolver's own (per-database, overlay-applied)
    definition of ``concept``; ``id_column`` names the stay identifier of the
    frames the callback parses (``None``: counted without a per-stay ledger).
    """

    database: str
    concept: str
    table: str
    definition: object
    id_column: Optional[str]
    #: Set once a parse in this context has counted (so the callback-boundary
    #: check of :func:`count_callback_losses` does not count the values twice).
    parsed: list = field(default_factory=list)


_PARSE_CONTEXT: ContextVar[Optional[SourceParseContext]] = ContextVar(
    "easyicu_source_parse_context", default=None
)


@contextmanager
def source_parse_context(context: Optional[SourceParseContext]) -> Iterator[None]:
    """Make ``context`` the source of every :func:`parse_source_numeric` in the block."""
    token = _PARSE_CONTEXT.set(context)
    try:
        yield
    finally:
        _PARSE_CONTEXT.reset(token)


def current_parse_context() -> Optional[SourceParseContext]:
    return _PARSE_CONTEXT.get()


def _counted_kind(definition, database: str) -> Optional[ValueKind]:
    try:
        return declared_value_kind(definition, database=database)
    except ConceptValueKindUndeclared:
        return None


#: Assessment instruments whose NAME can stand in a categorical value cell
#: (eICU 'Delirium Scale/Score' charts the scale used, 'CAM-ICU' or 'ICDSC',
#: in the same field as the result). Such a row is not a result: it is
#: reported as ``non_result_instrument_rows`` and never counted as a loss.
ASSESSMENT_INSTRUMENT_NAMES = frozenset({
    "cam-icu", "camicu", "icdsc", "rass", "sas", "cpot", "bps", "nu-desc", "4at",
})


def names_an_instrument(values: pd.Series) -> pd.Series:
    """Whether each cell is exactly the name of an assessment instrument."""
    text = values.astype("string").str.strip().str.casefold()
    return text.isin(ASSESSMENT_INSTRUMENT_NAMES).fillna(False).astype(bool)


@dataclass(frozen=True)
class CallbackParseContract:
    """What a callback parses, declared by the callback's owner.

    ``parsed_column``: the raw column the callback reads its quantity from
    when it is not the source's value column (eICU ``iv_exposure`` reads
    ``dosage`` whatever the value column holds). ``deliberate_missing``: the
    output rows the callback leaves missing on purpose (e.g. an unknown
    route): never losses, counted as ``intentional_missing_rows``.
    ``categorical_map``: the callback maps categories, so any unmapped value
    it leaves missing is a loss, even one that would parse as a number.
    """

    parsed_column: Optional[str] = None
    deliberate_missing: Optional[Callable[[pd.DataFrame], pd.Series]] = None
    categorical_map: bool = False


def parse_source_numeric(
    values: pd.Series,
    *,
    frame: Optional[pd.DataFrame] = None,
    parser: Optional[Callable[[pd.Series], pd.Series]] = None,
    rows=None,
    intentional_missing=None,
) -> pd.Series:
    """The first parse of a concept's raw source values into numbers.

    Returns exactly ``pd.to_numeric(values, errors="coerce")`` (or
    ``parser(values)``). Inside a callback's :func:`source_parse_context`,
    every non-null value that does not become a number is counted for that
    concept and source in the bounds owner's records (with the stays of
    ``frame``), and a concept that is numeric only by default (no class, no
    numeric bounds) refuses it with ``ConceptValueKindUndeclared``. A concept
    declared text is a deliberate parse and is not counted. Nothing is
    inferred from dtypes: a numeric column has no value to lose.

    ``rows`` (booleans, positional over ``frame``) says which rows of
    ``frame`` ``values`` are, when ``values`` is a subset: stays are matched
    by position, never by (possibly duplicate) index labels.
    ``intentional_missing`` (booleans aligned with ``values``) marks cells
    the parse grammar leaves missing on purpose (e.g. a GCS "unable to
    score"): they are recorded as ``intentional_missing_rows``, never losses.
    """
    converted = parser(values) if parser is not None else pd.to_numeric(values, errors="coerce")
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return converted
    _record_losses(
        values, pd.Series(np.asarray(converted), index=values.index), frame, rows=rows,
        intentional=intentional_missing,
    )
    return converted


def _stay_ids(values, frame, column, rows):
    """Each cell's stay, matched by position (``rows`` for a subset); ``None`` if unknown."""
    if frame is None or not column or column not in frame.columns:
        return None
    ids = frame[column].to_numpy()
    if rows is not None:
        ids = ids[np.asarray(rows, dtype=bool)]
    elif len(values) != len(frame):
        if not frame.index.is_unique:
            return None  # a subset of a duplicate-labelled frame: no stay identity
        ids = frame[column].reindex(values.index).to_numpy()
    if len(ids) != len(values):
        return None
    return pd.Series(ids, index=values.index)


def _record_losses(
    values, converted, frame, *, all_kinds=False, non_result=None, rows=None, intentional=None,
) -> None:
    """Record (and refuse for a classless concept) the cells of ``values`` lost in ``converted``."""
    context = _PARSE_CONTEXT.get()
    if context is None or context.definition is None:
        return
    implicit = implicitly_numeric(context.definition)
    if (
        not all_kinds and not implicit
        and _counted_kind(context.definition, context.database) not in ("numeric", "logical")
    ):
        return
    from ..source_bounds import record_series_coercion

    context.parsed.append(True)
    ids = _stay_ids(values, frame, context.id_column, rows)
    if intentional is not None:
        intentional = (
            np.asarray(intentional, dtype=bool) & values.notna().to_numpy() & converted.isna().to_numpy()
        )
        # An intentional missing value is not a loss: keep it non-null here.
        converted = converted.mask(intentional, 0.0)
    lost = record_series_coercion(
        database=context.database, concept=context.concept, table=context.table,
        stays=None if ids is None else ids.dropna().unique().tolist(),
        original=values, converted=converted, ids=ids, non_result=non_result,
        intentional=intentional if intentional is not None and intentional.any() else None,
    )
    if lost and implicit:
        from ..source_bounds import small_count

        raise ConceptValueKindUndeclared(
            concept_id=context.definition.name, database=context.database,
            class_name=context.definition.class_name,
            detail=(
                f"{small_count(lost)} value(s) of source {context.table!r} do not parse as "
                "numbers, and the concept is numeric only by default (no class, no "
                "numeric bounds)"
            ),
        )


def count_callback_losses(
    raw: pd.Series,
    raw_frame: pd.DataFrame,
    result,
    value_column: str,
    contract: Optional[CallbackParseContract] = None,
) -> None:
    """Count, at the callback boundary, raw values that a callback left missing.

    The safety net for a callback whose own parse does not go through
    :func:`parse_source_numeric`. ``raw`` is the column the callback parses
    (its contract's ``parsed_column`` when it declares one). On a row the
    callback kept under the same index and did not leave missing on purpose
    (``contract.deliberate_missing``), a non-null raw value whose output is
    missing is a loss when it is not a number, or, for a categorical map,
    whatever it is (an unmapped number is not hidden by parsing). A value that
    names an assessment instrument is never a loss: it is counted as
    ``non_result_instrument_rows``. A callback that parsed through the helper
    is not counted again.
    """
    contract = contract or CallbackParseContract()
    context = _PARSE_CONTEXT.get()
    if context is None or context.definition is None or context.parsed:
        return
    if not isinstance(result, pd.DataFrame) or value_column not in result.columns:
        return
    if not result.index.is_unique or not raw.index.is_unique or result.columns.duplicated().any():
        # Rows cannot be matched to their raw values: the read is not
        # judged, and says so (typed audit_unknown), instead of passing.
        from ..source_bounds import record_boundary_audit_unknown

        record_boundary_audit_unknown(
            database=context.database, concept=context.concept, table=context.table,
        )
        return
    kept = result.index.intersection(raw.index)
    if len(kept) == 0:
        return
    deliberate = pd.Series(False, index=kept)
    if contract.deliberate_missing is not None:
        deliberate = pd.Series(
            np.asarray(contract.deliberate_missing(result.loc[kept]), dtype=bool), index=kept
        )
    original = raw.loc[kept]
    output = result.loc[kept, value_column]
    present = original.notna()
    instrument = present & names_an_instrument(original)
    intentional = present & ~instrument & deliberate & output.isna()
    if contract.categorical_map:
        candidate = present & ~instrument & ~intentional
    else:
        candidate = (
            present & ~instrument & ~intentional & pd.to_numeric(original, errors="coerce").isna()
        )
    lost = candidate & output.isna()
    if not bool(lost.any() or instrument.any() or intentional.any()):
        return
    converted = pd.Series(np.where(lost.to_numpy(), np.nan, 0.0), index=kept)
    _record_losses(
        original, converted, raw_frame.loc[kept],
        all_kinds=contract.categorical_map,
        non_result=instrument.to_numpy() if bool(instrument.any()) else None,
        intentional=intentional.to_numpy() if bool(intentional.any()) else None,
    )
