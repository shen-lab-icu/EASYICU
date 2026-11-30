"""Split conformal prediction sets for a frozen binary model."""

import numpy as np
from pandas.api.types import is_string_dtype
from pyarrow.parquet import ParquetFile
from pydantic import ConfigDict, Field, StrictBool, ValidationError, model_validator

from ..contracts import ToolContext, ToolResult
from ..tools_w6_common import Column, Spec, rounded


class ConformalParams(Spec):
    model_config = ConfigDict(revalidate_instances="always")
    table_path: str = Field(pattern=r"^tables/[A-Za-z0-9][A-Za-z0-9_-]*\.parquet$")
    probability_column: Column = Field(
        description="Positive-class probability from a separately trained, frozen model."
    )
    outcome_column: Column
    subject_id_column: Column
    split_column: Column
    calibration_split: Column
    evaluation_split: Column
    alpha: float = Field(0.1, strict=True, gt=0, lt=1)
    mondrian: StrictBool = True

    def columns(self) -> tuple[str, ...]:
        return (
            self.probability_column,
            self.outcome_column,
            self.subject_id_column,
            self.split_column,
        )

    @model_validator(mode="after")
    def distinct_roles(self):
        if len(set(self.columns())) != len(self.columns()):
            raise ValueError("Use distinct table columns for each role.")
        if self.calibration_split == self.evaluation_split:
            raise ValueError("Declare distinct calibration and evaluation splits.")
        return self


def _held_out(ctx, params):
    from ..tools_results import _open_artifact

    with _open_artifact(ctx.workspace, params.table_path) as handle:
        parquet = ParquetFile(handle)
        columns = params.columns()
        if any(parquet.schema_arrow.names.count(col) != 1 for col in columns):
            raise ValueError("Missing or ambiguous column.")
        frame = parquet.read(columns=list(columns)).to_pandas(ignore_metadata=True)

    splits, subjects = frame[params.split_column], frame[params.subject_id_column]
    if not is_string_dtype(splits) or not (
        subjects.dtype.kind in "iu" or is_string_dtype(subjects)
    ):
        raise ValueError("Invalid split or subject dtype.")
    splits, subjects = (x.astype("string").str.strip() for x in (splits, subjects))
    if any(x.isna().any() or x.eq("").any() for x in (splits, subjects)):
        raise ValueError("Missing split or subject.")
    calibration = splits.eq(params.calibration_split)
    evaluation = splits.eq(params.evaluation_split)
    held_out = calibration | evaluation
    if not calibration.any() or not evaluation.any():
        raise ValueError("Both declared splits must be present.")
    if (
        not subjects[held_out].is_unique
        or subjects[held_out].isin(subjects[~held_out]).any()
    ):
        raise ValueError("Require one row per held-out subject and disjoint splits.")

    probability, outcome = (
        frame[params.probability_column],
        frame[params.outcome_column],
    )
    if probability.dtype.kind not in "iuf" or outcome.dtype.kind not in "biuf":
        raise ValueError("Invalid probability or binary outcome dtype.")
    probability, outcome = (
        x[held_out].to_numpy(dtype=float, na_value=np.nan)
        for x in (probability, outcome)
    )
    if (
        not np.all((0 <= probability) & (probability <= 1))
        or not np.isin(outcome, (0, 1)).all()
    ):
        raise ValueError("Invalid probability or binary outcome.")
    scores = 1.0 - np.column_stack((1.0 - probability, probability))
    return scores, outcome.astype(int), calibration[held_out].to_numpy(dtype=bool)


def _quantile(scores, alpha):
    rank = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    if rank > len(scores):
        return 1.0
    return np.partition(scores, rank - 1)[rank - 1]


def _metrics(scores, y, calibration, params, minimum):
    cal_y, eval_y = y[calibration], y[~calibration]
    metrics = dict(
        coverage=None,
        mean_set_size=None,
        empty_fraction=None,
        uncertain_fraction=None,
        per_class_coverage={"class_zero": None, "class_one": None},
    )
    calibration_counts = np.bincount(cal_y, minlength=2)
    if params.mondrian and np.any(
        (0 < calibration_counts) & (calibration_counts < minimum)
    ):
        return metrics
    observed = scores[calibration, cal_y]
    if params.mondrian:
        limits = [_quantile(observed[cal_y == label], params.alpha) for label in (0, 1)]
    else:
        limits = _quantile(observed, params.alpha)

    sets = scores[~calibration] <= limits
    covered = sets[np.arange(len(eval_y)), eval_y]
    sizes = sets.sum(axis=1)
    # Use the joint cells to check complementary disclosure across reported metrics.
    cells = np.bincount(6 * eval_y + 3 * covered + sizes, minlength=12).reshape(2, 2, 3)
    pooled = cells.sum(axis=0)
    if np.any((0 < pooled) & (pooled < minimum)):
        return metrics
    metrics.update(
        coverage=round(float(covered.mean()), 4),
        mean_set_size=round(float(sizes.mean()), 4),
        empty_fraction=round(float(np.mean(sizes == 0)), 4),
        uncertain_fraction=round(float(np.mean(sizes == 2)), 4),
    )
    if not np.any((0 < cells) & (cells < minimum)):
        for label, key in enumerate(metrics["per_class_coverage"]):
            if (n := int(cells[label].sum())) >= minimum:
                metrics["per_class_coverage"][key] = round(
                    float(cells[label, 1].sum() / n), 4
                )
    return metrics


def run(ctx: ToolContext, params: ConformalParams | dict | None) -> dict:
    try:
        params = ConformalParams.model_validate(params)
    except ValidationError:
        return ToolResult(
            status="error",
            error_code="pe_invalid_arguments",
            summary="Declare a scored workspace table and distinct split and column roles.",
        ).model_dump(mode="json")

    try:
        if ctx.config.round_to != 10:
            raise ValueError("Conformal count rounding requires tens.")
        scores, outcomes, calibration = _held_out(ctx, params)
        counts = rounded(
            ctx,
            calibration_n=int(calibration.sum()),
            evaluation_n=int((~calibration).sum()),
        )
        if None in counts.values():
            return ToolResult(
                status="error",
                error_code="method_small_cell",
                summary="The calibration or evaluation split has insufficient support.",
            ).model_dump(mode="json")
        metrics = _metrics(scores, outcomes, calibration, params, ctx.config.min_cell)
    except Exception as exc:
        return ToolResult(
            status="error",
            error_code="method_failed",
            summary="Could not evaluate distinct held-out subjects on the declared scored table.",
            data={"error_class": type(exc).__name__},
        ).model_dump(mode="json")

    summary = "Computed held-out split conformal prediction-set summaries."
    if metrics["coverage"] is None:
        summary = (
            "Withheld conformal coverage and set size for insufficient cell support."
        )
    return ToolResult(
        status="ok",
        summary=summary,
        data=dict(alpha=params.alpha, mondrian=params.mondrian, **counts, **metrics),
    ).model_dump(mode="json", exclude={"error_code"})


METHODS = [
    dict(
        key="prediction.conformal_intervals",
        hub_keys=("prediction.conformal_intervals",),
        params_model=ConformalParams,
        run=run,
        summary="Evaluate split conformal prediction sets with aggregate coverage and set size.",
    )
]
