"""Estimate time from ICU admission to recorded ICU exit."""

from math import isfinite
import warnings

from ._common import (
    CaseInputError,
    build_parser,
    count,
    definitions,
    run_case,
    stay_concepts,
    supported_counts,
    valid_age,
    valid_los,
)

HORIZON_DAYS = 7
REPORT_DAYS = (1, 3, HORIZON_DAYS)


def make_parser():
    return build_parser(__doc__)


def analyze(root):
    from lifelines import CoxPHFitter, KaplanMeierFitter
    from lifelines.exceptions import ConvergenceError, ConvergenceWarning

    names = ["age", "los_icu"]
    stays = stay_concepts(root, "miiv", names)
    cohort = stays.loc[valid_age(stays, 18) & valid_los(stays), names].copy()
    cohort["observed_days"] = cohort["los_icu"].clip(upper=HORIZON_DAYS)
    cohort["exit_event"] = cohort["los_icu"].le(HORIZON_DAYS)
    cohort["age_decades"] = cohort["age"] / 10
    days, events = cohort["observed_days"], cohort["exit_event"]
    print(f"Definitions: {definitions(*names)}")
    print(f"Adult ICU stays with valid follow-up: {count(len(cohort))}")
    if not supported_counts(int(events.sum()), int((~events).sum())):
        print("Kaplan–Meier and Cox withheld for small event or censoring cells.")
        return

    km = KaplanMeierFitter().fit(days, event_observed=events)
    print("Kaplan–Meier | day | probability of remaining in ICU")
    last_reported = 0
    for day in REPORT_DAYS:
        risk = int(days.ge(day).sum())
        exits = int((events & days.gt(last_reported) & days.le(day)).sum())
        if supported_counts(risk, exits):
            print(f"KM | {day} | {km.predict(day):.3f}")
            last_reported = day
        else:
            print(f"KM | {day} | suppressed")

    data = cohort[["observed_days", "exit_event", "age_decades"]]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = CoxPHFitter().fit(
                data, duration_col="observed_days", event_col="exit_event"
            )
            row = model.summary.loc["age_decades"]
    except (ConvergenceWarning, ConvergenceError):
        raise CaseInputError(
            "Cox estimate withheld because the fit did not converge."
        ) from None
    hr, lower, upper = row[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%"]]
    if not all(isfinite(x) and x > 0 for x in (hr, lower, upper)):
        raise CaseInputError("Cox estimate withheld because the HR or CI is invalid.")
    print(
        "Cox | ICU exit hazard ratio per decade of age [95% CI, unadjusted for patient clustering]"
    )
    print(f"Age | {hr:.2f} [{lower:.2f}, {upper:.2f}]")


def main(argv=None):
    run_case(make_parser(), analyze, argv)


if __name__ == "__main__":
    main()
