"""Build an ICU-stay cohort and summarize it in Table 1."""

from ._common import (
    build_parser,
    count,
    definitions,
    run_case,
    stay_concepts,
    supported_counts,
    valid_age,
    valid_los,
)


def make_parser():
    return build_parser(__doc__)


def report_flow(stages):
    # Keep the final denominator available for Table 1. Mask preceding totals
    # if consecutive released totals would expose a small exclusion.
    released = stages[-1][1]
    rows = [(stages[-1][0], count(released))]
    for label, n in reversed(stages[:-1]):
        display = "suppressed"
        if supported_counts(n, n - released):
            released = n
            display = count(n)
        rows.append((label, display))
    print("Cohort flow (ICU stays) | n")
    for label, display in reversed(rows):
        print(f"{label} | {display}")


def analyze(root):
    names = ["age", "sex", "los_icu"]
    stays = stay_concepts(root, "miiv", names)
    older = stays.loc[valid_age(stays, 45)]
    # Drop missing, invalid, and shorter stays. Sex is required for this Table 1.
    cohort = older.loc[
        valid_los(older)
        & older["los_icu"].ge(1)
        & older["sex"].isin(["Female", "Male"])
    ]
    print(f"Definitions: {definitions(*names)}")
    report_flow(
        [
            ("All ICU stays", len(stays)),
            ("Include known age ≥45 years", len(older)),
            ("Keep valid ICU LOS ≥1 day and known sex", len(cohort)),
        ]
    )
    print("Table 1 | Overall")
    if not supported_counts(len(cohort)):
        print("Summary withheld for a small cohort.")
        return
    for key, label in [("age", "Age (years)"), ("los_icu", "ICU LOS (days)")]:
        q1, median, q3 = cohort[key].quantile([0.25, 0.5, 0.75])
        print(f"{label}, median [IQR] | {median:.1f} [{q1:.1f}, {q3:.1f}]")
    female = int(cohort["sex"].eq("Female").sum())
    male = len(cohort) - female
    if supported_counts(female, male):
        print(f"Female, n | {count(female)}")
        print(f"Male, n | {count(male)}")
    else:
        print("Sex, n | suppressed")


def main(argv=None):
    run_case(make_parser(), analyze, argv)


if __name__ == "__main__":
    main()
