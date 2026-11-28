"""Train a prolonged ICU stay model on MIMIC-IV and evaluate it on eICU."""

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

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

PROLONGED_DAYS = 3


def make_parser():
    return build_parser(__doc__)


def design(root, database, names):
    stays = stay_concepts(root, database, names)
    cohort = stays.loc[
        valid_age(stays, 18) & stays["sex"].isin(["Female", "Male"]) & valid_los(stays)
    ]
    predictors = cohort[["age"]].div(10).rename(columns={"age": "age_decades"})
    predictors["male"] = cohort["sex"].eq("Male").astype(int)
    outcome = cohort["los_icu"].gt(PROLONGED_DAYS).astype(int)
    if not supported_counts(int(outcome.sum()), int(outcome.eq(0).sum())):
        raise CaseInputError(
            f"Model report withheld for small outcome cells in {database}."
        )
    return predictors, outcome


def analyze(root):
    names = ["age", "sex", "los_icu"]
    train_x, train_y = design(root, "miiv", names)
    model = LogisticRegression().fit(train_x, train_y)
    test_x, test_y = design(root, "eicu_demo", names)
    predicted = model.predict_proba(test_x)[:, 1]
    print(f"Definitions: {definitions(*names)}")
    print(f"Outcome: ICU LOS >{PROLONGED_DAYS} days")
    print(
        f"Development (MIMIC-IV) / validation (eICU) stays: {count(len(train_y))} / {count(len(test_y))}"
    )
    print("External validation | estimate")
    print(f"AUROC | {roc_auc_score(test_y, predicted):.3f}")
    print(f"Brier score | {brier_score_loss(test_y, predicted):.3f}")
    print(
        f"Observed minus mean predicted risk (percentage points) | {100 * (test_y.mean() - predicted.mean()):.1f}"
    )


def main(argv=None):
    run_case(make_parser(), analyze, argv)


if __name__ == "__main__":
    main()
