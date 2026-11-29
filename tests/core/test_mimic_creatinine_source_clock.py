import pytest

from easyicu.api import load_concepts

from tests.support.mimic_creatinine import HOUR, ORIGIN, write_mimic_creatinine_stay


def load_stay(root, concept, aligned):
    return load_concepts(
        concept,
        database="mimic",
        data_path=root,
        interval="1h" if aligned else None,
        align_to_admission=aligned,
        aggregate=False,
        merge=False,
        r_compatible=False,
        parallel_workers=1,
        concept_workers=1,
    )[concept].data.sort_values("charttime")


@pytest.mark.parametrize("aligned", [False, True], ids=["absolute", "aligned"])
def test_mimic_egfr_ranks_creatinine_channels(tmp_path, aligned):
    write_mimic_creatinine_stay(tmp_path)
    result = load_stay(tmp_path, "egfr", aligned)
    expected = [2, 10] if aligned else [ORIGIN.floor("h") + h * HOUR for h in (2, 10)]
    assert result.charttime.tolist() == expected
    assert result.egfr.tolist() == pytest.approx([57.52476, 34.11830], rel=1e-3)


@pytest.mark.parametrize("aligned", [False, True], ids=["absolute", "aligned"])
def test_mimic_kdigo_input_uses_the_same_ranked_creatinine(tmp_path, aligned):
    write_mimic_creatinine_stay(tmp_path)
    result = load_stay(tmp_path, "kdigo_creatinine_input", aligned)
    expected = [2, 10] if aligned else [ORIGIN + h * HOUR for h in (2, 10)]
    assert result.charttime.tolist() == expected
    assert result.kdigo_creatinine_input.tolist() == [1.1, 1.7]
