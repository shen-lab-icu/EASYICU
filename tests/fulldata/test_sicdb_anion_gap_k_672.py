"""Full-data check of the SICdb blood-gas panel against reported assay 672."""

import os
from pathlib import Path

import pytest

# These are laboratory assay codes, shared by the analyzer's sample panel.
QUERY = """
WITH lab AS (
    SELECT CaseID, "Offset", LaboratoryType, LaboratoryID, LaboratoryValue
    FROM read_parquet(?)
    WHERE LaboratoryID IN (686, 683, 666, 685, 672)
), resolved AS (
    SELECT CaseID, "Offset", LaboratoryType, LaboratoryID,
           min(LaboratoryValue) AS value
    FROM lab
    GROUP BY ALL
    HAVING count(LaboratoryValue) = count(*)
       AND bool_and(isfinite(LaboratoryValue))
       AND min(LaboratoryValue) = max(LaboratoryValue)
), panels AS (
    SELECT CaseID, "Offset", LaboratoryType,
           max(value) FILTER (WHERE LaboratoryID = 686) AS sodium,
           max(value) FILTER (WHERE LaboratoryID = 683) AS chloride,
           max(value) FILTER (WHERE LaboratoryID = 666) AS bicarbonate,
           max(value) FILTER (WHERE LaboratoryID = 685) AS potassium,
           max(value) FILTER (WHERE LaboratoryID = 672) AS reported
    FROM resolved
    GROUP BY ALL
), eligible AS (
    SELECT sodium - chloride - bicarbonate + potassium AS computed, reported
    FROM panels
    WHERE sodium BETWEEN 110 AND 165
      AND chloride BETWEEN 80 AND 130
      AND bicarbonate BETWEEN 5 AND 50
      AND sodium - chloride - bicarbonate BETWEEN -10 AND 50
      AND potassium IS NOT NULL
      AND reported BETWEEN -10 AND 50
)
SELECT count(*), count(*) FILTER (WHERE abs(computed - reported) <= 0.5)
FROM eligible
"""


def _r10(count):
    return str(count // 10 * 10) if count >= 10 else "<10"


def test_sicdb_anion_gap_k_within_half_mmol_l(tmp_path):
    default_root = Path.home() / "workspace" / "databases" / "sic"
    root = Path(os.environ.get("EASYICU_SICDB_DATA_ROOT", default_root))
    try:
        single = root / "laboratory.parquet"
        paths = [str(single)] if single.is_file() else []
        if not paths:
            paths = sorted(
                str(path) for path in (root / "laboratory").rglob("*.parquet")
            )
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)
    if not root.is_dir():
        pytest.skip("SICdb data root is absent")
    if not paths:
        pytest.fail("SICdb laboratory Parquet is absent", pytrace=False)

    duckdb = pytest.importorskip("duckdb")
    try:
        with duckdb.connect(
            config={
                "threads": 1,
                "memory_limit": "8GB",
                "temp_directory": str(tmp_path),
            }
        ) as connection:
            overlap, within = connection.execute(QUERY, [paths]).fetchone()
    except Exception as exc:
        pytest.fail(type(exc).__name__, pytrace=False)

    print(f"assay_672 overlaps_r10={_r10(overlap)} within_r10={_r10(within)}")
    if not overlap or 1000 * within < 999 * overlap:
        pytest.fail(
            "SICdb assay 672 agreement is below 99.9% or has no overlap", pytrace=False
        )
