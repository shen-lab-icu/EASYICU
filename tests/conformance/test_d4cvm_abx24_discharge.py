import pytest

from test_d4cvm_witnesses import ctx as ctx, event, mask


@pytest.mark.parametrize(
    ("admission", "onset", "covered"),
    [
        ("admission", "1999-12-31 12:00", True),
        ("admission", "2000-01-01 00:00", True),
        ("admission", "2000-01-01 00:01", False),
        ("other", "1999-12-31 12:00", False),
    ],
)
def test_abx24_discharge_roll(ctx, admission, onset, covered):
    ctx.db.execute(
        "INSERT INTO mimiciv_icu.icustays VALUES ('prior', ?, '1999-12-31 22:00', '2000-01-01', 0.0833)",
        [admission],
    )
    ctx.db.execute(
        "INSERT INTO mimiciv_hosp.prescriptions VALUES ('admission', 'ampicillin', 'IV', '1', ?, '2000-01-01 02:00')",
        [onset],
    )
    for name in ("abx_24h", "abx_stay"):
        assert mask(ctx, name, 0, 1, "abx_source_evidence")
        assert not mask(ctx, name, 1, 0, "abx_source_evidence")
    ctx.layer = "L1"
    assert mask(ctx, "abx_24h", 0, None, "abx_unavailable_negative") is covered


def test_abx24_discharge_roll_preserves_first_day_icu_input(ctx):
    ctx.db.execute("""
        INSERT INTO mimiciv_icu.icustays VALUES
            ('prior', 'admission', '1999-12-31 22:00', '2000-01-01', 0.0833);
        INSERT INTO mimiciv_hosp.prescriptions VALUES
            ('admission', 'ampicillin', 'IV', '1', '1999-12-31 12:00', '2000-01-01 02:00');
    """)
    event(ctx, "abx", "01:00", "02:00", 1, "units/min")
    ctx.db.execute(
        "INSERT INTO mimiciv_icu.d_items SELECT itemid, 'Ampicillin' FROM mimiciv_icu.inputevents"
    )
    ctx.layer = "L1"
    assert not mask(ctx, "abx_24h", 0, None, "abx_unavailable_negative")
