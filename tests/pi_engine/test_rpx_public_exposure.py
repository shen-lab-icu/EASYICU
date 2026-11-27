from test_b3_replay_e2e import PREDICTOR, official_raw as official_raw, replay as replay
from test_g7_methods_renderer import call, render as render
from easyicu.pi_engine import tools_data


def test_exposure_reaches_methods(replay, render, monkeypatch):
    load = tools_data._load_column

    def producer(*args, **kwargs):
        frame, quality = load(*args, **kwargs)
        frame.attrs["pi_definition"] = dict(
            role="exposure", threshold="<=2", source_tables=["src"]
        )
        return frame, quality

    ctx = replay.ctx
    (ctx.workspace / "results/result_tables.json").unlink()
    call(ctx, "pe_results_record", {"question": "Synthetic", "database": "eicu_demo"})
    assert "#### Observation windows" not in render(ctx)[0]
    monkeypatch.setattr(tools_data, "_load_column", producer)
    call(ctx, "pe_data_build_table", dict(name="test", concepts=[dict(key=PREDICTOR)]))
    assert "exposure | stay-level | — | none | threshold = <=2 | src" in render(ctx)[0]
