import json

import pytest

from banks import group_layout, surface_layouts
from config import CONFIG, load
from echo_method import policy, surface
from echo_method.replay import replay
from echo_method.weight import WorkRatio
from selection import Chooser


def test_default_profiles():
    assert set(CONFIG["models"]) == {
        f"E{e}D{136 - e}_overlap8" for e in range(64, 128, 8)
    }
    for profile, model in CONFIG["models"].items():
        assert set(model) == {"E_ms", "GPU_max_coefficients", "gap_coefficients"}
        assert model["gap_coefficients"] == [0] * 4
        groups = group_layout(*surface_layouts()[profile])
        e, d = set(groups["E"]), set(groups["D"])
        assert e | d == set(range(16))
        assert len(e & d) == 1


def test_surface_branches():
    for p, te, td in [
        ("E64D72_overlap8", 559.9199591488133, 13.226476448372171),
        ("E120D16_overlap8", 307.26616365675403, 25.47279825695871),
    ]:
        row = surface.predict(CONFIG, p, 3905, 7, 33703)
        assert row["E_ms"] == pytest.approx(te)
        assert row["D_period_ms"] == pytest.approx(td)


@pytest.mark.parametrize(
    "point", [(0, 1, 0), (6111, 1, 1), (1, 129, 0), (1, 1, 271809)]
)
def test_out_of_domain(point):
    rows = surface.rows_for(CONFIG, *point)
    assert not rows
    assert not policy.choose(rows, *point[:2], 1, 0.5)["supported"]


def row(e, encode, decode):
    return dict(profile=f"E{e}D{136 - e}_overlap8", E_ms=encode, D_period_ms=decode)


@pytest.mark.parametrize("u,expected", [(0.49, 104), (0.5, 96), (0.8, 96), (0.81, 88)])
def test_protected_corrections(u, expected):
    # With unit work, the center scores 1.0 and both neighbors score 0.96.
    rows = [row(88, 1 / 0.36, 1 / 0.6), row(96, 2, 2), row(104, 1 / 0.6, 1 / 0.36)]
    decision = policy.choose(rows, 1, 1, 1, u)
    assert decision["E_SM"] == expected
    assert decision["center_profile"] == rows[1]["profile"]


def test_floor_and_ties():
    rows = [row(96, 2, 2), row(104, 1.5, 4)]
    assert policy.choose(rows, 1, 1, 1, 0)["E_SM"] == 96
    rows = [row(96, 2, 2), row(104, 2, 2)]
    assert policy.choose(rows, 1, 1, 1, 0.5)["E_SM"] == 104


def test_work_ratio_and_replay():
    w = WorkRatio()
    assert w.observe(100, 0) == 1
    assert w.observe(300, 30) == 10
    assert w.observe(200, 70) == 5
    assert w.n == 2
    event = dict(N=3905, B=7, S=33703, u=0.6)
    rows, _, _ = replay(
        [dict(event, done_encoder_tokens=300, output_tokens=30), event], CONFIG
    )
    assert [r["weight"] for r in rows] == [1, 10]


def test_fixed_profile_has_launch_dimensions(monkeypatch):
    chooser = Chooser()
    chooser.live_used, chooser.live_snapshot = 0.2, {}
    for p in CONFIG["models"]:
        monkeypatch.setenv("ECHO_FIXED_PROFILE", p)
        result = chooser.choose(3905, 7, 33703, 0, 0)
        assert result["profile"] == p
        assert (
            result["E_SM"],
            result["D_SM"],
            result["overlap_SM"],
        ) == surface_layouts()[p]


@pytest.mark.parametrize("case", ["profile", "device", "coefficient"])
def test_reject_incompatible_config(tmp_path, case):
    data = json.loads(json.dumps(CONFIG))
    if case == "profile":
        data["models"].popitem()
    elif case == "device":
        data["signature"]["GPU_name"] = "other"
    else:
        data["models"]["E64D72_overlap8"]["E_ms"][0] = float("nan")
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load(path)
