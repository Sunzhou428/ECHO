import json
import subprocess
import sys
from pathlib import Path

import pytest

from config import CONFIG, load
from fit import refit


def test_empty_and_duplicate_runs(tmp_path):
    with pytest.raises(ValueError, match="Insufficient"):
        refit([tmp_path])
    for name in ["DSTEP.jsonl", "E_EVENT_SCALARS.jsonl"]:
        (tmp_path / name).touch()
    with pytest.raises(ValueError, match="Duplicate"):
        refit([tmp_path, tmp_path])


def test_refit_cli(tmp_path):
    with (
        (tmp_path / "DSTEP.jsonl").open("w") as d,
        (tmp_path / "E_EVENT_SCALARS.jsonl").open("w") as e,
    ):
        for p in CONFIG["models"]:
            for i in range(300):
                n = 1000 + 200 * (i % 13)
                b, s = i % 7 + 1, 1000 * (i % 173)
                period = max(3 + b / 4 + n / 10000, 2 + s / 40000)
                print(
                    json.dumps(
                        dict(profile=p, paired=True, B=b, S=s, N=n, period_ms=period)
                    ),
                    file=d,
                )
                if i < 60:
                    print(
                        json.dumps(
                            dict(
                                profile=p,
                                source="original_observe_E",
                                E_connector_tokens=n,
                                visual_GPU_event_ms=1 + n / 500 + (n / 1000) ** 2,
                            )
                        ),
                        file=e,
                    )
    out = tmp_path / "result.json"
    script = Path(__file__).resolve().parents[1] / "calibration/fit.py"
    subprocess.run(
        [sys.executable, "-B", str(script), str(tmp_path), "--out", str(out)],
        check=True,
    )
    for model in load(out)["models"].values():
        assert model["E_ms"] == pytest.approx([1, 2, 1])
        assert model["GPU_max_coefficients"] == pytest.approx(
            [3, 0.25, 0.1, 2, 131072 / 40000]
        )
