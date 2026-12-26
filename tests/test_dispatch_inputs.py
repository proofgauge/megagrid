"""Unit checks and reproducible dispatch series."""

import json
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from megagrid import renderer
from megagrid.cli import main
from megagrid.physics import _max_ramp, clear_sky_solar, wind_power_curve


def test_winter_day_does_not_repeat_sunlight_at_midnight():
    times = np.array([0, 4, 8.5, 12, 15.5, 20, 24, 36])
    expected = [0, 0, 0, 1, 0, 0, 0, 1]
    np.testing.assert_array_equal(clear_sky_solar(times, 12, 7), expected)
    np.testing.assert_array_equal(clear_sky_solar(times - 24, 12, 7), expected)


def test_integer_wind_samples_preserve_cubic_power():
    v = np.array([2, 6, 9, 12, 25], dtype=np.int16)
    np.testing.assert_allclose(wind_power_curve(v), [0, 1 / 27, 8 / 27, 1, 0])


@pytest.mark.parametrize("dt", [0.25, 1, 2, 4])
def test_ramp_is_in_gw_per_hour(dt):
    net = 2 * dt * np.arange(24)
    assert _max_ramp(net, dt) == pytest.approx(2)
    assert _max_ramp(net[::-1], dt) == 0


@pytest.mark.parametrize("duration", [0, 4])
def test_reconstruct_exported_energy_and_ramp(capsys, duration):
    assert main(["simulate", "--json", "--series", "--duration", str(duration)]) == 0
    data = json.loads(capsys.readouterr().out)
    scenario = data["scenario"]
    assert scenario["steps_per_day"] == 96
    s = {k: np.array(v) for k, v in data["series"].items()}
    assert all(len(v) == 288 for v in s.values())
    supply = s["solar_gw"] + s["wind_gw"] + s["firm_gw"] + s["fossil_gw"] + s["discharge_gw"]
    demand = s["demand_gw"] + s["charge_gw"] + s["curtail_gw"] - s["unserved_gw"]
    np.testing.assert_allclose(supply, demand, rtol=0, atol=1e-11)
    net = s["net_after_gw"]
    assert data["metrics"]["max_ramp_after_gw_per_h"] == pytest.approx(np.max(net[12:] - net[:-12]) / 3)
    if duration == 0:
        assert not np.any(s["discharge_gw"]) and not np.any(s["charge_gw"])


@pytest.mark.parametrize("args", [
    ["--battery", "-1"], ["--solar", "nan"], ["--duration", "-1"], ["--rte", "101"],
    ["--preset", "frequency-trip", "--wind", "10"], ["--series"],
])
def test_invalid_overrides_are_explicit(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["simulate", *args])
    assert exc.value.code == 2 and capsys.readouterr().out == ""


def test_animation_solves_the_requested_fleet_only_once(tmp_path):
    path = tmp_path / "custom.gif"
    with patch.object(renderer, "run_dispatch", wraps=renderer.run_dispatch) as solve:
        main(["render", "--solar", "13", "--duration", "0", "--frames", "4", "--out", str(path)])
    assert solve.call_count == 1
    scenario = solve.call_args.args[0]
    assert scenario.solar_gw == 13 and scenario.battery.duration_h == 0
    with Image.open(path) as im:
        assert im.n_frames == 4
