"""Tests for megagrid physics, dispatch, frequency response, renderer, CLI and studio."""

from __future__ import annotations

import json
import math
import threading
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from megagrid.cli import main as cli_main
from megagrid.physics import (
    REGIONS,
    BatterySpec,
    FrequencyCase,
    GridScenario,
    battery_energy_residual,
    build_profiles,
    capital_recovery_factor,
    clear_sky_solar,
    energy_balance_residual,
    lcoe_sweep,
    run_dispatch,
    simulate_frequency,
    wind_power_curve,
)
from megagrid.presets import PRESETS, preset_scenario
from megagrid.renderer import render_demo_gif, render_preset_frame, render_proof_sheet
from megagrid.studio import make_handler, preset_catalog

DISPATCH_PRESETS = [p for p, v in PRESETS.items() if v.view == "dispatch"]


@pytest.fixture(scope="module")
def results():
    return {pid: run_dispatch(PRESETS[pid].scenario) for pid in DISPATCH_PRESETS}


def test_six_presets_declared():
    assert list(PRESETS) == [
        "california-duck", "texas-ercot-wind", "tokyo-summer-peak",
        "island-100pct", "frequency-trip", "lcoe-cliff",
    ]
    assert set(REGIONS) == {"caiso", "ercot", "tokyo", "island"}


def test_clear_sky_zero_at_night_and_peak_at_noon():
    h = np.array([0.0, 3.0, 12.5, 23.0])
    cs = clear_sky_solar(h, 12.5, 12.6)
    assert cs[0] == 0 and cs[1] == 0 and cs[3] == 0
    assert cs[2] == pytest.approx(1.0)


def test_wind_power_curve_regions():
    v = np.array([0.0, 2.9, 3.0, 7.5, 12.0, 20.0, 25.0, 30.0])
    cf = wind_power_curve(v)
    assert cf[0] == 0 and cf[1] == 0
    assert cf[3] == pytest.approx(((7.5 - 3) / 9) ** 3)
    assert cf[4] == 1 and cf[5] == 1
    assert cf[6] == 0 and cf[7] == 0


def test_battery_spec_properties():
    b = BatterySpec(7.0, 4.0, 0.88)
    assert b.energy_gwh == 28.0
    assert b.one_way_eff == pytest.approx(math.sqrt(0.88))
    assert b.c_rate_limit == pytest.approx(0.25)
    assert b.max_power_gw == pytest.approx(7.0)


def test_profiles_deterministic_and_nonnegative():
    sc = PRESETS["california-duck"].scenario
    a, b = build_profiles(sc), build_profiles(sc)
    assert np.array_equal(a.solar_gw, b.solar_gw)
    assert len(a.t_h) == 3 * 96
    for arr in (a.demand_gw, a.solar_gw, a.wind_gw, a.firm_gw):
        assert np.all(arr >= 0)


@pytest.mark.parametrize("pid", DISPATCH_PRESETS)
def test_energy_balance_every_step(results, pid):
    assert energy_balance_residual(results[pid]) < 1e-9


@pytest.mark.parametrize("pid", DISPATCH_PRESETS)
def test_battery_energy_bookkeeping(results, pid):
    assert battery_energy_residual(results[pid]) < 1e-9


@pytest.mark.parametrize("pid", DISPATCH_PRESETS)
def test_soc_within_window(results, pid):
    b = PRESETS[pid].scenario.battery
    soc = results[pid].soc
    assert soc.min() >= b.soc_min - 1e-9
    assert soc.max() <= b.soc_max + 1e-9


@pytest.mark.parametrize("pid", DISPATCH_PRESETS)
def test_power_and_c_rate_limits(results, pid):
    b = PRESETS[pid].scenario.battery
    r = results[pid]
    assert r.charge_gw.max() <= b.max_power_gw + 1e-9
    assert r.discharge_gw.max() <= b.max_power_gw + 1e-9
    assert not np.any((r.charge_gw > 1e-9) & (r.discharge_gw > 1e-9))


@pytest.mark.parametrize("pid", DISPATCH_PRESETS)
def test_round_trip_losses_positive(results, pid):
    r = results[pid]
    assert r.metrics["battery_losses_gwh"] > 0
    # losses equal (1 - eta_c) charged + (1/eta_d - 1) discharged energy
    eta = PRESETS[pid].scenario.battery.one_way_eff
    dt = r.scenario.dt_h
    expected = float(r.charge_gw.sum() * (1 - eta) * dt + r.discharge_gw.sum() * (1 / eta - 1) * dt)
    assert r.metrics["battery_losses_gwh"] == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_lower_efficiency_increases_losses():
    sc = PRESETS["california-duck"].scenario
    hi = run_dispatch(replace(sc, battery=replace(sc.battery, round_trip_eff=0.95)))
    lo = run_dispatch(replace(sc, battery=replace(sc.battery, round_trip_eff=0.70)))
    assert lo.metrics["battery_losses_gwh"] > hi.metrics["battery_losses_gwh"]


def test_duck_curve_flattened_by_storage(results):
    m = results["california-duck"].metrics
    assert m["belly_net_load_gw"] < 0  # midday solar belly
    assert m["peak_shave_gw"] > 3.0
    assert m["max_ramp_after_gw_per_h"] < m["max_ramp_gw_per_h"]
    assert m["curtailment_gwh"] < m["curtailment_no_storage_gwh"]


def test_california_charges_midday_discharges_evening(results):
    r = results["california-duck"]
    hours = np.mod(r.profiles.t_h, 24)
    midday = (hours >= 10) & (hours <= 15)
    evening = (hours >= 17) & (hours <= 21)
    assert r.charge_gw[midday].sum() > 0.8 * r.charge_gw.sum()
    assert r.discharge_gw[evening].sum() > 0.6 * r.discharge_gw.sum()


def test_ercot_daily_arbitrage_cycles(results):
    soc = results["texas-ercot-wind"].soc
    for d in range(3):
        day = soc[d * 96:(d + 1) * 96]
        assert day.max() - day.min() > 0.5


def test_island_zero_fossil_and_no_unserved(results):
    r = results["island-100pct"]
    assert r.metrics["unserved_gwh"] == pytest.approx(0.0, abs=1e-9)
    assert r.metrics["unserved_no_storage_gwh"] > 10
    assert np.all(r.fossil_gw == 0)
    assert r.metrics["clean_share_pct"] == pytest.approx(100.0)


def test_no_battery_matches_baseline():
    sc = preset_scenario("california-duck", battery_gw=0.0)
    r = run_dispatch(sc)
    assert r.metrics["peak_shave_gw"] == pytest.approx(0.0)
    assert r.metrics["fossil_displaced_gwh"] == pytest.approx(0.0)


def test_optimal_dispatch_never_increases_peak():
    for pid in ("california-duck", "texas-ercot-wind", "tokyo-summer-peak"):
        m = run_dispatch(PRESETS[pid].scenario).metrics
        assert m["peak_net_after_gw"] <= m["peak_net_load_gw"] + 1e-9


def test_frequency_trip_nadir_and_rescue():
    tr = simulate_frequency()
    m = tr.metrics
    assert m["nadir_no_battery_hz"] == pytest.approx(49.44, abs=0.03)
    assert m["nadir_battery_hz"] > m["nadir_no_battery_hz"] + 0.15
    assert m["nadir_battery_hz"] > 49.5  # stays above first UFLS stage
    assert m["rocof_no_battery_hz_s"] == pytest.approx(-0.25, rel=1e-9)
    assert m["battery_peak_gw"] > 0.3


def test_frequency_swing_equation_initial_rocof():
    c = FrequencyCase()
    tr = simulate_frequency(c)
    # immediately after the trip the slope equals -f0 * dP / (2 H S)
    i = int(np.argmin(np.abs(tr.t_s - (c.trip_time_s + 0.01))))
    j = int(np.argmin(np.abs(tr.t_s - c.trip_time_s)))
    slope = (tr.f_no_battery_hz[i] - tr.f_no_battery_hz[j]) / (tr.t_s[i] - tr.t_s[j])
    assert slope == pytest.approx(-c.f0_hz * c.trip_gw / (2 * c.inertia_h_s * c.system_gw), abs=0.03)


def test_larger_inertia_reduces_rocof_and_deepens_less():
    a = simulate_frequency(FrequencyCase(inertia_h_s=3.0)).metrics
    b = simulate_frequency(FrequencyCase(inertia_h_s=6.0)).metrics
    assert abs(b["rocof_no_battery_hz_s"]) < abs(a["rocof_no_battery_hz_s"])


def test_capital_recovery_factor():
    assert capital_recovery_factor(0.06, 25) == pytest.approx(0.07823, abs=1e-4)


@pytest.fixture(scope="module")
def sweep():
    return lcoe_sweep()


def test_lcoe_sweep_shape_and_sweet_spot(sweep):
    assert sweep.lcoe.shape == (5, 14)
    assert list(sweep.storage_hours) == [2, 4, 8, 12, 24]
    assert sweep.meta["sweet_share"] >= 95.0
    assert np.all(sweep.lcoe > 0)


def test_lcoe_cost_cliff_with_overbuild(sweep):
    # beyond the sweet spot, more overbuild raises system LCOE for every duration
    j = int(np.argmin(np.abs(sweep.overbuild - 1.6)))
    for i in range(5):
        assert sweep.lcoe[i, -1] > sweep.lcoe[i, j]


@pytest.mark.parametrize("pid", list(PRESETS))
def test_render_each_preset(pid):
    img = render_preset_frame(pid, width=640, height=360)
    assert img.size == (640, 360)
    arr = np.asarray(img)
    assert arr.std() > 10


def test_render_with_cursor_and_overrides():
    img = render_preset_frame("california-duck", u=0.5, width=480, height=270, solar_gw=30.0, battery_gw=5.0)
    assert img.size == (480, 270)


def test_proof_sheet(tmp_path: Path):
    out = render_proof_sheet(tmp_path / "sheet.png", tile_w=480, tile_h=270)
    with Image.open(out) as im:
        assert im.size == (3 * 480, int(270 * 0.12) + 2 * 270)


def test_demo_gif(tmp_path: Path):
    out = render_demo_gif(tmp_path / "demo.gif", frames_per_preset=2)
    with Image.open(out) as im:
        assert im.size == (480, 270)
        assert im.n_frames == 12
    assert out.stat().st_size < 8 * 1024 * 1024


def test_cli_list(capsys):
    assert cli_main(["list"]) == 0
    assert "california-duck" in capsys.readouterr().out


def test_cli_simulate_json(capsys):
    assert cli_main(["simulate", "--preset", "island-100pct", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["metrics"]["unserved_gwh"] == pytest.approx(0.0, abs=1e-9)


def test_cli_simulate_with_overrides(capsys):
    assert cli_main(["simulate", "--preset", "tokyo-summer-peak", "--battery", "3", "--rte", "80"]) == 0
    out = capsys.readouterr().out
    assert "3 GW / 4 h" in out and "RTE 80%" in out


def test_cli_simulate_frequency_and_lcoe(capsys):
    assert cli_main(["simulate", "--preset", "frequency-trip"]) == 0
    assert "nadir_battery_hz" in capsys.readouterr().out
    assert cli_main(["simulate", "--preset", "lcoe-cliff"]) == 0
    assert "sweet_lcoe" in capsys.readouterr().out


def test_cli_render_png_and_gif(tmp_path: Path):
    png = tmp_path / "a.png"
    assert cli_main(["render", "--preset", "frequency-trip", "--out", str(png), "--width", "480", "--height", "270"]) == 0
    assert png.exists()
    gif = tmp_path / "a.gif"
    assert cli_main(["render", "--preset", "california-duck", "--out", str(gif), "--frames", "3",
                     "--width", "320", "--height", "180"]) == 0
    with Image.open(gif) as im:
        assert im.n_frames == 3


def test_cli_sheet(tmp_path: Path):
    out = tmp_path / "s.png"
    assert cli_main(["sheet", "--out", str(out), "--tile-width", "320", "--tile-height", "180"]) == 0
    assert out.exists()


def test_preset_scenario_overrides():
    sc = preset_scenario("california-duck", solar_gw=10.0, duration_h=8.0, round_trip_eff=0.9)
    assert sc.solar_gw == 10.0
    assert sc.battery.duration_h == 8.0
    assert sc.battery.round_trip_eff == 0.9
    assert isinstance(sc, GridScenario)


@pytest.fixture(scope="module")
def studio_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_studio_index_and_presets(studio_url):
    html = urllib.request.urlopen(studio_url + "/").read().decode()
    assert "MEGAGRID" in html and "Round-trip efficiency" in html
    data = json.loads(urllib.request.urlopen(studio_url + "/api/presets").read())
    assert set(data["presets"]) == set(PRESETS)
    assert set(preset_catalog()) == set(PRESETS)


def test_studio_simulate_and_render(studio_url):
    q = "preset=california-duck&solar=25&wind=5&battery=8&duration=4&rte=88"
    data = json.loads(urllib.request.urlopen(studio_url + "/api/simulate?" + q).read())
    assert data["view"] == "dispatch"
    assert data["scenario"]["solar_gw"] == 25.0
    assert data["scenario"]["battery"]["power_gw"] == 8.0
    resp = urllib.request.urlopen(studio_url + "/api/render.png?" + q + "&u=0.3")
    assert resp.headers["Content-Type"] == "image/png"
    assert resp.read(8) == b"\x89PNG\r\n\x1a\n"
    freq = json.loads(urllib.request.urlopen(studio_url + "/api/simulate?preset=frequency-trip").read())
    assert freq["view"] == "frequency"
    lcoe = json.loads(urllib.request.urlopen(studio_url + "/api/simulate?preset=lcoe-cliff").read())
    assert "sweet_lcoe" in lcoe["metrics"]


def test_studio_unknown_path(studio_url):
    with pytest.raises(urllib.error.HTTPError) as failure:
        urllib.request.urlopen(studio_url + "/nope")
    failure.value.close()
