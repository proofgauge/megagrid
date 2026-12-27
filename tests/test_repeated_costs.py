"""Storage cost accounting on a repeating hourly horizon."""

import json

import numpy as np
import pytest

from megagrid.cli import format_result, main, result_to_dict
from megagrid.physics import (
    BatterySpec,
    CostAssumptions,
    _cyclic_storage,
    capital_recovery_factor,
    lcoe_sweep,
)
from megagrid.presets import PRESETS
from megagrid.renderer import render_lcoe


@pytest.mark.parametrize("start", range(4))
def test_analytic_cycle_is_invariant_to_midnight(start):
    # One 2 GWh surplus produces at most 1.62 GWh of useful discharge at 81%.
    net = np.roll([-2.0, 0, 1.0, 1.0], start)
    battery = BatterySpec(2, 1, round_trip_eff=0.81)
    fossil, curtailment, stored = _cyclic_storage(net, battery, 61)
    assert stored[0] == pytest.approx(stored[-1])
    assert stored.max() <= 1.9 + 1e-10 and stored.min() >= 0.1 - 1e-10
    assert fossil.max() == pytest.approx(0.19)
    assert fossil.sum() == pytest.approx(0.38)
    assert curtailment.sum() == pytest.approx(0, abs=1e-10)
    delta = np.diff(stored)
    exchange = np.where(delta > 0, delta / 0.9, delta * 0.9)
    np.testing.assert_allclose(fossil - curtailment, net + exchange, atol=1e-12)


def test_no_generation_cannot_create_clean_energy():
    sw = lcoe_sweep(days=1, overbuild=[0], storage_hours=(0, 24), firm_clean_gw=0)
    np.testing.assert_array_equal(sw.clean_share, 0)
    assert sw.sweet_spot is None
    assert sw.meta["target_met"] is False and sw.meta["sweet_share"] is None
    assert "unmet" in format_result("lcoe-cliff", sw)
    json.dumps(result_to_dict(sw), allow_nan=False)
    assert render_lcoe(PRESETS["lcoe-cliff"], sw, 960, 540).size == (960, 540)


def test_zero_duration_has_no_storage_cost():
    # Without generator capacity charges this all-fossil case costs exactly the fuel rate.
    costs = CostAssumptions(discount_rate=0, gas_capex_per_kw_yr=0)
    sw = lcoe_sweep(days=1, overbuild=[0], storage_hours=(0,), firm_clean_gw=0, costs=costs)
    assert sw.lcoe[0, 0] == pytest.approx(costs.gas_fuel_vom_per_mwh)
    assert capital_recovery_factor(0, 25) == pytest.approx(0.04)
    assert capital_recovery_factor(1e-14, 25) == pytest.approx(0.04)


def test_solar_only_no_free_inventory():
    sw = lcoe_sweep(days=1, overbuild=[0.2, 0.8], storage_hours=(0, 4, 24),
                    firm_clean_gw=0, wind_to_solar=0)
    assert np.all(sw.clean_share <= sw.overbuild[None, :] * 100 + 1e-10)
    assert np.all(np.diff(sw.clean_share, axis=0) >= -1e-10)
    assert np.all(np.isfinite(sw.lcoe))


def test_cli_custom_sweep(capsys):
    assert main(["simulate", "--preset", "lcoe-cliff", "--overbuild", "0", "--storage-hours",
                 "0", "24", "--firm-clean-gw", "0", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["clean_share"] == [[0], [0]]
    assert obj["meta"]["sweet_lcoe"] is None
    assert obj["curtailment"] == [[0], [0]]


@pytest.mark.parametrize("options", [["--overbuild", "nan"], ["--storage-hours", "-3"], ["--wind", "2"]])
def test_bad_sweep_options(options, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "--preset", "lcoe-cliff", *options])
    assert exc.value.code == 2 and capsys.readouterr().out == ""
