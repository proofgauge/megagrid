"""Declarative studio presets for megagrid."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from megagrid.physics import BatterySpec, FrequencyCase, GridScenario


@dataclass(frozen=True)
class PresetSpec:
    id: str
    title: str
    subtitle: str
    badge: str
    view: str  # "dispatch" | "frequency" | "lcoe"
    scenario: GridScenario | None = None
    frequency: FrequencyCase | None = None
    lcoe_region: str = "caiso"
    default_u: float = 0.8
    controls: dict[str, float] = field(default_factory=dict)


def _sc(region: str, days: int, peak: float, solar: float, wind: float, firm: float,
        batt_gw: float, hours: float, **kw: object) -> GridScenario:
    return GridScenario(region, days, peak, solar, wind, firm, BatterySpec(batt_gw, hours), **kw)  # type: ignore[arg-type]


PRESETS: dict[str, PresetSpec] = {
    "california-duck": PresetSpec(
        id="california-duck",
        title="CALIFORNIA DUCK CURVE",
        subtitle="CAISO spring | 4 h Megapack fleet absorbs midday solar, discharges 17:00-21:00",
        badge="DUCK FLATTENED",
        view="dispatch",
        scenario=_sc("caiso", 3, 26.0, 22.0, 6.0, 3.0, 7.0, 4.0),
    ),
    "texas-ercot-wind": PresetSpec(
        id="texas-ercot-wind",
        title="TEXAS ERCOT SUMMER PEAK",
        subtitle="ERCOT summer | wind + solar with 2 h Megapack arbitrage & peaker displacement",
        badge="PEAKER DISPLACED",
        view="dispatch",
        scenario=_sc("ercot", 3, 80.0, 25.0, 38.0, 5.0, 10.0, 2.0, daily_cycles=True),
    ),
    "tokyo-summer-peak": PresetSpec(
        id="tokyo-summer-peak",
        title="TOKYO SUMMER COOLING PEAK",
        subtitle="TEPCO 50 Hz area | offshore wind + solar + urban BESS peak shaving",
        badge="URBAN BESS",
        view="dispatch",
        scenario=_sc("tokyo", 3, 55.0, 14.0, 6.0, 9.0, 6.0, 4.0),
    ),
    "island-100pct": PresetSpec(
        id="island-100pct",
        title="ISLAND 100% RENEWABLE MICROGRID",
        subtitle="72 h incl. overcast day 2 | solar + wind + 12 h BESS, zero fossil backup",
        badge="ZERO FOSSIL",
        view="dispatch",
        scenario=_sc("island", 3, 1.2, 2.2, 1.1, 0.15, 1.1, 12.0, fossil_allowed=False),
    ),
    "frequency-trip": PresetSpec(
        id="frequency-trip",
        title="1.2 GW GENERATOR TRIP",
        subtitle="50 Hz grid swing equation | synthetic battery inertia + fast frequency response",
        badge="INERTIA RESCUE",
        view="frequency",
        frequency=FrequencyCase(),
    ),
    "lcoe-cliff": PresetSpec(
        id="lcoe-cliff",
        title="LCOE CLIFF & STORAGE HOURS",
        subtitle="Overbuild ratio x storage duration | total system LCOE & clean-energy share",
        badge="2D SWEEP",
        view="lcoe",
        lcoe_region="caiso",
    ),
}


def preset_scenario(
    preset_id: str,
    solar_gw: float | None = None,
    wind_gw: float | None = None,
    battery_gw: float | None = None,
    duration_h: float | None = None,
    round_trip_eff: float | None = None,
) -> GridScenario:
    """Return the preset scenario with optional studio overrides applied."""
    p = PRESETS[preset_id]
    sc = p.scenario
    if sc is None:
        sc = PRESETS["california-duck"].scenario
    assert sc is not None
    b = sc.battery
    b = replace(
        b,
        power_gw=b.power_gw if battery_gw is None else max(0.0, battery_gw),
        duration_h=b.duration_h if duration_h is None else max(0.25, duration_h),
        round_trip_eff=b.round_trip_eff if round_trip_eff is None else min(1.0, max(0.5, round_trip_eff)),
    )
    return replace(
        sc,
        solar_gw=sc.solar_gw if solar_gw is None else max(0.0, solar_gw),
        wind_gw=sc.wind_gw if wind_gw is None else max(0.0, wind_gw),
        battery=b,
    )
