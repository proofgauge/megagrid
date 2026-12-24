"""megagrid: renewable + Megapack-class battery grid physics & dispatch simulator."""

from megagrid.physics import (
    REGIONS,
    BatterySpec,
    DispatchResult,
    FrequencyCase,
    FrequencyTrace,
    GridScenario,
    LCOESweep,
    RegionSpec,
    battery_energy_residual,
    build_profiles,
    energy_balance_residual,
    lcoe_sweep,
    optimize_dispatch,
    run_dispatch,
    simulate_frequency,
)
from megagrid.presets import PRESETS, PresetSpec, preset_scenario

__version__ = "1.0.0"

__all__ = [
    "PRESETS",
    "REGIONS",
    "BatterySpec",
    "DispatchResult",
    "FrequencyCase",
    "FrequencyTrace",
    "GridScenario",
    "LCOESweep",
    "PresetSpec",
    "RegionSpec",
    "__version__",
    "battery_energy_residual",
    "build_profiles",
    "energy_balance_residual",
    "lcoe_sweep",
    "optimize_dispatch",
    "preset_scenario",
    "run_dispatch",
    "simulate_frequency",
]
