"""Command-line interface for megagrid."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from megagrid._output import PngOutput, check_output
from megagrid.physics import (
    REGIONS,
    DispatchResult,
    FrequencyTrace,
    LCOESweep,
    lcoe_sweep,
    run_dispatch,
)
from megagrid.presets import PRESETS, preset_scenario
from megagrid.renderer import (
    render_animation_gif,
    render_demo_gif,
    render_preset_frame,
    render_proof_sheet,
    simulate_preset,
)
from megagrid.studio import run_studio

OVERRIDE_KEYS = ("solar_gw", "wind_gw", "battery_gw", "duration_h", "round_trip_eff")


def _add_overrides(p: argparse.ArgumentParser) -> None:
    p.add_argument("--solar", type=float, default=None, dest="solar_gw", help="Solar capacity [GW].")
    p.add_argument("--wind", type=float, default=None, dest="wind_gw", help="Wind capacity [GW].")
    p.add_argument("--battery", type=float, default=None, dest="battery_gw", help="BESS power rating [GW].")
    p.add_argument("--duration", type=float, default=None, dest="duration_h", help="BESS duration [h].")
    p.add_argument("--rte", type=float, default=None, dest="round_trip_eff",
                   help="Round-trip efficiency as a fraction (0.88) or percent (88).")


def _overrides(args: argparse.Namespace) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in OVERRIDE_KEYS:
        v = getattr(args, k, None)
        if k == "round_trip_eff" and v is not None and v > 1.0:
            v = v / 100.0
        out[k] = v
    return out


def format_result(name: str, data: object) -> str:
    lines = [f"megagrid | {name}", "-" * 64]
    if isinstance(data, DispatchResult):
        sc = data.scenario
        b = sc.battery
        lines.append(f"region            {REGIONS[sc.region_id].name}")
        lines.append(f"fleet             solar {sc.solar_gw:g} GW | wind {sc.wind_gw:g} GW | "
                     f"firm clean {sc.firm_clean_gw:g} GW")
        lines.append(f"battery           {b.power_gw:g} GW / {b.duration_h:g} h = {b.energy_gwh:g} GWh | "
                     f"RTE {b.round_trip_eff * 100:.0f}% | SOC {b.soc_min * 100:.0f}-{b.soc_max * 100:.0f}%")
        for k, v in data.metrics.items():
            lines.append(f"{k:<26}{v:>14.3f}")
    elif isinstance(data, FrequencyTrace):
        for k, v in data.metrics.items():
            lines.append(f"{k:<26}{v:>14.4f}")
    elif isinstance(data, LCOESweep):
        lines.append("storage_h  " + " ".join(f"{o:>6.1f}" for o in data.overbuild))
        for i, h in enumerate(data.storage_hours):
            lines.append(f"{h:>6.0f} h   " + " ".join(f"{v:>6.1f}" for v in data.lcoe[i]))
        lines.append("clean share (%)")
        for i, h in enumerate(data.storage_hours):
            lines.append(f"{h:>6.0f} h   " + " ".join(f"{v:>6.1f}" for v in data.clean_share[i]))
        for k, v in data.meta.items():
            if k == "target_met":
                lines.append("95% clean target          " + ("met" if v else "unmet"))
            elif v is not None:
                lines.append(f"{k:<26}{v:>14.3f}")
    lines.append("-" * 64)
    return "\n".join(lines)


def result_to_dict(data: object) -> dict:
    if isinstance(data, DispatchResult):
        return {"scenario": {**{k: v for k, v in asdict(data.scenario).items() if k != "battery"},
                             "battery": asdict(data.scenario.battery)}, "metrics": data.metrics}
    if isinstance(data, FrequencyTrace):
        return {"metrics": data.metrics}
    if isinstance(data, LCOESweep):
        return {"overbuild": data.overbuild.tolist(), "storage_hours": data.storage_hours.tolist(),
                "lcoe": data.lcoe.tolist(), "clean_share": data.clean_share.tolist(),
                "curtailment": data.curtailment.tolist(), "meta": data.meta}
    raise TypeError(type(data))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="megagrid",
        description="Renewable + Megapack-class battery grid physics & dispatch simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render a preset to PNG or GIF.")
    p_render.add_argument("--preset", choices=list(PRESETS), default="california-duck")
    p_render.add_argument("--progress", type=float, default=None, help="Cursor position u in [0, 1].")
    p_render.add_argument("--frames", type=int, default=40)
    p_render.add_argument("--fps", type=int, default=10)
    p_render.add_argument("--width", type=int, default=960)
    p_render.add_argument("--height", type=int, default=540)
    p_render.add_argument("--out", required=True)
    _add_overrides(p_render)

    p_sim = sub.add_parser("simulate", help="Run a preset (or custom fleet) and print telemetry.")
    p_sim.add_argument("--preset", choices=list(PRESETS), default="california-duck")
    p_sim.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    p_sim.add_argument("--series", action="store_true", help="Include dispatch intervals in JSON.")
    _add_overrides(p_sim)
    sweep = p_sim.add_argument_group("lcoe-cliff sweep only")
    sweep.add_argument("--overbuild", nargs="+", type=float, help="Clean supply to demand ratios.")
    sweep.add_argument("--storage-hours", nargs="+", type=float, help="Durations, 0 disables storage.")
    sweep.add_argument("--firm-clean-gw", type=float, help="Must-run clean output [GW].")
    sweep.add_argument("--wind-to-solar", type=float, help="Wind to solar capacity ratio.")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet covering all 6 presets.")
    p_sheet.add_argument("--out", default="docs/proof-sheet.png")
    p_sheet.add_argument("--tile-width", type=int, default=800)
    p_sheet.add_argument("--tile-height", type=int, default=450)

    p_demo = sub.add_parser("demo", help="Render the animated 480x270 10 fps demo GIF.")
    p_demo.add_argument("--out", default="docs/demo.gif")
    p_demo.add_argument("--width", type=int, default=480)
    p_demo.add_argument("--height", type=int, default=270)
    p_demo.add_argument("--fps", type=int, default=10)

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio.")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)

    sub.add_parser("list", help="List presets and regional grid archetypes.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args, parser)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args, parser) -> int:
    if (args.command in ("simulate", "render") and PRESETS[args.preset].view != "dispatch"
            and any(v is not None for v in _overrides(args).values())):
        parser.error("Fleet overrides require a dispatch preset")

    if args.command == "list":
        print("presets:")
        for pid, p in PRESETS.items():
            print(f"  {pid:<20} {p.title:<34} {p.subtitle}")
        print("regions:")
        for rid, r in REGIONS.items():
            print(f"  {rid:<20} {r.name:<36} {r.freq_hz:.0f} Hz  {r.note}")
        return 0

    if args.command == "sheet":
        print(f"Wrote proof sheet: {render_proof_sheet(args.out, args.tile_width, args.tile_height)}")
        return 0

    if args.command == "demo":
        check_output(args.out, ".gif")
        print(f"Wrote demo GIF: {render_demo_gif(args.out, args.width, args.height, args.fps)}")
        return 0

    if args.command == "studio":
        run_studio(args.host, args.port)
        return 0

    if args.command == "simulate":
        ov = _overrides(args)
        preset = PRESETS[args.preset]
        sweep_keys = ("overbuild", "storage_hours", "firm_clean_gw", "wind_to_solar")
        sweep = {k: getattr(args, k) for k in sweep_keys if getattr(args, k) is not None}
        if sweep and preset.view != "lcoe":
            parser.error("Sweep options require --preset lcoe-cliff")
        if args.series and (not args.json or preset.view != "dispatch"):
            parser.error("--series requires --json and a dispatch preset")
        if preset.view == "lcoe" and sweep:
            try:
                data = lcoe_sweep(region_id=preset.lcoe_region, **sweep)
            except ValueError as exc:
                parser.error(str(exc))
        elif preset.view == "dispatch":
            data: object = run_dispatch(preset_scenario(args.preset, **ov))
        else:
            data = simulate_preset(args.preset)
        if args.json:
            result = result_to_dict(data)
            if args.series:
                result["series"] = {
                    **{k: v.tolist() for k, v in vars(data.profiles).items()},
                    **{k: getattr(data, k).tolist() for k in (
                        "charge_gw", "discharge_gw", "soc", "fossil_gw", "curtail_gw",
                        "unserved_gw", "net_load_gw", "net_after_gw",
                    )},
                }
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(format_result(args.preset, data))
        return 0

    if args.command == "render":
        out = Path(args.out)
        ov = _overrides(args)
        if out.suffix.lower() == ".gif":
            check_output(out, ".gif")
            render_animation_gif(args.preset, out, frames=args.frames, width=args.width,
                                 height=args.height, fps=args.fps, **ov)
        else:
            output = PngOutput(out)
            img = render_preset_frame(args.preset, u=args.progress, width=args.width, height=args.height, **ov)
            output.save(img)
        print(f"Wrote {out}")
        return 0
    return 1
