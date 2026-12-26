"""Control-room style renderer for megagrid (Pillow + NumPy, CPU only)."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from megagrid.physics import (
    DispatchResult,
    FrequencyTrace,
    LCOESweep,
    lcoe_sweep,
    run_dispatch,
    simulate_frequency,
)
from megagrid.presets import PRESETS, PresetSpec, preset_scenario

Color = tuple[int, int, int]

BG: Color = (6, 9, 16)
PANEL: Color = (12, 17, 28)
PANEL_EDGE: Color = (34, 46, 68)
GRID: Color = (26, 36, 54)
TEXT: Color = (232, 239, 248)
TEXT2: Color = (150, 166, 190)
DIM: Color = (96, 112, 138)
SOLAR: Color = (255, 196, 61)
WIND: Color = (56, 196, 224)
FIRM: Color = (88, 120, 200)
BATT: Color = (86, 226, 140)
CHARGE: Color = (168, 120, 255)
FOSSIL: Color = (236, 104, 84)
UNSERVED: Color = (255, 64, 120)
DEMAND: Color = (245, 248, 255)
NETLOAD: Color = (255, 122, 200)
CURTAIL: Color = (120, 110, 150)
AMBER: Color = (255, 176, 64)
CYAN: Color = (80, 220, 255)

FONT_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
FONT_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


@lru_cache(maxsize=128)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in FONT_BOLD if bold else FONT_REG:
        if Path(path).exists():
            return ImageFont.truetype(path, max(6, size))
    return ImageFont.load_default()


def fs(px: float, s: float) -> int:
    """Scaled font size with a legibility floor for small (GIF) renders."""
    return max(int(round(px * s)), int(round(px * 0.78)))


def tw(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.ImageFont) -> int:
    b = draw.textbbox((0, 0), text, font=f)
    return int(b[2] - b[0])


def fit(draw: ImageDraw.ImageDraw, text: str, max_w: int, f: ImageFont.ImageFont) -> str:
    if tw(draw, text, f) <= max_w:
        return text
    while len(text) > 2 and tw(draw, text + "...", f) > max_w:
        text = text[:-1]
    return text + "..."


def panel(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], s: float) -> None:
    draw.rounded_rectangle(box, radius=max(3, int(6 * s)), fill=PANEL, outline=PANEL_EDGE, width=1)


def fmt_big(x: float) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:.2f}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.0f}"


def usd(x: float) -> str:
    return "$" + f"{x:.0f}"


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
def draw_header(draw: ImageDraw.ImageDraw, w: int, h: int, preset: PresetSpec, s: float,
                badge: str | None = None) -> int:
    hh = int(round(46 * s))
    draw.rectangle((0, 0, w, hh), fill=(9, 13, 22))
    draw.line((0, hh, w, hh), fill=PANEL_EDGE, width=1)
    f_brand = font(fs(11 * s, s), True)
    f_title = font(fs(16 * s, s), True)
    f_sub = font(fs(9.5 * s, s))
    x = int(12 * s)
    draw.text((x, int(5 * s)), "MEGAGRID", fill=BATT, font=f_brand)
    bx = x + tw(draw, "MEGAGRID", f_brand) + int(8 * s)
    draw.text((bx, int(5 * s)), "| " + preset.title, fill=TEXT, font=f_title)
    draw.text((x, int(27 * s)), fit(draw, preset.subtitle, int(w * 0.74), f_sub), fill=TEXT2, font=f_sub)
    b = badge or preset.badge
    f_b = font(fs(9.5 * s, s), True)
    bw = tw(draw, b, f_b)
    x1 = w - int(12 * s)
    x0 = x1 - bw - int(14 * s)
    draw.rounded_rectangle((x0, int(12 * s), x1, int(32 * s)), radius=int(5 * s), outline=BATT, width=1)
    draw.text((x0 + int(7 * s), int(15 * s)), b, fill=BATT, font=f_b)
    return hh


# --------------------------------------------------------------------------- #
# Dispatch view
# --------------------------------------------------------------------------- #
def _axes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], ymin: float, ymax: float,
          days: int, s: float, unit: str, yticks: int = 4, xlabels: bool = True) -> tuple:
    x0, y0, x1, y1 = box
    f = font(fs(8.5 * s, s))
    for k in range(yticks + 1):
        v = ymin + (ymax - ymin) * k / yticks
        y = y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)
        draw.line((x0, y, x1, y), fill=GRID, width=1)
        lab = f"{v:.1f}" if (ymax - ymin) < 8 else f"{v:.0f}"
        draw.text((x0 - tw(draw, lab, f) - int(4 * s), y - int(5 * s)), lab, fill=DIM, font=f)
    total_h = days * 24
    step = 6 if days <= 3 else 12
    for hgt in range(0, total_h + 1, step):
        x = x0 + hgt / total_h * (x1 - x0)
        draw.line((x, y0, x, y1), fill=GRID if hgt % 24 else (48, 64, 92), width=1)
        if xlabels and hgt < total_h:
            if hgt % 24 == 0 and days > 1:
                lab = f"D{hgt // 24 + 1}"
                draw.text((x + int(3 * s), y1 + int(3 * s)), lab, fill=TEXT2, font=font(fs(8.5 * s, s), True))
            elif days == 1 or hgt % 24 != 0:
                lab = f"{hgt % 24:02d}"
                draw.text((x - tw(draw, lab, f) / 2, y1 + int(3 * s)), lab, fill=DIM, font=f)
    if ymin < 0 < ymax:
        y = y1 - (0 - ymin) / (ymax - ymin) * (y1 - y0)
        draw.line((x0, y, x1, y), fill=(70, 86, 112), width=1)
    if unit:
        draw.text((x0 - int(4 * s) - tw(draw, unit, f), y0 - int(3 * s)), unit, fill=DIM, font=f)

    def X(t: float) -> float:
        return x0 + t / total_h * (x1 - x0)

    def Y(v: float) -> float:
        return y1 - (v - ymin) / (ymax - ymin) * (y1 - y0)

    return X, Y


def _area(draw: ImageDraw.ImageDraw, X, Y, t: np.ndarray, lo: np.ndarray, hi: np.ndarray, color: Color) -> None:
    pts = [(X(float(a)), Y(float(b))) for a, b in zip(t, hi, strict=True)]
    pts += [(X(float(a)), Y(float(b))) for a, b in zip(t[::-1], lo[::-1], strict=True)]
    if len(pts) >= 3:
        draw.polygon(pts, fill=color)


def _line(draw: ImageDraw.ImageDraw, X, Y, t: np.ndarray, y: np.ndarray, color: Color, width: int = 2,
          dash: bool = False) -> None:
    pts = [(X(float(a)), Y(float(b))) for a, b in zip(t, y, strict=True)]
    if not dash:
        draw.line(pts, fill=color, width=width, joint="curve")
        return
    for i in range(0, len(pts) - 1, 2):
        draw.line((pts[i], pts[i + 1]), fill=color, width=width)


def render_dispatch(preset: PresetSpec, res: DispatchResult, width: int, height: int,
                    cursor_u: float | None = None) -> Image.Image:
    s = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    hh = draw_header(draw, width, height, preset, s)
    sc = res.scenario
    p = res.profiles
    m = res.metrics
    days = sc.days
    t = p.t_h + 0.5 * sc.dt_h

    pad = int(10 * s)
    side_w = int(226 * s)
    left = pad + int(34 * s)
    right = width - side_w - 2 * pad
    top = hh + max(int(24 * s), 17)
    bottom = height - pad
    soc_h = int((bottom - top) * 0.22)
    gap = max(int(26 * s), 24)
    main_box = (left, top, right, bottom - soc_h - gap)
    soc_box = (left, bottom - soc_h, right, bottom - int(12 * s))
    panel(draw, (pad, hh + pad, right + pad, height - pad // 2), s)

    clean_direct = p.firm_gw + p.wind_gw + p.solar_gw
    ymax = float(max(p.demand_gw.max(), (clean_direct + res.discharge_gw).max(),
                     (p.demand_gw + res.charge_gw).max())) * 1.12
    ymin = min(0.0, float(res.net_load_gw.min()) * 1.15)
    X, Y = _axes(draw, main_box, ymin, ymax, days, s, "GW")

    layers = [
        (p.firm_gw, FIRM),
        (p.wind_gw, WIND),
        (p.solar_gw, SOLAR),
        (res.discharge_gw, BATT),
        (res.fossil_gw, FOSSIL),
        (res.unserved_gw, UNSERVED),
    ]
    base = np.zeros_like(t)
    for vals, col in layers:
        _area(draw, X, Y, t, base, base + vals, col)
        base = base + vals
    if res.curtail_gw.max() > 1e-6:
        _area(draw, X, Y, t, base - res.curtail_gw, base, CURTAIL)
    if res.charge_gw.max() > 1e-6:
        top_c = p.demand_gw + res.charge_gw
        _area(draw, X, Y, t, p.demand_gw, top_c, (70, 50, 110))
        pts = [(X(float(a)), Y(float(b))) for a, b in zip(t, top_c, strict=True)]
        draw.line(pts, fill=CHARGE, width=max(1, int(1.5 * s)))

    net_nl = res.net_load_gw
    _line(draw, X, Y, t, net_nl, NETLOAD, max(1, int(1.6 * s)), dash=True)
    _line(draw, X, Y, t, p.demand_gw, DEMAND, max(1, int(2.0 * s)))

    f_small = font(fs(8.5 * s, s), True)
    lab = f"net-load peak {net_nl.max():.1f} GW"
    draw.text((main_box[0] + int(6 * s), main_box[1] + int(4 * s)), lab, fill=NETLOAD, font=f_small)

    ceil = m["peak_net_after_gw"]
    if sc.fossil_allowed and m["peak_shave_gw"] > 0.05:
        yc = Y(ceil)
        for xx in range(int(main_box[0]), int(main_box[2]), int(10 * s)):
            draw.line((xx, yc, xx + int(5 * s), yc), fill=BATT, width=1)
        lab = f"shaved peak {ceil:.1f} GW"
        draw.text((main_box[2] - tw(draw, lab, f_small) - int(6 * s), yc + int(3 * s)), lab, fill=BATT, font=f_small)

    legend = [("Firm clean", FIRM), ("Wind", WIND), ("Solar", SOLAR), ("Battery disch.", BATT),
              ("Gas/thermal" if sc.fossil_allowed else "Unserved", FOSSIL if sc.fossil_allowed else UNSERVED),
              ("Demand", DEMAND), ("Net load (no BESS)", NETLOAD), ("Battery charge", CHARGE)]
    if res.curtail_gw.max() > 1e-6:
        legend.append(("Curtailed", CURTAIL))
    f_leg = font(fs(8.5 * s, s))
    lx = main_box[0]
    ly = hh + int(8 * s)
    for name, col in legend:
        wdt = tw(draw, name, f_leg)
        if lx + wdt + int(16 * s) > main_box[2]:
            break
        draw.rectangle((lx, ly + int(2 * s), lx + int(9 * s), ly + int(10 * s)), fill=col)
        draw.text((lx + int(12 * s), ly), name, fill=TEXT2, font=f_leg)
        lx += wdt + int(22 * s)

    Xs, Ys = _axes(draw, soc_box, 0.0, 100.0, days, s, "", yticks=2)
    for lim in (5.0, 95.0):
        yy = Ys(lim)
        draw.line((soc_box[0], yy, soc_box[2], yy), fill=(90, 70, 40), width=1)
    soc_pct = res.soc * 100.0
    _area(draw, Xs, Ys, t, np.zeros_like(t), soc_pct, (28, 80, 56))
    _line(draw, Xs, Ys, t, soc_pct, BATT, max(1, int(1.8 * s)))
    b = sc.battery
    lab = (f"BESS STATE OF CHARGE  ({b.power_gw:g} GW / {b.duration_h:g} h = {b.energy_gwh:g} GWh, "
           f"RTE {b.round_trip_eff * 100:.0f}%)")
    draw.text((soc_box[0] + int(4 * s), soc_box[1] - 13), lab, fill=TEXT2, font=font(fs(8.5 * s, s), True))
    draw.text((soc_box[2] - int(62 * s), Ys(95.0) + int(2 * s)), "95% max", fill=(190, 160, 100), font=font(fs(7.5 * s, s)))
    draw.text((soc_box[2] - int(62 * s), Ys(5.0) - int(11 * s)), "5% min", fill=(190, 160, 100), font=font(fs(7.5 * s, s)))

    if cursor_u is not None:
        cx = X(cursor_u * days * 24)
        draw.line((cx, main_box[1], cx, soc_box[3]), fill=(255, 255, 255), width=1)

    sx0 = right + 2 * pad
    sx1 = width - pad
    panel(draw, (sx0, hh + pad, sx1, height - pad // 2), s)
    if sc.fossil_allowed:
        cards = [
            ("CLEAN SHARE", f"{m['clean_share_pct']:.1f} %", BATT),
            ("PEAK SHAVED", f"{m['peak_shave_gw']:.2f} GW", CYAN),
            ("CURTAILMENT", f"{m['curtailment_pct']:.1f} %  (was {100 * m['curtailment_no_storage_gwh'] / max(m['renewable_available_gwh'], 1e-9):.1f}%)", SOLAR),
            ("GAS DISPLACED", f"{m['fossil_displaced_gwh']:.1f} GWh / {days} d", FOSSIL),
            ("CO2 AVOIDED", f"{fmt_big(m['co2_avoided_t_per_day'])} t/day", AMBER),
            ("BESS THROUGHPUT", f"{m['discharge_gwh']:.1f} GWh discharged", BATT),
        ]
    else:
        served_pct = 100.0 * (1 - m["unserved_gwh"] / max(m["demand_gwh"], 1e-9))
        cards = [
            ("DEMAND SERVED", f"{served_pct:.2f} %", BATT),
            ("FOSSIL BACKUP", "0 MW", CYAN),
            ("UNSERVED (no BESS)", f"{m['unserved_no_storage_gwh']:.1f} GWh", UNSERVED),
            ("CURTAILMENT", f"{m['curtailment_pct']:.1f} %  (was {100 * m['curtailment_no_storage_gwh'] / max(m['renewable_available_gwh'], 1e-9):.1f}%)", SOLAR),
            ("DIESEL AVOIDED", f"{fmt_big(m['co2_avoided_t_per_day'])} t CO2/day", AMBER),
            ("MIN SOC", f"{m['soc_min_pct']:.1f} %", BATT),
        ]
    _cards(draw, cards, sx0, sx1, hh + pad + int(8 * s), height - pad // 2, s)
    return img


def _cards(draw: ImageDraw.ImageDraw, cards: list, sx0: int, sx1: int, cy: float, y_end: float, s: float) -> None:
    ch = (y_end - cy - int(6 * s)) / len(cards)
    f_l = font(fs(8.5 * s, s), True)
    f_v = font(fs(15 * s, s), True)
    for lab, val, col in cards:
        draw.text((sx0 + int(10 * s), cy), lab, fill=DIM, font=f_l)
        draw.text((sx0 + int(10 * s), cy + int(11 * s)), fit(draw, val, sx1 - sx0 - int(18 * s), f_v), fill=col, font=f_v)
        cy += ch


# --------------------------------------------------------------------------- #
# Frequency view
# --------------------------------------------------------------------------- #
def render_frequency(preset: PresetSpec, tr: FrequencyTrace, width: int, height: int,
                     cursor_u: float | None = None) -> Image.Image:
    s = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    hh = draw_header(draw, width, height, preset, s)
    pad = int(10 * s)
    side_w = int(226 * s)
    left = pad + int(44 * s)
    right = width - side_w - 2 * pad
    top = hh + max(int(26 * s), 18)
    bottom = height - pad
    p_h = int((bottom - top) * 0.28)
    gap = max(int(26 * s), 22)
    f_box = (left, top, right, bottom - p_h - gap)
    p_box = (left, bottom - p_h, right, bottom - int(12 * s))
    panel(draw, (pad, hh + pad, right + pad, height - pad // 2), s)

    tmax = 20.0
    sel = tr.t_s <= tmax
    t = tr.t_s[sel]
    fnb = tr.f_no_battery_hz[sel]
    fb = tr.f_hz[sel]
    fmin = min(float(fnb.min()), float(fb.min())) - 0.08
    fmax = 50.06
    f_tick = font(fs(8.5 * s, s))

    def X(v: float) -> float:
        return f_box[0] + v / tmax * (f_box[2] - f_box[0])

    def Y(v: float) -> float:
        return f_box[3] - (v - fmin) / (fmax - fmin) * (f_box[3] - f_box[1])

    for v in np.arange(math.floor(fmin * 10) / 10, fmax, 0.1):
        y = Y(v)
        draw.line((f_box[0], y, f_box[2], y), fill=GRID, width=1)
        lab = f"{v:.1f}"
        draw.text((f_box[0] - tw(draw, lab, f_tick) - int(4 * s), y - int(5 * s)), lab, fill=DIM, font=f_tick)
    for sec in range(0, int(tmax) + 1, 2):
        x = X(sec)
        draw.line((x, f_box[1], x, f_box[3]), fill=GRID, width=1)
        lab = f"{sec}"
        draw.text((x - tw(draw, lab, f_tick) / 2, f_box[3] + int(3 * s)), lab, fill=DIM, font=f_tick)
    draw.text((f_box[0] - int(4 * s) - tw(draw, "Hz", f_tick), f_box[1] - 4), "Hz", fill=DIM, font=f_tick)
    yu = Y(49.5)
    if yu < f_box[3]:
        for xx in range(int(f_box[0]), int(f_box[2]), int(8 * s)):
            draw.line((xx, yu, xx + int(4 * s), yu), fill=UNSERVED, width=1)
        draw.text((f_box[2] - int(122 * s), yu + int(2 * s)), "49.5 Hz UFLS stage 1", fill=UNSERVED,
                  font=font(fs(8 * s, s)))
    xt = X(1.0)
    draw.line((xt, f_box[1], xt, f_box[3]), fill=AMBER, width=1)
    draw.text((xt + int(4 * s), f_box[1] + int(2 * s)), "1.2 GW thermal trip", fill=AMBER, font=font(fs(8.5 * s, s), True))

    _line(draw, X, Y, t, fnb, FOSSIL, max(1, int(2 * s)), dash=True)
    _line(draw, X, Y, t, fb, BATT, max(2, int(2.6 * s)))
    m = tr.metrics
    i_nb = int(np.argmin(fnb))
    i_b = int(np.argmin(fb))
    f_lab = font(fs(9 * s, s), True)
    for i, arr, col in ((i_nb, fnb, FOSSIL), (i_b, fb, BATT)):
        cx, cy = X(t[i]), Y(arr[i])
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=col)
    lab = f"nadir {m['nadir_no_battery_hz']:.2f} Hz (no BESS)"
    draw.text((X(t[i_nb]) - tw(draw, lab, f_lab) / 2, Y(fnb[i_nb]) + int(6 * s)), lab, fill=FOSSIL, font=f_lab)
    lab = f"nadir {m['nadir_battery_hz']:.2f} Hz (BESS)"
    draw.text((X(t[i_b]) + int(8 * s), Y(fb[i_b]) - int(16 * s)), lab, fill=BATT, font=f_lab)

    f_leg = font(fs(8.5 * s, s))
    lx = f_box[0]
    ly = hh + int(8 * s)
    for name, col in (("With Megapack synthetic inertia + FFR", BATT), ("Governor only (no BESS)", FOSSIL)):
        draw.rectangle((lx, ly + int(2 * s), lx + int(9 * s), ly + int(10 * s)), fill=col)
        draw.text((lx + int(12 * s), ly), name, fill=TEXT2, font=f_leg)
        lx += tw(draw, name, f_leg) + int(24 * s)

    pb = tr.p_battery_gw[sel]
    pg = tr.p_governor_gw[sel]
    pmax = max(float(pb.max()), float(pg.max())) * 1.25

    def Yp(v: float) -> float:
        return p_box[3] - v / pmax * (p_box[3] - p_box[1])

    for k in range(3):
        v = pmax * k / 2
        y = Yp(v)
        draw.line((p_box[0], y, p_box[2], y), fill=GRID, width=1)
        lab = f"{v:.1f}"
        draw.text((p_box[0] - tw(draw, lab, f_tick) - int(4 * s), y - int(5 * s)), lab, fill=DIM, font=f_tick)
    for sec in range(0, int(tmax) + 1, 2):
        x = X(sec)
        draw.line((x, p_box[1], x, p_box[3]), fill=GRID, width=1)
    _line(draw, X, Yp, t, pg, FIRM, max(1, int(1.8 * s)))
    _line(draw, X, Yp, t, pb, CYAN, max(1, int(2 * s)))
    draw.text((p_box[0] + int(4 * s), p_box[1] - 13),
              "INJECTED POWER (GW):  battery (cyan) vs governor primary response (blue)", fill=TEXT2,
              font=font(fs(8.5 * s, s), True))

    if cursor_u is not None:
        cx = X(cursor_u * tmax)
        draw.line((cx, f_box[1], cx, p_box[3]), fill=(255, 255, 255), width=1)

    sx0 = right + 2 * pad
    sx1 = width - pad
    panel(draw, (sx0, hh + pad, sx1, height - pad // 2), s)
    cards = [
        ("NADIR, GOVERNOR ONLY", f"{m['nadir_no_battery_hz']:.2f} Hz", FOSSIL),
        ("NADIR, WITH BESS", f"{m['nadir_battery_hz']:.2f} Hz", BATT),
        ("RoCoF AT TRIP", f"{m['rocof_no_battery_hz_s']:.2f} Hz/s", AMBER),
        ("RoCoF AFTER 150 ms", f"{m['rocof_battery_hz_s']:.2f} Hz/s", CYAN),
        ("BESS PEAK INJECTION", f"{m['battery_peak_gw'] * 1000:.0f} MW", BATT),
        ("INVERTER RESPONSE", f"{m['response_ms']:.0f} ms", CYAN),
    ]
    _cards(draw, cards, sx0, sx1, hh + pad + int(8 * s), height - pad // 2, s)
    return img


# --------------------------------------------------------------------------- #
# LCOE view
# --------------------------------------------------------------------------- #
def _heat_color(v: float) -> Color:
    stops = [
        (0.0, (24, 60, 120)),
        (0.25, (30, 140, 170)),
        (0.5, (70, 190, 130)),
        (0.75, (240, 200, 70)),
        (1.0, (230, 80, 70)),
    ]
    v = min(max(v, 0.0), 1.0)
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:], strict=True):
        if a <= v <= b:
            w = (v - a) / (b - a)
            return tuple(int(round(ca[k] + (cb[k] - ca[k]) * w)) for k in range(3))  # type: ignore[return-value]
    return stops[-1][1]


@lru_cache(maxsize=4)
def cached_lcoe(region: str) -> LCOESweep:
    return lcoe_sweep(region_id=region)


def render_lcoe(preset: PresetSpec, sw: LCOESweep, width: int, height: int,
                cursor_u: float | None = None) -> Image.Image:
    s = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    hh = draw_header(draw, width, height, preset, s)
    pad = int(10 * s)
    side_w = int(226 * s)
    right_panel = width - side_w - pad
    panel(draw, (pad, hh + pad, right_panel, height - pad // 2), s)
    x0 = pad + int(58 * s)
    x1 = right_panel - pad - int(12 * s)
    y0 = hh + int(46 * s)
    y1 = height - int(48 * s)
    rows, cols = sw.lcoe.shape
    cw = (x1 - x0) / cols
    chh = (y1 - y0) / rows
    lo, hi = float(sw.lcoe.min()), float(sw.lcoe.max())
    f_cell = font(fs(9.5 * s, s), True)
    f_tick = font(fs(8.5 * s, s))
    for i in range(rows):
        for j in range(cols):
            v = float(sw.lcoe[i, j])
            col = _heat_color((v - lo) / max(hi - lo, 1e-9))
            xa, ya = x0 + j * cw, y0 + (rows - 1 - i) * chh
            draw.rectangle((xa + 1, ya + 1, xa + cw - 1, ya + chh - 1), fill=col)
            lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
            tc = (10, 14, 22) if lum > 120 else TEXT
            txt = f"{v:.0f}"
            share = f"{sw.clean_share[i, j]:.0f}%"
            draw.text((xa + cw / 2 - tw(draw, txt, f_cell) / 2, ya + chh * 0.5 - int(13 * s)), txt, fill=tc, font=f_cell)
            draw.text((xa + cw / 2 - tw(draw, share, f_tick) / 2, ya + chh * 0.5 + int(1 * s)), share, fill=tc, font=f_tick)
            if sw.clean_share[i, j] >= 95.0:
                draw.rectangle((xa + 2, ya + 2, xa + cw - 2, ya + chh - 2), outline=(255, 255, 255), width=1)
    if sw.sweet_spot is not None:
        si, sj = sw.sweet_spot
        xa, ya = x0 + sj * cw, y0 + (rows - 1 - si) * chh
        draw.rectangle((xa, ya, xa + cw, ya + chh), outline=BATT, width=max(2, int(3 * s)))
    for j in range(cols):
        lab = f"{sw.overbuild[j]:.1f}"
        draw.text((x0 + (j + 0.5) * cw - tw(draw, lab, f_tick) / 2, y1 + int(4 * s)), lab, fill=TEXT2, font=f_tick)
    for i in range(rows):
        lab = f"{sw.storage_hours[i]:.0f} h"
        yc = y0 + (rows - 1 - i + 0.5) * chh
        draw.text((x0 - tw(draw, lab, f_tick) - int(6 * s), yc - int(5 * s)), lab, fill=TEXT2, font=f_tick)
    cap = "OVERBUILD RATIO  (clean energy available / demand)"
    draw.text(((x0 + x1) / 2 - tw(draw, cap, f_tick) / 2, y1 + int(18 * s)), cap, fill=DIM, font=f_tick)
    draw.text((x0, hh + int(14 * s)), "CELL: total system LCOE [$/MWh]  /  clean-energy share", fill=TEXT,
              font=font(fs(9.5 * s, s), True))
    draw.text((x0, hh + int(29 * s)), "white outline = 95%+ clean   |   green outline = cheapest 95%+ cell",
              fill=TEXT2, font=f_tick)
    draw.text((pad + int(6 * s), y0 - int(14 * s)), "STORAGE", fill=DIM, font=font(fs(8 * s, s), True))

    if cursor_u is not None:
        j = int(round(cursor_u * (cols - 1)))
        xa = x0 + j * cw
        draw.rectangle((xa, y0, xa + cw, y1), outline=(255, 255, 255), width=max(1, int(2 * s)))

    sx0 = right_panel + pad
    sx1 = width - pad
    panel(draw, (sx0, hh + pad, sx1, height - pad // 2), s)
    cards = [
        ("LOWEST LCOE (ANY SHARE)", usd(sw.meta["min_lcoe"]) + " /MWh", CYAN),
    ]
    if sw.sweet_spot is None:
        cards.extend([
            ("95% CLEAN TARGET", "Not reached", FOSSIL),
            ("HIGHEST CLEAN SHARE", f"{sw.meta['max_clean_share']:.1f} %", SOLAR),
        ])
    else:
        cards.extend([
            ("95%+ SWEET SPOT", usd(sw.meta["sweet_lcoe"]) + " /MWh", BATT),
            ("SWEET SPOT SHARE", f"{sw.meta['sweet_share']:.1f} %", BATT),
            ("SWEET OVERBUILD", f"{sw.meta['sweet_overbuild']:.1f} x", SOLAR),
            ("SWEET STORAGE", f"{sw.meta['sweet_hours']:.0f} h", CHARGE),
        ])
    cards.append(("MAX LCOE (CLIFF)", usd(hi) + " /MWh", FOSSIL))
    _cards(draw, cards, sx0, sx1, hh + pad + int(8 * s), height - pad // 2, s)
    return img


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def simulate_preset(preset_id: str, **overrides: float | None):
    preset = PRESETS[preset_id]
    if preset.view == "frequency":
        return simulate_frequency(preset.frequency)
    if preset.view == "lcoe":
        return cached_lcoe(preset.lcoe_region)
    return run_dispatch(preset_scenario(preset_id, **overrides))


def render_preset_frame(preset_id: str, u: float | None = None, width: int = 960, height: int = 540,
                        **overrides: float | None) -> Image.Image:
    preset = PRESETS[preset_id]
    data = simulate_preset(preset_id, **overrides)
    return _render_result(preset, data, u, width, height)


def _render_result(preset: PresetSpec, data, u: float | None, width: int, height: int) -> Image.Image:
    if preset.view == "frequency":
        return render_frequency(preset, data, width, height, u)
    if preset.view == "lcoe":
        return render_lcoe(preset, data, width, height, u)
    return render_dispatch(preset, data, width, height, u)


def render_proof_sheet(out: str | Path, tile_w: int = 800, tile_h: int = 450) -> Path:
    cols, rows = 3, 2
    title_h = int(tile_h * 0.12)
    sheet = Image.new("RGB", (cols * tile_w, title_h + rows * tile_h), BG)
    draw = ImageDraw.Draw(sheet)
    f = font(int(tile_h * 0.052), True)
    title = "MEGAGRID v1.0.0  -  RENEWABLE + MEGAPACK-CLASS BATTERY GRID PHYSICS & DISPATCH SIMULATOR"
    draw.text((int(tile_w * 0.02), (title_h - int(tile_h * 0.052)) // 2 - 2), title, fill=TEXT, font=f)
    sub = "demand | clear-sky solar + clouds | Weibull wind | BESS DP dispatch | swing equation | LCOE sweep"
    fs = font(int(tile_h * 0.03))
    draw.text((cols * tile_w - tw(draw, sub, fs) - int(tile_w * 0.02), title_h // 2 - int(tile_h * 0.015)), sub,
              fill=TEXT2, font=fs)
    for k, pid in enumerate(PRESETS):
        tile = render_preset_frame(pid, width=tile_w, height=tile_h)
        r, c = divmod(k, cols)
        sheet.paste(tile, (c * tile_w, title_h + r * tile_h))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out


def _save_gif(frames: list[Image.Image], out: str | Path, fps: int) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return out


def render_demo_gif(out: str | Path, width: int = 480, height: int = 270, fps: int = 10,
                    frames_per_preset: int = 12) -> Path:
    frames: list[Image.Image] = []
    for pid in PRESETS:
        data = simulate_preset(pid)
        for k in range(frames_per_preset):
            u = k / max(frames_per_preset - 1, 1)
            frames.append(_render_result(PRESETS[pid], data, u, width, height))
    return _save_gif(frames, out, fps)


def render_animation_gif(preset_id: str, out: str | Path, frames: int = 40, width: int = 960,
                         height: int = 540, fps: int = 10, **overrides: float | None) -> Path:
    if frames < 1 or fps < 1:
        raise ValueError("Frame count and frame rate must be positive")
    data = simulate_preset(preset_id, **overrides)
    preset = PRESETS[preset_id]
    imgs = [_render_result(preset, data, k / max(frames - 1, 1), width, height) for k in range(frames)]
    return _save_gif(imgs, out, fps)
