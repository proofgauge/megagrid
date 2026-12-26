"""Dark-mode local web studio for megagrid (standard library HTTP server)."""

from __future__ import annotations

import io
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from megagrid.physics import DispatchResult, run_dispatch
from megagrid.presets import PRESETS, preset_scenario
from megagrid.renderer import render_preset_frame

STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>megagrid studio</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #060910; color: #e8eff8; font-family: system-ui, sans-serif; }
  header { padding: 12px 20px; border-bottom: 1px solid #22304a; display: flex; gap: 12px; align-items: baseline; }
  header h1 { margin: 0; font-size: 20px; color: #56e28c; letter-spacing: 1px; }
  header span { color: #96a6be; font-size: 13px; }
  main { display: grid; grid-template-columns: 300px 1fr; gap: 16px; padding: 16px; }
  .panel { background: #0c111c; border: 1px solid #22304a; border-radius: 8px; padding: 14px; }
  .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  button { background: #121a2a; color: #c8d4e6; border: 1px solid #2a3a58; border-radius: 6px; padding: 5px 9px; cursor: pointer; font-size: 12px; }
  button.active { border-color: #56e28c; color: #56e28c; }
  label { display: block; font-size: 12px; color: #96a6be; margin: 12px 0 4px; }
  label b { float: right; color: #e8eff8; }
  input[type=range] { width: 100%; accent-color: #56e28c; }
  #vp { width: 100%; border-radius: 8px; border: 1px solid #22304a; background: #060910; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 12px; }
  .kpi { background: #0c111c; border: 1px solid #22304a; border-radius: 8px; padding: 10px; }
  .kpi div:first-child { font-size: 11px; color: #60708a; font-weight: 600; }
  .kpi div:last-child { font-size: 20px; font-weight: 700; color: #50dcff; margin-top: 4px; }

@media (max-width: 920px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  input[type=range] { box-sizing: border-box; margin-inline: 0; }
  .kpis { grid-template-columns: repeat(auto-fit, minmax(min(128px, 100%), 1fr)); }
  .kpi { overflow-wrap: anywhere; }
}
</style>
</head>
<body>
<header><h1>MEGAGRID</h1><span>renewable + Megapack-class BESS grid physics studio</span></header>
<main>
  <div class="panel">
    <div class="presets" id="presetBtns"></div>
    <label for="solar">Solar capacity <b id="solarVal"></b></label>
    <input type="range" id="solar" min="0" max="80" step="0.1">
    <label for="wind">Wind capacity <b id="windVal"></b></label>
    <input type="range" id="wind" min="0" max="80" step="0.1">
    <label for="batt">Battery power <b id="battVal"></b></label>
    <input type="range" id="batt" min="0" max="30" step="0.1">
    <label for="dur">Battery duration <b id="durVal"></b></label>
    <input type="range" id="dur" min="0.5" max="24" step="0.5">
    <label for="rte">Round-trip efficiency <b id="rteVal"></b></label>
    <input type="range" id="rte" min="60" max="100" step="1">
    <label for="u">Timeline cursor <b id="uVal"></b></label>
    <input type="range" id="u" min="0" max="100" step="1" value="100">
    <div style="margin-top:12px"><button id="playBtn">Play</button> <button id="resetBtn">Reset preset</button></div>
  </div>
  <div>
    <img id="vp" alt="megagrid render">
    <div class="kpis" id="kpis"></div>
  </div>
</main>
<script>
  const ids = ["solar", "wind", "batt", "dur", "rte", "u"];
  const els = Object.fromEntries(ids.map(i => [i, document.getElementById(i)]));
  let presets = {};
  let active = "california-duck";
  let timer = null;

  function gw(v, peak) { return (peak < 5 ? Number(v).toFixed(2) : Number(v).toFixed(1)) + " GW"; }

  function labels() {
    const p = presets[active] || {};
    const peak = p.peak || 26;
    document.getElementById("solarVal").textContent = gw(els.solar.value, peak);
    document.getElementById("windVal").textContent = gw(els.wind.value, peak);
    document.getElementById("battVal").textContent = gw(els.batt.value, peak);
    document.getElementById("durVal").textContent = Number(els.dur.value).toFixed(1) + " h";
    document.getElementById("rteVal").textContent = els.rte.value + " %";
    document.getElementById("uVal").textContent = els.u.value + " %";
  }

  function query() {
    return new URLSearchParams({
      preset: active, solar: els.solar.value, wind: els.wind.value, battery: els.batt.value,
      duration: els.dur.value, rte: els.rte.value, u: (Number(els.u.value) / 100).toFixed(3),
    });
  }

  function kpi(name, value) {
    return '<div class="kpi"><div>' + name + '</div><div>' + value + '</div></div>';
  }

  async function refresh(reloadImage = true) {
    labels();
    const q = query();
    if (reloadImage) document.getElementById("vp").src = "/api/render.png?" + q.toString();
    const d = await (await fetch("/api/simulate?" + q.toString())).json();
    const m = d.metrics || {};
    let html = "";
    if (d.view === "frequency") {
      html = kpi("NADIR NO BESS", m.nadir_no_battery_hz.toFixed(2) + " Hz") + kpi("NADIR WITH BESS", m.nadir_battery_hz.toFixed(2) + " Hz")
        + kpi("RoCoF AT TRIP", m.rocof_no_battery_hz_s.toFixed(2) + " Hz/s") + kpi("BESS PEAK", (m.battery_peak_gw * 1000).toFixed(0) + " MW");
    } else if (d.view === "lcoe") {
      html = kpi("LOWEST LCOE", "$" + m.min_lcoe.toFixed(0) + "/MWh");
      html += m.target_met
        ? kpi("95%+ SWEET SPOT", "$" + m.sweet_lcoe.toFixed(0) + "/MWh")
          + kpi("SWEET OVERBUILD", m.sweet_overbuild.toFixed(1) + "x") + kpi("SWEET STORAGE", m.sweet_hours.toFixed(0) + " h")
        : kpi("95% CLEAN TARGET", "Not reached") + kpi("HIGHEST CLEAN SHARE", m.max_clean_share.toFixed(1) + "%");
    } else {
      html = kpi("CLEAN SHARE", m.clean_share_pct.toFixed(1) + " %") + kpi("PEAK SHAVED", m.peak_shave_gw.toFixed(2) + " GW")
        + kpi("CURTAILMENT", m.curtailment_pct.toFixed(1) + " %") + kpi("CO2 AVOIDED", m.co2_avoided_t_per_day.toFixed(0) + " t/day")
        + kpi("GAS DISPLACED", m.fossil_displaced_gwh.toFixed(1) + " GWh") + kpi("UNSERVED", m.unserved_gwh.toFixed(2) + " GWh")
        + kpi("SOC MIN", m.soc_min_pct.toFixed(1) + " %") + kpi("BATT. LOSSES", m.battery_losses_gwh.toFixed(2) + " GWh");
    }
    document.getElementById("kpis").innerHTML = html;
  }

  function loadPreset(id) {
    active = id;
    const p = presets[id];
    const peak = p.peak || 26;
    const scale = peak < 5 ? 6 : 1.6;
    els.solar.max = Math.max(10, (p.solar || 10) * scale + 5);
    els.wind.max = Math.max(10, (p.wind || 10) * scale + 5);
    els.batt.max = Math.max(2, (p.battery || 5) * 3);
    els.solar.value = p.solar || 0;
    els.wind.value = p.wind || 0;
    els.batt.value = p.battery || 0;
    els.dur.value = p.duration || 4;
    els.rte.value = Math.round((p.rte || 0.88) * 100);
    document.querySelectorAll("#presetBtns button").forEach(b => b.classList.toggle("active", b.dataset.id === id));
    refresh();
  }

  async function init() {
    presets = (await (await fetch("/api/presets")).json()).presets;
    const box = document.getElementById("presetBtns");
    for (const id of Object.keys(presets)) {
      const b = document.createElement("button");
      b.textContent = id;
      b.dataset.id = id;
      b.onclick = () => loadPreset(id);
      box.appendChild(b);
    }
    ids.forEach(i => els[i].oninput = () => refresh(true));
    document.getElementById("resetBtn").onclick = () => loadPreset(active);
    document.getElementById("playBtn").onclick = () => {
      if (timer) { clearInterval(timer); timer = null; return; }
      timer = setInterval(() => { els.u.value = (Number(els.u.value) + 2) % 101; refresh(); }, 200);
    };
    loadPreset(active);
  }
  init();
</script>
</body>
</html>
"""


def _float(qs: dict[str, list[str]], key: str) -> float | None:
    vals = qs.get(key)
    if not vals or vals[0] == "":
        return None
    return float(vals[0])


def _overrides(qs: dict[str, list[str]]) -> dict[str, float | None]:
    rte = _float(qs, "rte")
    if rte is not None and rte > 1.0:
        rte /= 100.0
    return {
        "solar_gw": _float(qs, "solar"),
        "wind_gw": _float(qs, "wind"),
        "battery_gw": _float(qs, "battery"),
        "duration_h": _float(qs, "duration"),
        "round_trip_eff": rte,
    }


def _preset_id(qs: dict[str, list[str]]) -> str:
    pid = qs.get("preset", ["california-duck"])[0]
    return pid if pid in PRESETS else "california-duck"


def preset_catalog() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    for pid, p in PRESETS.items():
        sc = p.scenario or PRESETS["california-duck"].scenario
        assert sc is not None
        out[pid] = {
            "title": p.title,
            "view": p.view,
            "peak": sc.peak_demand_gw,
            "solar": sc.solar_gw,
            "wind": sc.wind_gw,
            "battery": sc.battery.power_gw,
            "duration": sc.battery.duration_h,
            "rte": sc.battery.round_trip_eff,
        }
    return out


def simulate_for_studio(qs: dict[str, list[str]]) -> dict[str, object]:
    pid = _preset_id(qs)
    preset = PRESETS[pid]
    if preset.view == "dispatch":
        res = run_dispatch(preset_scenario(pid, **_overrides(qs)))
        assert isinstance(res, DispatchResult)
        from megagrid.cli import result_to_dict

        d = result_to_dict(res)
    else:
        from megagrid.cli import result_to_dict
        from megagrid.renderer import simulate_preset

        data = simulate_preset(pid)
        d = result_to_dict(data)
        if preset.view == "lcoe":
            d["metrics"] = d["meta"]
    d["view"] = preset.view
    d["preset"] = pid
    return d


def make_handler() -> type[BaseHTTPRequestHandler]:
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send(self, raw: bytes, ctype: str) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            try:
                self._respond()
            except ValueError as exc:
                self.send_error(HTTPStatus.BAD_REQUEST, str(exc))

        def _respond(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/presets":
                self._send(json.dumps({"presets": preset_catalog()}).encode(), "application/json")
                return
            if parsed.path == "/api/simulate":
                self._send(json.dumps(simulate_for_studio(qs)).encode(), "application/json")
                return
            if parsed.path == "/api/render.png":
                pid = _preset_id(qs)
                u = _float(qs, "u")
                ov = _overrides(qs) if PRESETS[pid].view == "dispatch" else {}
                img = render_preset_frame(pid, u=u, width=960, height=540, **ov)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                self._send(buf.getvalue(), "image/png")
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return StudioHandler


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"megagrid studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["STUDIO_HTML", "make_handler", "run_studio"]
