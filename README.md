# megagrid

Utility-scale renewable + Megapack-class battery energy storage (BESS) **grid physics & dispatch simulator**. CPU-only (NumPy + Pillow), deterministic, and built as a control-room telemetry view of how storage flattens the duck curve, rides through cloudy days, catches a generator trip, and where the cost cliff of deep decarbonisation sits.

![megagrid demo](docs/demo.gif)

## Six Studio Presets

![megagrid proof sheet](docs/proof-sheet.png)

| Preset | Grid | What It Demonstrates |
| :--- | :--- | :--- |
| `california-duck` | CAISO, spring | Classic solar duck: 4 h Megapack fleet absorbs the midday belly and discharges across the 17:00-21:00 evening ramp |
| `texas-ercot-wind` | ERCOT, summer | Wind + solar summer peak with daily 2 h battery arbitrage and peaker displacement |
| `tokyo-summer-peak` | TEPCO area, 50 Hz | Dense urban cooling peak shaved by offshore wind + solar + urban BESS |
| `island-100pct` | Island microgrid | 72 h including an overcast day, 100 % renewable with zero fossil backup |
| `frequency-trip` | 50 Hz system | 1.2 GW thermal trip: 50.00 -> 49.44 Hz governor-only nadir, rescued by synthetic battery inertia + FFR |
| `lcoe-cliff` | CAISO mix | 2D sweep of overbuild ratio x storage hours (2/4/8/12/24 h): system LCOE and clean-energy share |

## First-Principles Models

### 1. Regional profiles
* **Demand**: stylised hourly regional shapes (spring duck, ERCOT summer afternoon peak, Tokyo cooling peak, island evening peak) with smooth AR(1) day-to-day variation, 15-minute steps.
* **Solar**: clear-sky output from the solar elevation, attenuated by cloud cover with a Kasten-Czeplak-style law

$$P_{\text{PV}} = P_{\text{AC}} \cdot \left[\cos\!\left(\pi \frac{h - h_{\text{noon}}}{L_{\text{day}}}\right)\right]_+^{1.15} \cdot \left(1 - 0.75\,c^{3.4}\right) \cdot 0.92$$

* **Wind**: diurnal mean speed with log-normal AR(1) gusts (variance scaled by the Weibull shape $k$), passed through the turbine power curve: cubic ramp between cut-in 3 m/s and rated 12 m/s, cut-out 25 m/s.

### 2. Megapack-class BESS
Energy $E_{\text{nom}} = P_{\text{rated}} \cdot d$, one-way efficiency $\eta = \sqrt{\eta_{\text{rt}}}$ (so $\eta_{\text{rt}} \approx 0.88$), operating window $SOC \in [5\%, 95\%]$, and C-rate limit $|P| \le E_{\text{nom}} / d$:

$$E_{t+1} = E_t + \eta\, P^{\text{ch}}_t \Delta t - \frac{P^{\text{dis}}_t}{\eta} \Delta t$$

### 3. Optimal dispatch (peak shaving + curtailment capture)
The fleet schedule is solved by dynamic programming over a discretised state of charge, with a continuous forward rollout. The lexicographic objective is: (1) minimise unserved energy, (2) minimise the peak residual net load (peak shaving), (3) minimise fossil energy (capturing otherwise-curtailed surplus and arbitrage), (4) prefer storing surplus. Every step satisfies the power balance

$$P_{\text{solar}} + P_{\text{wind}} + P_{\text{firm}} + P^{\text{dis}} + P_{\text{fossil}} + P_{\text{unserved}} = P_{\text{demand}} + P^{\text{ch}} + P_{\text{curt}}$$

Reported telemetry: clean-energy share, curtailment % (with and without storage), gas displaced, CO₂ avoided (t/day, from the regional marginal fossil intensity), peak shaved, and 3-hour net-load ramp.

### 4. Grid frequency response (swing equation)
For a system of inertia constant $H$ and base $S$, after a generator trip $\Delta P$:

$$\frac{2HS}{f_0}\frac{df}{dt} = -\Delta P + P_{\text{gov}}(t) + P_{\text{BESS}}(t) - D\,S\,\frac{f - f_0}{f_0}$$

Governors provide droop primary response through a first-order lag. The battery inverter adds synthetic inertia and fast frequency response after its latency:

$$P_{\text{BESS}} = \operatorname{clip}\!\left(-2 H_{\text{virt}} P_{\text{rated}} \frac{1}{f_0}\frac{df}{dt} - \frac{P_{\text{rated}}}{R_{\text{FFR}} f_0}\left(\Delta f + f_{\text{db}}\right),\, \pm P_{\text{rated}}\right)$$

### 5. LCOE & storage-hours trade-off
$$\text{LCOE} = \frac{C^{\text{ann}}_{\text{solar+wind}} + C^{\text{ann}}_{\text{BESS}} + C_{\text{gas capacity}} + C_{\text{fuel}} + C_{\text{firm clean}}}{E_{\text{served}}}$$

The capital recovery factor is $r/[1-(1+r)^{-n}]$ and tends to $1/n$ at zero discount.
The overbuild ratio counts total available clean energy divided by demand. Must-run clean
generation sets a floor on that ratio. A zero-hour row excludes both storage power and energy
costs. The cheapest tested cell reaching 95% clean is highlighted only if the target is met.

The cost sweep repeats a synthetic group of days for annualization. The battery ends each
cycle with exactly its starting energy, so each repetition pays for its own charging losses.
The hourly solver charges only from clean surplus and discharges only into deficits. It
bisects the feasible fossil peak, then uses spare energy to reduce fossil generation while
holding enough for later peaks. The Python `levels` argument limits bisection iterations.
The standalone dispatch presets still simulate a finite period from a specified initial
charge and can draw down that inventory.

### Audit individual dispatch intervals

```bash
megagrid simulate --preset california-duck --duration 0 --series --json > baseline.json
megagrid simulate --preset california-duck --duration 4 --series --json > storage.json
```

A zero duration or zero battery rating disables storage. Invalid fleet sizes
and efficiencies are rejected. GIF and PNG renders both use the requested
fleet. The GIF computes dispatch once and reuses it as the cursor moves.

In the optional `series` object, `t_h` gives interval starts and `soc` gives
the stored fraction at interval ends. Multiply each power series by
`scenario.dt_h` before summing to obtain GWh. Check the energy balance above
for each interval. The `max_ramp_gw_per_h` and `max_ramp_after_gw_per_h`
metrics give the largest positive change over three hours divided by three,
with linear interpolation between samples. A 6 GW rise in three hours
therefore reports 2 GW/h. A falling-only series has zero upward ramp.

### Reproduce a storage accounting check

```bash
megagrid simulate --preset lcoe-cliff --overbuild 0 --firm-clean-gw 0 --storage-hours 0 24 --json
megagrid simulate --preset lcoe-cliff --overbuild 0.8 1.2 1.6 --wind-to-solar 0 --storage-hours 0 4 12
```

The first case has no clean supply. Both rows must report 0% clean, `target_met` is false
and the `sweet_*` values are null. The second case removes wind and retains the default
must-run clean supply. Each JSON matrix uses storage durations as rows and overbuild
ratios as columns. The cost unit is USD/MWh. Clean share and curtailment use percentages.

The default illustrative sweep selects 12 h and 1.4× overbuild at about $102.05/MWh
and 96.1% clean. This is a comparison across a finite set of synthetic scenarios. It omits
multi-year weather variability, transmission constraints and storage degradation.

## Quick Start

```bash
pip install -e ".[dev]"

megagrid list
megagrid simulate --preset california-duck
megagrid simulate --preset texas-ercot-wind --battery 12 --duration 4 --rte 90 --json

megagrid render --preset island-100pct --out island.png
megagrid render --preset frequency-trip --frames 40 --out trip.gif

megagrid sheet --out docs/proof-sheet.png
megagrid demo --out docs/demo.gif

megagrid studio --port 8765
```

## Interactive Studio

`megagrid studio` serves a zero-dependency dark-mode web UI with preset buttons and live sliders for **Solar GW**, **Wind GW**, **Battery GW**, **Battery Duration (hours)**, **Round-Trip Efficiency (%)** and a timeline cursor with play/pause, plus KPI cards (clean share, peak shaved, curtailment, CO₂ avoided, gas displaced, SOC minimum).

## Grid Engineering Notes

* 4-hour lithium-ion fleets are sized for the evening ramp; beyond ~90-95 % clean share the marginal value shifts to 8-24 h durations and overbuild, which is why the LCOE surface bends upward at high clean shares.
* Round-trip losses mean storage only reduces fossil burn when it moves low-marginal-cost (often otherwise curtailed) energy; pure fossil-to-fossil arbitrage mainly reduces capacity (peaker) needs.
* Inverter-based synthetic inertia responds in ~100 ms, far faster than thermal governors (seconds), which is what arrests the nadir after a large trip.
* All regional profiles are stylised teaching models, not market data.

## Development & Verification

```bash
ruff check .
pytest
```

## License

MIT - see [LICENSE](LICENSE).

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `megagrid studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

## Replacing a PNG

Use `.png` for a still frame or proof sheet and `.gif` for the animated
demo. With `render`, a `.gif` filename selects an animation. The CLI checks the extension before rendering.

```sh
megagrid render --out figures/frame.png
megagrid sheet --out figures/sheet.png
```

Choose a writable folder with room for a second copy. The exporter checks
the destination before rendering, writes a temporary PNG alongside it and
verifies the format, dimensions and PNG structure before replacement. A
failed or interrupted encode leaves the previous file intact. Choose a
regular file without symbolic or hard links. Avoid concurrent writers.
The final file check cannot prevent every race or protect against power loss.

Run `python -m pytest -q tests/test_png_output.py` to check interrupted
writes, links, output names and the pixels in a successful replacement.

## GIF timing and export

Use `demo --fps 24` for a 24 fps timeline. The default is 10 fps. Accepted rates
are integers from 1 to 100. GIF stores time in 10 ms units. Rounding each frame
boundary keeps the cumulative error within 5 ms. For example, six frames at
24 fps take 250 ms. Identical frames may merge. Some viewers impose a longer
minimum delay, especially above 50 fps.

The encoder writes a temporary GIF alongside the destination, then replaces
the target once encoding succeeds. Use a regular file, allow room for the new
GIF and avoid concurrent writers. The frames are still held in memory.

Run `python -m pytest -q tests/test_gif_output.py` for the export checks.
