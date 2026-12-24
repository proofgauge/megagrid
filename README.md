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

with capital recovery factor $\text{CRF} = r(1+r)^n / ((1+r)^n - 1)$. The overbuild ratio is clean energy available divided by demand. Pushing the clean share past ~95 % forces overbuild and long-duration storage, which is the visible cost cliff; the cheapest cell at or above 95 % clean is marked as the sweet spot.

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
