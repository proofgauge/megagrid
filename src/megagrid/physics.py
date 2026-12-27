"""Grid physics core for megagrid.

Everything is in GW (power), GWh (energy) and hours unless stated otherwise.
The modules cover:

* synthetic multi-day regional profiles (demand, clear-sky solar with cloud
  cover, Weibull/diurnal wind),
* a Megapack-class battery energy storage system (BESS) with round-trip
  efficiency, state-of-charge window and C-rate limit,
* a peak-shaving + curtailment-capture dispatch solved by bisection on the
  flat net-load band (a classic "water-filling" / "valley-filling" target),
* the synchronous-grid swing equation with governor primary response and
  inverter-based synthetic inertia + fast frequency response,
* a total-system LCOE sweep over renewable overbuild ratio and storage
  duration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np


# --------------------------------------------------------------------------- #
# Declarative tables
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BatterySpec:
    """Megapack-class BESS. Duration = energy / power, C-rate limit = 1 / duration."""

    power_gw: float
    duration_h: float = 4.0
    round_trip_eff: float = 0.88
    soc_min: float = 0.05
    soc_max: float = 0.95
    soc_init: float = 0.50

    def __post_init__(self) -> None:
        if not (0 <= self.power_gw < math.inf and 0 <= self.duration_h < math.inf
                and math.isfinite(self.energy_gwh)):
            raise ValueError("Battery power and duration must be finite and nonnegative")
        if not 0 < self.round_trip_eff <= 1:
            raise ValueError("Round-trip efficiency must be in (0, 1]")
        if not (0 <= self.soc_min < self.soc_max <= 1 and self.soc_min <= self.soc_init <= self.soc_max):
            raise ValueError("Initial state of charge must be within the usable battery window")

    @property
    def energy_gwh(self) -> float:
        return self.power_gw * self.duration_h

    @property
    def one_way_eff(self) -> float:
        return math.sqrt(self.round_trip_eff)

    @property
    def c_rate_limit(self) -> float:
        return 1.0 / self.duration_h if self.duration_h > 0 else 1.0

    @property
    def max_power_gw(self) -> float:
        # |P| <= C_rate * E_nom, which equals the inverter rating by construction.
        return min(self.power_gw, self.c_rate_limit * self.energy_gwh)


@dataclass(frozen=True)
class RegionSpec:
    """A regional grid archetype with stylized but realistic daily shapes."""

    id: str
    name: str
    freq_hz: float
    demand_shape: tuple[float, ...]  # 24 hourly values, normalized later
    solar_peak_hour: float
    day_length_h: float
    wind_mean_ms: float
    wind_weibull_k: float
    wind_peak_hour: float  # hour of diurnal wind maximum
    wind_diurnal_amp: float
    cloud_by_day: tuple[float, ...]  # mean cloud fraction per day
    co2_t_per_mwh: float  # marginal fossil fleet intensity
    note: str


def _shape(*v: float) -> tuple[float, ...]:
    assert len(v) == 24
    return v


REGIONS: dict[str, RegionSpec] = {
    "caiso": RegionSpec(
        id="caiso",
        name="California (CAISO, spring)",
        freq_hz=60.0,
        demand_shape=_shape(
            0.70, 0.67, 0.65, 0.64, 0.65, 0.68, 0.74, 0.80, 0.80, 0.78, 0.76, 0.75,
            0.74, 0.74, 0.75, 0.78, 0.83, 0.90, 0.97, 1.00, 0.97, 0.91, 0.83, 0.76,
        ),
        solar_peak_hour=12.5,
        day_length_h=12.6,
        wind_mean_ms=6.8,
        wind_weibull_k=2.0,
        wind_peak_hour=18.0,
        wind_diurnal_amp=0.18,
        cloud_by_day=(0.10, 0.18, 0.08),
        co2_t_per_mwh=0.43,
        note="Spring shoulder: mild demand, strong solar -> the classic duck.",
    ),
    "ercot": RegionSpec(
        id="ercot",
        name="Texas (ERCOT, summer)",
        freq_hz=60.0,
        demand_shape=_shape(
            0.72, 0.69, 0.67, 0.66, 0.66, 0.68, 0.71, 0.74, 0.77, 0.81, 0.85, 0.89,
            0.92, 0.95, 0.98, 1.00, 1.00, 0.99, 0.97, 0.94, 0.90, 0.85, 0.80, 0.76,
        ),
        solar_peak_hour=13.4,
        day_length_h=14.0,
        wind_mean_ms=8.2,
        wind_weibull_k=2.2,
        wind_peak_hour=1.0,
        wind_diurnal_amp=0.28,
        cloud_by_day=(0.12, 0.22, 0.10),
        co2_t_per_mwh=0.45,
        note="Summer afternoon cooling peak; West-Texas wind peaks overnight.",
    ),
    "tokyo": RegionSpec(
        id="tokyo",
        name="Tokyo (TEPCO area, summer)",
        freq_hz=50.0,
        demand_shape=_shape(
            0.66, 0.63, 0.61, 0.60, 0.60, 0.62, 0.68, 0.76, 0.84, 0.90, 0.94, 0.96,
            0.93, 0.97, 1.00, 0.99, 0.96, 0.93, 0.91, 0.89, 0.85, 0.80, 0.74, 0.69,
        ),
        solar_peak_hour=11.7,
        day_length_h=14.4,
        wind_mean_ms=7.6,
        wind_weibull_k=2.1,
        wind_peak_hour=15.0,
        wind_diurnal_amp=0.15,
        cloud_by_day=(0.20, 0.35, 0.15),
        co2_t_per_mwh=0.45,
        note="Dense urban cooling peak 13:00-15:00 on the 50 Hz eastern grid.",
    ),
    "island": RegionSpec(
        id="island",
        name="Island microgrid (72 h, incl. cloudy day)",
        freq_hz=60.0,
        demand_shape=_shape(
            0.64, 0.61, 0.59, 0.58, 0.59, 0.63, 0.70, 0.76, 0.77, 0.76, 0.75, 0.74,
            0.74, 0.75, 0.77, 0.80, 0.85, 0.92, 0.98, 1.00, 0.96, 0.88, 0.78, 0.70,
        ),
        solar_peak_hour=12.4,
        day_length_h=12.2,
        wind_mean_ms=8.6,
        wind_weibull_k=2.4,
        wind_peak_hour=14.0,
        wind_diurnal_amp=0.20,
        cloud_by_day=(0.12, 0.80, 0.22),
        co2_t_per_mwh=0.62,
        note="Isolated system, diesel baseline; day 2 is heavily overcast.",
    ),
}


@dataclass(frozen=True)
class GridScenario:
    region_id: str
    days: int
    peak_demand_gw: float
    solar_gw: float
    wind_gw: float
    firm_clean_gw: float  # nuclear / hydro / geothermal must-run
    battery: BatterySpec
    dt_h: float = 0.25
    seed: int = 7
    fossil_allowed: bool = True
    daily_cycles: bool = False  # optimise each day separately (daily arbitrage)
    steps_per_day: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if not isinstance(self.days, int) or self.days < 1 or not 0 < self.dt_h <= 24:
            raise ValueError("Use positive whole days and a positive time step up to 24 hours")
        steps = 24 / self.dt_h
        if not math.isfinite(steps) or not math.isclose(steps, round(steps), rel_tol=1e-12):
            raise ValueError("The time step must divide 24 hours")
        if not all(0 <= v < math.inf for v in (
            self.peak_demand_gw, self.solar_gw, self.wind_gw, self.firm_clean_gw
        )):
            raise ValueError("Demand and capacities must be finite and nonnegative")
        object.__setattr__(self, "steps_per_day", round(steps))


# --------------------------------------------------------------------------- #
# Profiles
# --------------------------------------------------------------------------- #
def _interp_hourly(shape: tuple[float, ...], hours: np.ndarray) -> np.ndarray:
    xp = np.arange(25, dtype=float)
    fp = np.array(shape + (shape[0],), dtype=float)
    return np.interp(np.mod(hours, 24.0), xp, fp)


def _smooth_noise(rng: np.random.Generator, n: int, corr_steps: float) -> np.ndarray:
    """AR(1) noise normalized to unit standard deviation."""
    a = math.exp(-1.0 / max(corr_steps, 1e-6))
    x = np.zeros(n)
    eps = rng.standard_normal(n)
    for i in range(1, n):
        x[i] = a * x[i - 1] + math.sqrt(1 - a * a) * eps[i]
    s = x.std()
    return x / s if s > 0 else x


def clear_sky_solar(hours: np.ndarray, peak_hour: float, day_length_h: float) -> np.ndarray:
    """Clear-sky PV output shape: sin of the solar elevation, clipped at night."""
    if not 0 < day_length_h <= 24 or not math.isfinite(peak_hour):
        raise ValueError("Use a finite solar noon and a day length in (0, 24]")
    # Distance to the nearest solar noon on a 24 h clock. Restrict the
    # cosine to one daylight lobe even during short winter days.
    offset = (np.asarray(hours, dtype=float) - peak_hour + 12) % 24 - 12
    daylight = np.abs(offset) < day_length_h / 2
    phase = np.where(daylight, offset, 0) / day_length_h
    return np.where(daylight, np.cos(np.pi * phase), 0.0) ** 1.15


def wind_power_curve(v: np.ndarray, cut_in: float = 3.0, rated: float = 12.0, cut_out: float = 25.0) -> np.ndarray:
    """Normalized turbine power curve: cubic ramp between cut-in and rated."""
    if not 0 <= cut_in < rated < cut_out < math.inf:
        raise ValueError("Use ordered finite wind cut-in, rated and cut-out speeds")
    v = np.asarray(v, dtype=float)
    cf = np.zeros_like(v)
    ramp = (v >= cut_in) & (v < rated)
    cf[ramp] = ((v[ramp] - cut_in) / (rated - cut_in)) ** 3
    cf[(v >= rated) & (v < cut_out)] = 1.0
    return cf


@dataclass
class Profiles:
    t_h: np.ndarray
    demand_gw: np.ndarray
    solar_gw: np.ndarray
    wind_gw: np.ndarray
    firm_gw: np.ndarray
    cloud: np.ndarray
    wind_speed_ms: np.ndarray


def build_profiles(sc: GridScenario) -> Profiles:
    region = REGIONS[sc.region_id]
    n = sc.days * sc.steps_per_day
    t = np.arange(n) * sc.dt_h
    hours = np.mod(t, 24.0)
    rng = np.random.default_rng(sc.seed)

    demand = sc.peak_demand_gw * _interp_hourly(region.demand_shape, hours + 0.5 * sc.dt_h)
    demand *= 1.0 + 0.012 * _smooth_noise(rng, n, 8 / sc.dt_h)

    # Cloud cover: per-day mean plus correlated fluctuations, clipped to [0, 0.97].
    day_idx = np.minimum((t // 24).astype(int), len(region.cloud_by_day) - 1)
    base_cloud = np.array(region.cloud_by_day)[day_idx]
    cloud = np.clip(base_cloud + 0.12 * _smooth_noise(rng, n, 2.0 / sc.dt_h), 0.0, 0.97)
    # Kasten-Czeplak style attenuation: transmittance falls with cloud fraction^3.4
    transmittance = 1.0 - 0.75 * cloud**3.4
    cs = clear_sky_solar(hours + 0.5 * sc.dt_h, region.solar_peak_hour, region.day_length_h)
    solar = sc.solar_gw * np.clip(cs * transmittance * 0.92, 0.0, 1.0)  # 0.92 inverter/soiling factor

    # Wind: diurnal mean speed, AR(1) gusts; Weibull k shapes variability amplitude.
    diurnal = 1.0 + region.wind_diurnal_amp * np.cos(2 * np.pi * (hours - region.wind_peak_hour) / 24.0)
    gust = _smooth_noise(rng, n, 3.0 / sc.dt_h)
    # Aggregate (farm-diversified) wind: gust variance shrinks with Weibull k.
    cv = 0.30 / region.wind_weibull_k * 2.0
    v = np.clip(region.wind_mean_ms * diurnal * np.exp(cv * gust - 0.5 * cv * cv), 0.0, None)
    wind = sc.wind_gw * wind_power_curve(v)

    firm = np.full(n, sc.firm_clean_gw)
    return Profiles(t, demand, solar, wind, firm, cloud, v)


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
@dataclass
class DispatchResult:
    scenario: GridScenario
    profiles: Profiles
    charge_gw: np.ndarray  # power drawn from the grid by the battery
    discharge_gw: np.ndarray  # power delivered to the grid by the battery
    soc: np.ndarray  # state of charge at end of step, fraction of E_nom
    fossil_gw: np.ndarray
    curtail_gw: np.ndarray
    unserved_gw: np.ndarray
    net_load_gw: np.ndarray  # demand - solar - wind - firm (before storage)
    net_after_gw: np.ndarray  # after storage (fossil + unserved - surplus export)
    metrics: dict[str, float]


def _simulate_band(
    demand: np.ndarray,
    clean: np.ndarray,
    batt: BatterySpec,
    dt: float,
    floor: float,
    ceil: float,
    fossil_allowed: bool,
) -> tuple[np.ndarray, ...]:
    """Chronological band dispatch.

    * net load below ``floor``  -> charge (valley filling / surplus capture)
    * net load above ``ceil``   -> discharge (peak shaving)
    * surplus inside the band   -> opportunistic curtailment capture
    * deficit inside the band   -> fossil (or battery if no fossil exists)
    """
    n = len(demand)
    e_nom = batt.energy_gwh
    eta = batt.one_way_eff
    pmax = batt.max_power_gw
    e = batt.soc_init * e_nom
    e_lo, e_hi = batt.soc_min * e_nom, batt.soc_max * e_nom
    ch = np.zeros(n)
    dis = np.zeros(n)
    soc = np.zeros(n)
    fossil = np.zeros(n)
    curt = np.zeros(n)
    uns = np.zeros(n)
    for i in range(n):
        nl = demand[i] - clean[i]
        c = d = 0.0
        if pmax > 0 and e_nom > 0:
            room = max(0.0, (e_hi - e) / (eta * dt))
            avail = max(0.0, (e - e_lo) * eta / dt)
            if nl < floor:
                c = min(floor - nl, pmax, room)
            elif nl > ceil:
                d = min(nl - ceil, pmax, avail)
            elif nl < 0.0:
                c = min(-nl, pmax, room)
        rest = nl + c - d
        if rest < 0.0:
            # leftover surplus: capture if the battery still has room
            if pmax > 0 and e_nom > 0:
                room = max(0.0, (e_hi - e - c * eta * dt) / (eta * dt))
                extra = min(-rest, pmax - c, room)
                c += extra
                rest += extra
            curt[i] = -rest
        elif rest > 0.0:
            if fossil_allowed:
                fossil[i] = rest
            else:
                if pmax > 0 and e_nom > 0:
                    avail = max(0.0, (e - e_lo - d / eta * dt) * eta / dt)
                    extra = min(rest, pmax - d, avail)
                    d += extra
                    rest -= extra
                uns[i] = rest
        e += (c * eta - d / eta) * dt
        ch[i], dis[i] = c, d
        soc[i] = e / e_nom if e_nom > 0 else 0.0
    return ch, dis, soc, fossil, curt, uns


def optimize_dispatch(
    demand: np.ndarray,
    clean: np.ndarray,
    batt: BatterySpec,
    dt: float,
    fossil_allowed: bool = True,
    levels: int = 121,
) -> tuple[np.ndarray, ...]:
    """Dynamic-programming optimal dispatch of a single BESS fleet.

    The lexicographic objective is
      1. minimise unserved energy (only matters without fossil backup),
      2. minimise the peak residual fossil / net load (peak shaving),
      3. minimise fossil energy (curtailment capture & arbitrage),
      4. prefer storing surplus over curtailing it.
    Charging and discharging are mutually exclusive; conversion losses use the
    one-way efficiency sqrt(eta_rt); power is limited by the inverter rating and
    the C-rate; stored energy stays inside [soc_min, soc_max] * E_nom.
    """
    n = len(demand)
    e_nom = batt.energy_gwh
    pmax = batt.max_power_gw
    if pmax <= 0 or e_nom <= 0:
        return _simulate_band(demand, clean, batt, dt, -1e9, 1e9, fossil_allowed)
    eta = batt.one_way_eff
    e_lo, e_hi = batt.soc_min * e_nom, batt.soc_max * e_nom
    grid = np.linspace(e_lo, e_hi, levels)
    step = grid[1] - grid[0]
    nl = demand - clean
    deficit = np.clip(nl, 0.0, None)
    surplus = np.clip(-nl, 0.0, None)
    d_max_e = pmax * dt / eta  # stored energy removed by full-power discharge
    c_max_e = pmax * dt * eta  # stored energy added by full-power charge
    k_dn = min(levels - 1, int(math.ceil(d_max_e / step)) + 1)
    k_up = min(levels - 1, int(math.ceil(c_max_e / step)) + 1)

    # J[j]: optimal cost-to-go from energy grid[j]; terminal cost 0 (finite horizon)
    J_u = np.zeros(levels)
    J_p = np.zeros(levels)
    J_f = np.zeros(levels)
    J_c = np.zeros(levels)
    pol = np.zeros((n, levels), dtype=np.int32)  # next energy index
    N_u = np.zeros((n, levels))
    N_p = np.zeros((n, levels))
    N_f = np.zeros((n, levels))
    N_c = np.zeros((n, levels))

    idx = np.arange(levels)
    for i in range(n - 1, -1, -1):
        best = np.full((4, levels), np.inf)
        best_next = idx.copy()

        def consider(nxt: np.ndarray, valid: np.ndarray, u, pk, fe, cu, src: np.ndarray, *,
                     J_u=J_u, J_p=J_p, J_f=J_f, J_c=J_c, best=best, best_next=best_next) -> None:
            tu = u + J_u[nxt]
            tp = np.maximum(pk, J_p[nxt])
            tf = fe + J_f[nxt]
            tc = cu + J_c[nxt]
            cur = best
            better = valid & (
                (tu < cur[0] - 1e-9)
                | ((np.abs(tu - cur[0]) <= 1e-9) & (tp < cur[1] - 1e-9))
                | ((np.abs(tu - cur[0]) <= 1e-9) & (np.abs(tp - cur[1]) <= 1e-9) & (tf < cur[2] - 1e-9))
                | (
                    (np.abs(tu - cur[0]) <= 1e-9)
                    & (np.abs(tp - cur[1]) <= 1e-9)
                    & (np.abs(tf - cur[2]) <= 1e-9)
                    & (tc < cur[3] - 1e-9)
                )
            )
            cur[0][better] = tu[better]
            cur[1][better] = tp[better]
            cur[2][better] = tf[better]
            cur[3][better] = tc[better]
            best_next[better] = nxt[better]

        # idle
        u0 = deficit[i] * dt if not fossil_allowed else 0.0
        f0 = deficit[i] * dt if fossil_allowed else 0.0
        consider(idx, np.ones(levels, bool), np.full(levels, u0), np.full(levels, deficit[i]),
                 np.full(levels, f0), np.full(levels, surplus[i] * dt), idx)
        # discharge: next = j - k, k>=1, limited by power
        for k in range(1, k_dn + 1):
            nxt = idx - k
            valid = nxt >= 0
            nxt_c = np.clip(nxt, 0, None)
            de = k * step
            if de > d_max_e + 1e-12:
                # partial: cap at power limit -> skip, handled by interpolation below
                break
            d_grid = de * eta / dt
            rest = nl[i] - d_grid
            u = max(rest, 0.0) * dt if not fossil_allowed else 0.0
            fe = max(rest, 0.0) * dt if fossil_allowed else 0.0
            pk = max(rest, 0.0) if fossil_allowed else max(rest, 0.0)
            cu = max(-rest, 0.0) * dt
            consider(nxt_c, valid, np.full(levels, u), np.full(levels, pk), np.full(levels, fe),
                     np.full(levels, cu), idx)
        # exact power-limited discharge and empty-limited discharge via interpolation
        for k in range(0, k_up + 1):
            nxt = idx + k
            valid = nxt < levels
            nxt_c = np.clip(nxt, None, levels - 1)
            ce = k * step
            if ce > c_max_e + 1e-12:
                break
            c_grid = ce / eta / dt
            rest = nl[i] + c_grid
            u = max(rest, 0.0) * dt if not fossil_allowed else 0.0
            fe = max(rest, 0.0) * dt if fossil_allowed else 0.0
            pk = max(rest, 0.0)
            cu = max(-rest, 0.0) * dt
            consider(nxt_c, valid, np.full(levels, u), np.full(levels, pk), np.full(levels, fe),
                     np.full(levels, cu), idx)
        J_u, J_p, J_f, J_c = best
        pol[i] = best_next
        N_u[i], N_p[i], N_f[i], N_c[i] = best

    def value_after(e_next: float, i: int) -> tuple[float, float, float, float]:
        """Interpolated cost-to-go J_{i+1}(e_next) for continuous stored energy."""
        x = (e_next - e_lo) / step
        j0 = int(min(max(math.floor(x), 0), levels - 1))
        j1 = min(j0 + 1, levels - 1)
        w = min(max(x - j0, 0.0), 1.0)
        if i + 1 >= n:
            return 0.0, 0.0, 0.0, 0.0
        ju = (1 - w) * N_u[i + 1, j0] + w * N_u[i + 1, j1]
        jp = (1 - w) * N_p[i + 1, j0] + w * N_p[i + 1, j1]
        jf = (1 - w) * N_f[i + 1, j0] + w * N_f[i + 1, j1]
        jc = (1 - w) * N_c[i + 1, j0] + w * N_c[i + 1, j1]
        return ju, jp, jf, jc

    def lex_less(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
        for x, y in zip(a, b, strict=True):
            if x < y - 1e-9:
                return True
            if x > y + 1e-9:
                return False
        return False

    # Continuous forward rollout: evaluate the DP cost-to-go at the exact next
    # energy for a small set of candidate actions (idle, match net load, full
    # power, and the grid-policy successor), so dispatch is not quantised.
    e = float(np.clip(batt.soc_init * e_nom, e_lo, e_hi))
    ch = np.zeros(n)
    dis = np.zeros(n)
    soc = np.zeros(n)
    fossil = np.zeros(n)
    curt = np.zeros(n)
    uns = np.zeros(n)
    for i in range(n):
        max_c = min(pmax, max(0.0, (e_hi - e) / (eta * dt)))
        max_d = min(pmax, max(0.0, (e - e_lo) * eta / dt))
        cands: list[tuple[float, float]] = [(0.0, 0.0)]
        if nl[i] > 0:
            cands.append((0.0, min(nl[i], max_d)))
            cands.append((0.0, max_d))
        elif nl[i] < 0:
            cands.append((min(-nl[i], max_c), 0.0))
            cands.append((max_c, 0.0))
        else:
            cands.append((max_c, 0.0))
        # grid policy successor from the nearest grid state
        j = int(round((e - e_lo) / step))
        e_pol = grid[int(pol[i, j])]
        if e_pol > e:
            cands.append((min((e_pol - e) / (eta * dt), max_c), 0.0))
        elif e_pol < e:
            cands.append((0.0, min((e - e_pol) * eta / dt, max_d)))
        best_cost: tuple[float, ...] | None = None
        best_cd = (0.0, 0.0)
        for c, d in cands:
            e_next = e + (c * eta - d / eta) * dt
            rest = nl[i] + c - d
            u = max(rest, 0.0) * dt if not fossil_allowed else 0.0
            fe = max(rest, 0.0) * dt if fossil_allowed else 0.0
            pk = max(rest, 0.0)
            cu = max(-rest, 0.0) * dt
            ju, jp, jf, jc = value_after(e_next, i)
            cost = (u + ju, max(pk, jp), fe + jf, cu + jc)
            if best_cost is None or lex_less(cost, best_cost):
                best_cost = cost
                best_cd = (c, d)
        c, d = best_cd
        e = e + (c * eta - d / eta) * dt
        rest = nl[i] + c - d
        if rest < 0:
            curt[i] = -rest
        elif rest > 0:
            if fossil_allowed:
                fossil[i] = rest
            else:
                uns[i] = rest
        ch[i], dis[i] = c, d
        soc[i] = e / e_nom
    return ch, dis, soc, fossil, curt, uns


def _max_ramp(x: np.ndarray, dt: float) -> float:
    """Maximum upward rate over three hours, in GW per hour."""
    if len(x) < 2:
        return 0.0
    t = np.arange(len(x)) * dt
    window = min(3.0, t[-1])
    # For piecewise-linear data, a maximum has a knot at either endpoint.
    starts = np.concatenate((t[t <= t[-1] - window], t[t >= window] - window))
    change = np.interp(starts + window, t, x) - np.interp(starts, t, x)
    return max(0.0, float(change.max() / window))


def run_dispatch(sc: GridScenario) -> DispatchResult:
    """Optimal peak-shaving + curtailment-capture dispatch (dynamic programming)."""
    prof = build_profiles(sc)
    demand = prof.demand_gw
    clean = prof.solar_gw + prof.wind_gw + prof.firm_gw
    batt = sc.battery
    dt = sc.dt_h
    nl = demand - clean
    if sc.daily_cycles and sc.days > 1:
        spd = sc.steps_per_day
        parts = []
        soc0 = batt.soc_init
        for d in range(sc.days):
            sl = slice(d * spd, (d + 1) * spd if d < sc.days - 1 else len(demand))
            b_d = replace(batt, soc_init=soc0)
            part = optimize_dispatch(demand[sl], clean[sl], b_d, dt, sc.fossil_allowed)
            parts.append(part)
            soc0 = float(np.clip(part[2][-1], batt.soc_min, batt.soc_max))
        ch, dis, soc, fossil, curt, uns = (np.concatenate([p_[k] for p_ in parts]) for k in range(6))
    else:
        ch, dis, soc, fossil, curt, uns = optimize_dispatch(demand, clean, batt, dt, sc.fossil_allowed)
    net_after = nl + ch - dis

    base_surplus = np.clip(-nl, 0.0, None)
    base_deficit = np.clip(nl, 0.0, None)
    base_fossil = base_deficit if sc.fossil_allowed else np.zeros_like(nl)
    base_uns = np.zeros_like(nl) if sc.fossil_allowed else base_deficit

    total_demand = float(demand.sum() * dt)
    clean_avail = float(clean.sum() * dt)
    days = sc.days
    fossil_e = float(fossil.sum() * dt)
    fossil_displaced = float(base_fossil.sum() * dt) - fossil_e
    uns_e = float(uns.sum() * dt)
    served = total_demand - uns_e
    region = REGIONS[sc.region_id]
    # Fossil grids: net fossil energy displaced by storage. Island: diesel the renewable + BESS system replaces.
    avoided_mwh = fossil_displaced * 1000.0 if sc.fossil_allowed else served * 1000.0
    curt_e = float(curt.sum() * dt)
    clean_to_load = served - fossil_e

    metrics = {
        "days": float(days),
        "demand_gwh": total_demand,
        "peak_demand_gw": float(demand.max()),
        "renewable_available_gwh": clean_avail,
        "clean_share_pct": 100.0 * clean_to_load / served if served > 0 else 0.0,
        "renewable_penetration_pct": 100.0 * clean_to_load / total_demand if total_demand > 0 else 0.0,
        "curtailment_pct": 100.0 * curt_e / clean_avail if clean_avail > 0 else 0.0,
        "curtailment_gwh": curt_e,
        "curtailment_no_storage_gwh": float(base_surplus.sum() * dt),
        "fossil_gwh": fossil_e,
        "fossil_no_storage_gwh": float(base_fossil.sum() * dt),
        "fossil_displaced_gwh": fossil_displaced,
        "unserved_gwh": uns_e,
        "unserved_no_storage_gwh": float(base_uns.sum() * dt),
        "co2_avoided_t_per_day": avoided_mwh * region.co2_t_per_mwh / days,
        "peak_net_load_gw": float(nl.max()),
        "peak_net_after_gw": float(net_after.max()),
        "peak_shave_gw": float(nl.max() - net_after.max()),
        "max_ramp_gw_per_h": _max_ramp(nl, dt),
        "max_ramp_after_gw_per_h": _max_ramp(net_after, dt),
        "belly_net_load_gw": float(nl.min()),
        "soc_min_pct": 100.0 * float(min(soc.min(), batt.soc_init)),
        "soc_max_pct": 100.0 * float(max(soc.max(), batt.soc_init)),
        "battery_losses_gwh": float((ch.sum() - dis.sum()) * dt) - (soc[-1] - batt.soc_init) * batt.energy_gwh,
        "charge_gwh": float(ch.sum() * dt),
        "discharge_gwh": float(dis.sum() * dt),
    }
    return DispatchResult(sc, prof, ch, dis, soc, fossil, curt, uns, nl, net_after, metrics)


def energy_balance_residual(res: DispatchResult) -> float:
    """Max |supply - demand| over all steps (should be ~0)."""
    p = res.profiles
    supply = p.solar_gw + p.wind_gw + p.firm_gw + res.discharge_gw + res.fossil_gw + res.unserved_gw
    sink = p.demand_gw + res.charge_gw + res.curtail_gw
    return float(np.max(np.abs(supply - sink)))


def battery_energy_residual(res: DispatchResult) -> float:
    """Stored-energy bookkeeping error in GWh."""
    b = res.scenario.battery
    eta = b.one_way_eff
    dt = res.scenario.dt_h
    delta = (res.soc[-1] - b.soc_init) * b.energy_gwh
    flow = float((res.charge_gw.sum() * eta - res.discharge_gw.sum() / eta) * dt)
    return abs(delta - flow)


# --------------------------------------------------------------------------- #
# Frequency response (swing equation)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FrequencyCase:
    f0_hz: float = 50.0
    system_gw: float = 30.0  # synchronous system demand / base
    trip_gw: float = 1.2
    trip_time_s: float = 1.0
    inertia_h_s: float = 4.0  # system inertia constant H
    load_damping_d: float = 1.0  # load damping coefficient (pu/pu)
    governor_share: float = 0.35  # fraction of system providing primary response
    governor_droop: float = 0.05
    governor_tau_s: float = 6.0
    governor_headroom_gw: float = 2.5
    battery_gw: float = 0.9
    battery_delay_s: float = 0.05  # inverter response latency
    battery_tau_s: float = 0.08  # inverter actuation time constant
    synthetic_inertia_h_s: float = 28.0  # virtual H of the battery (on its own rating)
    ffr_droop: float = 0.01
    ffr_deadband_hz: float = 0.03
    duration_s: float = 30.0
    dt_s: float = 0.002


@dataclass
class FrequencyTrace:
    t_s: np.ndarray
    f_hz: np.ndarray
    f_no_battery_hz: np.ndarray
    p_battery_gw: np.ndarray
    p_governor_gw: np.ndarray
    rocof_hz_s: np.ndarray
    metrics: dict[str, float]


def _simulate_frequency(c: FrequencyCase, battery: bool) -> tuple[np.ndarray, ...]:
    n = int(round(c.duration_s / c.dt_s)) + 1
    t = np.arange(n) * c.dt_s
    f = np.full(n, c.f0_hz)
    pb = np.zeros(n)
    pg = np.zeros(n)
    rocof = np.zeros(n)
    delay_steps = int(round(c.battery_delay_s / c.dt_s))
    df_hist = [0.0] * (delay_steps + 1)
    rocof_f = 0.0
    for i in range(1, n):
        df = f[i - 1] - c.f0_hz
        trip = c.trip_gw if t[i - 1] >= c.trip_time_s else 0.0
        # governor primary response (first-order lag, droop, headroom)
        kg = c.governor_share * c.system_gw / (c.governor_droop * c.f0_hz)
        pg_target = float(np.clip(-kg * df, -c.governor_headroom_gw, c.governor_headroom_gw))
        pg[i] = pg[i - 1] + (pg_target - pg[i - 1]) * c.dt_s / c.governor_tau_s
        if battery:
            df_hist.append(df)
            df_delayed = df_hist.pop(0)
            roc_delayed = rocof_f
            # df/dt measurement low-pass (50 ms) to avoid noise amplification
            p_syn = -c.synthetic_inertia_h_s * c.battery_gw * 2.0 / c.f0_hz * roc_delayed
            dev = df_delayed + c.ffr_deadband_hz if df_delayed < -c.ffr_deadband_hz else 0.0
            p_ffr = -c.battery_gw / (c.ffr_droop * c.f0_hz) * dev
            target = float(np.clip(p_syn + p_ffr, -c.battery_gw, c.battery_gw))
            pb[i] = pb[i - 1] + (target - pb[i - 1]) * c.dt_s / c.battery_tau_s
        damp = c.load_damping_d * c.system_gw * df / c.f0_hz
        d_f = c.f0_hz / (2.0 * c.inertia_h_s * c.system_gw) * (-trip + pg[i] + pb[i] - damp)
        rocof[i] = d_f
        rocof_f += (d_f - rocof_f) * c.dt_s / 0.05
        f[i] = f[i - 1] + d_f * c.dt_s
    return t, f, pb, pg, rocof


def simulate_frequency(case: FrequencyCase | None = None) -> FrequencyTrace:
    c = case or FrequencyCase()
    t, f_nb, _, _, _ = _simulate_frequency(c, battery=False)
    _, f_b, pb, pg, roc = _simulate_frequency(c, battery=True)
    i_nb = int(np.argmin(f_nb))
    i_b = int(np.argmin(f_b))
    after = t >= c.trip_time_s
    idx_trip = int(np.argmax(after))
    metrics = {
        "nadir_no_battery_hz": float(f_nb[i_nb]),
        "nadir_battery_hz": float(f_b[i_b]),
        "nadir_no_battery_time_s": float(t[i_nb] - c.trip_time_s),
        "nadir_battery_time_s": float(t[i_b] - c.trip_time_s),
        "rocof_no_battery_hz_s": float(-c.f0_hz * c.trip_gw / (2 * c.inertia_h_s * c.system_gw)),
        "rocof_battery_hz_s": float(
            (f_b[idx_trip + int(0.5 / c.dt_s)] - f_b[idx_trip + int(0.15 / c.dt_s)]) / 0.35
        ),
        "battery_peak_gw": float(pb.max()),
        "settling_no_battery_hz": float(f_nb[-1]),
        "settling_battery_hz": float(f_b[-1]),
        "response_ms": 1000.0 * (c.battery_delay_s + c.battery_tau_s),
    }
    k = max(1, int(round(0.01 / c.dt_s)))  # plot at 10 ms resolution
    return FrequencyTrace(t[::k], f_b[::k], f_nb[::k], pb[::k], pg[::k], roc[::k], metrics)


# --------------------------------------------------------------------------- #
# LCOE & storage-hours tradeoff
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CostAssumptions:
    solar_capex_per_kw: float = 1000.0
    wind_capex_per_kw: float = 1350.0
    battery_energy_capex_per_kwh: float = 170.0
    battery_power_capex_per_kw: float = 150.0
    firm_clean_per_mwh: float = 45.0
    gas_capex_per_kw_yr: float = 110.0
    gas_fuel_vom_per_mwh: float = 62.0
    fixed_om_frac: float = 0.02
    discount_rate: float = 0.06
    life_years: float = 25.0
    battery_life_years: float = 15.0


def capital_recovery_factor(r: float, n: float) -> float:
    """Annualized payment per unit capital, including the zero-rate limit."""
    if not 0 <= r < math.inf or not 0 < n < math.inf:
        raise ValueError("Use a finite nonnegative discount rate and positive asset life")
    return 1.0 / n if r == 0 else r / -math.expm1(-n * math.log1p(r))


@dataclass
class LCOESweep:
    overbuild: np.ndarray
    storage_hours: np.ndarray
    lcoe: np.ndarray  # [len(hours), len(overbuild)]
    clean_share: np.ndarray
    curtailment: np.ndarray
    sweet_spot: tuple[int, int] | None
    meta: dict[str, float | bool | None]


def _cyclic_storage(
    net: np.ndarray, batt: BatterySpec, levels: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hourly surplus-only storage with equal initial and final energy.

    For a candidate peak, work backwards to find the minimum energy required
    before each hour. One extra pass covers intervals crossing the boundary.
    Positive net energy demand over a cycle is infeasible regardless of capacity.
    """
    deficit, surplus = np.maximum(net, 0), np.maximum(-net, 0)
    if batt.energy_gwh == 0:
        return deficit, surplus, np.zeros(len(net) + 1)
    eta, power = batt.one_way_eff, batt.max_power_gw
    floor = batt.soc_min * batt.energy_gwh
    capacity = (batt.soc_max - batt.soc_min) * batt.energy_gwh
    incoming = np.minimum(surplus, power) * eta
    outgoing = np.minimum(deficit, power) / eta

    def reserves(peak: float) -> np.ndarray | None:
        required = np.maximum(deficit - peak, 0) / eta - incoming
        if required.sum() > 0:
            return None
        # Maximum cumulative draw over any future prefix, including wraparound.
        cumulative = np.concatenate(([0.0], np.cumsum(np.tile(required, 2))))
        future_max = np.maximum.accumulate(cumulative[::-1])[::-1]
        reserve = (future_max - cumulative)[:len(net) + 1]
        if reserve.max() > capacity:
            return None
        return reserve

    low = max(0.0, float(deficit.max()) - power)
    high = float(deficit.max())
    for _ in range(levels):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        if reserves(mid) is None:
            low = mid
        else:
            high = mid
    reserve = reserves(high)
    if reserve is None:
        raise ArithmeticError("No feasible storage schedule")

    def rollout(start: float) -> np.ndarray:
        stored = np.empty(len(net) + 1)
        stored[0] = start
        for i in range(len(net)):
            # Serve as much demand as possible while preserving the peak limit.
            stored[i + 1] = min(capacity, max(reserve[i + 1],
                                              stored[i] + incoming[i] - outgoing[i]))
        return stored

    # Each update is an offset clipped between two bounds, so the whole cycle
    # is too. Its fixed point is reached from the upper bound for a net surplus
    # and from the lower bound for a net deficit.
    bound = capacity if incoming.sum() >= outgoing.sum() else reserve[0]
    energy = rollout(rollout(bound)[-1])
    delta = np.diff(energy)
    fossil = np.maximum(0, deficit + np.minimum(delta, 0) * eta)
    curtailed = np.maximum(0, surplus - np.maximum(delta, 0) / eta)
    return fossil, curtailed, energy + floor


def lcoe_sweep(
    region_id: str = "caiso",
    peak_demand_gw: float = 26.0,
    firm_clean_gw: float = 3.0,
    wind_to_solar: float = 0.35,
    overbuild: np.ndarray | None = None,
    storage_hours: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0, 24.0),
    costs: CostAssumptions | None = None,
    days: int = 3,
    levels: int = 61,
) -> LCOESweep:
    """Total system LCOE ($/MWh) over overbuild ratio x storage duration.

    Overbuild ratio = annual clean energy available / annual demand, using the
    simulated capacity factors of the solar + wind mix. Levels sets the maximum
    number of bisections of the feasible fossil peak for a repeated horizon.
    """
    costs = costs or CostAssumptions()
    if overbuild is None:
        overbuild = np.round(np.arange(0.4, 3.01, 0.2), 2)
    hours = np.asarray(storage_hours, dtype=float)
    overbuild = np.asarray(overbuild, dtype=float)
    for axis in (hours, overbuild):
        if axis.ndim != 1 or not axis.size or not np.all(np.isfinite(axis) & (axis >= 0)):
            raise ValueError("Sweep axes must be nonempty finite nonnegative vectors")
    if not isinstance(levels, int) or levels < 3:
        raise ValueError("Use at least three storage levels")
    if not isinstance(days, int) or days < 1 or not 0 < peak_demand_gw < math.inf:
        raise ValueError("Use positive days and peak demand")
    if not 0 <= firm_clean_gw < math.inf or not 0 <= wind_to_solar < math.inf:
        raise ValueError("Wind ratio and firm clean capacity must be finite and nonnegative")
    base = GridScenario(region_id, days, peak_demand_gw, 1.0, wind_to_solar, firm_clean_gw,
                        BatterySpec(0.0), dt_h=1.0)
    prof = build_profiles(base)
    dt = base.dt_h
    demand_e = float(prof.demand_gw.sum() * dt)
    # The base profile already includes wind_to_solar, including zero.
    mix = prof.solar_gw + prof.wind_gw
    mix_e = float(mix.sum() * dt)
    firm_e = firm_clean_gw * days * 24.0
    crf = capital_recovery_factor(costs.discount_rate, costs.life_years)
    crf_b = capital_recovery_factor(costs.discount_rate, costs.battery_life_years)
    hours_per_sim = days * 24.0
    annual_factor = 8760.0 / hours_per_sim

    lcoe = np.zeros((len(hours), len(overbuild)))
    share = np.zeros_like(lcoe)
    curt = np.zeros_like(lcoe)
    # Must-run firm clean output sets a floor on the achievable ratio.
    overbuild = np.maximum(overbuild, firm_e / demand_e)
    for j, ob in enumerate(overbuild):
        # Overbuild ratio counts all clean energy (firm clean + variable renewables).
        solar_gw = max(0.0, ob * demand_e - firm_e) / mix_e
        wind_gw = wind_to_solar * solar_gw
        for i, h in enumerate(hours):
            # Storage power equals the average load, so it can carry the grid overnight.
            p_b = float(prof.demand_gw.mean()) if h > 0 else 0.0
            batt = BatterySpec(p_b, float(h))
            vre = solar_gw * mix
            fossil, curt_a, _ = _cyclic_storage(
                prof.demand_gw - vre - firm_clean_gw, batt, levels
            )
            served = float(prof.demand_gw.sum())
            fossil_e = float(fossil.sum())
            clean_avail = float(vre.sum()) + firm_e
            m = {
                "fossil_gwh": fossil_e,
                "clean_share_pct": 100.0 * (served - fossil_e) / served,
                "curtailment_pct": 100.0 * float(curt_a.sum()) / clean_avail if clean_avail > 0 else 0.0,
            }
            fossil_peak = float(fossil.max())
            served_mwh = served * 1000.0 * annual_factor
            capex_re = (solar_gw * costs.solar_capex_per_kw + wind_gw * costs.wind_capex_per_kw) * 1e6
            ann_re = capex_re * (crf + costs.fixed_om_frac)
            capex_b = (p_b * h * 1e6 * costs.battery_energy_capex_per_kwh
                       + p_b * 1e6 * costs.battery_power_capex_per_kw)
            ann_b = capex_b * (crf_b + costs.fixed_om_frac)
            gas_peak_kw = fossil_peak * 1e6
            ann_gas = gas_peak_kw * costs.gas_capex_per_kw_yr
            fuel = m["fossil_gwh"] * 1000.0 * annual_factor * costs.gas_fuel_vom_per_mwh
            firm = firm_clean_gw * 1000.0 * hours_per_sim * annual_factor * costs.firm_clean_per_mwh
            lcoe[i, j] = (ann_re + ann_b + ann_gas + fuel + firm) / served_mwh
            share[i, j] = m["clean_share_pct"]
            curt[i, j] = m["curtailment_pct"]

    # sweet spot: cheapest cell among those reaching >= 95% clean share
    ok = share >= 95.0
    idx = None
    if ok.any():
        masked = np.where(ok, lcoe, np.inf)
        i, j = np.unravel_index(int(np.argmin(masked)), lcoe.shape)
        idx = (int(i), int(j))
    meta = {
        "min_lcoe": float(lcoe.min()),
        "max_clean_share": float(share.max()),
        "target_met": idx is not None,
        "sweet_lcoe": float(lcoe[idx]) if idx else None,
        "sweet_share": float(share[idx]) if idx else None,
        "sweet_overbuild": float(overbuild[idx[1]]) if idx else None,
        "sweet_hours": float(hours[idx[0]]) if idx else None,
    }
    return LCOESweep(overbuild, hours, lcoe, share, curt, idx, meta)


def with_battery(sc: GridScenario, **kw: float) -> GridScenario:
    return replace(sc, battery=replace(sc.battery, **kw))
