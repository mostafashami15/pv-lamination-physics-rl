"""Lamination environments used in the JIM revision (R1).

`OriginalEnv` reproduces the submitted model exactly (circman5 backup of 11 June 2025,
which produced run_20250612_161943). `CureEnv` adds an explicit degree-of-cure
(thermal dose) model so the quality metric Q is defined from process physics.
"""
import math
import numpy as np

R_GAS = 8.314
PARAMS = {  # name: (min, max, baseline)
    'temperature': (152.0, 158.0, 155.0),
    'pressure': (0.95, 1.05, 1.0),
    'heating_rate': (7.0, 9.0, 8.0),
    'cooling_rate': (4.0, 6.0, 5.0),
    'vacuum_level': (0.28, 0.32, 0.30),
    'hold_time': (13.0, 17.0, 15.0),
}
NAMES = list(PARAMS)
BASELINE = {k: v[2] for k, v in PARAMS.items()}
LOW = np.array([PARAMS[k][0] for k in NAMES])
HIGH = np.array([PARAMS[k][1] for k in NAMES])


class OriginalEnv:
    """Exact copy of the submitted model (Eq. 5-7 of the manuscript)."""
    baseline_cycle_time = 26.0

    def __init__(self, Ea=155000.0, alpha=0.35, reward_mode='physics', noise=None, rng=None):
        self.Ea, self.alpha, self.reward_mode = Ea, alpha, reward_mode
        self.noise = noise or {}          # e.g. {'temperature': sd_in_units}
        self.rng = rng or np.random.default_rng()
        self.n_actions = 3 * len(NAMES)
        self.reset()

    # ---- model -------------------------------------------------------
    def cycle_time(self, p=None):
        p = p or self.p
        Tb, Tc = BASELINE['temperature'] + 273.15, p['temperature'] + 273.15
        rate_ratio = math.exp(-self.Ea / R_GAS * (1 / Tc - 1 / Tb))
        temp_effect = (1 - self.alpha) + self.alpha / rate_ratio
        hold_ratio = p['hold_time'] / BASELINE['hold_time']
        heating_effect = 1.0 - 0.01 * (p['heating_rate'] / BASELINE['heating_rate'] - 1)
        ct = self.baseline_cycle_time * temp_effect * hold_ratio * heating_effect
        return max(self.baseline_cycle_time * 0.75, ct)

    def quality(self, p=None):
        p = p or self.p
        q, T, h = 1.0, p['temperature'], p['hold_time']
        if T < 152: q *= max(0.4, 1 - (152 - T) / 8)
        elif T > 158: q *= max(0.4, 1 - (T - 158) / 8)
        hr = h / BASELINE['hold_time']
        if hr < 0.87: q *= 0.5
        elif hr < 0.9: q *= 0.8
        if abs(p['pressure'] - 1.0) / 1.0 > 0.1: q *= 0.85
        return max(0.4, q)

    def energy(self, p=None):
        p = p or self.p
        return ((p['temperature'] / 155) ** 1.5 * (p['heating_rate'] / 8) ** 1.2
                * (p['hold_time'] / 15))

    def reward(self, ct, q, e):
        ti = (self.baseline_cycle_time - ct) / self.baseline_cycle_time
        if self.reward_mode == 'time_only':          # ablation: plain objective, no shaping
            return 10 * ti
        if q < 0.9: qp = -50 * (0.9 - q)
        elif q < 0.95: qp = -20 * (0.95 - q)
        else: qp = 0.0
        er = 0.1 * (1 - e) if e < 1 else 0.0
        r = 10 * ti + qp + er
        if 0.05 <= ti <= 0.15: r += 5
        return r

    # ---- RL interface --------------------------------------------------
    def state(self):
        return np.array([(self.p[k] - PARAMS[k][0]) / (PARAMS[k][1] - PARAMS[k][0]) for k in NAMES])

    def reset(self):
        self.p = dict(BASELINE)
        return self.state()

    def step(self, a):
        k = NAMES[a // 3]; adj = (a % 3) - 1
        lo, hi, _ = PARAMS[k]
        self.p[k] = min(hi, max(lo, self.p[k] + adj * 0.05 * (hi - lo)))
        ct, q, e = self.cycle_time(), self.quality(), self.energy()
        return self.state(), self.reward(ct, q, e)


# ---------------- degree-of-cure (thermal dose) model --------------------------
def cure_dose(T_set, hold, heating_rate, Ea=155000.0, T_start=95.0, T_ref=155.0, dt=0.01):
    """Equivalent minutes at T_ref delivered by ramp (T_start->T_set) + isothermal hold.

    For first-order (peroxide-controlled) crosslinking, degree of cure is
    alpha_c = 1 - exp(-k_ref * dose), so equal dose means equal cure, whatever A is.
    """
    Tr = T_ref + 273.15
    ramp_t = (T_set - T_start) / heating_rate
    ts = np.arange(0, ramp_t, dt)
    Tk = T_start + heating_rate * ts + 273.15
    ramp_dose = float(np.sum(np.exp(-Ea / R_GAS * (1 / Tk - 1 / Tr))) * dt)
    hold_dose = hold * math.exp(-Ea / R_GAS * (1 / (T_set + 273.15) - 1 / Tr))
    return ramp_dose + hold_dose
