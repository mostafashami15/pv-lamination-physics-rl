"""Option A: batch-to-batch lamination problem where adapting the recipe can matter.

Every number is listed in PARAMETER_SOURCES.md. Scenario values that are not known
(lot variation, drift, QC error) are arguments and are swept in the experiments.
"""
import math
import numpy as np

R = 8.314
# Arrhenius fit of Wallner et al. 2022 Table 2, POE time to 95% crosslinking (see fit_kinetics.py)
T95_EA = 110.9e3            # J/mol
T95_LN_PRE = None           # filled by fit at import
_T = np.array([125, 130, 135, 140, 145, 150.]) + 273.15
_t95 = np.array([6320, 4120, 2975, 2040, 1240, 875.]) / 60.0   # minutes
_b, _a = np.polyfit(1 / _T, np.log(_t95), 1)
T95_EA = _b * R
T95_LN_PRE = _a


def t95_minutes(T_c, lot_factor=1.0):
    """Isothermal minutes to 95% crosslinking progress for POE at T_c (deg C)."""
    return lot_factor * math.exp(T95_LN_PRE + T95_EA / R / (T_c + 273.15))


def cure_progress(T_c, hold_min, lot_factor=1.0):
    """First-order progress X = 1 - exp(-ln(20) t / t95): X = 0.95 exactly at t = t95.
    Only the hold at temperature counts (cure during the ramp is ignored: conservative)."""
    return 1.0 - math.exp(-math.log(20) * hold_min / t95_minutes(T_c, lot_factor))


BASE_T, BASE_HOLD, BASE_CYCLE, HEAT_RATE = 155.0, 15.0, 26.0, 8.0   # SoliTek (submitted paper)
COLD_SPOT = 2.2           # deg C, Sraisth et al. 2025
TC_SD = 0.75              # deg C, IEC 60584-1 class 1 (+/-1.5 C as 2 sigma)
X_MIN = 0.95              # cure requirement (95% progress, Wallner et al. 2022 definition)
T_SET = np.arange(152.0, 158.01, 1.0)          # validated temperature window (SoliTek)
HOLDS = np.arange(8.0, 17.01, 0.5)                  # 8-17 min; below 13 min needs plant confirmation
ACTIONS = [(float(t), float(h)) for t in T_SET for h in HOLDS]


def cycle_time(T_set, hold):
    """26 min baseline; extra hold adds 1:1; each extra degree adds 1/heating-rate minutes of ramp."""
    return BASE_CYCLE + (hold - BASE_HOLD) + (T_set - BASE_T) / HEAT_RATE


class BatchProcess:
    """Generates a stream of batches. Each lot of `lot_size` batches has one cure-speed factor."""

    def __init__(self, lot_cv=0.15, lot_size=20, drift_sd=0.1, drift_max=2.0, qc_cv=0.05, seed=0):
        self.lot_cv, self.lot_size, self.drift_sd, self.drift_max, self.qc_cv = lot_cv, lot_size, drift_sd, drift_max, qc_cv
        self.rng = np.random.default_rng(seed)
        self.n, self.offset = 0, 0.0
        self._new_lot()

    def _new_lot(self):
        s = math.sqrt(math.log(1 + self.lot_cv ** 2)) if self.lot_cv > 0 else 0.0
        self.lot = float(math.exp(self.rng.normal(-s * s / 2, s))) if s > 0 else 1.0   # mean 1
        self.lot_meas = self.lot * (float(math.exp(self.rng.normal(0, self.qc_cv))) if self.qc_cv > 0 else 1.0)

    def next_batch(self):
        if self.n > 0 and self.n % self.lot_size == 0:
            self._new_lot()
        self.n += 1
        self.offset = float(np.clip(self.offset + self.rng.normal(0, self.drift_sd), -self.drift_max, self.drift_max))
        self.offset_meas = self.offset + float(self.rng.normal(0, TC_SD))
        return self.observation()

    def observation(self):
        # what the controller can see: measured lot cure speed, measured platen offset
        return np.array([math.log(self.lot_meas) * 5, self.offset_meas / 2.0])

    def outcome(self, T_set, hold):
        T_cold = T_set + self.offset - COLD_SPOT
        x = cure_progress(T_cold, hold, self.lot)
        return cycle_time(T_set, hold), x
