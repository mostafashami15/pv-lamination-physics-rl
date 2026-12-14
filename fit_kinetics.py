"""Arrhenius fits of POE crosslinking data from Wallner et al., Polymers 14(7):1441 (2022), Table 2.
Prints Ea, its standard error and R^2 for gelation time and time to 95% crosslinking progress."""
import numpy as np
R = 8.314
T = np.array([125, 130, 135, 140, 145, 150.]) + 273.15
data = {'t_gel_s': [1559, 945, 582, 297, 177, 111], 't95_s': [6320, 4120, 2975, 2040, 1240, 875]}
for name, y in data.items():
    y = np.log(np.array(y, float)); x = 1 / T
    b, a = np.polyfit(x, y, 1); res = y - (a + b * x)
    se = np.sqrt(res.var(ddof=2) / ((x - x.mean()) ** 2).sum())
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    pred = {Tc: float(np.exp(a + b / (Tc + 273.15)) / 60) for Tc in (152, 155, 158)}
    print(f"{name}: Ea = {b*R/1000:.1f} +/- {se*R/1000:.1f} kJ/mol, R2 = {r2:.4f}, predicted minutes {pred}")
