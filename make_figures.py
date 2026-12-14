"""Figures for the revised manuscript (all from saved results files)."""
import json, glob, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10, 'font.family': 'serif'})
import os
OUT = 'figs/'
os.makedirs(OUT, exist_ok=True)
# Fig. kinetics
R = 8.314; T = np.array([125, 130, 135, 140, 145, 150.]); t95 = np.array([6320, 4120, 2975, 2040, 1240, 875.]) / 60
b, a = np.polyfit(1 / (T + 273.15), np.log(t95), 1)
Tf = np.linspace(122, 160, 200)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
ax.axvspan(152, 158, color='0.88', label='Validated window (SoliTek)')
ax.semilogy(T, t95, 'ko', label='POE, Wallner et al. (2022), Table 2')
ax.semilogy(Tf, np.exp(a + b / (Tf + 273.15)), 'k-', label=f'Arrhenius fit, $E_a$ = {b*R/1000:.1f} kJ/mol')
ax.axvline(150, color='0.5', ls=':', lw=0.8); ax.text(150.3, 40, 'end of data', fontsize=8, color='0.3')
ax.set_xlabel('Encapsulant temperature (°C)'); ax.set_ylabel('Time to 95% crosslinking (min)')
ax.legend(fontsize=8, loc='upper right'); fig.tight_layout(); fig.savefig(OUT + 'cure_kinetics.eps'); fig.savefig(OUT + 'cure_kinetics.png', dpi=200)
# Fig. adaptive results
rows = [json.load(open(f))[0] for f in sorted(glob.glob('results_adaptive_0.*.json'))]
cv = [r['config']['lot_cv'] * 100 for r in rows]
lab = {'best_fixed': ('Best fixed recipe', 's--'), 'model_ff': ('Physics feed-forward', 'o-'), 'dqn': ('DQN agent', '^-'), 'dqn_physics_state': ('DQN + physics input', 'v:')}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
for k, (l, st) in lab.items():
    m = [r['summary'][k]['reduction_mean'] for r in rows]; s = [r['summary'][k]['reduction_sd'] for r in rows]
    u = [r['summary'][k]['undercure_mean'] for r in rows]; us = [r['summary'][k]['undercure_sd'] for r in rows]
    axs[0].errorbar(cv, m, yerr=s, fmt=st, capsize=3, label=l, color='k' if 'DQN' not in l else '0.45', mfc='white' if 'physics input' in l else None)
    axs[1].errorbar(cv, u, yerr=[np.minimum(u, us), us], fmt=st, capsize=3, label=l, color='k' if 'DQN' not in l else '0.45', mfc='white' if 'physics input' in l else None)
axs[0].axhline(0, color='0.6', lw=0.8); axs[0].set_xlabel('Lot-to-lot variation of cure time, CV (%)'); axs[0].set_ylabel('Cycle-time reduction vs. 26 min (%)')
axs[1].axhline(1, color='0.6', lw=0.8, ls='--'); axs[1].set_ylim(bottom=0); axs[1].set_xlabel('Lot-to-lot variation of cure time, CV (%)'); axs[1].set_ylabel('Under-cured batches (%)')
axs[0].legend(fontsize=7.5); fig.tight_layout(); fig.savefig(OUT + 'adaptive_results.eps'); fig.savefig(OUT + 'adaptive_results.png', dpi=200)
# Fig. penalty trade-off
try:
    p = json.load(open('results_penalty_sweep.json')); ks = sorted(p, key=float)
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    ax.errorbar([p[k]['undercure_mean'] for k in ks], [p[k]['reduction_mean'] for k in ks], xerr=[[min(p[k]['undercure_mean'], p[k]['undercure_sd']) for k in ks], [p[k]['undercure_sd'] for k in ks]], yerr=[p[k]['reduction_sd'] for k in ks], fmt='ko-', capsize=3)
    for k in ks: ax.annotate(f'{float(k):g}', (p[k]['undercure_mean'], p[k]['reduction_mean']), textcoords='offset points', xytext=(-14, 6) if float(k) == 20 else (5, 4), fontsize=8)
    ax.set_xscale('symlog', linthresh=1); ax.set_xlim(left=0); ax.text(0.03, 0.96, 'labels: under-cure penalty', transform=ax.transAxes, fontsize=8, va='top'); ax.set_xlabel('Under-cured batches (%)'); ax.set_ylabel('Cycle-time reduction (%)')
    fig.tight_layout(); fig.savefig(OUT + 'penalty_tradeoff.eps'); fig.savefig(OUT + 'penalty_tradeoff.png', dpi=200)
except FileNotFoundError:
    print('penalty sweep not finished')
