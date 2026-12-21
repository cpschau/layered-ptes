"""Figure B.1 of the paper: the catalogue two-point standing-loss law with every
temperature-resolved loss datum (DEA catalogue decay points, Task 39 cold idle at the mean
pit temperature of the ten models, Dronninglund 2014 window).
Run: python scripts/plot_loss_law.py
Output: results/round_robin/loss_law.{png,pdf}
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _round_robin import ENSEMBLE, HOURS_MONTH, PTES_1_C, RHOCP  # noqa: E402
from _loss_law import DEA_POINTS, cooling_rate
from _measured_loss import measured_losses

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "round_robin"
INK, MUTED = "#222", "#777"

cold = ENSEMBLE["monthly"]["QLTOT"].loc[10:12].sum()
cold_rate = cold / (3 * HOURS_MONTH / 24) / (PTES_1_C.volume * RHOCP)
cold_qie = ENSEMBLE["qie"].loc[9 * HOURS_MONTH + 1:12 * HOURS_MONTH].mean().mean()
cold_t = 10.0 + cold_qie / (PTES_1_C.volume * RHOCP)
idle = slice(9 * HOURS_MONTH + 1, 12 * HOURS_MONTH)
parts = {c: np.mean([p[f"{c}_kW"].loc[idle].sum() / 1e3 for p in ENSEMBLE["parts"].values()])
         for c in ("QLt", "QLs", "QLb")}
print(f"Task 39 idle months 10-12 (Appendix B): net loss {cold.mean():.1f} MWh (range {cold.min():.1f}-{cold.max():.1f}); "
      f"lid {parts['QLt']:.1f}, side {parts['QLs']:.1f}, floor {parts['QLb']:.1f} MWh; mean temperature {cold_t:.1f} degC")
balance = measured_losses()
losses = np.array([balance["plant_loss_MWh"], balance["dataset_loss_MWh"]])
dl_rate = losses / (balance["hours"] / 24) / (60400 * RHOCP)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "measured_loss.json").write_text(json.dumps(balance, indent=2, allow_nan=False) + "\n")

T = np.linspace(10, 95, 200)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(T, cooling_rate(T) * 24, color="#2a78d6", lw=2,
        label=r"standing-loss law: $\gamma\,(T - 34\,°\mathrm{C})$, $\gamma = 7.58\cdot10^{-5}$ h$^{-1}$")
ax.scatter([p[0] for p in DEA_POINTS], [p[1] for p in DEA_POINTS], s=60, color=INK, zorder=5,
           label="DEA catalogue: Marstal pit, design simulations")
ax.errorbar([cold_t], [cold_rate.mean()],
            yerr=[[cold_rate.mean() - cold_rate.min()], [cold_rate.max() - cold_rate.mean()]],
            fmt="s", color=INK, mfc="white", ms=7, capsize=4, zorder=5,
            label=f"Task 39 test case, year 5 idle at a mean of {cold_t:.0f} °C (ten models, net loss)")
ax.errorbar([balance["mean_temperature_C"]], [dl_rate.mean()],
            yerr=[[dl_rate.mean() - dl_rate.min()], [dl_rate.max() - dl_rate.mean()]],
            fmt="^", color=INK, mfc="white", ms=8, capsize=4, zorder=5,
            label="Dronninglund 2014, Jun–Dec (monitoring data)")
ax.annotate("0.08 K/d at 78 °C", (78, 0.08), xytext=(58, 0.098), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.annotate("0.04 K/d at 56 °C", (56, 0.04), xytext=(38, 0.064), fontsize=8.5, color=INK,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
ax.set(xlabel="storage temperature [°C]", ylabel="cooling rate of the mean temperature [K/d]",
       xlim=(10, 95), ylim=(0, 0.13))
ax.grid(alpha=0.25)
ax.legend(fontsize=7.5, loc="upper left", frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"loss_law.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {OUT / 'loss_law.png'}")
