"""Figure 2 of the paper: the layered model against the ten Task 39 models.

Test case PTES-1-C, year 5; the layered model with five layers and the catalogue loss
law (nothing fitted). Panels (a)-(c): temperature profiles at the three protocol
snapshots; panel (d): internal energy, with the deviation of the model from the mean
of the Task 39 models on the right axis.

The figure is drawn with the font sizes of ``RC`` (they set the legend's handle and
spacing sizes) and saved at the text width of the manuscript (6.38 x 3.6 in) with every
text in ``PT`` = 8 pt.

Run: python scripts/plot_task39_figure.py
Output: results/round_robin/task39.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.legend_handler import HandlerPatch, HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from _loss_law import K_DEA, dea_weights  # noqa: E402
from _round_robin import (CH_END, DC_END, ENSEMBLE, HOURS_YEAR, IDLE1_END, LAYER_SETS,  # noqa: E402
                          N_YEARS, PTES_1_C, REF_PROFILE_HOURS, REF_PROFILES, REF_QIE,
                          REF_QIE_BAND, RHOCP, SENSOR_H, simulate_layered, year_slice)
from _validation import MODEL_C, plot_step_profile  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results" / "round_robin"
WIDTH, HEIGHT = 6.38, 3.6  # in, text width of the manuscript
DPI = 300
PT = 8.0
TITLE, LABEL, TICK, SMALL = 8.7, 8.7, 8.0, 7.7
RC = {"font.size": SMALL, "axes.titlesize": TITLE, "axes.labelsize": LABEL,
      "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": SMALL}
SIDE = 1.2  # edge of a square legend marker [font sizes]
INSET = 3.0  # distance of a panel tag from the axes corner [pt]

Y5 = year_slice(N_YEARS)
Y5_OFF = Y5.start
HY = np.arange(HOURS_YEAR)
N_PART = len(ENSEMBLE["pids"])
CMAP = plt.get_cmap("coolwarm")
VMIN, VMAX = 10.0, 90.0
PHASES = [(0, CH_END, "charge 90 \N{DEGREE SIGN}C"), (CH_END, IDLE1_END, "idle"),
          (IDLE1_END, DC_END, "discharge 30 \N{DEGREE SIGN}C"), (DC_END, HOURS_YEAR, "idle")]


E_CAP = PTES_1_C.volume * RHOCP * (VMAX - VMIN)  # usable capacity 10-90 degC [MWh]
EDGE = [pe.Stroke(linewidth=3.0, foreground="0.45"), pe.Normal()]
BAND = [pe.withStroke(linewidth=3.0, foreground="0.925")]  # colour of the idle shading
ZREL = np.linspace(0.0, 1.0, 400)
DEV_ZERO = 1.0
DEV_TICKS = np.array([-0.8, -0.4, 0.0, 0.4])


class SquarePatch(HandlerPatch):
    """Legend handle of a patch as a square of ``SIDE`` font sizes, centred in the handle box."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        side = min(SIDE * fontsize, width)
        p = Rectangle((-xdescent + (width - side) / 2, -ydescent + (height - side) / 2), side, side)
        self.update_prop(p, orig_handle, legend)
        p.set_transform(trans)
        return [p]


def layer_color(t):
    return CMAP((t - VMIN) / (VMAX - VMIN))


def shade_phases(ax):
    """Grey idle bands and the phase names above the axes ("idle" inside its band)."""
    for h0, h1, name in PHASES:
        if name == "idle":
            ax.axvspan(h0, h1, color="0.85", alpha=0.5, lw=0, zorder=0)
            ax.text((h0 + h1) / 2, 0.99, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=SMALL, path_effects=BAND)
        else:
            ax.text((h0 + h1) / 2, 1.01, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=SMALL)
    for h in (CH_END, IDLE1_END, DC_END):
        ax.axvline(h, color="k", lw=0.5, ls=":")


def draw_profile(ax, res, pname, hour):
    """Task 39 profiles, their mean and the model step profile at one snapshot."""
    pf = ENSEMBLE["profiles"][pname]
    for pid in ENSEMBLE["pids"]:
        ax.plot(pf[pid].to_numpy(), SENSOR_H, "-o", color="0.6", ms=2.0, lw=0.6, alpha=0.8)
    ax.plot(REF_PROFILES[pname], SENSOR_H, "k--", lw=1.2)
    zr = ZREL[1:]   # the floor point itself belongs to no layer
    tz = PTES_1_C.volumes_to_profile(res.volumes[Y5_OFF + hour - 1], res.layer_temperatures,
                                     zr * PTES_1_C.depth)
    plot_step_profile(ax, tz, zr, lw=2.0)
    ax.set(xlim=(5, 95), ylim=(0, 1.0))
    ax.set_xticks(range(10, 100, 20))
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.25, 0.75], minor=True)
    ax.grid(alpha=0.3, which="both")


def draw_energy(ax, res):
    """Internal energy of year 5 with the deviation from the mean on a right axis drawn at
    the scale of the left one, zero shifted to ``DEV_ZERO`` GWh."""
    lo, hi = REF_QIE_BAND
    for pid in ENSEMBLE["pids"]:
        ax.plot(HY, ENSEMBLE["qie"][pid].to_numpy() / 1e3, lw=0.6, color="0.6")
    ax.plot(HY, REF_QIE / 1e3, "k--", lw=1.2)
    energy = res.energy[Y5]
    ax.plot(HY, energy / 1e3, color=MODEL_C, lw=1.6)
    shade_phases(ax)
    ax.set(xlabel="hour of year 5", ylabel="internal energy [GWh]", ylim=(0, 8.4))
    ax.set_xticks(range(0, HOURS_YEAR, 2000))
    ax.grid(alpha=0.3)
    ax.set_xlim(0, HOURS_YEAR)
    dev = ax.twinx()
    dev.set_ylim(*(np.array(ax.get_ylim()) - DEV_ZERO))
    dev.fill_between(HY, (lo - REF_QIE) / 1e3, (hi - REF_QIE) / 1e3, color="0.5", alpha=0.4, lw=0)
    err = (energy - REF_QIE) / 1e3
    dev.fill_between(HY, err, 0, color=MODEL_C, alpha=0.45, lw=0)
    dev.plot(HY, err, color="0.25", lw=0.8)
    dev.axhline(0, color="k", lw=0.6)
    labels = [f"{v:+.1f} | {100 * v * 1e3 / E_CAP:+.0f} %" if v else "0" for v in DEV_TICKS]
    dev.set_yticks(DEV_TICKS, [t.replace("-", "\N{MINUS SIGN}") for t in labels])
    dev.spines["right"].set_bounds(DEV_TICKS[0], DEV_TICKS[-1])
    dev.set_ylabel("model \N{MINUS SIGN} mean [GWh | %]", loc="bottom")


def legend(fig):
    tri = tuple(Line2D([], [], color=layer_color(t), lw=2.0, path_effects=EDGE) for t in (90, 50, 10))
    handles = [Line2D([], [], color="0.6", marker="o", ms=2.0, lw=0.6),
               Line2D([], [], color="k", ls="--", lw=1.2), tri,
               Line2D([], [], color=MODEL_C, lw=1.6),
               Patch(facecolor=MODEL_C, alpha=0.45), Patch(facecolor="0.5", alpha=0.4)]
    labels = [f"Task 39 models (n = {N_PART})", "Task 39 mean",
              "model, L = 5: layer temperatures (a\N{EN DASH}c)", "model, L = 5: internal energy (d)",
              "model \N{MINUS SIGN} mean (d, right axis)", "Task 39 range (d, right axis)"]
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, columnspacing=1.5,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0), Patch: SquarePatch()})


def uniform(fig):
    """Set every text of ``fig`` (ticks, labels, legend, annotations) in ``PT``."""
    for ax in fig.findobj(Axes):
        ax.tick_params(which="both", labelsize=PT)
    for t in fig.findobj(Text):
        t.set_fontsize(PT)


def tag(ax, text):
    """Panel tag ``INSET`` points inside the upper left corner of ``ax``."""
    ax.annotate(text, (0, 1), xycoords="axes fraction", xytext=(INSET, -INSET), textcoords="offset points",
                ha="left", va="top", fontsize=PT, zorder=10, annotation_clip=False)


def figure(res):
    """Profiles (a)-(c) in a left column, the internal energy (d) in a wider right column;
    two subfigures, so the profile column is laid out independently of (d)."""
    fig = plt.figure(figsize=(WIDTH, HEIGHT), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[2.5, 4.4], wspace=0.0)
    paxes = left.subplot_mosaic([["a"], ["b"], ["c"]], sharex=True)
    for letter, (pname, hour) in zip("abc", REF_PROFILE_HOURS.items()):
        draw_profile(paxes[letter], res, pname, hour)
    paxes["c"].set_xlabel("temperature [\N{DEGREE SIGN}C]")
    paxes["b"].set_ylabel("relative height [-]")
    energy = right.subplots()
    draw_energy(energy, res)
    legend(fig)
    uniform(fig)
    for letter in "abc":
        tag(paxes[letter], f"({letter})")
    tag(energy, "(d)")
    return fig


def save(fig, path):
    """Write ``path``; fail if any text or axes leaves the canvas or a text is not in ``PT``."""
    fig.draw_without_rendering()  # runs the layout engine
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = fig.get_size_inches()
    if box.x0 < -0.01 or box.y0 < -0.01 or box.x1 > w + 0.01 or box.y1 > h + 0.01:
        raise ValueError(f"{path.name}: content {box.bounds} leaves the {w:.2f} x {h:.2f} in canvas")
    sizes = {t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text()}
    if sizes != {PT}:
        raise ValueError(f"{path.name}: text sizes {sorted(sizes)} pt, expected {PT}")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path} ({w:.2f} x {h:.2f} in, {DPI} dpi)")


if __name__ == "__main__":
    lt5 = np.asarray(LAYER_SETS[5])
    run = simulate_layered(lt5, PTES_1_C.volume, K_DEA, gamma_weights=dea_weights(lt5))
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC):
        save(figure(run), OUT / "task39.png")
