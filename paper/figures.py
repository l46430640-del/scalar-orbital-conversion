"""Rebuild the two Letter figures from the pair energies and the saved passages."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "physical_checks"
INK, GRAY, B = "#25292a", "#63696a", "#176782"
plt.rcParams.update({
    "font.size": 8, "font.family": "DejaVu Sans", "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "axes.linewidth": .55, "axes.labelcolor": INK, "text.color": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 7.3, "ytick.labelsize": 7.3, "lines.solid_capstyle": "round",
    "path.simplify": False, "savefig.transparent": False,
})


def save(fig, name):
    fig.savefig(HERE / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def levels():
    inkscape = os.getenv("INKSCAPE") or shutil.which("inkscape")
    if not inkscape:
        raise RuntimeError("Set INKSCAPE to the Inkscape executable or add it to PATH.")
    subprocess.run([str(inkscape), "pair-energies.svg", "--export-area-page",
                    "--export-filename=pair-energies.pdf"], cwd=HERE, check=True,
                   env={**os.environ, "SOURCE_DATE_EPOCH": "0"})


def passage():
    summary = json.loads((DATA / "summary.json").read_bytes())
    cases = summary["cases"]
    fig, ax = plt.subplots(figsize=(3.46, 1.94))
    fig.subplots_adjust(left=.155, bottom=.24, top=.96, right=.798)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", length=2.6, width=.55, pad=2.4)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 4, 3
    ax.set(xlim=(-8,20), ylim=(-.10,1.32), xticks=[-5,0,5,10,15,20],
           yticks=[0,.4,.8,1.2], xlabel=r"$(t-t_*)/T$", ylabel=r"$C_B/N_{\rm ref}$ (%)")
    ax.axvline(0, color="#8b9190", lw=.65, ls=(0,(1.4,2)), zorder=0)
    ax.text(.38, .97, r"$t_*$", transform=ax.get_xaxis_transform(), va="top",
            fontsize=8.5, color=GRAY)

    t1, t2 = 15., 20.
    for key, color, style, width, order in (
        ("calibrated", B, "-", .62, 2),
        ("calibrated_off", GRAY, (0,(3,2)), .8, 3),
    ):
        c = cases[key]
        packed = (DATA / c["trace"]).read_bytes()
        assert hashlib.sha256(packed).hexdigest() == c["sha256"]
        rows = np.array(json.loads(gzip.decompress(packed)))
        cols = dict(zip(summary["trace_columns"], rows.T, strict=True))
        x = (cols["elapsed_tau"] + c["absolute_start"] - c["forecast"]["tau"]) / c["clock_width"]
        total = cols["bound_B"] + cols["horizon_B"] + cols["escaped_B"]
        y = total - total[0] + c["initial_net"]
        assert np.all(np.diff(x) > 0) and x[0] <= t1 and np.isclose(x[-1], t2)
        bounds = np.r_[t1, x[(x > t1) & (x < t2)], t2]
        mean = np.trapz(np.interp(bounds, x, y), bounds) / (t2-t1)
        assert np.isclose(mean, c["measured"]["net"], atol=1e-12, rtol=0)
        ax.plot(x, y*100, color=color, ls=style, lw=width, zorder=order)
        if key == "calibrated":
            ax.plot([t1,t1,t2,t2], [.985,1.03,1.03,.985], color=INK, lw=.65, clip_on=False)
            ax.annotate(f"Mean {100*mean:.2f}%", ((t1+t2)/2,1.03), xytext=(0,3),
                        textcoords="offset points", ha="center", fontsize=7)
    ax.text(5, .072, "No pair conversion", color=GRAY, fontsize=7)

    # The prediction has an ordinate but no time coordinate.
    forecast = 100 * cases["calibrated"]["forecast"]["prediction"]
    pos = (1.025, forecast)
    ax.plot(*pos, transform=ax.get_yaxis_transform(), marker="D", ms=3.2,
            mfc="white", mec=INK, mew=.8, clip_on=False)
    ax.annotate("Prediction", pos, xycoords=ax.get_yaxis_transform(), xytext=(4,0),
                textcoords="offset points", va="center", fontsize=7, annotation_clip=False)
    save(fig, "first-passage")


if __name__ == "__main__":
    levels()
    passage()
