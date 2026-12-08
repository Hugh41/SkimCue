"""Render the SkimCue benchmark plots and method overview."""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
import numpy as np
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.path import Path as MatplotlibPath
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, QhullError

from plot_helpers import (
    CASES, EXP, FIG, PROJECT, WIDTH, contrasts, ledger, load, loss_parts,
)

BLUE, RED, INK = "#1f77b4", "#d62728", "#243247"
NAVY = "#164974"
MUTE, GRID = "#526175", "#d9dfe7"
COLORS = [BLUE, RED]
MARKERS = ["o", "s", "^"]
COHORT_LABELS = ["8 / 1024", "8 / 1800", "16 / 1024"]
QUOTAS = ["N8_B1024", "N8_B1800"]
EXTERNAL = "skimcue_external_panel_20261126"
MECHANISM = "skimcue_mechanism_panel_20261126"
ASSETS = PROJECT / "resources/illustrations/coastal_scene"
plt.rcParams.update({
    "font.size": 8.8, "axes.labelsize": 8.3, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#738297", "axes.linewidth": .6,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.labelcolor": INK, "pdf.fonttype": 42,
})


PLOT_NAMES = {
    "method": "method_overview",
    "external_pairs": "external_comparison",
    "mechanism_pairs": "mechanism_comparison",
    "traffic_accounting": "traffic_accounting",
    "prototype_profiles": "prototype_profiles",
    "prototype_execution": "execution_replay",
}


def save(fig, name):
    if name == "method":
        for image in fig.axes[0].images:
            image.set_interpolation("none")
    FIG.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"image.composite_image": name != "method"}):
        fig.savefig(FIG / f"{PLOT_NAMES[name]}.pdf", facecolor="white", dpi=320)
    plt.close(fig)


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=.5, ls=(0, (3, 3)), color=GRID)
    ax.tick_params(pad=2.5)


def panel(ax, name, offset=-.27):
    ax.text(.5, offset, name, ha="center", va="top", transform=ax.transAxes, weight="bold")


def handle(label, color, marker=None, ls="-"):
    return Line2D([], [], color=color, marker=marker, mfc="white", ms=4.4, lw=1, ls=ls, label=label)


def legend(fig, handles, y=.99):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y), ncol=len(handles),
               frameon=True, fancybox=False, edgecolor="#a2afbd", framealpha=1,
               borderpad=.35, handletextpad=.45, columnspacing=1.25, handlelength=1.45)


def methodology():
    fig, ax = plt.subplots(figsize=(WIDTH, WIDTH/2.1))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")
    uplink, screening = "#205e8d", "#5e478e"
    selection, execution = "#30654d", "#9a4624"

    def glass(x, y, w, h, *, tint="#f9fcff", alpha=.45, radius=1.05):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                    fc=tint, ec="none", alpha=alpha, zorder=2))

    def label(x, y, text, *, align="left", size=8, color=INK, halo=None):
        artist = ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color, zorder=12)
        if halo:
            artist.set_path_effects([effects.withStroke(linewidth=1.65, foreground=halo)])
        return artist

    def arrow(src, dst, color, *, lw=.8, head=8, halo=None, linestyle="-"):
        patch = FancyArrowPatch(src, dst, arrowstyle="-|>", mutation_scale=head, shrinkA=0, shrinkB=0,
                                color=color, lw=lw, linestyle=linestyle, zorder=7)
        if halo:
            patch.set_path_effects([effects.withStroke(linewidth=lw+1.1, foreground=halo)])
        ax.add_patch(patch)

    def curve(points, color, *, lw=2, head=11, halo=None, linestyle="-"):
        path = MatplotlibPath(points, [MatplotlibPath.MOVETO]+[MatplotlibPath.CURVE4]*(len(points)-1))
        patch = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=head,
                                color=color, lw=lw, linestyle=linestyle, zorder=7)
        if halo:
            patch.set_path_effects([effects.withStroke(linewidth=lw+1.1, foreground=halo)])
        ax.add_patch(patch)

    def straight(x, y, color=MUTE, *, lw=.7, **kwargs):
        ax.plot(x, y, color=color, lw=lw, zorder=6, **kwargs)

    def bar(x, y, w, h, fill, edge):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=.65, zorder=4))

    snapshot = load("paired_execution/terminal_field_figure_input.json")
    structure = load("skimcue_neural_rank_20261126/figure_structure.json")
    layers = structure["layers_output_input"]
    panorama = plt.imread(ASSETS / "water_cutaway_panorama.png")
    ax.imshow(panorama, extent=(0, 100, 0, 100), aspect="auto", interpolation="lanczos", zorder=0)
    catamaran = plt.imread(ASSETS / "webots_white_catamaran.png")
    vessels = ("A", "B", "C", "D")
    positions = [(29, 35), (40, 50), (54.5, 36.5), (55, 51)]
    for i, ((x, y), vessel) in enumerate(zip(positions, vessels)):
        boat = catamaran[:, ::-1] if i % 2 else catamaran
        # Use the original hull alpha for a soft contact shadow on the water plane.
        half_width, half_height = (4.35, 6.9) if i in (0, 2) else (3.75, 5.95)
        # Preserve the shadow's original footprint and feather in scene coordinates.
        mask = Image.fromarray(boat[:, :, 3]).resize((1083, 1196), Image.Resampling.LANCZOS)
        opacity = np.pad(np.asarray(mask).clip(0, 1), 14)
        shadow = np.zeros((*opacity.shape, 4))
        shadow[:, :, :3] = (.035, .16, .19)
        shadow[:, :, 3] = .43*gaussian_filter(opacity, 7)
        ax.imshow(shadow, extent=(x-half_width-.1, x+half_width+1.3, y-4.7, y+2.8),
                  aspect="auto", interpolation="bilinear", zorder=3)
        ax.imshow(boat, extent=(x-half_width, x+half_width, y-half_height, y+half_height),
                  aspect="auto", interpolation="lanczos", zorder=4)
        label(x-half_width-.5, y-3.1, vessel, align="center", size=7.8, color="white", halo=NAVY)
    label(3.75, 73.1, "Gateway", color=NAVY, halo="white")
    curve([(8.8, 65.7), (11, 82), (15, 90), (22.5, 90)], uplink, lw=2.5, halo="#dcecf7")
    curve([(38.6, 55.5), (35, 65.4), (20, 59.6), (9.3, 64.8)], uplink, lw=1.25, head=9,
          halo="#edf6fb", linestyle=(0, (3.5, 2)))
    curve([(9.3, 62.2), (18, 53.4), (27, 59.1), (31.1, 41.0)], execution, lw=1.2, head=8.5,
          halo="#fff2e5", linestyle=(0, (3.5, 2)))
    label(25.9, 62.7, r"Report $n_{\rm report}^{\rm IP}$", align="center", size=7.7, color=uplink, halo="white")
    label(14.9, 56.9, r"Grant $n_{\rm grant}^{\rm IP}$", align="center", size=7.7, color=execution, halo="white")

    # Keep the replay in map coordinates, separate from the perspective of the illustration.
    glass(3.2, 23.7, 19.0, 27.8, tint="#edf6fc", alpha=.43)
    field = fig.add_axes([.037, .299, .131, .183])
    extent = snapshot["extent_m"]
    density = field.imshow(np.asarray(snapshot["field_xy"]).T, origin="lower",
                           extent=(0, extent, 0, extent), vmin=0, vmax=snapshot["density_scale_max"],
                           cmap="viridis", interpolation="nearest", alpha=.89)
    field.set(xticks=[], yticks=[])
    field.set_title("Terminal field", fontsize=7.9, pad=2.2, color=NAVY)
    field.spines[:].set_visible(False)
    along, across = snapshot["footprint_sigma_m"]
    label_positions = [(.29, .23), (.12, .82), (.85, .38), (.94, .49)]
    for (x, y, yaw), vessel, position in zip(snapshot["terminal_poses_xy_yaw"], vessels, label_positions):
        field.add_patch(Ellipse((x, y), 2*along, 2*across, angle=np.degrees(yaw), fill=False,
                                ec="white", lw=.8, ls=(0, (2, 1.4)), zorder=4))
        field.plot(x, y, marker="s", ms=3.75, mfc=RED, mec="white", mew=.55, zorder=5)
        name = field.annotate(vessel, (x, y), xytext=position, textcoords="axes fraction",
                              ha="center", va="center", color=NAVY, fontsize=7.5, zorder=8,
                              arrowprops={"arrowstyle": "-", "color": "white", "lw": .55,
                                          "shrinkA": 3.4, "shrinkB": 2.6})
        name.set_path_effects([effects.withStroke(linewidth=1.7, foreground="white")])
    for report in snapshot["arrived_reports"]:
        field.plot(*report["xy_m"], marker="D", ms=4, mfc="#ffd783", mec=INK, mew=.65, zorder=6)
    scale = fig.colorbar(density, cax=fig.add_axes([.159, .333, .007, .134]), ticks=[])
    scale.outline.set_linewidth(.45)
    label(19.5, 47.8, "U/m²", align="center", size=7.3, color=NAVY, halo="#e3eef1")
    label(19.5, 42.3, "High", align="center", size=7.25, color=NAVY, halo="#e3eef1")
    label(19.5, 35.8, "Low", align="center", size=7.25, color=NAVY, halo="#e3eef1")
    ax.plot(4.9, 28.3, marker="D", mfc="#ffd783", mec=INK, ms=3.8, lw=0, zorder=9)
    label(6, 28.3, "Report", size=7.35, color=NAVY, halo="#e3eef1")
    ax.plot(13.7, 28.3, marker="s", color=RED, mec="white", ms=4.2, lw=0, zorder=9)
    label(14.75, 28.3, "Vessel", size=7.35, color=NAVY, halo="#e3eef1")
    straight([8.3, 10.3], [25.1, 25.1], NAVY, linestyle=(0, (2, 1.4)))
    label(10.95, 25.1, "Footprint", size=7.35, color=NAVY, halo="#e3eef1")

    label(29.9, 90, r"$b_q=\Phi(\mathcal{H}_q^G)$", align="center", size=9.2, color=uplink)
    arrow((36.9, 90), (40.2, 90), uplink, lw=1.6, head=9)
    straight([40.2, 40.2], [70, 90], screening)
    label(31, 78.2, r"$u,\mathcal{Q}_q$", align="center", size=7.7, color=NAVY)
    arrow((35, 78.2), (39.9, 78.2), uplink, lw=.95)

    # Each bar uses the same height per neuron, including the concatenation and scalar output.
    branches = [("report", "r", "#e7def6", "#cbbbe7"),
                ("command", "d", "#dbd0ef", "#bba7de"),
                ("team", "c", "#cec0e7", "#a992d2")]
    centers, unit, width = (89, 79.5, 70), .50, 1.65
    xl, xh, xc, xf, xo = 46.1, 58.5, 69.4, 78.8, 88.2
    mid = centers[1]
    ncat, nfuse = layers["combine"][1], layers["combine"][0]
    top = mid+unit*ncat/2
    for (name, sub, input_tone, output_tone), y in zip(branches, centers):
        hidden, features = layers[name]
        hi, hh = unit*features, unit*hidden
        bar(xl, y-hi/2, width, hi, input_tone, screening)
        bar(xh, y-hh/2, width, hh, output_tone, screening)
        arrow((40.2, y), (xl-.2, y), screening, lw=.65, head=6.5)
        label(43.65, y+3.0, rf"$x_{sub}\in\mathbb{{R}}^{{{features}}}$", align="center", size=7.5)
        arrow((xl+width, y), (xh-.2, y), screening, lw=.65, head=6.5)
        top -= hh
        bar(xc, top, width, hh, output_tone, screening)
        arrow((xh+width, y), (xc-.2, top+hh/2), screening, lw=.65, head=6.5)
        label(63.8, y+3.2, rf"$h_{sub}\in\mathbb{{R}}^{{{hidden}}}$", align="center", size=7.5)
    label(53.0, 96.3, r"$\mathrm{Normalize},\ W_g,b_g,\tanh$", align="center", size=7.55, color=screening)
    label(71.4, 94.5, rf"$[h_r;h_d;h_c]\in\mathbb{{R}}^{{{ncat}}}$", align="center", size=7.55)
    bar(xf, mid-unit*nfuse/2, width, unit*nfuse, "#9e88cc", screening)
    label(80.2, 88.1, rf"$h_f\in\mathbb{{R}}^{{{nfuse}}}$", align="center", size=7.55)
    arrow((xc+width, mid), (xf-.2, mid), screening, lw=.65, head=6.5)
    label(75.0, 74.6, r"$W_f,b_f,\tanh$", align="center", size=7.4)
    scalar = unit*layers["output"][0]
    bar(xo, mid-scalar/2, width, scalar, screening, screening)
    arrow((xf+width, mid), (xo-.2, mid), screening, lw=.65, head=6.5)
    label(85.0, 83.8, r"$w_o,b_o$", align="center", size=7.4)
    label(89, 88.5, r"$\widehat y\in\mathbb{R}$", align="center", size=8)

    neck = xo+width/2
    arrow((neck, mid-.5), (neck, 73), screening, lw=1.8, head=9)
    ax.add_patch(Polygon([(neck-2, 72.4), (neck+2, 72.4), (neck+.54, 67.6), (neck+.54, 65.6),
                          (neck-.54, 65.6), (neck-.54, 67.6)], ec=screening, fc="#cdbfea", lw=.75, zorder=4))
    label(85.9, 68.8, r"$\mathcal{S}_q=\mathrm{TopK}_{\rm wait}(\widehat y;\mathcal{U}_q^{\rm adm})$",
          align="right", size=8, color=screening, halo="#d7e5ee")
    curve([(neck, 65.4), (neck, 59.5), (90.7, 63), (90.7, 55.1)], selection, lw=2.2, halo="#f6faf8")
    curve([(40.2, 69.9), (40.2, 57.9), (52, 58.4), (64, 58.4),
           (77, 58.4), (86.7, 58.4), (90, 55.1)], uplink, lw=.95, head=7.5)
    label(61, 62.7, "Full admissible bank", align="center", size=7.65, color=NAVY)

    glass(60.2, 29.9, 32.3, 25.2, tint="#f7fbf7", alpha=.44)
    ax.plot(90.7, 53.8, "o", ms=4.0, mfc="#f8fbf7", mec=selection, mew=.85, zorder=8)
    arrow((90.1, 54.0), (83.5, 52.8), selection, lw=1.45, head=8, halo="#e9f2ee")
    arrow((90.4, 53.1), (83.5, 46.6), selection, lw=1.25, head=8, halo="#e9f2ee", linestyle=(0, (3, 2)))
    label(86.7, 55.1, r"$p_r$", align="center", size=7.55, color=selection, halo="#ebf4ef")
    label(89.9, 46.3, r"$1-p_r$", align="center", size=7.55, color=selection, halo="#ebf4ef")
    label(82.75, 52.8, "Arrived scalar", align="right", size=7.75, halo="#ebf4ef")
    label(82.75, 46.6, "No report", align="right", size=7.75, halo="#ebf4ef")
    straight([73.1, 70.4, 70.4, 74.9], [52.8, 52.8, 46.6, 46.6], "#e9f2ee", lw=2.0)
    straight([73.1, 70.4, 70.4, 74.9], [52.8, 52.8, 46.6, 46.6], selection, lw=.95)
    arrow((70.4, 49.7), (66.15, 42.4), selection, lw=1.35, head=8.5, halo="#e9f2ee")
    label(75.1, 40.1, r"$\widehat Q_q(u)=\sum_s w_s[\widehat A_q^{u,s}+\lambda_B\widehat C_q^{u,s}+\widehat V_{\rm tail}]$",
          align="center", size=8.65, halo="#ebf4ef")
    arrow((75.5, 38.0), (75.5, 35.5), selection, lw=1.4, halo="#e9f2ee")
    label(75.0, 32.65, r"$\widehat u_q\in\underset{u\in\mathcal{A}_q}{\mathrm{arg\,min}}\,\widehat Q_q(u)$",
          align="center", size=8.9, color=selection, halo="#ebf4ef")
    curve([(67.7, 32.9), (65.4, 31.5), (63.1, 31.8), (60.8, 33.0)], execution, lw=2.1,
          head=.1, halo="#fff1e5")
    curve([(60.8, 33.0), (59.8, 33.6), (58.9, 35), (57.9, 36.0)], execution, lw=2.1,
          halo="#fff1e5", linestyle=(0, (2.5, 1.4)))
    label(48.0, 24.9, r"Command $n_{\rm full}^{\rm IP}$ / Renewal $n_{\rm renew}^{\rm IP}$",
          align="center", size=7.6, color=execution, halo="#fff2e5")
    straight([58.6, 61.6], [26, 32.7], "#fff1e5", lw=1.55)
    straight([58.6, 61.6], [26, 32.7], execution, lw=.65)

    # The timing annotations sit within the front face, leaving the right face exposed.
    glass(2.6, 6.4, 77.8, 14.0, tint="#e9f3ec", alpha=.46)
    palette = {"grant": "#f1d5ba", "report": "#bfd9ee", "full": "#edbd9c", "renew": "#f4d4bc"}
    names = {"grant": "Grant", "report": "Report", "full": "Command", "renew": "Renewal"}
    for kind, x in [("grant", 13.7), ("report", 22.8), ("full", 40.0), ("renew", 52.2)]:
        packet_width = .183*structure["ip_bytes"][kind]
        bar(x, 15.05, packet_width, 4.2, palette[kind], uplink if kind == "report" else execution)
        label(x+packet_width/2, 17.15, names[kind], align="center", size=7.7)
    label(3.6, 17.15, r"Link $\mathcal{Q}_q$", size=8.0, color=NAVY, halo="#e7f2ed")
    label(51.26, 17.15, "/", align="center", size=8.9, color=execution, halo="#e7f2ed")
    straight([44.5, 44.5], [15.05, 11.9], execution, lw=.65)
    arrow((11.65, 11.9), (79.5, 11.9), NAVY, lw=.85, halo="#d3e9e1")
    straight([13.7, 13.7], [11.12, 12.7], NAVY)
    label(13.7, 8.7, r"$t_q$", align="center", size=7.9, halo="#e7f2ed")
    label(64, 18.6, r"$t_{q+1}=t_q+\tau_q$", size=8.15, color=NAVY, halo="#e7f2ed")
    straight([64, 77], [9.9, 9.9], execution, lw=1.5)
    straight([64, 64], [11.9, 9.9], execution, lw=.65)
    ax.plot(64, 9.9, "o", color=execution, ms=2.6, zorder=8)
    straight([77, 77], [9.3, 12.5], NAVY, linestyle=(0, (2, 1.5)))
    label(70.6, 14.9, r"$\ell_j^a=L_c-d_0$", align="center", size=8.05, color=execution, halo="#e7f2ed")
    straight([70.6, 70.6], [13.1, 9.9], execution, lw=.5)
    label(64, 7.25, r"$t_q+d_0$", align="center", size=7.55, halo="#e7f2ed")
    label(77, 7.25, r"$t_q+L_c$", align="center", size=7.55, halo="#e7f2ed")
    # Overlay the scheduling, observation-value, and matched-benchmark annotations.
    glass(1.75, 92.6, 39.25, 6.8, tint="#f4f8fc", alpha=.64)
    label(3.0, 97.6, "Joint scheduling", size=7.5, color=uplink)
    label(16.5, 97.55, r"$(a_q,d_q,g_q,\tau_q)$", size=7.7)
    arrow((27.7, 97.55), (30.2, 97.55), uplink, lw=.8, head=6.5)
    label(31.2, 97.55, r"$\min\, J_T(\mu)$", size=7.7)
    label(3.0, 94.38, "Shared service", size=7.1, color=uplink)
    label(16.5, 94.38, "Command validity", size=7.1, color=execution)
    label(31.2, 94.38, "Storage", size=7.1, color=selection)

    # Opposing arrows encode the algebraic signs, with no quantitative scale.
    glass(13.1, 65.9, 25.7, 9.0, tint="#f4f8fc", alpha=.64)
    label(25.95, 73.0, "Report value vs. cost", align="center", size=7.35, color=NAVY)
    label(25.95, 69.1, r"$\Delta_{\rm obs}=I_0-D_{\rm exec}-\lambda_B\mathbb{E}[C_{\rm obs}]$",
          align="center", size=7.45)
    arrow((18.8, 67.0), (22.4, 67.0), uplink, lw=1.0, head=6)
    arrow((33.0, 67.0), (29.4, 67.0), execution, lw=1.0, head=6)

    glass(82.8, 1.55, 15.9, 21.1, tint="#f4f9f6", alpha=.67)
    label(90.75, 20.4, "Paired validation", align="center", size=7.45, color=selection)
    label(90.75, 16.65, "Same realization", align="center", size=7.15)
    ax.plot(85.05, 13.6, "o", ms=3.0, color=selection, zorder=8)
    straight([85.05, 85.05], [13.6, 5.15], selection, lw=.8)
    arrow((85.05, 10.7), (87.0, 10.7), selection, lw=.8, head=6)
    arrow((85.05, 5.15), (87.0, 5.15), uplink, lw=.8, head=6)
    label(88.05, 10.68, "SkimCue", size=7.25, color=selection)
    label(88.05, 5.15, "Reference", size=7.25, color=uplink)

    save(fig, "method")


def absolute(groups, case, arm, key):
    return np.array([r["records"][arm]["metrics"][key] for r in groups if r["case"]["name"] == case])


def external():
    groups = ledger(f"{EXTERNAL}/groups.jsonl")
    refs = ["pomcp256", "qmdp", "cao", "age"]
    names = ["POMCP", "QMDP", "Cao", "Age"]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.93))
    fig.subplots_adjust(left=.069, right=.985, bottom=.31, top=.78, wspace=.47)
    settings = [("J", "Priced loss (U·s)"), ("terminal_mass", "Terminal mass (U)")]
    x = np.arange(len(refs))
    for row, (key, unit) in enumerate(settings):
        for col, (case, quota) in enumerate(zip(QUOTAS, [1024, 1800])):
            ax = axes[2*row+col]
            samples = np.array([absolute(groups, case, ref, key) for ref in refs])
            mean, std = samples.mean(axis=1), samples.std(axis=1, ddof=1)
            proposed = absolute(groups, case, "candidate", key)
            m, sd = proposed.mean(), proposed.std(ddof=1)
            low = min((mean-std).min(), m-sd)
            high = max((mean+std).max(), m+sd)
            pad = (high-low)*.09
            ax.axhspan(m-sd, m+sd, color=RED, alpha=.13, lw=0)
            ax.axhline(m, color=RED, lw=1, ls="--")
            ax.errorbar(x, mean, yerr=std, fmt="o", color=BLUE, mfc="white",
                        ms=4, capsize=2, linewidth=.85)
            ax.set(xticks=x, xticklabels=names, xlim=(-.36, len(refs)-.64),
                   ylim=(low-pad, high+pad), ylabel=unit if col == 0 else "")
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xticks(x, names, rotation=24, ha="right")
            grid(ax)
            panel(ax, f"({chr(97+2*row+col)}) {quota} bit/s", -.49)
    legend(fig, [handle("Reference mean and SD", BLUE, "o"),
                 Patch(facecolor=RED, alpha=.18, label="SkimCue mean ± SD"),
                 handle("SkimCue mean", RED, ls="--")], y=.99)
    save(fig, "external_pairs")


def mechanism():
    groups = ledger(f"{MECHANISM}/groups.jsonl")
    csv = contrasts(f"{MECHANISM}/contrasts.csv", ("case", "mean_change", "lower95", "upper95"))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.02))
    fig.subplots_adjust(left=.105, right=.983, bottom=.29, top=.79, wspace=.42)
    for i, (ax, case) in enumerate(zip(axes, CASES)):
        averages = []
        for arm, color in zip(["ask_type", "skimcue"], COLORS):
            xy = np.column_stack((absolute(groups, case, arm, "task_IP_bytes")/1000,
                                  absolute(groups, case, arm, "A")))
            if len(xy) >= 3:
                try:
                    hull = xy[ConvexHull(xy).vertices]
                except QhullError:
                    pass  # A degenerate subset still has valid trial points.
                else:
                    ax.fill(*hull.T, fc=color, ec=color, alpha=.14, lw=.75, zorder=1)
            ax.scatter(*xy.T, marker=MARKERS[i], s=12, fc=color, ec="none", alpha=.48, zorder=3)
            averages.append(xy.mean(axis=0))
        ax.annotate("", averages[1], averages[0], zorder=4,
                    arrowprops={"arrowstyle": "->", "color": INK, "lw": .85, "shrinkA": 4, "shrinkB": 4})
        for point, color in zip(averages, COLORS):
            ax.scatter(*point, marker=MARKERS[i], s=34, facecolors="white", edgecolors=color, lw=1.15, zorder=5)
        burden = csv[case, "ask_type", "A"][0]
        traffic_change = csv[case, "ask_type", "task_IP_bytes"][0]
        ax.set_title(f"{traffic_change:+,.0f} B  ·  {burden:+.2f}% burden", fontsize=8.1, pad=3)
        ax.set_xlabel("Task traffic (kB)")
        if i == 0:
            ax.set_ylabel("Burden (U·s)")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        grid(ax, "both")
        panel(ax, f"({chr(97+i)}) {COHORT_LABELS[i]}", -.41)
    legend(fig, [handle("Ask-type", BLUE, "o", ""), handle("SkimCue", RED, "s", "")])
    save(fig, "mechanism_pairs")


def traffic():
    groups = ledger(f"{MECHANISM}/groups.jsonl")
    fig = plt.figure(figsize=(WIDTH/2, 2.70))
    cost = fig.add_axes([.237, .632, .741, .211])
    for i, case in enumerate(CASES):
        burden, traffic_cost = loss_parts(groups, case, "skimcue", "ask_type")
        total = burden+traffic_cost
        cost.barh(i, burden, .42, fc=RED, alpha=.34, ec=RED)
        cost.barh(i, traffic_cost, .42, left=burden, fc=RED)
        cost.annotate(f"{traffic_cost:+.3f}%", (total, i), (total-.30, i),
                      color=RED, ha="right", va="center", fontsize=7.6,
                      arrowprops={"arrowstyle": "-", "color": RED, "lw": .6})
        cost.text(-.47, i, f"{total:.2f}%", color=INK, ha="right", va="center", fontsize=7.6)
    cost.set(xticks=[-8, -4, 0], xlim=(-10, .25), yticks=range(3), yticklabels=COHORT_LABELS,
             ylim=(2.6, -.6), xlabel="Loss contribution (%)")
    cost.tick_params(axis="y", length=0)
    cost.spines["left"].set_visible(False)
    cost.xaxis.labelpad = 1
    grid(cost, "x")
    fig.text(.56, .481, "(a) Loss decomposition", ha="center", weight="bold")
    legend(fig, [Patch(facecolor=RED, alpha=.34, label="Burden term"),
                 Patch(facecolor=RED, label="Priced traffic term")], y=.999)

    mix = fig.add_axes([.237, .136, .741, .243])
    packet_mix = EXP / MECHANISM / "packet_mix.json"
    if packet_mix.is_file():
        mix_by_arm = {entry["arm"]: entry for entry in load(f"{MECHANISM}/packet_mix.json")}
        means = [[round(mix_by_arm[arm][category]) for category in ("observations", "guidance")]
                 for arm in ("ask_type", "skimcue")]
    else:
        means = [[2661, 1798], [293, 1858]]  # Rounded benchmark values for rendering from the archive.
    x = np.arange(2)
    for i, (row, color) in enumerate(zip(means, COLORS)):
        pos = x+(i-.5)*.33
        mix.bar(pos, row, width=.30, fc=color, alpha=.28, ec=color, linewidth=.8)
        mix.plot(pos, row, color=color, marker=MARKERS[i], mfc="white", ms=3.8, lw=.8)
        for xi, value in zip(pos, row):
            mix.annotate(str(value), (xi, value), (0, 4), textcoords="offset points",
                         ha="center", va="bottom", color=color, fontsize=7.6)

    mix.set(xticks=x, xticklabels=["Grant + report", "Command + renewal"], ylabel="Mean IP bytes",
            ylim=(0, 3470), yticks=[0, 1500, 3000], xlim=(-.45, 1.45))
    grid(mix)
    mix.legend(handles=[handle("Ask-type", BLUE, "o"), handle("SkimCue", RED, "s")],
               loc="lower center", bbox_to_anchor=(.5, .99), ncol=2,
               frameon=True, fancybox=False, edgecolor="#a2afbd", framealpha=1,
               borderpad=.28, handletextpad=.35, columnspacing=1.1, fontsize=7.5)
    fig.text(.56, .017, "(b) Packet mix, 16 robots", ha="center", weight="bold")
    save(fig, "traffic_accounting")


def profiles():
    plan = load("joint_event_20261121/plan.json")["cases"]
    metrics = load("joint_event_20261121/analysis.json")["per_case"]
    if (EXP / "joint_event_20261121/profile_plot_inputs.json").is_file():
        values = load("joint_event_20261121/profile_plot_inputs.json")
    else:
        raw = load("profile_labels/profile_label_audit.json")
        values = raw["plots"]["joint_profile_landscape_clarity_20261122"]["numeric_inputs"]
    from matplotlib.colors import LinearSegmentedColormap
    signed = LinearSegmentedColormap.from_list("signed", [RED, "#ffffff", BLUE])
    bound = math.ceil(max(abs(np.array(values[key])).max() for key in ("J", "terminal")))
    fig = plt.figure(figsize=(WIDTH, 3.41))
    side = fig.add_axes([.026, .201, .273, .637])
    side.set(xlim=(0, 1), ylim=(13.5, -.5))
    side.axis("off")
    xs = [.043, .19, .34, .48, .65, .81, .98]
    for x, title in zip(xs, ["ID", "Robots", "m", "s", "bit/s", "Loss", "Env."]):
        side.text(x, -.94, title, ha="center", weight="bold", fontsize=7.5)
    for i, p in enumerate(plan):
        if i%2:
            side.axhspan(i-.5, i+.5, color="#f0f3f7")
        env = "D+O" if p["outage"] else "D" if p["dynamic"] else "N"
        for x, value in zip(xs, [f"{i+1:02d}", p["N"], int(p["L"]), int(p["T"]), p["B"], p["loss"], env]):
            side.text(x, i, str(value), ha="center", va="center", fontsize=8)
    for x, key, title in [(.326, "J", "(a) Priced loss"), (.53, "terminal", "(b) Terminal mass")]:
        ax = fig.add_axes([x, .201, .184, .637])
        a = np.array(values[key])
        im = ax.imshow(a, cmap=signed, vmin=-bound, vmax=bound, aspect="auto")
        ax.set(xticks=range(3), xticklabels=["Periodic", "Age", "Separate"], yticks=[])
        ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(a):
            ax.text(j, i, f"{value:+.1f}", color="white" if abs(value)>.72*bound else INK,
                    ha="center", va="center", fontsize=7.8)
        panel(ax, title, -.20)
    cb = fig.colorbar(im, cax=fig.add_axes([.733, .234, .012, .57]), ticks=[-bound, 0, bound])
    cb.ax.tick_params(labelsize=7.5, pad=2)
    cb.set_label("%", rotation=0, labelpad=2, fontsize=7.7)
    ax = fig.add_axes([.815, .201, .165, .637])
    for i, cond in enumerate(plan):
        a, b = [metrics[cond["name"]][key]["bytes"]/1000 for key in ["separated", "joint"]]
        ax.plot([a, b], [i, i], color="#a7b2c0", lw=.8)
        ax.plot(a, i, "s", color=BLUE, ms=3.6, mfc="white")
        ax.plot(b, i, "o", color=RED, ms=3.6, mfc="white")
    ax.set(ylim=(13.5, -.5), yticks=[], xlabel="Task traffic (kB)")
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    panel(ax, "(c) Task traffic", -.20)
    fig.text(.025, .105, "Loss: packet erasure probability\nN: nominal · D: dynamic · O: outage", fontsize=7.7)
    legend(fig, [handle("Separate scheduling", BLUE, "s"), handle("Joint scheduling", RED, "o")])
    save(fig, "prototype_profiles")


def execution():
    selection = load("paired_execution/illustration_selection.json")
    duration, extent, quota = (selection["case"][key] for key in ("T", "L", "B"))
    modes = [("separated", BLUE, "--"), ("joint", RED, "-")]
    data = {}
    for mode, _, _ in modes:
        item = load(f"paired_execution/illustration/{mode}.json")
        data[mode] = {name: np.asarray(item[name]) for name in ("trajs", "masses", "final_field")}
        data[mode]["events"] = item["events"]
    vmax = max(row["final_field"].max() for row in data.values())
    fig = plt.figure(figsize=(WIDTH, 4.02))
    dashes = [(0, (3, 1.5)), (0, (1.2, 1.2)), (0, (4, 1, 1, 1)), (0, (2, 1, 1, 1))]
    for i, (mode, color, _) in enumerate(modes):
        x0 = .005 + i*.347
        row = data[mode]
        field = row["final_field"].T
        dy = extent/field.shape[0]
        dx = extent/field.shape[1]
        xg, yg = np.meshgrid(np.arange(field.shape[1])*dx+dx/2, np.arange(field.shape[0])*dy+dy/2)
        surface = fig.add_axes([x0+.068, .636, .272, .331], projection="3d")
        heatmap = surface.plot_surface(xg, yg, field, cmap="viridis", vmin=0, vmax=vmax,
                                       linewidth=0, antialiased=False, rcount=field.shape[0],
                                       ccount=field.shape[1], rasterized=True)
        surface.set(xlim=(0, extent), ylim=(0, extent), zlim=(0, vmax),
                    xticks=[0, 1, 2, extent], yticks=[0, 1, 2, extent], zticks=[0, .5, 1])
        surface.set_xlabel("x (m)", labelpad=-8, fontsize=7.5)
        surface.set_ylabel("y (m)", labelpad=-8, fontsize=7.5)
        surface.tick_params(axis="both", pad=-3, labelsize=7.2, colors=INK)
        surface.set_box_aspect((1, 1, .62), zoom=1.13)
        surface.set_proj_type("ortho")
        surface.view_init(elev=28, azim=-56)
        for axis in (surface.xaxis, surface.yaxis, surface.zaxis):
            axis.pane.set_facecolor("#f1f4f7")
            axis.pane.set_edgecolor("#9baaba")
            axis.line.set_color("#738297")
            axis.line.set_linewidth(.55)
            axis._axinfo["grid"].update(color=GRID, linewidth=.52)

        ax = fig.add_axes([x0+.012, .751, .106, .151])
        ax.imshow(field, origin="lower", extent=(0, extent, 0, extent),
                  vmin=0, vmax=vmax, cmap="viridis", alpha=.33, interpolation="nearest")
        targets = [p["goal"] for p in row["events"]["packets"] if p["delivered"] and p.get("goal")]
        if targets:
            ax.scatter(*np.asarray(targets).T, marker="+", s=13, color=INK, lw=.6, alpha=.85)
        for robot, track in enumerate(row["trajs"].transpose(1, 0, 2)):
            xx, yy = track[:, :2].T
            ax.plot(xx, yy, color="white", lw=1.55, alpha=.85)
            ax.plot(xx, yy, color=color, lw=.95, ls=dashes[robot])
            ax.plot(xx[0], yy[0], "D", mfc="white", color=color, ms=2.95, mew=.62)
            ax.plot(xx[-1], yy[-1], "s", mfc=color, mec="white", mew=.38, ms=2.8)
        ax.set(xticks=[0, extent], yticks=[0, extent], xlim=(0, extent), ylim=(0, extent))
        ax.set_title("Paths (m)", fontsize=7.3, pad=2)
        ax.tick_params(pad=.75, labelsize=7.1)
        for spine in ax.spines.values():
            spine.set_visible(True)
        fig.text(x0+.177, .588, ["(a) Separate execution", "(b) Joint execution"][i],
                 ha="center", weight="bold")
    cb = fig.colorbar(heatmap, cax=fig.add_axes([.694, .706, .011, .170]), ticks=[0, .5, 1])
    cb.ax.set_title("Density\n(U/m²)", fontsize=7.4, pad=3)
    cb.ax.tick_params(labelsize=7.1, pad=1.5, length=2)
    cb.outline.set_linewidth(.48)

    mass_ax = fig.add_axes([.802, .706, .176, .204])
    for mode, color, style in modes:
        masses = data[mode]["masses"]
        mass_ax.plot(np.linspace(0, duration, len(masses)), masses, style, color=color, lw=1.25)
    mass_ax.axvspan(.2*duration, .75*duration, color="#e8edf3", zorder=0)
    mass_ax.set(xlim=(0, duration), ylabel="Mass (U)", xlabel="Time (s)")
    mass_ax.set_xticks([0, duration/2, duration])
    mass_ax.yaxis.set_major_locator(MaxNLocator(4))
    grid(mass_ax)
    fig.text(.887, .588, "(c) Remaining mass", ha="center", weight="bold")

    left, width = .178, .738
    wire = fig.add_axes([left, .253, width, .251])
    marks = {"Grant": "s", "Report": "o", "Command": "^"}
    ticks = np.arange(0, duration+1, 5)
    for i, (mode, color, _) in enumerate(modes):
        events = data[mode]["events"]
        offset = i*4.65
        wire.axhspan(offset-.51, offset+3.49, color=color, alpha=.11, zorder=0)
        wire.plot([-.133, -.125, -.125, -.133],
                  [offset-.44, offset-.44, offset+3.44, offset+3.44],
                  transform=wire.get_yaxis_transform(), color=INK, lw=.65, clip_on=False)
        wire.text(-.143, offset+1.5, ("Joint" if mode == "joint" else "Separate"), transform=wire.get_yaxis_transform(),
                  ha="right", va="center", weight="bold", fontsize=8.8)
        for query in events["queries"]:
            wire.plot(query["at"], offset, "|", color=INK, ms=5.5, mew=.85, clip_on=False)
        for packet in events["packets"]:
            if not packet["emitted"]:
                continue
            kind = packet["kind"].title()
            if kind not in marks:
                kind = "Command"
            marker = marks[kind]
            y = offset+list(marks).index(kind)+1
            if packet["delivered"]:
                wire.plot(packet["arrival"], y, marker, color=color, ms=4)
            else:
                wire.plot(packet["start"], y, "x", color=color, ms=4.3, mew=.9)
    wire.set(xlim=(0, duration), ylim=(8.19, -.54), xticks=ticks,
             yticks=[0, 1, 2, 3, 4.65, 5.65, 6.65, 7.65],
             yticklabels=["Query", "Grant", "Report", "Command"]*2)
    wire.tick_params(axis="both", length=0, labelbottom=False, labelsize=8.2, pad=3)
    wire.spines[["left", "bottom"]].set_visible(False)
    grid(wire)
    wire.legend(handles=[
        Line2D([], [], color=INK, marker="|", ls="", ms=5, label="Query"),
        Line2D([], [], color=INK, marker="o", ls="", ms=4, label="Packet arrival"),
        Line2D([], [], color=INK, marker="x", ls="", ms=4.4, label="Erased at emission")],
        loc="lower center", bbox_to_anchor=(left+width/2, .518),
        bbox_transform=fig.transFigure, borderaxespad=0,
        ncol=3, frameon=True, fancybox=False, edgecolor="#a2afbd", fontsize=8, handlelength=1.4, columnspacing=1.2)
    fig.text(left+width/2, .238, "(d) Queries and packet timing", ha="center", va="top", weight="bold")

    usage, labels = [], []
    for mode, _, _ in modes:
        metrics = data[mode]["events"]["metrics"]
        usage.append([metrics["charged_second_bits"].get(str(t), 0)*100/quota for t in range(int(duration))])
        labels.append(f"{'Joint' if mode == 'joint' else 'Separate'} ({metrics['task_IP_bytes']:.0f} B)")
    ax = fig.add_axes([left, .110, width, .096], sharex=wire)
    heatmap = ax.imshow(usage, extent=(0, duration, 1.5, -.5), vmin=0, vmax=100,
                        aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set(yticks=[0, 1], yticklabels=labels, xticks=ticks, xlabel="Mission time (s)")
    ax.xaxis.labelpad = .5
    cb = fig.colorbar(heatmap, cax=fig.add_axes([.954, .111, .011, .094]), ticks=[0, 50, 100])
    cb.ax.tick_params(labelsize=8, pad=1, length=2)
    cb.ax.set_title("%", fontsize=8.2, pad=4)
    cb.outline.set_linewidth(.45)
    fig.text(left+width/2, .013, "(e) Quota used per one-second window", ha="center", weight="bold")
    legend(fig, [handle("Separate", BLUE, ls="--"), handle("Joint", RED),
                 handle("Start", INK, "D", ""), handle("Finish", INK, "s", ""),
                 handle("Delivered target", INK, "+", "")], y=1.003)
    save(fig, "prototype_execution")


def main():
    global FIG
    renderers = {
        "method_overview": methodology, "external_comparison": external,
        "mechanism_comparison": mechanism, "traffic_accounting": traffic,
        "execution_replay": execution, "prototype_profiles": profiles,
    }
    parser = argparse.ArgumentParser(description="Render plots from the archived benchmark inputs.")
    parser.add_argument("--plots", nargs="+", choices=renderers,
                        default=["external_comparison", "mechanism_comparison", "traffic_accounting", "execution_replay"])
    parser.add_argument("--output", type=Path, default=PROJECT / "artifacts" / "figures")
    args = parser.parse_args()
    FIG = args.output
    FIG.mkdir(parents=True, exist_ok=True)
    for name in args.plots:
        renderers[name]()
        print(f"Wrote {FIG / (name + '.pdf')}")



if __name__ == "__main__":
    main()
