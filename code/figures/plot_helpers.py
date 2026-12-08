"""Rebuild the SkimCue benchmark plots from archived results, without running missions."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

PROJECT = Path(__file__).resolve().parents[2]
EXP = PROJECT / "experiments"
FIG = PROJECT / "artifacts" / "figures"
INK, TEAL, BLUE, WARM, GRID = "#22333e", "#176e62", "#416a96", "#a35139", "#dde5e8"
PALE_TEAL, PALE_BLUE, PALE_GREY = "#e6f2ed", "#eaf1f8", "#f0f3f4"
GOLD = "#c68b48"
TRAFFIC_INK = "#75471f"
COMMAND_FILL = "#b8c4cf"
WIDTH = 7.05
STYLES = [(TEAL, "o"), (BLUE, "s"), (WARM, "^")]
QUOTAS = [(1024, "N8_B1024"), (1800, "N8_B1800")]
CASES = ["N8_B1024", "N8_B1800", "N16_B1024"]
CASE_LABELS = ["8 robots / 1024 bit/s", "8 robots / 1800 bit/s", "16 robots / 1024 bit/s"]
PROTOTYPE_REFS = ["periodic", "age", "separated"]
PROTOTYPE_NAMES = ["Periodic", "Age priority", "Separate"]
DENSITY = LinearSegmentedColormap.from_list("density", ["#fcfcf8", "#d2e7e2", "#74aa9b", TEAL, INK])
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9.1,
    "axes.labelsize": 8.7, "xtick.labelsize": 8.4, "ytick.labelsize": 8.4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#82959e", "axes.linewidth": .65, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})


def load(path):
    return json.loads((EXP / path).read_text())


def ledger(path):
    with (EXP / path).open() as entries:
        return [json.loads(line) for line in entries if line.strip()]


def contrasts(path, fields):
    condition, mean, low, high = fields
    with (EXP / path).open(newline="") as source:
        return {(row[condition], row["reference"], row["endpoint"]):
                tuple(float(row[k]) for k in (mean, low, high))
                for row in csv.DictReader(source)}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    plt.close(fig)


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(pad=3)


def panel(ax, title, y=-.27):
    ax.text(.5, y, title, transform=ax.transAxes, ha="center", va="top", weight="bold")


def legend(fig, handles, **kwargs):
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, handlelength=1.7, columnspacing=1.5, **kwargs)


def interval(ax, y, triple, color, marker):
    mean, lo, hi = triple
    ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt=marker, color=color,
                ms=4.4, lw=1.15, capsize=2.4, mfc="white", zorder=4)


def contrast_axis(ax, references, xlim, xticks, guard=False):
    ax.set(xlim=xlim, xticks=xticks, ylim=(len(references)-.45, -.62),
           yticks=range(len(references)), yticklabels=references, xlabel="Paired change (%)")
    grid(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=INK, lw=.65)
    if guard:
        ax.axvline(1, color=WARM, lw=.9, ls="--")
        ax.annotate("+1% guard", (1, 1), xycoords=("data", "axes fraction"),
                    xytext=(-3, 2), textcoords="offset points",
                    color=WARM, fontsize=8, va="bottom", ha="right")


def group_handles(labels):
    return [Line2D([], [], color=color, marker=marker, mfc="white", lw=1, label=label)
            for label, (color, marker) in zip(labels, STYLES)]


def methodology():
    fig = plt.figure(figsize=(WIDTH, 3.95))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.axis("off")

    def rect(x, y, w, h, fill, edge="none", hatch=None, z=1):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge,
                               hatch=hatch, lw=.65, zorder=z))

    def arrow(start, end, color=INK, lw=.85):
        ax.annotate("", end, start,
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8})

    def node(x, y, w, h, value, fill, size=9.3):
        rect(x-w/2, y-h/2, w, h, fill, "#8ca3a9", z=3)
        ax.text(x, y, value, ha="center", va="center", fontsize=size, zorder=4)

    rect(1, 43, 98, 55, "#f6f8f9")
    rect(1, 4, 98, 31, "#f6f8f9")
    ax.text(2.7, 94.5, "Current query", fontsize=9.4, weight="bold")
    ax.text(22, 94.5, "Shared channel and vessel state", fontsize=9.4, weight="bold")
    ax.text(85, 94.5, "Collected mass", fontsize=9.4, weight="bold", ha="center")

    channel_start, channel_end, expiry = 23, 69, 44
    # S-II reports these IP lengths; serialization widths share a common scale.
    packet_bytes = {"Grant": 41, "Report": 81, "Command": 57}
    packet_styles = {"Grant": ("#c9d9e8", BLUE, None),
                     "Report": (BLUE, "none", None),
                     "Command": ("#243d60", "none", None)}
    states = {"Driving": (TEAL, "none", None),
              "Stopped": ("white", "#82959e", None),
              "Bin full": ("#f5e5d8", WARM, "////")}
    scenarios = [
        ("Ask", [("Grant", 24), ("Report", 31), ("Command", 48)],
         [("Driving", 23, 44), ("Stopped", 44, 58), ("Driving", 58, 69)],
         [(23, 0), (44, .38), (58, .38), (69, .88)]),
        ("Send command", [("Command", 24)],
         [("Driving", 23, 55), ("Bin full", 55, 69)],
         [(23, 0), (55, .64), (69, .64)]),
        ("Wait", [], [("Driving", 23, 44), ("Stopped", 44, 69)],
         [(23, 0), (44, .29), (69, .29)]),
    ]
    for i, (label, packets, motion, collection) in enumerate(scenarios):
        top = 88-i*12.2
        rect(2.6, top-9, 94.8, 10, "#ffffff")
        ax.text(3.7, top-4, label, va="center", weight="bold")
        for y, layer in [(top-1.5, "Link"), (top-6, "Vessel")]:
            ax.text(21.4, y, layer, ha="right", va="center", fontsize=8)
            rect(channel_start, y-1.65, channel_end-channel_start, 3.3, PALE_GREY)
        for kind, left in packets:
            width = .135*packet_bytes[kind]
            rect(left, top-3.15, width, 3.3, *packet_styles[kind], z=3)
        for state, left, right in motion:
            fill, edge, hatch = states[state]
            rect(left, top-7.65, right-left, 3.3, fill, edge, hatch, z=3)

        times, amounts = np.asarray(collection).T
        spark_x = np.interp(times, [channel_start, channel_end], [75.6, 96])
        spark_y = top-7.2+amounts*6.9
        tint = [TEAL, BLUE, INK][i]
        ax.plot([75, 96.4], [top-7.2]*2, color="#a9b6bb", lw=.55, zorder=2)
        ax.plot(spark_x, spark_y, color=tint, lw=1.45, zorder=3)
        ax.plot(spark_x[-1], spark_y[-1], marker=["o", "s", "D"][i], ms=3.3, color=tint, zorder=3)

    ax.plot([expiry]*2, [54, 91], ls="--", lw=1.0, color=WARM, zorder=5)
    ax.text(expiry, 91.1, "Held command expires", color=WARM, ha="center", va="bottom",
            fontsize=8.2, bbox={"facecolor": "#f6f8f9", "edgecolor": "none", "pad": 1}, zorder=6)
    arrow((channel_start, 52.1), (channel_end+.4, 52.1))
    ax.text(70.7, 52.1, "Time", va="center", fontsize=8.4)

    key_groups = [
        ("Link", PALE_BLUE, 4, 43, [12, 23, 35], packet_styles),
        ("Vessel", PALE_TEAL, 50, 46, [61, 73, 86], states),
    ]
    for group, background, left, width, entries, styles in key_groups:
        rect(left, 44.9, width, 4.8, background)
        ax.text(left+1.2, 47.25, group, fontsize=8.1, va="center", weight="bold")
        for x, (label, (fill, edge, hatch)) in zip(entries, styles.items()):
            rect(x, 46, 3.2, 2.5, fill, edge, hatch)
            ax.text(x+4.2, 47.25, label, fontsize=8.1, va="center")
    ax.text(50, 39.8, "(a) Candidate timing and collection", ha="center", weight="bold")

    headings = [(12, "Root intent"), (31, "At next query"), (50, "Follow-up action"),
                (67, "Leaf loss"), (86.6, "Weight & select root")]
    for x, title in headings:
        ax.text(x, 32.6, title, ha="center", va="center", weight="bold", fontsize=8.8)

    node(12, 20, 13, 7, r"$u$  (Ask)", PALE_BLUE)
    node(31, 25.2, 16, 5.9, "Report arrived", PALE_TEAL)
    node(31, 15, 16, 5.9, "No report", PALE_GREY)
    node(50, 25.2, 14, 6.8, "Replan with\nreport", PALE_TEAL, size=8.4)
    node(50, 15, 14, 6.8, "Replan from\nforecast", PALE_GREY, size=8.4)
    node(67, 25.2, 11.5, 6.6, "Burden +\ntraffic + tail", PALE_TEAL)
    node(67, 15, 11.5, 6.6, "Burden +\ntraffic + tail", PALE_GREY)
    node(86.6, 20, 18, 10, r"$\arg\min_u\,\widehat Q_q(u)$" + "\nApply selected root", PALE_BLUE)
    for y in (25.2, 15):
        arrow((18.7, 20), (22.7, y))
        arrow((39.3, y), (42.7, y))
        arrow((57.3, y), (60.9, y))
        arrow((73.1, y), (77.25, 20+(y-20)*.48))
    ax.plot([86.6, 86.6, 12], [14.75, 7.3, 7.3], color=INK, lw=.85)
    arrow((12, 7.3), (12, 16.1))
    ax.text(50, 7.25, "Next query", ha="center", va="center", fontsize=8.6,
            bbox={"facecolor": "#f6f8f9", "edgecolor": "none", "pad": 1.4}, zorder=5)
    ax.text(50, .5, "(b) Two-stage search", ha="center", va="bottom", weight="bold")
    save(fig, "method")


def external():
    rows = contrasts("skimcue_external_panel_20261126/contrasts.csv",
                     ("condition", "mean_pct", "lower95_pct", "upper95_pct"))
    refs = ["pomcp256", "qmdp", "cao", "age"]
    labels = ["POMCP (256 samples)", "QMDP-style", "Cao-style", "Age priority"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.20))
    fig.subplots_adjust(left=.19, right=.967, bottom=.26, top=.79, wspace=.18)
    for i, (ax, key, title, limits) in enumerate(zip(
            axes, ["J", "terminal_mass"], ["(a) Priced mission loss", "(b) Terminal mass"],
            [(-17.4, .65), (-19.8, 2.7)])):
        contrast_axis(ax, labels if i == 0 else [""]*4, limits, [-15, -10, -5, 0], i == 1)
        for j, (_, case) in enumerate(QUOTAS):
            for y, ref in enumerate(refs):
                interval(ax, y+(j-.5)*.28, rows[case, ref, key], *STYLES[j])
        panel(ax, title, -.35)
    legend(fig, group_handles(["1024 bit/s", "1800 bit/s"]))
    save(fig, "external_pairs")


def mechanism():
    rows = contrasts("skimcue_mechanism_panel_20261126/contrasts.csv",
                     ("case", "mean_change", "lower95", "upper95"))
    refs = ["ask_type", "separated", "periodic", "execution_delay_control"]
    labels = ["Ask-type adapter", "Separate scheduling", "Periodic round robin", "Delay control"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.30))
    fig.subplots_adjust(left=.19, right=.975, bottom=.255, top=.79, wspace=.18)
    for i, (ax, key, title, ticks) in enumerate(zip(
            axes, ["A", "terminal_mass"], ["(a) Cumulative burden", "(b) Terminal mass"],
            [[-18, -12, -6, 0], [-30, -20, -10, 0, 10]])):
        contrast_axis(ax, labels if i == 0 else [""]*4,
                      (-19, 3) if i == 0 else (-33, 13.5), ticks, i == 1)
        for j, case in enumerate(CASES):
            for y, ref in enumerate(refs):
                interval(ax, y+(j-1)*.21, rows[case, ref, key], *STYLES[j])
        panel(ax, title, -.35)
    legend(fig, group_handles(CASE_LABELS))
    save(fig, "mechanism_pairs")


def loss_parts(groups, case, candidate, reference):
    parts = []
    for group in groups:
        if case is not None and group["case"]["name"] != case:
            continue
        records = group["records"]
        a, b = (records[key]["metrics"] for key in (candidate, reference))
        parts.append((100*(a["A"]-b["A"])/b["J"],
                      100*((a["J"]-a["A"])-(b["J"]-b["A"]))/b["J"]))
    return np.mean(parts, axis=0)


def stacked_change(ax, y, burden, traffic, height=.52):
    ax.barh(y, burden, color=TEAL, height=height)
    ax.barh(y, traffic, color=GOLD, edgecolor=TRAFFIC_INK, lw=.45,
            left=burden if burden*traffic >= 0 else 0, height=height)


def traffic():
    rows = contrasts("skimcue_mechanism_panel_20261126/contrasts.csv",
                     ("case", "mean_change", "lower95", "upper95"))
    groups = ledger("skimcue_mechanism_panel_20261126/groups.jsonl")
    fig = plt.figure(figsize=(WIDTH, 2.45))
    loss_ax = fig.add_axes([.105, .29, .303, .50])
    byte_ax = fig.add_axes([.458, .29, .209, .50])
    mix_ax = fig.add_axes([.782, .29, .196, .50])
    for y, case in enumerate(CASES):
        burden, bytes_cost = loss_parts(groups, case, "skimcue", "ask_type")
        stacked_change(loss_ax, y, burden, bytes_cost, height=.42)
        total = burden+bytes_cost
        loss_ax.text(-.23, y, f"{total:.2f}%", color="white", ha="right",
                     va="center", fontsize=8.5, weight="bold")
        loss_ax.annotate(f"{bytes_cost:+.3f}%", (total, y), (total-.52, y), color=TRAFFIC_INK,
                         ha="right", va="center", fontsize=8.4,
                         arrowprops={"arrowstyle": "-", "color": TRAFFIC_INK, "lw": .7,
                                     "shrinkA": 2, "shrinkB": 1})
        interval(byte_ax, y, rows[case, "ask_type", "task_IP_bytes"], *STYLES[y])
    for ax in (loss_ax, byte_ax):
        ax.set(ylim=(2.6, -.6), yticks=range(3))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        grid(ax)
        ax.axvline(0, color=INK, lw=.65)
    loss_ax.set(yticklabels=["8 / 1024", "8 / 1800", "16 / 1024"],
                xlim=(-9.7, .15), xticks=[-8, -6, -4, -2, 0], xlabel="Contribution (%)")
    byte_ax.set(yticklabels=[""]*3, xlim=(-3260, 135), xticks=[-3000, -1500, 0],
                xlabel="Paired change (bytes)")
    # Archived ledger summary reports two grouped, rounded packet classes.
    for y, (obs, command) in enumerate([(2661, 1798), (293, 1858)]):
        mix_ax.barh(y, obs, color=BLUE, height=.43)
        mix_ax.barh(y, command, left=obs, color=COMMAND_FILL, height=.43)
        if obs < 500:
            mix_ax.annotate(str(obs), (obs/2, y-.215), xytext=(4, 5), textcoords="offset points",
                            ha="left", va="bottom", fontsize=8.3, color=BLUE,
                            arrowprops={"arrowstyle": "-", "color": BLUE, "lw": .65,
                                        "shrinkA": 1.2, "shrinkB": 0})
        else:
            mix_ax.text(obs/2, y, str(obs), color="white", ha="center", va="center", fontsize=8.5)
        mix_ax.text(obs+command/2, y, str(command), ha="center", va="center", fontsize=8.5)
    mix_ax.set(yticks=[0, 1], yticklabels=["Ask-type", "SkimCue"],
               ylim=(1.52, -.52), xlim=(0, 4610), xticks=[0, 2000, 4000], xlabel="Mean IP bytes")
    mix_ax.tick_params(axis="y", length=0)
    grid(mix_ax)
    for ax, title in zip((loss_ax, byte_ax, mix_ax),
                         ["(a) Loss breakdown", "(b) Task traffic change", "(c) Traffic mix, 16 robots"]):
        panel(ax, title, -.39)
    legend(fig, [Patch(facecolor=face, edgecolor=edge, label=label)
                 for face, edge, label in [(TEAL, TEAL, "Burden"), (GOLD, TRAFFIC_INK, "Priced traffic"),
                                            (BLUE, BLUE, "Grants + reports"),
                                            (COMMAND_FILL, COMMAND_FILL, "Commands + renewals")]])
    save(fig, "traffic_accounting")

def prototype_pairs():
    data = load("joint_event_20261121/analysis.json")
    rows = {(r["reference"], r["metric"]): r for r in data["contrasts"]}
    groups = ledger("joint_event_20261121/groups.jsonl")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.10))
    fig.subplots_adjust(left=.125, right=.976, bottom=.27, top=.77, wspace=.25)
    for i, (ax, key, title) in enumerate(zip(axes[:2], ["J", "terminal"],
                                            ["(a) Priced loss", "(b) Terminal mass"])):
        contrast_axis(ax, PROTOTYPE_NAMES if i == 0 else [""]*3,
                      (-8, 5), [-8, -4, 0, 4], i == 1)
        for y, ref in enumerate(PROTOTYPE_REFS):
            row = rows[ref, key]
            ax.scatter(row["seed_means"], [y+.17]*len(row["seed_means"]),
                       color=BLUE, s=8, alpha=.56, lw=0)
            interval(ax, y-.10, (row["mean_percent"], *row["simultaneous95"]), TEAL, "D")
        panel(ax, title, -.38)
    ax = axes[2]
    for y, ref in enumerate(PROTOTYPE_REFS):
        stacked_change(ax, y, *loss_parts(groups, None, "joint", ref))
    ax.set(ylim=(2.55, -.62), yticks=[], xlim=(-5, .15), xticks=[-4, -2, 0],
           xlabel="Contribution (%)")
    grid(ax)
    ax.spines["left"].set_visible(False)
    panel(ax, "(c) Sources of loss change", -.38)
    legend(fig, [Line2D([], [], color=BLUE, marker="o", ls="", label="Trial-group mean"),
                 Line2D([], [], color=TEAL, marker="D", mfc="white", label="Mean and 95% interval"),
                 Line2D([], [], color=TEAL, lw=4, label="Burden"),
                 Line2D([], [], color=GOLD, lw=4, label="Priced traffic")])
    save(fig, "prototype_pairs")


def profiles():
    plan = load("joint_event_20261121/plan.json")["cases"]
    metrics = load("joint_event_20261121/analysis.json")["per_case"]
    audit = load("profile_labels/profile_label_audit.json")
    inputs = audit["plots"]["joint_profile_landscape_clarity_20261122"]["numeric_inputs"]
    fig = plt.figure(figsize=(WIDTH, 3.47))
    side = fig.add_axes([.025, .225, .28, .65])
    side.set(xlim=(0, 1), ylim=(13.5, -.5))
    side.axis("off")
    xs = [.045, .19, .34, .48, .66, .83, .97]
    for x, name in zip(xs, ["ID", "Robots", "m", "s", "bit/s", "Loss", "Env."]):
        side.text(x, -.96, name, ha="center", fontsize=7.8, weight="bold")
    for y, c in enumerate(plan):
        env = "D+O" if c["outage"] else "D" if c["dynamic"] else "N"
        if y % 2:
            side.axhspan(y-.5, y+.5, color=PALE_GREY)
        for x, value in zip(xs, [f"{y+1:02d}", c["N"], int(c["L"]), int(c["T"]), c["B"], c["loss"], env]):
            side.text(x, y, str(value), ha="center", va="center", fontsize=8.2)

    signed = LinearSegmentedColormap.from_list("change", [TEAL, "#cee5df", "#faf8f3", "#f5dfd6", "#ce916f"])
    bound = int(np.ceil(max(np.abs(inputs[key]).max() for key in ("J", "terminal"))))
    for left, key, title in [(.34, "J", "(a) Priced loss"), (.54, "terminal", "(b) Terminal mass")]:
        ax = fig.add_axes([left, .225, .18, .65])
        values = np.asarray(inputs[key])
        heatmap = ax.imshow(values, cmap=signed, vmin=-bound, vmax=bound, aspect="auto")
        ax.set(xticks=range(3), xticklabels=["Periodic", "Age", "Separate"], yticks=[])
        ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0, labelsize=8)
        ax.spines[:].set_visible(False)
        for (y, x), value in np.ndenumerate(values):
            ax.text(x, y, f"{value:+.1f}", ha="center", va="center", fontsize=8.1,
                    color="white" if value < -.76*bound else INK)
        for y in (5.5, 9.5):
            ax.axhline(y, color=INK, lw=.48, alpha=.65)
        panel(ax, title, -.22)
    cb = fig.colorbar(heatmap, cax=fig.add_axes([.735, .275, .012, .55]),
                      ticks=[-bound, 0, bound])
    cb.ax.tick_params(labelsize=7.2)
    cb.outline.set_linewidth(.45)
    ax = fig.add_axes([.80, .225, .18, .65])
    for i, c in enumerate(plan):
        joint, separate = [metrics[c["name"]][m]["bytes"]/1000 for m in ["joint", "separated"]]
        ax.plot([joint, separate], [i, i], color="#95a4b4", lw=.8)
        ax.plot(joint, i, "o", color=TEAL, ms=3.6)
        ax.plot(separate, i, "s", color=BLUE, ms=3.6, mfc="white")
    ax.set(ylim=(13.5, -.5), yticks=[], xlabel="Mean kB")
    ax.spines["left"].set_visible(False)
    grid(ax)
    ax.legend(handles=group_handles(["Joint", "Separate"]), loc="lower center",
              bbox_to_anchor=(.50, 1), frameon=False, handlelength=.9, labelspacing=.15,
              ncol=2, columnspacing=.65, fontsize=7.6, borderaxespad=.1)
    panel(ax, "(c) Task traffic", -.22)
    fig.text(.025, .072, "Loss = packet erasure probability\nN = nominal · D = dynamic · O = outage", fontsize=7.8)
    fig.text(.53, .968, "Mean paired change (%)", ha="center", fontsize=8.3)
    save(fig, "prototype_profiles")


def scaling():
    data = load("scale_quota_20261126/analysis.json")["cells"]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.98))
    fig.subplots_adjust(left=.085, right=.973, bottom=.145, top=.86, wspace=.245, hspace=.83)
    specs = [("J", "(a) Priced loss (%)"), ("terminal_mass", "(b) Terminal mass (%)"),
             ("task_IP_bytes", "(c) Task traffic saved (%)"), ("max_query_cpu_ms", "(d) Peak query CPU (ms)")]
    for ax, (key, title) in zip(axes.flat, specs):
        grid(ax, "y")
        for j, (quota, _) in enumerate(QUOTAS):
            cells = sorted((r for r in data if r["case"]["B"] == quota), key=lambda r: r["case"]["N"])
            color, marker = STYLES[j]
            xpos = np.arange(3)+(j-.5)*.25
            if key == "max_query_cpu_ms":
                for mode, style in [("joint", "-"), ("separated", "--")]:
                    ax.plot(xpos, [r[key][mode] for r in cells], style, color=color,
                            marker=marker, mfc="white", ms=3.6, lw=.9)
                continue
            sign = -1 if key == "task_IP_bytes" else 1
            for x, row in zip(xpos, cells):
                values = row[key]
                seed = sign*np.array(values["seed_values"])
                ax.scatter(x+np.linspace(-.075, .075, len(seed)), seed, s=9, color=color, alpha=.32, lw=0)
                ax.plot(x, sign*values["mean"], marker=marker, ms=4.1, mfc="white", color=color)
                if key != "task_IP_bytes":
                    lo, hi = values["simultaneous95"]
                    ax.errorbar(x, values["mean"], [[values["mean"]-lo], [hi-values["mean"]]],
                                fmt="none", capsize=2, color=color, lw=1)
        ax.set(xlim=(-.45, 2.45), xticks=range(3), xticklabels=[4, 8, 16])
        if key in ("J", "terminal_mass"):
            ax.axhline(0, color=INK, lw=.55)
        if key == "terminal_mass":
            ax.axhline(1, color=WARM, lw=.9, ls="--")
            ax.annotate("+1% guard", (.61, 1), xytext=(0, 3), textcoords="offset points",
                        ha="center", color=WARM, fontsize=8.0)
        if key == "max_query_cpu_ms":
            ax.set_ylim(0, 11.6)
            ax.axhline(10, color=WARM, lw=.9, ls="--")
            ax.annotate("10 ms limit", (2.42, 10), xytext=(0, 2), textcoords="offset points",
                        ha="right", color=WARM, fontsize=8.0)
        panel(ax, title, -.25)
    legend(fig, group_handles(["1024 bit/s", "1800 bit/s"])+[
        Line2D([], [], color=INK, ls="-", label="Joint CPU"),
        Line2D([], [], color=INK, ls="--", label="Separate CPU")])
    fig.text(.52, .023, "Robots per team", ha="center")
    save(fig, "prototype_scaling")
