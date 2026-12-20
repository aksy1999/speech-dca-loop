"""Draw the layer comparison, with optional output-level character and recognition results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from paper_release.eval.plot_treble_recovery import BLUE, GOLD, GRAY, INK, axis, save


NAMES = {"whisper": "Whisper Turbo", "parakeet": "Parakeet"}
WER_KEYS = {"whisper": "whisper_turbo", "parakeet": "parakeet_0p6b"}
TEAL = "#007464"


def read_reports(results):
    folder = results / "treble_recovery"
    reference = json.loads((folder / "distil.json").read_bytes())["conditions"]
    reports = {}
    for name in NAMES:
        report = json.loads((folder / f"depth_{name}.json").read_bytes())
        meta = report["metadata"]
        previous = json.loads((results / "aligned_probes" / f"{name}-gpu.json").read_bytes())["metadata"]
        if (any(meta[key] != previous[key] for key in ("model", "revision", "checkpoint_sha256", "threshold"))
                or meta["blocks"] != previous["blocks"][-1] or meta["records"] != [1863, 469, 753]
                or meta["held_speakers"] != 18 or meta["repeats"] != 5000
                or meta["condition"] != "treble10_snr5db" or meta["reference"] != "treble10_farfield"
                or any(meta["audio_text_sha256"][key] != reference[key]["audio_text_sha256"]
                       for key in (meta["condition"], meta["reference"]))):
            raise ValueError(f"Unmatched model, audio or speaker split for {name}")
        blocks = report["blocks"]
        keys = [str(i) for i in range(1, meta["blocks"] + 1)] + ["out"]
        if set(blocks) != set(keys) or meta["dca_blocks"] != list(range(4, meta["blocks"] + 1, 4)):
            raise ValueError(f"Missing or unexpected blocks or DCA locations for {name}")
        for key in keys:
            block = blocks[key]
            for comp, row in block["comparisons"].items():
                b, a = comp.split("_minus_")
                diff = block["scores"][b]["score"] - block["scores"][a]["score"]
                if abs(row["delta"] - diff) > 1e-8 or not np.isfinite([diff, *row["ci95"]]).all():
                    raise ValueError(f"Inconsistent comparison: {name} {key} {comp}")
            if key.isdigit() and int(key) < min(meta["dca_blocks"]):
                if abs(block["comparisons"]["adapted_minus_bypass"]["delta"]) > 1e-5:
                    raise ValueError("DCA bypass changed a state before the first intervention")
            if key != "1":
                # The access-only validation optimum can differ from the real
                # encoder comparison. Use the same penalty in both plots.
                idx = meta["penalties"].index(block["penalty"])
                scores = block["access_control"]["scores"]
                if abs(scores["original"]["fixed_scores"][idx] - block["scores"]["original"]["score"]) > 1e-8:
                    raise ValueError("Early access control does not match the original encoder")
                block["early_score"] = scores["with_block1"]["fixed_scores"][idx]
        reports[name] = [blocks[k] for k in keys]
    return reports


def matched_reports(results, reports):
    """Match both encoder tasks; transcription WER is measured on the full test set."""
    folder = results / "treble_recovery"
    wer = json.loads((results / "clean_gt_and_treble10_robustness.json").read_bytes())
    reference = json.loads((folder / "layers.json").read_bytes())["metadata"]
    matched = {}
    alignment = None
    for name, rows in reports.items():
        acoustic = json.loads((folder / f"depth_{name}.json").read_bytes())["metadata"]
        chars = json.loads((folder / f"character_{name}.json").read_bytes())
        meta = chars["metadata"]
        if (meta["task"] != "character" or meta["held_letters"] != reference["held_letters"]
                or meta["aligner"] != reference["aligner"] or len(chars["blocks"]) != len(rows)
                or any(meta[k] != v for k, v in acoustic.items() if k != "device")):
            raise ValueError(f"Unmatched acoustic and character measurements for {name}")
        if alignment is not None and alignment != meta["alignment_sha256"]:
            raise ValueError("Different character alignments across models")
        alignment = meta["alignment_sha256"]
        model = wer[WER_KEYS[name]]
        transcripts = [model[k][meta["condition"]] for k in ("base", "ours")]
        if any(r["num_utts"] != sum(meta["records"]) for r in transcripts):
            raise ValueError("Incomplete WER evaluation")
        keys = [str(i) for i in range(1, len(rows))] + ["out"]
        letters = [chars["blocks"][k] for k in keys]
        for block in letters:
            for variant in ("adapted", "bypass"):
                expected = block["scores"][variant]["score"] - block["scores"]["original"]["score"]
                actual = block["comparisons"][variant + "_minus_original"]["delta"]
                if not np.isclose(actual, expected, atol=1e-8):
                    raise ValueError(f"Inconsistent character comparison for {name}")
        matched[name] = rows, letters, tuple(r["wer"] for r in transcripts)
    return matched


def output_metrics(matched):
    metrics = {}
    for name, (rows, letters, (a, b)) in matched.items():
        scores = []
        for block in (rows[-1], letters[-1]):
            before, after = [block["scores"][k]["score"] for k in ("original", "adapted")]
            difference = block["comparisons"]["adapted_minus_original"]["delta"]
            scores.append((before, after, difference))
        metrics[name] = [*scores, (a, b, b - a)]
    return metrics


def compact(folder, matched):
    """Plot changes at every block and a separate paired comparison at the output."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.08), sharey=True)
    fig.subplots_adjust(left=.085, right=.993, top=.731, bottom=.242, wspace=.09)
    styles = (dict(color=BLUE, marker="o", ls="-", label="Acoustic score"),
              dict(color=GOLD, marker="s", ls="--", label="Character score"))
    for ax, (name, (acoustic, letters, wer)) in zip(axes, matched.items()):
        n = len(acoustic) - 1
        # Only the first pass has block numbers. The last two positions are
        # alternative outputs of the same checkpoint, not two more layers.
        step = (n - 1) / 4
        off, on = n + 1.08 * step, n + 2.52 * step
        axis(ax)
        ax.set_xlim(1 - .14 * step, on + 1.34 * step)
        ax.set_ylim(-.62, 3.55)
        ax.set_yticks([0, 1, 2, 3])
        ax.spines[["bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=8)
        ax.axvspan(n + .41 * step, ax.get_xlim()[1], lw=0, color="#EFF4F7", zorder=-2)
        ax.axhline(0, color=GRAY, lw=.8)
        ticks = [1, *range(n // 4, n + 1, n // 4)]
        ax.set_xticks([*ticks, off, on], [*map(str, ticks), "DCA off", "DCA on"])
        for label, x in (("Encoder block", (n + 1) / 2), ("Encoder output", (on + off) / 2)):
            ax.text(x, -.236, label, transform=ax.get_xaxis_transform(), ha="center", va="top")
        ax.text(0, 1.085, NAMES[name], transform=ax.transAxes, weight="bold", fontsize=9.2)
        # WER compares the original and full recognizers, not the two DCA settings.
        change = wer[1] - wer[0]
        direction = "↓" if change < 0 else "↑" if change > 0 else "="
        ax.text(.995, 1.085, f"WER {direction} {abs(change):.2f} percentage points", transform=ax.transAxes,
                ha="right", color=GRAY, fontsize=8)
        for series, style in zip((acoustic, letters), styles):
            y = [r["comparisons"]["adapted_minus_original"]["delta"] for r in series]
            control = series[-1]["comparisons"]["bypass_minus_original"]["delta"]
            ax.plot(range(1, n + 1), y[:-1], markevery=[i - 1 for i in ticks],
                    lw=1.45, ms=3.3, mec="white", mew=.45, **style)
            ax.plot([off, on], [control, y[-1]], lw=1.25, ms=4.2, mew=.8,
                    color=style["color"], marker=style["marker"], ls=style["ls"])
            ax.plot(off, control, marker=style["marker"], color=style["color"], mfc="white", mew=1, ms=4.2)
            ax.annotate(f"{y[-1]:+.2f}", (on, y[-1]), xytext=(5, 1.4 if style["marker"] == "o" else -1.4),
                        textcoords="offset points",
                        color=style["color"], fontsize=8, weight="bold", va="center")
    axes[0].set_ylabel("Change from original\n(score points)")
    fig.legend(handles=[Line2D([], [], lw=1.45, ms=4, **style) for style in styles],
               loc="upper center", ncol=2, frameon=False, fontsize=8.5, handlelength=2.3)
    save(fig, folder, "figure3_compact")


def axes_for_blocks(ax, n):
    axis(ax)
    step = n / 4
    out = n + .62 * step
    ticks = [1, *range(n // 4, n + 1, n // 4)]
    ax.set_xticks([*ticks, out], [*map(str, ticks), "Output"])
    ax.set_xlim(1 - .08 * step, n + .98 * step)
    ax.axvspan(n + .25 * step, n + .98 * step, color="#EDF3F7", lw=0, zorder=-1)
    return np.arange(1, n + 1), out


def absolute(folder, reports):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True)
    fig.subplots_adjust(left=.085, right=.99, top=.747, bottom=.213, wspace=.1)
    for j, (name, rows) in enumerate(reports.items()):
        ax = axes[j]
        n = len(rows) - 1
        x, out = axes_for_blocks(ax, n)
        ax.set_title(f"({chr(97 + j)}) {NAMES[name]}")
        ax.set_xlabel("Encoder block")
        base = np.array([r["scores"]["original"]["score"] for r in rows])
        other = np.array([r["scores"]["adapted"]["score"] for r in rows])
        ax.fill_between(x, base[:-1], other[:-1], color=BLUE, alpha=.13, lw=0)
        for i, (values, c, m, face) in enumerate(((base, GRAY, "o", "white"), (other, BLUE, "s", BLUE))):
            ax.plot(x, values[:-1], color=c, lw=1.18, ls="--" if i == 0 else "-",
                    marker=m, ms=3.4 - .6*i, markevery=[0, *range(3, n, 4)], mfc=face, mew=.72)
            ax.plot(out + (i - .5) * n * .055, values[-1], marker=m, color=c, ms=4, mfc=face, mew=.8)
            ax.text(out, 69 - i * 5, f"{values[-1]:.2f}", color=c, ha="center", va="center",
                    weight="bold" if i else "normal", fontsize=7.4)
    axes[0].set_ylabel("Acoustic score (%)")
    axes[0].set_ylim(35, 73)
    axes[0].set_yticks([40, 50, 60, 70])
    fig.legend(handles=[Line2D([], [], lw=1.15, color=GRAY, marker="o", ms=4, mfc="white", ls="--"),
                        Line2D([], [], lw=1.15, color=BLUE, marker="s", ms=3.5)],
               labels=("Original", "Adapted"), loc="upper center", frameon=False, ncol=2)
    save(fig, folder, "depth_scores")


def paired_changes(ax, rows):
    n = len(rows) - 1
    x, out = axes_for_blocks(ax, n)
    ax.set_xlabel("Encoder block")
    ax.axhline(0, color=INK, lw=.65)
    for i, key in enumerate(("adapted_minus_original", "adapted_minus_bypass")):
        color = GOLD if i else BLUE
        pairs = [r["comparisons"][key] for r in rows]
        delta = np.array([v["delta"] for v in pairs])
        lo, hi = np.array([v["ci95"] for v in pairs]).T
        ax.fill_between(x, lo[:-1], hi[:-1], color=color, alpha=.16, lw=0)
        style = dict(color=color, marker="o" if i else "s", ms=3.1, mfc="white" if i else color,
                     mew=.75, lw=1.05, ls="--" if i else "-")
        ax.plot(x, delta[:-1], markevery=[0, *range(3, n, 4)], **style)
        xp = out + (i - .5) * n * .073
        ax.errorbar(xp, delta[-1], yerr=[[delta[-1] - lo[-1]], [hi[-1] - delta[-1]]],
                    capsize=2, **style)
        ax.annotate(f"{delta[-1]:+.2f}", (out, lo[-1]), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", weight="bold", color=color, fontsize=7.2)
    ax.set_ylim(-1, 3.65)
    ax.set_yticks([-1, 0, 1, 2, 3])


def output_table(fig, ax, values):
    """Keep the two model columns; no third curve or second vertical scale."""
    box = ax.get_position()
    table = fig.add_axes([box.x0, .02, box.width, .19])
    table.set_axis_off()
    table.set(xlim=(0, 1), ylim=(0, 4))
    table.axhline(4, color=GRAY, lw=.8)
    table.axhline(3, color="#C0CED9", lw=.6)
    table.axhline(0, color=GRAY, lw=.8)
    columns = (.485, .695, .91)
    for x, label in zip(columns, ("Original", "Adapted", "Change")):
        table.text(x, 3.5, label, ha="center", va="center", fontsize=7.5, weight="bold")
    for i, label in enumerate(("Acoustic score ↑", "Character score ↑", "WER (%) ↓")):
        a, b, diff = values[i]
        y = 2.5 - i
        table.text(.012, y, label, va="center", fontsize=7.6)
        for x, text, color in zip(columns, (f"{a:.2f}", f"{b:.2f}", f"{diff:+.2f}"), (GRAY, INK, BLUE)):
            table.text(x, y, text.replace("-", "−"), ha="center", va="center", color=color,
                       fontsize=7.7, weight="bold" if color == BLUE else "normal")


def figure_three(folder, reports, metrics=None):
    """Separate an illustrative input to the predictor from the real encoder measurements."""
    height = 4.82 if metrics else 3.73
    fig, axes = plt.subplots(2, 2, figsize=(7.1, height), sharex="col", sharey="row",
                             gridspec_kw=dict(height_ratios=[1.14, 1]))
    scale = 3.73 / height
    fig.subplots_adjust(left=.094, right=.989, top=1 - .18 * scale, bottom=1 - .861 * scale,
                        wspace=.12, hspace=.41)
    colors = (GRAY, TEAL, BLUE, GOLD)
    labels = ("Original", "Original with block 1 also given to the predictor",
              "Adapted − original", "Same adapted model: DCA on − off")
    handles = [Line2D([], [], lw=1.15, color=c, marker=m, ms=3.5, mfc=face, ls=ls, label=label)
               for c, m, face, ls, label in zip(colors, "osso", ("white", TEAL, BLUE, "white"),
                                                ("--", "-", "-", "--"), labels)]
    for j, (name, rows) in enumerate(reports.items()):
        top, bottom = axes[:, j]
        n = len(rows) - 1
        x, out = axes_for_blocks(top, n)
        top.set_title(f"({chr(97 + j)}) {NAMES[name]}")
        original = np.array([r["scores"]["original"]["score"] for r in rows])
        access = np.array([original[0], *[r["early_score"] for r in rows[1:]]])
        marks = [0, *range(3, n, 4)]
        top.fill_between(x, original[:-1], access[:-1], lw=0, color=TEAL, alpha=.13)
        for i, values in enumerate((original, access)):
            style = dict(color=colors[i], marker="s" if i else "o", mfc=TEAL if i else "white",
                         mew=.8, ms=3.25, lw=1.12, ls="-" if i else "--")
            top.plot(x, values[:-1], markevery=marks, **style)
            top.plot(out, values[-1], **style)
        paired_changes(bottom, rows)
        if metrics:
            output_table(fig, bottom, metrics[name])
    axes[0, 0].set_ylabel("Acoustic\nscore (%)")
    axes[0, 0].set_ylim(35, 73)
    axes[0, 0].set_yticks([40, 50, 60, 70])
    axes[1, 0].set_ylabel("Change in score\n(points)")
    for i, y in enumerate((.977, .503)):
        fig.legend(handles=handles[2*i:2*i+2], ncol=2, loc="upper center",
                   bbox_to_anchor=(.54, 1 - (1 - y) * scale), frameon=False, fontsize=7.9)
    save(fig, folder, "figure3_matched" if metrics else "figure3_acoustic")


def changes(folder, reports):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.54), sharey=True)
    fig.subplots_adjust(left=.088, right=.99, top=.75, bottom=.205, wspace=.1)
    for j, (name, rows) in enumerate(reports.items()):
        ax = axes[j]
        paired_changes(ax, rows)
        ax.set_title(f"({chr(97 + j)}) {NAMES[name]}")
    axes[0].set_ylabel("Change in acoustic\nscore (points)")
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="s", ms=3.6, lw=1.15),
                        Line2D([], [], color=GOLD, marker="o", mfc="white", ms=3.6, lw=1.15, ls="--")],
               labels=("Adapted − original", "Same adapted model: DCA on − off"), loc="upper center",
               frameon=False, ncol=2)
    save(fig, folder, "depth_changes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--matched", action="store_true", help="Add character score and WER under each model")
    layout.add_argument("--compact", action="store_true", help="One row with both score changes and output controls")
    args = parser.parse_args()
    results = args.results
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .55,
                         "axes.edgecolor": GRAY, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlesize": 8.6, "axes.titleweight": "bold", "axes.titlepad": 6})
    data = read_reports(results)
    folder = results / "treble_recovery"
    if args.compact:
        compact(folder, matched_reports(results, data))
    elif args.matched:
        figure_three(folder, data, output_metrics(matched_reports(results, data)))
    else:
        absolute(folder, data)
        changes(folder, data)
        figure_three(folder, data)
