"""Plot layerwise changes and label the two encoder-output controls."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def series(folder, name, task, count):
    data = json.loads((folder / f"{task}_{name}.json").read_bytes())
    meta = data["metadata"]
    if meta["blocks"] != count or meta["records"] != [1863, 469, 753] or meta["condition"] != "treble10_snr5db":
        raise ValueError("Expected the paper's held-out Treble10 experiment")
    blocks = data["blocks"]
    delta = [blocks[str(i)]["comparisons"]["adapted_minus_original"]["delta"] for i in range(1, count+1)]
    output = blocks["out"]["comparisons"]
    return delta, [output[mode + "_minus_original"]["delta"] for mode in ("bypass", "adapted")]


def draw(folder, output):
    ink = "#122f43"
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8,
                         "text.color": ink, "axes.labelcolor": ink, "axes.titlecolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 1.98))
    fig.subplots_adjust(left=.082, right=.994, bottom=.24, top=.72, wspace=.085)
    for ax, name, title, n in zip(axes, ("whisper", "parakeet"), ("Whisper Turbo", "Parakeet"), (32, 24)):
        ax.set_title(title, weight="bold", fontsize=9.2, pad=5)
        ax.set_xlim(0, 1.55*n)
        ax.set_ylim(-.62, 3.95)
        ax.set_yticks([0, 1, 2, 3])
        ticks = [1, *range(n//4, n+1, n//4)]
        out = [n*1.19, n*1.43]
        ax.set_xticks(ticks + out, [*map(str, ticks), "DCA off", "DCA on"])
        ax.tick_params(length=0, pad=3)
        ax.spines[:].set_visible(False)
        ax.axvspan(1.065*n, 1.55*n, color="#eff4f7", lw=0, zorder=-2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d5dfe6", lw=.55)
        ax.axhline(0, color="#728790", lw=.8)
        for key, label, color, marker, style in [
            ("depth", "Acoustic score", "#0861a8", "o", "-"),
            ("character", "Character score", "#ae4d17", "s", "--"),
        ]:
            changes, points = series(folder, name, key, n)
            ax.plot(range(1, n+1), changes, color=color, ls=style, label=label, marker=marker,
                    markevery=[i-1 for i in ticks], ms=3.4, mec="white", mew=.45, lw=1.35)
            ax.plot(out, points, color=color, ls=style, marker=marker, ms=4.5, lw=1.3)
            ax.plot(out[0], points[0], color=color, marker=marker, ms=4.5, mfc="white")
            for x, value in zip(out, points):
                above = key == "depth"
                ax.annotate(f"{value:+.2f}", (x, value), color=color, fontsize=7.2,
                            xytext=(0, 4 if above else -4), textcoords="offset points",
                            ha="center", va="bottom" if above else "top")
        for x, label in [((n+1)/2, "Encoder block"), (sum(out)/2, "Encoder output")]:
            ax.text(x, -.26, label, transform=ax.get_xaxis_transform(), ha="center", va="top")
    axes[0].set_ylabel("Change from original\n(score points)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, borderaxespad=0, fontsize=8.5)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


def draw_original(folder, output):
    """Figure 1 uses only numbered blocks of the unadapted encoders."""
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(3.5, 1.44))
    fig.subplots_adjust(left=.11, right=.894, bottom=.21, top=.734, wspace=.41)
    for ax, name, title, count in zip(axes, ("whisper", "parakeet"), ("Whisper Turbo", "Parakeet"), (32, 24)):
        ax.set_title(title, fontsize=8.4, weight="bold", pad=4)
        ax.set_xticks([1, *range(count//4, count+1, count//4)])
        ax.set_yticks([0, 20, 40, 60])
        ax.set_ylim(0, 70)
        ax.set_xlim(1-count*.055, count*1.02)
        ax.tick_params(labelsize=7, length=2, pad=2)
        ax.tick_params(axis="y", length=0)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#728790")
        ax.grid(axis="y", color="#d5dfe6", lw=.55)
        for key, label, color, marker, style in [
            ("depth", "Acoustic features", "#0861a8", "o", "-"),
            ("character", "Transcript characters", "#ae4d17", "s", "--"),
        ]:
            records = json.loads((folder / f"{key}_{name}.json").read_bytes())["blocks"]
            blocks = range(1, count+1)
            y = [records[str(i)]["scores"]["original"]["score"] for i in blocks]
            ax.plot(blocks, y, color=color, marker=marker, markevery=[0, count-1], ms=3.2,
                    lw=1.25, ls=style, label=label)
            offset = -8 if key == "depth" else 14
            for x, value, dx, dy in [(1, y[0], -1, offset), (count, y[-1], 3, 0)]:
                ax.annotate(f"{value:.2f}", (x, value), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7, weight="bold", color=color, va="center")
    axes[0].set_ylabel("Prediction score", fontsize=7.5, labelpad=2)
    fig.text(.55, .03, "Encoder block", ha="center", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=7,
               frameon=False, handlelength=1.8, handletextpad=.5, columnspacing=1.4, borderaxespad=0)
    fig.savefig(output, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Experiment results/treble_recovery directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--original", type=Path, help="also draw Figure 1 here")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    draw(args.folder, args.output)
    if args.original:
        args.original.parent.mkdir(exist_ok=True, parents=True)
        draw_original(args.folder, args.original)
