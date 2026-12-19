"""Draw the development diagnostic from aggregate scores, without loading model weights."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FAMILIES = {"whisper": "Whisper-v3-Turbo", "parakeet": "Parakeet-TDT", "cohere": "Cohere-Transcribe"}
STYLES = {"base": ("#20578B", "o", "-"), "adapted": ("#B34412", "^", "--")}


def draw(directory, matched):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "text.color": "#192D40",
                         "xtick.color": "#304961", "ytick.color": "#304961"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.3), sharey=True)
    fig.subplots_adjust(left=.075, right=.988, top=.83, bottom=.18, hspace=.32, wspace=.1)
    for col, (name, title) in enumerate(FAMILIES.items()):
        report = json.loads((directory / f"{name}-gpu.json").read_bytes())
        blocks = report["metadata"]["blocks"]
        comparisons = report["comparisons"]
        endpoint = "gated" if "gated" in comparisons else "output"
        last = blocks[-1]
        axes[0, col].set_title(title, weight="bold", pad=10, fontsize=12)
        for row, (task, label) in enumerate([("acoustic", "Acoustic features"), ("character", "Characters")]):
            ax = axes[row, col]
            if col == 0:
                ax.set_ylabel(f"{label}\nError reduction (%)", labelpad=7)
            ax.axvspan(1.08 * last, 1.30 * last, color="#F0F4F7", zorder=0)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#DDE4EB", linewidth=.7)
            for side, (color, marker, line) in STYLES.items():
                def value(key):
                    pair = comparisons[str(key)][task]
                    return (pair["matched"] if matched else pair)[side]["score"]

                curve = [value(k) for k in blocks]
                final = value(endpoint)
                if not all(0 <= s <= 100 for s in [*curve, final]):
                    raise ValueError("Use a wider common scale; a score would be clipped")
                original = side == "base"
                style = dict(color=color, marker=marker, markerfacecolor="white" if original else color,
                             markersize=5.5 if original else 4, markeredgewidth=1.2)
                ax.plot(blocks, curve, linestyle=line, linewidth=1.55, **style)
                ax.plot(last * (1.145 if original else 1.235), final, **style)
                ax.text(last * 1.19, 92 if original else 80, f"{final:.2f}", ha="center",
                        va="center", color=color, weight="medium", size=9.5)
            ax.set_ylim(0, 100)
            ax.set_xlim(0, 1.30 * last)
            ticks = [1, last // 4, last // 2, 3 * last // 4, last]
            ax.set_xticks([*ticks, last * 1.19], [*map(str, ticks), "Out"])
            ax.spines[["right", "top", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#B7C5D0")
            ax.tick_params(length=0, pad=5)
    handles = axes[0, 0].lines[::2]
    fig.legend(handles, ["Original", "Adapted"], loc="upper center", ncol=2,
               frameon=False, fontsize=11, handlelength=3, bbox_to_anchor=(.52, .985))
    mode = "Shared" if matched else "Separately selected"
    fig.text(.52, .081, "Encoder block (first pass)      •      Out = final encoder output used for recognition",
             ha="center", fontsize=10.5)
    fig.text(.52, .034, f"{mode} regularization   /   90 held-out recordings   /   "
             "Zero = constant prediction; 100 = perfect prediction", ha="center", color="#435E73", fontsize=9.5)
    stem = "matched" if matched else "independent"
    fig.savefig(directory / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(directory / f"{stem}.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    for matched in (False, True):
        draw(args.directory, matched)
