"""Generate the candidate publication figures from aggregate reports, without the audio or models."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


INK, GRAY, BLUE, GOLD = "#112F42", "#506477", "#075FA3", "#AD4817"
STYLES = [(GRAY, "o", "white"), (BLUE, "s", BLUE)]
KEYS = ("treble10_farfield", "treble10_snr10db", "treble10_snr5db")
LABELS = ("None", "10 dB", "5 dB")
NAMES = {
    "cohere_2p0": "Cohere-Transcribe",
    "distil_whisper": "Distil-Whisper",
    "whisper_turbo": "Whisper Turbo",
    "parakeet_0p6b": "Parakeet",
    "qwen3_0p6b": "Qwen3-ASR",
    "oruk_2b": "Oruk",
    "musci_2b": "Musci",
    "stageai_turbo": "TheStageAI",
}


def axis(ax, grid="y"):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color="#DBE3E9", lw=.55)
    ax.tick_params(length=2.2, pad=3)


def legend(fig, curves=False):
    handles = [Line2D([], [], color=c, marker=m, mfc=f, lw=1.15, ms=4.4, label=label,
                      ls="--" if curves and label == "Adapted" else "-")
               for (c, m, f), label in zip(STYLES, ("Original", "Adapted"))]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)


def save(fig, folder, name):
    fig.savefig(folder / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(folder / (name + ".png"), dpi=225)
    plt.close(fig)


def all_models(folder, wer):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    fig.subplots_adjust(left=.177, right=.875, wspace=.49, top=.765, bottom=.15)
    for j, ax in enumerate(axs):
        key = KEYS[j + 1]
        axis(ax, "x")
        ax.set_title(f"({chr(97+j)}) {LABELS[j+1]}")
        ax.set_yticks(range(8), list(NAMES.values()))
        ax.set_ylim(7.6, -.6)
        ax.set_xlim(0, 20)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Word error rate (%)")
        for i, model in enumerate(NAMES):
            pair = [wer[model][k][key] for k in ("base", "ours")]
            if any(v["num_utts"] != 3085 for v in pair):
                raise ValueError("Incomplete set of recordings")
            values = [v["wer"] for v in pair]
            ax.plot(values, [i, i], lw=1.3, color="#8DA4B5")
            for k, (v, (c, m, f)) in enumerate(zip(values, STYLES)):
                ax.plot(v, i, marker=m, color=c, mfc=f, ms=4.6 - .9*k, mew=.85)
                ax.text(1.175 + .19*k, i, f"{v:.2f}", transform=ax.get_yaxis_transform(),
                        color=c, va="center", ha="right", weight="bold" if k else "normal")
    legend(fig)
    save(fig, folder, "eight_models")


def overview(folder, wer, output, relative=False):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.46))
    fig.subplots_adjust(left=.074, right=.988, top=.73, bottom=.212, wspace=.41)
    titles = ("Word error rate", "Acoustic features", "Characters")
    if relative:
        titles = ("Increase in WER", "Drop in acoustic score", "Drop in character score")
    for j, (ax, title) in enumerate(zip(axs, titles)):
        axis(ax)
        ax.set_title(f"({chr(97 + j)}) {title}")
        if relative:
            ax.set_ylabel("Percentage points" if j == 0 else "Score points")
        else:
            ax.set_ylabel("WER (%)" if j == 0 else "Prediction score (%)")
        ax.set_xticks(range(3), LABELS)
        ax.set_xlabel("Added noise")
        ax.set_xlim(-.24, 2.73 if relative else 2.25)
        for k, (color, marker, fill) in enumerate(STYLES):
            if j == 0:
                values = [wer["cohere_2p0"][("base", "ours")[k]][c]["wer"] for c in KEYS]
            else:
                task = ("acoustic", "character")[j - 1]
                values = [output[task][c]["scores"][("original", "adapted")[k]]["score"] for c in KEYS]
            if relative:
                values = [(v - values[0]) * (1 if j == 0 else -1) for v in values]
                ax.text(2.12, values[-1], f"{values[-1]:.2f}", color=color, va="center",
                        weight="bold" if k else "normal", fontsize=7.8)
            ax.plot(range(3), values, color=color, marker=marker, mfc=fill, ms=4.4 - .7*k, lw=1.2,
                    ls="-" if not k else "--")
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    common = axs if relative else axs[1:]
    lims = [ax.get_ylim() for ax in common]
    for ax in common:
        ax.set_ylim(min(lo for lo, _ in lims), max(hi for _, hi in lims))
    legend(fig, curves=True)
    save(fig, folder, "noise_cost" if relative else "noise_recovery")


def effect(ax, result, position, color, marker):
    d = result["delta"]
    lo, hi = result["ci95"]
    ax.plot([lo, hi], [position] * 2, color=color, lw=1.1, solid_capstyle="round")
    ax.plot(d, position, color=color, marker=marker, ms=4)


def controls(folder, output, loop):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.52), sharey=True, sharex=True)
    fig.subplots_adjust(left=.318, right=.985, wspace=.11, top=.81, bottom=.145)
    labels = ("Adapted − original", "Fine-tuned − original", "Adapted − fine-tuned",
              "DCA on − off, same weights", "DCA only − neither*", "Loop only − neither*",
              "Both − neither*", "Both − DCA only*")
    for j, (ax, task) in enumerate(zip(axs, ("acoustic", "character"))):
        axis(ax, "x")
        ax.axvline(0, color=INK, lw=.65)
        ax.axhline(3.5, color=GRAY, lw=.55, ls=":")
        ax.set_title(("(a) Acoustic features", "(b) Characters")[j])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - .48, -.52)
        ax.set_xlabel("Change in score (points)")
        for c, shift, color, marker in zip(KEYS[1:], (-.14, .14), (GOLD, BLUE), ("o", "s")):
            comp = output[task][c]["comparisons"]
            for i, pair in enumerate(("adapted_minus_original", "finetune_minus_original",
                                      "adapted_minus_finetune", "adapted_minus_bypass")):
                effect(ax, comp[pair], i + shift, color, marker)
            for i, pair in enumerate(("pass1_minus_no_dca_pass1", "no_dca_gated_minus_no_dca_pass1",
                                      "gated_minus_no_dca_pass1", "gated_minus_pass1"), 4):
                effect(ax, loop[task][c]["comparisons"][pair], i + shift, color, marker)
    handles = [Line2D([], [], color=c, marker=m, lw=1.1, ms=4, label=label)
               for c, m, label in zip((GOLD, BLUE), ("o", "s"), LABELS[1:])]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.text(.014, .038, "*Separate checkpoint.", fontsize=7.3, color=GRAY)
    save(fig, folder, "controls")


def detail(folder, output, layers):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.63))
    fig.subplots_adjust(left=.068, right=.97, wspace=.95, top=.82, bottom=.205)
    labels = ("Upper vs. lower bands", "Frame-to-frame change", "Middle vs. outer bands",
              "Relative energy", "Four-feature average")
    key = KEYS[2]
    a, b = axs
    axis(a)
    a.set_title("(a) Acoustic prediction at 5 dB")
    blocks = layers["metadata"]["models"]["paper"]["blocks"]
    coords = [*blocks, blocks[-1] + 11]
    for k, (color, marker, fill) in enumerate(STYLES):
        name = ("original", "adapted")[k]
        vals = [layers[str(i)]["acoustic"][key]["scores"][f"{name}_{i}"]["score"] for i in blocks]
        score = output["acoustic"][key]["scores"][name]["score"]
        a.plot(coords, [*vals, score], color=color, marker=marker, mfc=fill, ms=4.3 - k, lw=1.15,
               ls="--" if k else "-", label=name.capitalize())
    a.set_xticks(coords, [*map(str, blocks), "Out"])
    a.set_ylabel("Prediction score (%)")
    a.set_xlabel("Encoder block")
    a.set_ylim(bottom=min(0, a.get_ylim()[0]))
    a.legend(frameon=False, loc="best")
    axis(b, "x")
    b.set_title("(b) Output features at 5 dB")
    b.axvline(0, color=INK, lw=.65)
    comp = output["acoustic"][key]["comparisons"]["adapted_minus_original"]
    for i, feat in enumerate(("high_minus_low", "frame_change", "mid_minus_outer", "relative_energy")):
        effect(b, comp["features"][feat], i, BLUE, "o")
    effect(b, comp, 4, INK, "D")
    b.axhline(3.5, color=GRAY, lw=.55, ls=":")
    b.set_yticks(range(5), labels)
    b.set_ylim(4.5, -.5)
    b.set_xlabel("Adapted − original (points)")
    save(fig, folder, "acoustic_detail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Repository results directory")
    args = parser.parse_args()
    path = args.results / "treble_recovery"
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .55,
                         "axes.edgecolor": GRAY, "text.color": INK, "axes.labelcolor": INK,
                         "axes.titlesize": 8.6, "axes.titleweight": "bold", "axes.titlepad": 6})
    wer = json.loads((args.results / "clean_gt_and_treble10_robustness.json").read_bytes())
    distil = json.loads((path / "distil.json").read_bytes())["conditions"]
    reports = {k: json.loads((path / f"{k}.json").read_bytes()) for k in ("outputs", "layers", "loop")}
    for key in KEYS:
        for variant in ("base", "ours"):
            if round(distil[key][variant]["wer"], 2) != wer["distil_whisper"][variant][key]["wer"]:
                raise ValueError("The Distil-Whisper row in the benchmark is out of date")
    hashes = {k: distil[k]["audio_text_sha256"] for k in KEYS}
    for report in reports.values():
        meta = report["metadata"]
        if (any(m["audio_text_sha256"] != hashes for m in meta["models"].values())
                or meta["records"] != reports["outputs"]["metadata"]["records"]):
            raise ValueError("The diagnostic reports do not use the same Treble10 inputs or splits")
    all_models(path, wer)
    outputs = reports["outputs"]["output"]
    overview(path, wer, outputs)
    overview(path, wer, outputs, relative=True)
    detail(path, outputs, reports["layers"])
    controls(path, outputs, reports["loop"]["output"])
