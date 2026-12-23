"""Build the main and appendix comparisons from shared, checked evaluation records."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from .matched_rtfx import BATCH, CONTROLS, COUNTS, MODELS, MODES, SELECTED, TREBLE
from .prepare_eval import SPLITS
from .restore import BASES


NAMES = {
    "whisper": "Whisper Turbo", "distil": "Distil-Whisper", "parakeet": "Parakeet",
    "qwen": "Qwen3-ASR", "cohere": "Cohere", "musci": "Musci", "stageai": "TheStageAI",
    "oruk": "Oruk",
}
MAIN = ("whisper", "distil", "parakeet", "qwen", "cohere")
COMMUNITY = ("musci", "stageai", "oruk")
SETS = ("AMI", "Earnings-22", "GigaSpeech", "SPGISpeech", "URGENT-24", "Monsoon (EN-IN)",
        "VoxPopuli", "URGENT-Clean", "LibriSpeech Clean", "LibriSpeech Other")
ROW = r" \\"
ROBUST = ("librispeech_test_other", "ls_other_codec_8khz", "ls_other_snr5db",
          "treble10_farfield", "treble10_snr10db", TREBLE)
TITLES = ("Original audio", "Telephone (8 kHz)", "Noise (5 dB)", "Original audio", "Noise (10 dB)", "Noise (5 dB)")


def validate(reports):
    if set(reports) != set(MODELS):
        raise ValueError("Incomplete model set")
    paired = {}
    for name, data in reports.items():
        settings = data["settings"]
        arch, source, stem, tau = MODELS[name]
        expected = dict(model=name, arch=arch, original=source, revision=BASES[source], checkpoint=f"best_{stem}.pt",
                        batch=BATCH, threshold=tau, selected=SELECTED[name], control_prefix=CONTROLS.get(name))
        if any(settings[k] != v for k, v in expected.items()):
            raise ValueError(f"{name}: wrong model, batch or configuration")
        modes = set(MODES) | ({"lora", "scalar"} if name in CONTROLS else set())
        if set(data["summary"]) != modes or set(data["sets"]) != set(COUNTS) | {TREBLE}:
            raise ValueError(f"{name}: incomplete conditions")
        for key, count in {**COUNTS, TREBLE: 3085}.items():
            split = data["sets"][key]
            expected_split = SPLITS[key]
            if (split["order_sha256"] != expected_split.order_sha256 or
                    split["audio_samples"] != expected_split.samples):
                raise ValueError(f"{name}: different inputs or order for {key}")
            info = (split["order_sha256"], split["audio_samples"], settings["gpu"],
                    settings["torch"], settings["transformers"])
            if split["clips"] != count or paired.setdefault(key, info) != info:
                raise ValueError(f"{name}: unmatched batches or runtime on {key}")
            for mode in modes:
                m = split[mode]
                if (m["seconds"] <= 0 or not math.isfinite(m["seconds"]) or m["words"] <= 0
                        or not math.isclose(m["wer"], 100 * m["edits"] / m["words"])
                        or not math.isclose(m["rtfx"], split["audio_samples"] / 16000 / m["seconds"])):
                    raise ValueError(f"{name}: inconsistent raw counts on {key}")
        audio = sum(data["sets"][k]["audio_samples"] for k in COUNTS) / 16000
        if not math.isclose(audio, 602060.545, abs_tol=.01):
            raise ValueError("Wrong Public-10 duration")
        for mode in modes:
            rows = [data["sets"][k][mode] for k in COUNTS]
            seconds = sum(r["seconds"] for r in rows)
            check = dict(public7=mean(r["wer"] for r in rows[:7]), public10=mean(r["wer"] for r in rows),
                         treble5=data["sets"][TREBLE][mode]["wer"], seconds=seconds, rtfx=audio/seconds)
            if any(not math.isclose(v, data["summary"][mode][k]) for k, v in check.items()):
                raise ValueError(f"{name}: inconsistent {mode} summary")
        for key in ROBUST:
            if key in data["sets"]:
                continue
            condition = data["conditions"][key]
            fingerprint = condition["audio_text_sha256"]
            libri = key.startswith("ls_")
            if paired.setdefault(key, fingerprint) != fingerprint or condition["clips"] != (2939 if libri else 3085):
                raise ValueError(f"{name}: different audio in {key}")
            for mode in ("original", SELECTED[name]):
                row = condition[mode]
                if row["words"] != (52841 if libri else 58889) or not math.isclose(row["wer"], 100*row["edits"]/row["words"]):
                    raise ValueError(f"{name}: wrong score in {key}")


def cell(value, metric):
    return f"{value:.1f}" if metric == "rtfx" else f"{value:.2f}"


def highlight(s):
    return r"\textbf{" + s + "}"


def pair(a, b, metric="wer"):
    left, right = cell(a, metric), cell(b, metric)
    if left != right and ((b > a) if metric == "rtfx" else (b < a)):
        right = highlight(right)
    return left + " & " + right


def previous_stats(path=Path(__file__).with_name("previous_adapted_wer.csv")):
    """Compute both statistics from the same three runs, never from the timed result."""
    runs = {name: {} for name in MAIN}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            group = runs[row["model"]]
            source = row["report"], row["setting"]
            values = {k: float(row[k]) for k in COUNTS}
            report = Path(__file__).resolve().parents[1] / "results" / row["report"]
            block = json.loads(report.read_bytes())
            for key in row["setting"].split("/"):
                block = block[key]
            if any(values[k] != block["per_dataset"][k]["wer"] for k in COUNTS):
                raise ValueError(f"Recorded WER mismatch: {source}")
            if source in group or not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError(f"Duplicate or invalid earlier result: {source}")
            scores = list(values.values())
            group[source] = dict(values, public7=mean(scores[:7]), public10=mean(scores))
    result = {}
    for name, group in runs.items():
        if len(group) != 3:
            raise ValueError(f"{name}: expected three earlier runs")
        result[name] = {}
        for key in (*COUNTS, "public7", "public10"):
            values = [run[key] for run in group.values()]
            result[name][key] = mean(values), stdev(values)
    return result


def main_table(data):
    stats = previous_stats()

    def wer_pair(name, key):
        if key in COUNTS:
            base = data[name]["sets"][key]["original"]["wer"]
        else:
            base = data[name]["summary"]["original"][key]
        avg, sd = stats[name][key]
        return pair(base, avg) + rf"{{\footnotesize$\,\pm\,${sd:.2f}}}"

    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{OpenASR WER (\%). We report the mean $\pm$ sample standard deviation over three adapted runs.}",
             r"\label{tab:main_results}", r"\small", r"\setlength{\tabcolsep}{2pt}",
             r"\renewcommand{\arraystretch}{1.08}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{5}{rr}@{}}", r"\toprule",
             "Test set & " + " & ".join(r"\multicolumn{2}{c}{" + highlight(NAMES[n]) + "}" for n in MAIN) + ROW,
             "".join(r"\cmidrule(lr){%d-%d}" % (i, i+1) for i in range(2, 12, 2)),
             " & ".join([""] + ["Base & Adapted"] * 5) + ROW, r"\midrule"]
    for index, (key, title) in enumerate(zip(COUNTS, SETS)):
        lines.append(" & ".join([title, *(wer_pair(n, key) for n in MAIN)]) + ROW)
        if index in (6, 9):
            metric = "public7" if index == 6 else "public10"
            cells = [highlight(f"Public-{index + 1} average"), *(wer_pair(n, metric) for n in MAIN)]
            lines.extend([r"\midrule", " & ".join(cells) + ROW, r"\midrule"])
    lines.append(r"\multicolumn{11}{l}{\textit{Selected configurations (WER and speed from the same run)}}" + ROW)
    for metric, title in (("public7", "Public-7 WER"), ("public10", "Public-10 WER"), ("rtfx", "Public-10 RTFx")):
        cells = [title]
        for name in MAIN:
            values = data[name]["summary"]
            cells.append(pair(values["original"][metric], values[SELECTED[name]][metric], metric))
        lines.append(" & ".join(cells) + ROW)
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def ablation_table(data, appendix=False):
    names = COMMUNITY if appendix else [n for n in MAIN if n in CONTROLS]
    columns = ["original", "one_pass", "conditional"]
    headings = ["Original", r"\shortstack{DCA,\\one pass}", r"\shortstack{DCA + conditional\\Looping}"]
    if not appendix:
        columns[1:1] = ["lora", "scalar"]
        headings[1:1] = [r"\shortstack{LoRA\\only}", r"\shortstack{Scalar DCA\\+ Looping}"]
    title = ("Additional models" if appendix else "Effect of fine-tuning, DCA and Looping")
    label = "tab:community_matched" if appendix else "tab:ablation_5row"
    spacing = "1.04" if appendix else "1.36"
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{" + title + r". WER (\%) on Public-7 and Treble10 at 5\,dB, and RTFx on Public-10.}",
             r"\label{" + label + "}", r"\small", r"\renewcommand{\arraystretch}{" + spacing + "}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll" + "r"*len(columns) + "@{}}",
             r"\toprule", " & ".join(["Model", "Metric"] + headings) + ROW]
    for name in names:
        lines.append(r"\midrule")
        rows = data[name]["summary"]
        for metric, title in (("public7", r"Public-7 WER $\downarrow$"),
                              ("treble5", r"Treble10 WER $\downarrow$"),
                              ("rtfx", r"Public-10 RTFx $\uparrow$")):
            values = [cell(rows[m][metric], metric) for m in columns]
            best = (max if metric == "rtfx" else min)(float(v) for v in values)
            group = highlight(NAMES[name]) if metric == "treble5" else ""
            cells = [highlight(v) if float(v) == best else v for v in values]
            lines.append(" & ".join([group, title] + cells) + ROW)
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    lines.append(r"\end{table*}")
    return "\n".join(lines) + "\n"


def robustness_table(data):
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{WER (\%) before and after adaptation on LibriSpeech test-other and Treble10.}",
             r"\label{tab:robustness}", r"\setlength{\tabcolsep}{3pt}",
             r"\renewcommand{\arraystretch}{1.1}", r"\resizebox{.99\textwidth}{!}{%",
             r"\begin{tabular}{@{}l*{12}{r}@{}}", r"\toprule",
             r" & \multicolumn{6}{c}{\textbf{LibriSpeech test-other}} & \multicolumn{6}{c}{\textbf{Treble10}}" + ROW,
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
             " & " + " & ".join(r"\multicolumn{2}{c}{" + title + "}" for title in TITLES) + ROW,
             "".join(r"\cmidrule(lr){%d-%d}" % (i, i+1) for i in range(2, 14, 2)),
             " & ".join(["Model"] + ["Base & Adapted"] * 6) + ROW, r"\midrule"]
    for name in MAIN + COMMUNITY:
        scores = {**data[name]["conditions"], **data[name]["sets"]}
        cells = [NAMES[name]] + [pair(scores[k]["original"]["wer"], scores[k][SELECTED[name]]["wer"])
                                 for k in ROBUST]
        lines.append(" & ".join(cells) + ROW)
    lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def agreement_table():
    """Appendix A used an earlier evaluation, not the matched throughput run."""
    path = Path(__file__).resolve().parents[1] / "results/openasr_76443_reference_noise_floor.json"
    report = json.loads(path.read_bytes())
    splits = [report["per_dataset"][k] for k in COUNTS]
    fields = ("num_recordings", "total_ref_words", "mean_4family_wer",
              "mean_pairwise_inter_family_wer", "oracle_4family_achievable_wer", "mom_irreducible_floor_wer")
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Agreement among four ASR models. $\bar W$ is their mean WER, $\bar D$ is their mean pairwise disagreement, "
        r"and $\widehat\epsilon$ is defined in~\eqref{eq:mom_floor}. We give the number of recordings after grouping "
        r"Earnings-22 segments by call. All error rates are in percent.}",
        r"\label{tab:appendix_noise_floor}", r"\renewcommand{\arraystretch}{1.08}", r"\normalsize",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
        r"Test set & Recordings & Reference words & $\bar W$ & $\bar D$ & Oracle WER & $\widehat\epsilon$\\",
    ]
    for i, (title, split) in enumerate(zip(("AMI Meeting", *SETS[1:8], "LS-Clean", "LS-Other"), splits)):
        if i in (0, 7):
            lines.append(r"\midrule")
        counts = [f"{split[k]:,}" for k in fields[:2]]
        lines.append(" & ".join([title, *counts, *(f"{split[k]:.2f}" for k in fields[2:])]) + ROW)
    lines.append(r"\midrule")
    for n in (7, 10):
        counts = [f"{sum(s[k] for s in splits[:n]):,}" for k in fields[:2]]
        rates = [f"{mean(s[k] for s in splits[:n]):.2f}" for k in fields[2:4]]
        rates.extend(f"{report[f'public_{n}_{k}_avg']:.2f}" for k in ("oracle_4fam", "mom_floor"))
        lines.append(" & ".join([f"Public-{n}", *counts, *rates]) + ROW)
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""])


def collect(work):
    reports = {}
    for name in MODELS:
        folder = work / name
        report = json.loads((folder / "summary.json").read_bytes())
        conditions = json.loads((folder / "conditions.json").read_bytes())
        if report["settings"] != conditions["settings"]:
            raise ValueError(f"{name}: conditions and OpenASR settings differ")
        report["conditions"] = conditions["sets"]
        reports[name] = report
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--results", type=Path, default=Path(__file__).with_name("matched_results.json"))
    inputs.add_argument("--work", type=Path, help="combine fresh summary.json and conditions.json files for all eight models")
    parser.add_argument("--out", type=Path, default=Path("reproduction-output/tables"))
    args = parser.parse_args(argv)
    reports = collect(args.work) if args.work else json.loads(args.results.read_bytes())
    validate(reports)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.work:
        (args.out / "matched_results.json").write_text(json.dumps(reports, indent=2) + "\n")
    (args.out / "table1_main_base_vs_ours.tex").write_text(main_table(reports))
    (args.out / "table2_5row_ablation.tex").write_text(ablation_table(reports))
    (args.out / "table_community_matched.tex").write_text(ablation_table(reports, appendix=True))
    (args.out / "table_robustness.tex").write_text(robustness_table(reports))
    (args.out / "table_appendix_noise_floor.tex").write_text(agreement_table())
    print("Model           Public-7 WER    Public-10 WER    Treble10 5 dB    Public-10 RTFx")
    for name in MAIN + COMMUNITY:
        row = reports[name]["summary"]
        fields = []
        for metric in ("public7", "public10", "treble5", "rtfx"):
            fields.append(" -> ".join(cell(row[m][metric], metric) for m in ("original", SELECTED[name])))
        print(f"{NAMES[name]:15} " + "  ".join(f"{f:15}" for f in fields))
    for key in ("treble10_snr10db", TREBLE):
        rows = [(d["sets"] if key == TREBLE else d["conditions"])[key] for d in reports.values()]
        gain = mean(r["original"]["wer"] - r[SELECTED[n]]["wer"] for n, r in zip(reports, rows))
        print(f"{key}: {gain:.2f} percentage points lower, averaged over eight models")
    print(f"Tables II, III, IV and VII plus the archived Table VI: {args.out}")


if __name__ == "__main__":
    main()
