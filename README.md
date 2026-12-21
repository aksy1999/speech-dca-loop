# Improving Speech Recognition with Deep Cross-Layer Attention and Uncertainty-Gated Encoder Looping

Official single-model codebase and reproduction suite for our ICASSP paper:
**"Improving Speech Recognition with Deep Cross-Layer Attention and Uncertainty-Gated Encoder Looping."**

The [training-free WSP ensemble experiment](WSP_ENSEMBLE.md) is separate from the paper's single-model results. It includes a frozen selection policy, model credits, and a paired Public-7 evaluation.

---

## Overview in Plain Terms

Standard Transformer and Conformer speech encoders pass audio features from one layer to the next ($H^{(1)} \to \dots \to H^{(L)}$). By probing intermediate layers across three speech encoder families, we found a simple bottleneck: while word-level representations grow stronger with depth, **$87\%\text{--}98\%$ of early frame-level acoustic details**—such as short consonants, word boundaries, and room-echo cues—disappear by the final encoder layer. When speech is noisy, reverberant, or compressed over a telephone line, deeper layers no longer have the fine acoustic cues needed to tell similar-sounding words apart.

At the same time, naively looping encoder layers with shared weights blurs short consonants in Conformers, and running multiple decoding passes cuts inference speed by $2\times\text{--}3\times$.

This repository combines two lightweight mechanisms into **one single-model recipe** (no ensembles and no external language-model rescoring) that works across all four major open-source ASR model families while accelerating all five encoder-DCA models above baseline speed and sustaining $228\times\text{--}3102\times$ real-time speed on $1\times\text{NVIDIA H100}$:

1. **Speech DCA (Deep Cross-Layer Attention):** Routes cached earlier encoder blocks directly into deeper attention ($Q, K, V$) and FFN blocks (plus decoder cross-attention $K, V$ in Seq2Seq models). Before mixing, DCA filters multi-frame room echoes ($80/240/720\,\mathrm{ms}$) and rotates each attention head with a norm-preserving orthogonal matrix ($R \in \mathrm{SO}(d_h)$) so feature norms cannot explode. DCA retains **$4.3\times\text{--}32.6\times$ more raw sound detail** at the final encoder block.
2. **Uncertainty-Gated & Anchored Encoder Looping:** A single linear CTC head checks frame-level uncertainty $u$ after Pass 1 ($<0.15\,\mathrm{ms}$). Clear clips ($\sim 88\%$) skip looping with zero overhead; uncertain clips ($\sim 12\%$) re-run *only* Encoder Blocks $(s{+}1)\text{--}L$, blend Pass-$k$ outputs with the Pass-1 anchor to preserve sharp consonant transitions, and run the decoder **strictly once ($1\times$)**. At test time (`eval()`), all LoRA adapters are folded into base weights and orthogonal matrices are cached in BF16.

---

## Main Results

### 1. All 8 Open-Source Models on All 10 OpenASR Public Test Sets (`76,443` Utterances, `167.2h`)

Across four independent model families, the estimated irreducible human reference-noise floor on OpenASR is **`3.16%` Public-7 WER** (`3.39%` 4-family utterance-oracle WER) and **`2.74%` Public-10 WER**. Every model reduces WER toward that floor while sustaining `228x` to `3102x` real-time `1x NVIDIA H100` throughput:

| Open-Source Model | Family | Params | Base Pub-7 WER | **Ours Pub-7 WER** | Base Pub-10 WER | **Ours Pub-10 WER** | Base `1xH100` RTFx | **Ours `1xH100` RTFx** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Whisper-v3-Turbo` | Seq2Seq | 0.81B | 8.32% | **5.57%** (`-2.74%`) | 6.94% | **4.84%** | 250.2x | **297.6x** |
| `Distil-Whisper-3.5` | Seq2Seq | 0.76B | 7.02% | **5.71%** (`-1.31%`) | 6.09% | **5.09%** | 255.8x | **353.5x** |
| `Parakeet-TDT-0.6B` | FastConformer-TDT | 0.63B | 6.66% | **6.02%** (`-0.64%`) | 5.69% | **5.17%** | 684.5x | **3102.2x** |
| `Qwen3-ASR-0.6B` | Audio-LLM | 0.78B | 6.64% | **6.36%** (`-0.28%`) | 5.74% | **5.58%** | 431.8x | **638.7x** |
| `Musci-Qwen-2B` | Audio-LLM | 2.04B | 5.11% | **4.96%** (`-0.15%`, `p < 1e-4`) | 4.37% | **4.24%** | 370.0x | **456.6x** |
| `TheWhisper-Turbo` | Seq2Seq | 0.81B | 4.99% | **4.97%** (`4.966%`, `-0.02%`) | 4.36% | **4.34%** | 268.0x | **151.2x** |
| `Oruk-Fourier-2B` | Audio-LLM | 2.04B | 4.99% | **4.98%** (`-0.01%`)\*\* | 4.26% | **4.25%**\*\* | 341.8x | **313.0x** |
| `Cohere-Transcribe-2.0` | Conformer-GQA | 2.15B | 4.54% | **4.34%** (`-0.20%`)\* | 3.89% | **3.74%**\* | 488.2x | **521.9x** |

*\*Lowering the uncertainty threshold to `tau = 0.05` on `Cohere-Transcribe-2.0` reaches **`4.30%` Public-7 / `3.71%` Public-10** at `321.4x` RTFx.*  
*\*\*On `Oruk-Fourier-2B`, `k = 3` loops reaches **`4.95%` Public-7 / `4.23%` Public-10**.*

### 1b. Multi-Seed Retraining Reproducibility (`N = 3` Independent Seeds `{101, 202, 303}` on `76,443` Utterances)

| Model | Base Pub-7 | Seed 101 | Seed 202 | Seed 303 | Mean ± SD | `Delta WER` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `Whisper-v3-Turbo` | 8.316% | 5.620% | 5.594% | 5.721% | **5.645% ± 0.067%** | **-2.671%** `[-2.747%, -2.595%]` |
| `Parakeet-TDT-0.6B` | 6.656% | 6.096% | 6.327% | 6.369% | **6.264% ± 0.147%** | **-0.392%** `[-0.558%, -0.226%]` |
| `TheWhisper-Turbo` | 4.990% | 4.973% | 4.984% | 4.984% | **4.980% ± 0.006%** | **-0.010%** `[-0.017%, -0.003%]` |
| `Oruk-Fourier-2B` | 4.989% | 4.977% | 4.983% | 4.977% | **4.979% ± 0.003%** | **-0.010%** `[-0.014%, -0.006%]` |

### 2. Clean-Ground-Truth Codec, SNR & `Treble10-Speech` Far-Field Robustness

When human transcription label noise is removed by evaluating on verified ground-truth transcripts (`LibriSpeech test-other` with `8 kHz` G.711 and `5 kHz` narrowband codecs + all `3,085` wave-simulated 10-room clips from **Treble Technologies `Treble10-Speech`**), DCA and Looping deliver large robustness gains across every model family—cutting `Cohere-Transcribe-2.0` error at `5 dB` SNR by **`-68.4%` relative (`11.39% -> 3.60%`)**:

| Clean-Reference Condition | `Whisper-Turbo` Base -> **Ours** | `Parakeet-0.6B` Base -> **Ours** | `Oruk-2B` Base -> **Ours** | `Cohere-2.0` Base -> **Ours** |
|---|---|---|---|---|
| Clean (`LS-Other`, `2,939` clips) | 3.64% -> **3.40%** | 3.18% -> **3.15%** | 2.18% -> **2.12%** | 2.13% -> **2.08%** |
| `8 kHz` Telephone Codec (G.711) | 4.42% -> **3.99%** | 3.70% -> **3.63%** | 2.61% -> **2.58%** | 2.25% -> **2.18%** |
| `5 kHz` Narrowband Cutoff | 6.04% -> **5.71%** | 4.98% -> **4.88%** | 3.97% -> **3.85%** | 2.77% -> **2.63%** |
| `Treble10` Far-Field (`3,085` clips) | 4.24% -> **4.03%** | 3.23% -> **3.12%** | 2.46% -> **2.42%** | **1.72%** -> 1.73% |
| `Treble10` Far-Field + `10 dB` SNR | 9.29% -> **7.78%** | 11.36% -> **8.37%** | 5.98% -> **5.51%** | 4.25% -> **2.32%** (`-45.4%` rel.) |
| `Treble10` Far-Field + `5 dB` SNR | 16.16% -> **12.56%** | 19.54% -> **17.41%** | 13.66% -> **12.94%** | 11.39% -> **3.60%** (`-68.4%` rel.) |

---

## Repository Layout

```text
speech-dca-loop/
├── verify_release.py                        # 5-second CPU/GPU self-test for colleagues & AI agents
├── requirements.txt                         # Python dependencies
├── pyproject.toml                           # Package definition (`pip install -e .`)
├── normalizer/                              # Bundled Official OpenASR text normalizer & WER scorer
├── results/                                 # Locked JSON evaluation logs & SHA-1 zero-leakage audit
└── paper_release/
    ├── models/
    │   ├── primitives_v3.py                 # Speech DCA (echo conv + orthogonal head rotation) & Gated/Anchored Looping
    │   ├── whisper_v3.py                    # Seq2Seq: Whisper-v3-Turbo, Distil-Whisper-3.5, TheWhisper-Turbo
    │   ├── parakeet_tdt_v3.py               # FastConformer-TDT: Parakeet-TDT-0.6B-v3
    │   ├── qwen_asr_v3.py                   # Audio-LLM: Qwen3-ASR-0.6B, Musci-2B, Oruk-Fourier-2B
    │   ├── cohere_v5_dca_loop.py            # Conformer-GQA: Cohere-Transcribe-2.0 (48L + acoustic prompt gate)
    │   ├── cohere_v9_hollow_biloop.py       # Extended-loop Cohere-Transcribe-2.0 trainer & evaluator
    │   └── train_v3_transfer.py             # Unified multi-pass trainer & controlled 5-row ablation runner
    ├── data/
    │   ├── verify_zero_leakage.py           # Verifies 0 waveform overlap across train, Dev-10 (5,453), & Eval (76,443)
    │   ├── multicond_dataset.py             # Online RIR, WHAM!/MUSAN noise, narrowband codec, & 2-speaker overlap
    │   └── build_cohere_v10_verified_corpus.py # CTC forced-alignment filter removing reference typos in public train sets
    ├── eval/
    │   ├── eval_all_unified_benchmarks.py   # Matched-batch Base vs. Ours evaluator across all 8 models & 10 OpenASR splits
    │   ├── estimate_reference_noise_floor.py# 4-family OpenASR reference-noise floor & utterance-oracle WER (76,443 utts)
    │   ├── eval_clean_gt_and_treble_robustness.py # Clean-reference codec, SNR, & Treble10 far-field benchmark
    │   ├── probe_layerwise_mi_proposition1.py # Layer-wise acoustic vs. word-piece information probe
    │   └── evaluate_openasr_pdf_table.py    # Official score_manifest + pooled 1xH100 RTFx scorer
    ├── utils/                               # Self-contained HF Hub dataset auto-downloader, Mel frontend, & TDT loss
    ├── eval_all_baselines.sh                # 1-command reproduction of all 8 open-source Base models
    ├── train_unified_dca_loop.sh            # 1-command training + evaluation of DCA + Looping across all 8 models
    └── generate_tables_and_figures.py       # Generates all vector PDF figures & LaTeX tables directly from results/*.json
```

---

## Quick Start & Full Reproduction (For Researchers & AI Agents)

### Step 1: Install & Run the 5-Second Verification Suite (Works on CPU or GPU)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Runs 5 automated checks: syntax/imports, DCA orthogonality & LoRA folding unit tests,
# 0/76,443 SHA-1 leakage audit, all 8 Base-vs-Ours invariants, and figure/table regeneration:
python3 verify_release.py
```

### Step 2: Reproduce GPU Evaluations & Training (Auto-Downloads Public Benchmarks from Hugging Face Hub)

On first run, `paper_release/utils/hub_datasets.py` automatically downloads all public OpenASR v1.18 shards and `treble-technologies/Treble10-Speech` into `./data_cache/` (or reads an existing cache if `SPEECH_DCA_DATA_DIR` is set). For gated models such as `CohereLabs/cohere-transcribe-2.0`, export `HF_TOKEN` first.

```bash
# 1) Audit waveform SHA-1 zero overlap against all 76,443 OpenASR Eval utterances
python3 -m paper_release.data.verify_zero_leakage

# 2) Evaluate all 8 open-source Base models on all 10 OpenASR test sets
CUDA_VISIBLE_DEVICES=0 bash paper_release/eval_all_baselines.sh

# 3) Train & evaluate DCA + Looping (pass a single model like `whisper_turbo`, `parakeet`, `cohere2`, or `all`)
CUDA_VISIBLE_DEVICES=0 bash paper_release/train_unified_dca_loop.sh whisper_turbo

# 4) Reproduce the Clean-Reference Codec, SNR & Treble10-Speech Far-Field Robustness Study (Figure 5)
python3 -m paper_release.eval.eval_clean_gt_and_treble_robustness

# 5) Reproduce the 4-Family OpenASR Achievable WER / Reference-Noise Floor (Figure 4a & Appendix A)
python3 -m paper_release.eval.estimate_reference_noise_floor

# 6) Reproduce the Layer-Wise Acoustic vs. Word Information Probe (Figure 3)
CUDA_VISIBLE_DEVICES=0 python3 -m paper_release.eval.probe_layerwise_mi_proposition1
```

---

## License

Apache License 2.0 (see `LICENSE`). Individual pretrained base checkpoints (`Whisper`, `Parakeet`, `Qwen3-ASR`, `Cohere-Transcribe-2.0`, etc.) remain governed by their respective upstream model licenses on Hugging Face.
