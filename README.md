# Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping

Amit Kumar Singh Yadav · Kratika Bhagtani · Yu Chen (Robert) Xu

[arXiv:2612.39586](https://arxiv.org/abs/2612.39586) · [Paper (PDF)](https://arxiv.org/pdf/2612.39586) · [DOI: 10.48550/arXiv.2612.39586](https://doi.org/10.48550/arXiv.2612.39586) · [Results and checkpoints](#adapted-checkpoints-and-results) · [BibTeX](#citation)

<a href="https://arxiv.org/html/2612.39586v1#S1.F2">
  <img src="https://arxiv.org/html/2612.39586v1/fig1_unified_architecture.svg" width="100%" alt="Figure 2. The baseline passes speech through the encoder once. DCA reuses earlier speech features, and Looping repeats the last encoder blocks when uncertainty reaches a threshold.">
</a>

**Deep Cross-Layer Attention (DCA)** gives later encoder blocks access to speech features from earlier blocks. **Looping** repeats the last few blocks when the model is uncertain about its first prediction.

On Treble10 with background noise added at a signal-to-noise ratio of 5 dB, **word error rate (WER) fell for all eight models** after adaptation. The average reduction was 2.72 percentage points. On the seven standard OpenASR test sets, average WER fell by 0.14 to 2.66 percentage points for six models.

**Licensing:** [Apache 2.0](LICENSE) covers the project code, not the weights or data. Public access to the adapted checkpoints does not grant commercial or redistribution rights. See the [model licenses and credits](NOTICE.md#base-models) and [data terms](NOTICE.md#before-sharing).

## Get the paper code

To check the paper's results from `main`, use Python 3.12 and run:

```bash
git clone https://github.com/aksy1999/speech-dca-loop.git
cd speech-dca-loop
python3 -m reproduction.matched_tables
```

For a [fixed snapshot of the paper code and results](https://github.com/aksy1999/speech-dca-loop/tree/275ebec1256451bc1c2a2c58f67551e0b335ea0f), use **Code → Download ZIP**, extract it and run the Python command from the extracted directory.

| What you want to do | What you need |
|---|---|
| [Check the paper numbers](#check-the-paper-numbers) | After checkout, Python only. No GPU, audio or checkpoints. |
| [Evaluate a public model](#evaluate-a-public-model) | A BF16 CUDA GPU, public test audio and the upstream model. |
| [Evaluate an adapted model](#evaluate-an-adapted-model) | The same setup as for the original model, plus `zstd` to restore the public checkpoint. |
| [Repeat the matched comparison](#repeat-the-matched-comparison) | One idle H100, the public checkpoints and controls, and access to the private noise bank. |
| [Train or repeat the other experiments](docs/experiments.md) | See the [data sources](#data-sources) and experiment-specific requirements. |

**Access:** The [adapted checkpoints on Hugging Face](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/tree/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta) are public. No sign-in is required to download them. The prepared training and development data and the original noise bank remain private. Those dataset links may return a 404 without permission. For research access questions, contact [founders@ishikilabs.ai](mailto:founders@ishikilabs.ai).

## Check the paper numbers

From a checkout of this release, run:

```bash
python3 -m reproduction.matched_tables
python3 verify_release.py
python3 -m unittest discover -s reproduction
```

The first command prints all eight models and writes LaTeX to `reproduction-output/tables/`. It checks the [recorded counts and times](reproduction/matched_results.json) before rendering Tables II, III, IV and VII, and uses the separate [agreement study](results/openasr_76443_reference_noise_floor.json) for Table VI. This is a replay of measurements, not new inference. Use Python 3.12 for the instructions and tests below.

- WER is 100 × (substitutions + insertions + deletions) / reference words. Public-7 and Public-10 average test-set WERs equally. Earnings-22 joins 341 chunks into six calls before scoring.
- [Table II](https://arxiv.org/html/2612.39586v1#S4.T2) reports adapted WER as **mean ± sample SD** across [three runs per model](reproduction/previous_adapted_wer.csv). Training settings or pass counts varied. For Public-7 and Public-10, average the test sets within each run first, then compute both statistics across runs. The bottom rows report WER and speed from the same selected run.
- [Table III](https://arxiv.org/html/2612.39586v1#S4.T3) compares all eight models on LibriSpeech test-other and Treble10, including the added-noise conditions.
- [Table IV](https://arxiv.org/html/2612.39586v1#S5.T4) uses only the four models with all five ablation conditions. The Qwen3-ASR training job ran `full_cdr_ppc` only; it did not produce the two control weights. The one-pass and conditional columns share the same adapted checkpoint.
- [Table V](https://arxiv.org/html/2612.39586v1#S5.T5) is a separate Whisper development experiment, batch size 32. The [available sweep and its limits](docs/experiments.md#table-v-whisper-threshold-sweep) are documented separately. The original three-decode timing and repeat-rate logs are not available.

Redraw [Figure 1](https://arxiv.org/html/2612.39586v1#S1.F1) and [Figure 5](https://arxiv.org/html/2612.39586v1#S5.F5) from the [probe scores](results/treble_recovery/):

```bash
python3 -m pip install matplotlib
python3 -m reproduction.plot_adaptation results/treble_recovery \
  reproduction-output/figure5.pdf --original reproduction-output/figure1.pdf
```

## Adapted checkpoints and results

Click a model name for the **original** weights or its CLI alias for the **adapted checkpoint**. The `.delta.zst` files are not standalone `from_pretrained` models. [Restore a checkpoint](#evaluate-an-adapted-model) with its pinned base model before evaluation. The table reports original → selected adapted values. Lower WER and higher RTFx are better.

**Oruk Fourier 2B is noncommercial (CC BY-NC 4.0).** Oruk requires a separate license for hosted/API serving or commercial use here. This also matters when running `--models all`. [Terms and exceptions](NOTICE.md#base-models).

| Original model | Adapted checkpoint · CLI alias | Selected pass | Public-7 WER (%) | Public-10 WER (%) | Public-10 RTFx | Treble10 WER, 5 dB (%) |
|---|---|---|---:|---:|---:|---:|
| [Whisper Turbo](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) | [`whisper`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt.delta.zst "best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt") | Conditional | 8.25 → 5.59 | 6.85 → 4.85 | 669.0 → 330.6 | 16.22 → 12.57 |
| [Distil-Whisper 3.5](https://huggingface.co/distil-whisper/distil-large-v3.5/tree/728a7691f3ff1d3d971528d3203a6e9559165d41) | [`distil`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_v3_distil_whisper_v3p5_v34_full_cdr_ppc.pt.delta.zst "best_v3_distil_whisper_v3p5_v34_full_cdr_ppc.pt") | Conditional | 7.01 → 5.70 | 6.08 → 5.08 | 718.9 → 367.9 | 18.28 → 12.47 |
| [Parakeet TDT 0.6B](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/tree/541d1f99c6b0c3cd0b11a95167540bb8edefd82b) | [`parakeet`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt.delta.zst "best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt") | Conditional | 6.70 → 6.02 | 5.74 → 5.17 | 4523.8 → 2964.7 | 19.45 → 17.41 |
| [Qwen3-ASR 0.6B](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/tree/7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c) | [`qwen`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_v3_qwen06b_v11_s101_full_cdr_ppc.pt.delta.zst "best_v3_qwen06b_v11_s101_full_cdr_ppc.pt") | One | 6.65 → 6.35 | 5.73 → 5.58 | 661.2 → 642.9 | 18.38 → 17.63 |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201) | [`cohere`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_cohere_v9_r1_hollow.pt.delta.zst "best_cohere_v9_r1_hollow.pt") | One | 4.59 → 4.33 | 3.92 → 3.72 | 937.5 → 498.3 | 11.44 → 3.66 |
| [Musci-Qwen 2B](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf/tree/90caacb67144e9f105dc1b66964789ae803b6b29) | [`musci`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt.delta.zst "best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt") | Conditional | 5.11 → 4.97 | 4.37 → 4.25 | 642.4 → 564.8 | 13.07 → 12.50 |
| [TheStageAI Whisper Turbo](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/tree/6990767a4b1c15bd7d3a77ba6953236bc8acdb1d) | [`stageai`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_v3_stageai_all_dca_s101_full_cdr_ppc.pt.delta.zst "best_v3_stageai_all_dca_s101_full_cdr_ppc.pt") | Conditional | 5.00 → 4.97 | 4.36 → 4.34 | 666.8 → 152.4 | 9.49 → 9.08 |
| [Oruk Fourier 2B](https://huggingface.co/oruk/oruk-fourier-2b/tree/f6380e78e53e25c29f011548dcb86fee7548e10a) | [`oruk`](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_oruk_fourier_2b_stage2.pt.delta.zst "best_oruk_fourier_2b_stage2.pt") | Conditional | 5.01 → 4.99 | 4.27 → 4.26 | 554.6 → 395.6 | 13.87 → 13.10 |

Cohere needs its [stage-1 checkpoint](https://huggingface.co/fern-ishiki/speech-dca-loop-checkpoints/blob/efa199c33d0bee25cc02c882a72488edd3b06c97/checkpoints_delta/best_cohere_v9_stage1_enc_pure_r1_hollow.pt.delta.zst) as well; `restore` includes it automatically. Its optional second pass compares decoder alternatives. Oruk repeats language-model layers. For the other models the conditional pass repeats encoder blocks. See the [model settings](reproduction/matched_rtfx.py) and [pinned revisions and SHA-256 digests](reproduction/restore.json).

The adapted models reduce WER on noisy Treble10 by **1.28 percentage points at 10 dB** and **2.72 at 5 dB** on average. All five selected configurations in Table II have lower throughput than their original models. RTFx is total Public-10 audio duration divided by total synchronized transcription time, not the mean of per-set RTFx values.

## Data sources

The [training pools](results/unified_zero_leakage_audit.json) include SPGISpeech, which has separate research and redistribution restrictions. [Check the data terms before sharing](NOTICE.md#before-sharing).

| Split | Source and preparation |
|---|---|
| Public-7 | AMI, GigaSpeech, SPGISpeech, URGENT-24 and VoxPopuli from [OpenASR](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard/tree/de79e57adf9983993bcc72586d7313460825f5eb), [Monsoon English (India)](https://huggingface.co/datasets/VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN/tree/bc1da7b42ef6e2853123c97bf6d22067e4802d11), and Earnings-22 [call references](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA/tree/5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276) and [chunks](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked/tree/27f7d0056d593231974a752ce03c1e965da69b3f). |
| Public-10 | Public-7 plus URGENT-Clean and LibriSpeech test-clean and test-other from the same OpenASR revision. Total: 76,443 clips, 167.24 hours. |
| Robustness | [Treble10-Speech](https://huggingface.co/datasets/treble-technologies/Treble10-Speech/tree/ecbe24d87ac4225e4da0cffa598c3cdd9a7a9de9/data), 3,085 mono far-field recordings. We added [MUSAN](https://www.openslr.org/17/) noise at 10 and 5 dB. Exact mixtures require the [ordered bank](https://huggingface.co/datasets/fern-ishiki/speech-dca-loop-datasets/tree/97918ca7bbd8fd5d5a1c08f5e7156c2ec8919346/noise_and_eval). LibriSpeech noise and telephone coding are separate conditions. |
| Dev-10 | 5,453 recordings in `openasr_faithful_dev10_clean.pt`. The [private development archive](https://huggingface.co/datasets/fern-ishiki/speech-dca-loop-datasets/tree/97918ca7bbd8fd5d5a1c08f5e7156c2ec8919346/noise_and_eval) includes the earlier version too. [Split definitions](docs/experiments.md#where-the-training-and-development-data-came-from). |
| Training | [Prepared manifests](https://huggingface.co/datasets/fern-ishiki/speech-dca-loop-datasets/tree/97918ca7bbd8fd5d5a1c08f5e7156c2ec8919346/manifests), [pool A](https://huggingface.co/datasets/ishiki-labs/speech-dca-loop-datasets/tree/a8ef773f3e5fd6e0cc04d000b87bfd9ac1153456/audio_pool_flac) and [pool B](https://huggingface.co/datasets/fern-ishiki/speech-dca-loop-datasets/tree/97918ca7bbd8fd5d5a1c08f5e7156c2ec8919346/audio_pool_flac), all private. Full restoration also needs three audio parts (017–019) and four rank-order files supplied separately. [Corpus provenance and training commands](docs/experiments.md#training-a-new-model). |

To inspect input names for training, run `python -m reproduction.restore --train --dev --noise --dry-run`. With authorized access, restore them using `python -m reproduction.restore --train --dev --noise --supplement DIR --trust-archives`, where `DIR` contains the missing `audio_pool_flac/` and `layouts/` files. Training is not required for evaluation.

## Evaluate a public model

Run from the repository root. Use Linux, Python 3.12, a BF16-capable CUDA GPU and `libsndfile`. Install `zstd` for archive restoration. The paper environment used CUDA 12.8, PyTorch 2.8 and a specific Transformers development revision. The pinned installation needs Git. It is separate from the older `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r reproduction/requirements.txt
python -m pip install -e .

export HF_HOME="$PWD/hf_cache"                  # use a fresh, dedicated cache
export WORK="$PWD/reproduction-output"
export PUBLIC_CACHE="$WORK/cache"
export CUDA_VISIBLE_DEVICES=0

python -m reproduction.prepare_eval --cache "$PUBLIC_CACHE" --split voxpopuli_cleaned_aa
python -m reproduction.evaluate whisper --cache "$PUBLIC_CACHE" --split voxpopuli_cleaned_aa --batch 8
```

This downloads the selected split and stock model, then prints WER. It uses the upstream decoding path, **not** the matched Table II implementation. Choose any alias in the checkpoint table, subject to upstream access. Omit `--split` from both commands for Public-7 and Public-10. The large SPGISpeech split alone holds about 23 GB of float32 audio. Allow extra RAM for decoding and serialization and space for source audio, caches and weights.

The [cache builder](reproduction/prepare_eval.py) checks pinned input hashes, clip counts, audio lengths, recording order and chunk metadata. For a local mirror use `--offline --data-root DIR`, with files under `DIR/owner__dataset/`. Set `SPEECH_DCA_DATA_DIR` to the same directory for subsequent stages. Only use trusted `.pt` files and private scratch space.

## Evaluate an adapted model

This Whisper example uses the [public split and environment prepared above](#evaluate-a-public-model). It does not require the private datasets. `--dry-run` lists the inputs without downloading them. The restore command verifies each checkpoint against the [SHA-256 manifest](reproduction/restore.json) before loading it. Use `--trust-archives` only for a trusted publisher: PyTorch pickle files can execute code.

```bash
python -m reproduction.restore --models whisper --dry-run
python -m reproduction.restore --models whisper --trust-archives
HF_HUB_OFFLINE=1 python -m reproduction.evaluate whisper --adapted \
  --cache "$PUBLIC_CACHE" --split voxpopuli_cleaned_aa
```

The last command reports original, one-pass and conditional WER using the same first-pass decoder. You can also supply a trusted directory of already restored files with `--weights DIR` and the pinned base models cached. `restore --local DIR` uses a local archive tree and cached base snapshots without downloading. Existing outputs are never overwritten; `--resume` skips them and assumes you already verified them.

To list all 17 public files used by the paper's evaluation (eight selected checkpoints, Cohere stage 1 and eight ablation controls), run `python -m reproduction.restore --models all --controls --dry-run`. Other files in the backup are not needed.

## Repeat the matched comparison

Use one idle H100 per process. The `--musan` option requires access to the [private noise bank](#data-sources) used for the exact mixtures, **not** training data. Sign in to Hugging Face with an authorized account for this step. Start with a clean `WORK` directory per measurement and use the same environment variables as above. A restored single model can be reused with `--resume`.

```bash
python -m reproduction.restore --models all --controls --musan --resume --trust-archives
python -m reproduction.prepare_eval --cache "$PUBLIC_CACHE" --treble "$WORK/treble5.pt"
bash reproduction/run_matched.sh all
```

For one model, replace `all` with its alias in the first and last commands. The [launcher](reproduction/run_matched.sh) prepares the other noise and bandwidth conditions, then measures and scores each model separately. It uses the same sorted batches of up to 64 clips, rotates configuration order and times waveform-to-transcript inference after warmup. It excludes loading and scoring. Hardware and runtime differences can affect measured speeds.

- `"$WORK/runs/<alias>/summary.json"` contains per-test counts, timings and averages. `conditions.json` adds the other robustness conditions. Keep raw output files private.
- `"$WORK/fresh-tables/"` contains the combined report and tables after all eight models finish. To rebuild them use `python -m reproduction.matched_tables --work "$WORK/runs" --out "$WORK/fresh-tables"`. The three-run means and SDs and the separate Appendix A table still use historical measurements. The launcher does not rerun the earlier training configurations.
- [Detailed experiments](docs/experiments.md) covers training, dev thresholds, character alignment, acoustic probes, model agreement and limits of the historical records. The older `paper_release/generate_tables_and_figures.py` predates this evaluation; do not use it to regenerate the current paper.

See [NOTICE.md](NOTICE.md) for the upstream model cards, license texts, required credits and bundled evaluation code.

## Citation

```bibtex
@misc{yadav2026improvingspeechrecognitiondeep,
  title         = {Improving Speech Recognition with Deep Cross-Layer Attention and Encoder Looping},
  author        = {Amit Kumar Singh Yadav and Kratika Bhagtani and Robert Xu},
  year          = {2026},
  eprint        = {2612.39586},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  doi           = {10.48550/arXiv.2612.39586},
  url           = {https://arxiv.org/abs/2612.39586}
}
```
