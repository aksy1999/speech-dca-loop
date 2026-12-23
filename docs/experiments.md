# Training and additional paper experiments

For the matched WER and speed tables, model weights and evaluation inputs, start
with the [repository README](../README.md). You do **not** need to retrain the
recognizers to measure those results.

* [Figures 1 and 5](#figures-1-and-5-encoder-probes): redraw the measurements from
  four included JSON files, or fit new probes with the original models and audio.
* [Table V](#table-v-whisper-threshold-sweep): run the available Whisper development
  sweep. The original three-decode comparison is not in this harness.
* [Table VI](#table-vi-appendix-a-disagreement): check the published aggregates or
  generate four sets of predictions and score their disagreements.
* [Data](#where-the-training-and-development-data-came-from) and
  [training](#training-a-new-model): the public source corpora are not the
  prepared training shards or Dev-10. These examples run new experiments; the
  release does not reconstruct every historical training run from raw speech.

Run commands from the repository root. Use a private scratch directory with
enough space for the experiment. Keep audio, labels, alignments, per-recording
predictions and checkpoints out of Git. Only load trusted `.pt` files; several
loaders unpickle Python and NumPy objects.

```bash
export EXP_WORK="$(mktemp -d)"
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"
```

The JSON checks need only Python, plus Matplotlib for plotting. For fresh runs
use the README's research environment: Linux, Python 3.12, CUDA PyTorch
2.8.0+cu128, matching TorchAudio 2.8 and the pinned Transformers 5.28.0.dev0
build. `paper_release.models` imports multiple families even for Whisper:
`ParakeetForTDT`, `Qwen3ASRForConditionalGeneration` and the internal
`cohere_asr_v2` module must all be available. You also need NumPy, SciPy,
SoundFile/libsndfile, PyArrow, `huggingface_hub`, `regex`, `num2words`,
`kaldialign` and the bundled `normalizer`. Use BF16-capable GPUs, NCCL for
multi-GPU training and the matching Triton build for the fast TDT loss.
Use an isolated job with writable `/dev/shm`: several scripts reuse fixed cache
and result names there across invocations.

## Figures 1 and 5: encoder probes

### Redraw from the published scores

The inputs are [`depth_{whisper,parakeet}.json` and
`character_{whisper,parakeet}.json`](../results/treble_recovery/). Run the same plotting code on either the archived reports or new probe fits:

```bash
reports=results/treble_recovery
python -m reproduction.plot_adaptation "$reports" "$EXP_WORK/figure5.pdf" --original "$EXP_WORK/figure1.pdf"
```

Figure 1 compares **numbered blocks**, not the separate `out` entry. In
Whisper the acoustic score goes from 55.79 to 47.53 and the character score
from 6.84 to 29.64. In Parakeet the corresponding changes are 56.28 to 41.02
and 7.63 to 12.25. Figure 5 shows first-pass block differences, then two
outputs relative to the original: the same trained encoder with its block and
readout DCA updates disabled (`bypass`) or enabled (`adapted`). The gated
output may include a second pass. The final acoustic/character gains are
+2.97/+2.51 and +2.63/+1.15 points, respectively. To measure the effect of
turning DCA on **at inference**, read `out.comparisons.adapted_minus_bypass`,
not the full gain over the original model.

`plot_acoustic_depth --compact` produces an earlier layout with older WER
annotations. The Dev-10 `aligned_probes` study and `probe_layerwise_mi_proposition1`
are different experiments.

### Refit on Treble10 at 5 dB

No Dev-10 or training shards are needed. Use both mono Parquet shards of
[Treble10-Speech](https://huggingface.co/datasets/treble-technologies/Treble10-Speech/tree/ecbe24d87ac4225e4da0cffa598c3cdd9a7a9de9)
in the original order. Run `prepare_eval` with `--treble` first. The waveform and
speaker metadata loaders both use `SPEECH_DCA_DATA_DIR` (default `data_cache/`)
and fall back to the pinned mono shards on the Hub. Keep `HF_HOME` set to the
dedicated base model cache. TorchAudio's
`WAV2VEC2_ASR_BASE_960H` uses the separate Torch Hub cache and may download
on first use. The aligner requires
`torchaudio.functional.forced_align` and `merge_tokens`.

Place these files in the repository's `checkpoints/` directory (or use a
private directory linked there). The probe loaders import `CKPT_DIR` from
`train_v3_transfer`; passing a directory to a different evaluator does not
redirect them.

* Whisper Turbo: `best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt`, threshold 0.30.
* Parakeet: `best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt`, threshold 0.36.
* Both: `musan_1000_cache.pt`, the ordered [MUSAN](https://www.openslr.org/17/)
  bank. A different selection changes the noisy inputs. Compare
  `metadata.audio_text_sha256` for both conditions, not just the number of clips.

Restoring the same tensors can change the serialized checkpoint hash. Verify
the archive and base revisions first; do not edit the published JSON to make
an older plotting script accept a new file hash.

The reported runs used batch 24 on an 80 GB H100. Whisper also holds more than
100 GB of unpadded states in host RAM. Reducing the batch does not remove that
host-memory requirement. Run one model and task at a time.

```bash
work="$EXP_WORK/treble"
reports="$EXP_WORK/probes"
mkdir -p "$reports"
python -m paper_release.eval.treble_paired prepare "$work"
python -m paper_release.eval.treble_reference "$work" --workers 16
for name in whisper parakeet; do
  python -m paper_release.eval.treble_acoustic_depth "$work" "$name" \
    "$reports/depth_$name.json" --task acoustic --batch 24 --device cuda:0
  python -m paper_release.eval.treble_acoustic_depth "$work" "$name" \
    "$reports/character_$name.json" --task character --batch 24 --device cuda:0
done
```

`prepare` builds `suites.pt`; `treble_reference` aligns letters on the
unmodified **reverberant room** recordings and writes `reference.pt`. Skip
the latter for acoustic-only work. The noisy input and the clean targets must
refer to the same recording. The [probe](../paper_release/eval/treble_acoustic_depth.py)
splits 14 long recordings near the midpoint on 80 ms boundaries (3,099 chunks
from 3,085 clips), removes padding, and uses every block of the frozen encoders.

* The four acoustic targets are high-minus-low and middle-minus-outer log-Mel
  energy, mean absolute frame change and energy above the tenth percentile
  (clipped to 0–6). They use 80 Mel bands, 25 ms windows and 10 ms hops
  before pooling to the valid 20 ms Whisper or 80 ms Parakeet frames.
* Each aligned letter has a 26-way one-hot target at the nearest valid noisy
  frame. Multiple letters can use one frame. Check `alignment_sha256` across
  both reports and the count of 59,659 held-out letters.
* [Splitting and scoring](../paper_release/eval/score_treble_recovery.py)
  separate speakers within LibriSpeech source splits: 1,863 recordings for
  fitting, 469 for validation and 753 from 18 other speakers for testing.
  Choose a shared ridge penalty per comparison by mean validation score over
  0.01, 0.1, 1 and 10; refit, including standardization, on fit + validation.
  Use `scores.*.score`, not `independent_score` or the extra `access_control`.
* The score is `100 × (1 − squared error / training-mean predictor error)`.
  Average the four acoustic scores; for characters sum errors over the 26
  coordinates before taking the ratio. Intervals use 5,000 paired speaker
  resamples. Neither score is WER; transcription uses all 3,085 recordings.

## Where the training and development data came from

The [saved audit](../results/unified_zero_leakage_audit.json) is the source
for the final counts, hours, domain breakdown and reserved shard names. These
are **prepared** data. Public corpus references below identify the speech,
not immutable manifests of the selected rows. Obtain each source under its
own terms; some require access approval.

**Dev-10** has 5,453 recordings. The first seven conditions form Dev-7. The
keys are shared with the test evaluator, but the recordings are not.

* [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) IHM validation: 600.
  Earnings-22 validation (Del Rio et al., *Earnings-22: A Practical Benchmark
  for Accents in the Wild*, Interspeech 2022): 340 chunks assembled in time
  order within source calls, not the 341 public test segments.
* [GigaSpeech](https://huggingface.co/datasets/speechcolab/gigaspeech) dev
  validation with non-speech tags filtered: 700.
  [SPGISpeech](https://huggingface.co/datasets/kensho/spgispeech) S validation: 800.
* URGENT-24 noisy validation: 406 (Zhang et al., *URGENT Challenge*,
  Interspeech 2024). Monsoon proxy: 600 held-out Indian-English examples,
  drawn from candidates in reserved NPTEL and Accented English training
  shards, **not** the Monsoon test set. Exclude `train-00023-of-00215.parquet`
  and `train-00010-of-00011-b36976c446bc2ee8.parquet` from training.
  [VoxPopuli](https://doi.org/10.18653/v1/2021.acl-long.80) English validation
  with gold transcripts: 500.
* Dev-10 adds URGENT clean validation: 407, and
  [LibriSpeech](https://www.openslr.org/12/) dev-clean and dev-other: 550
  each, despite the keys `librispeech_test_clean` and `librispeech_test_other`.

The historical `build_openasr_faithful_dev.py` sampled and filtered 16 kHz
candidates, checked references against Ishiki, TheStageAI and Musci, and
allowed unanimous transcript corrections on Earnings-22, VoxPopuli and the
Monsoon proxy. That builder and the source-row selections are not part of this
release. `openasr_faithful_dev10_v3.pt` is the earlier prepared file;
`openasr_faithful_dev10_clean.pt` is the audited version after filtering
empty/placeholder references. Equal counts alone do not reproduce Dev-10.

**Training pools.** The non-Cohere pool was 144,000 utterances (317.02 h).
The historical preparation reports (`clean_openasr_v2_train_audit.json`,
`rover_v2_dataset_summary.json` and `rover_v3_dataset_summary.json`, not
distributed here) record 36,000 cleaned examples, 44,000 selected using
teacher agreement and disagreement, and 64,000 additional examples from
`openasr_v3_cortical_rover_80k`. Cohere's verified pool was 125,989
utterances (245.46 h). These are pool sizes, not examples seen by every run.
The audit includes AMI headset and distant-microphone speech, Earnings-22,
GigaSpeech, SPGISpeech, LibriSpeech, VoxPopuli, TED-LIUM (Rousseau et al.,
LREC 2012), [The People's Speech](https://huggingface.co/datasets/MLCommons/peoples_speech),
NPTEL and Accented English. The latter two are identified by domain and
reserved shard in the audit; it does not pin their upstream repositories.

`verify_zero_leakage` does **not** create Dev-10 from the public corpora. It
needs the earlier Dev file and loads the full public evaluation data. It
writes a clean Dev file and can rewrite training shards in place. Only run on
disposable copies of `checkpoints/cohere_v10_verified_ws3/` and
`checkpoints/v3_merged_144k_ws4/`; missing directories are skipped. It
checks quantized two- and three-second waveform prefixes, not
speaker identity or every possible overlap. The saved audit records two
evaluation collisions removed from the Cohere pool.

```bash
python -m paper_release.data.verify_zero_leakage \
  --raw_dev_pt checkpoints/openasr_faithful_dev10_v3.pt \
  --clean_dev_pt "$EXP_WORK/openasr_faithful_dev10_clean.pt" \
  --out_json "$EXP_WORK/audit.json"
```

## Training a new model

### Prepare inputs before launching

If authorized to use the original archives, inspect the required inputs first:

```bash
python -m reproduction.restore --dev --noise --train --dry-run
```

`--dev` restores the two development files independently of `--train`.
`--noise` selects all three noise/reverb banks. Training also needs **local**
audio parts 017–019 and four rank layouts under `--supplement DIR` (or the
complete tree under `--local DIR`). The Hub snapshots alone cannot supply
the training set. Restoration needs the `zstd` executable and explicit
`--trust-archives` in place of `--dry-run` for trusted inputs. For a new
dataset, or to check a restored one, use the following layout:

1. Under `checkpoints/`, supply a trusted `torch.save` dictionary with a
   `splits` mapping for Dev. Use all ten [keys](../paper_release/utils/text_manifold.py)
   with nonempty lists of `{"pcm16": array, "text": transcript}`. Audio is
   one-dimensional mono NumPy `int16` at 16 kHz. V3 prefers the clean filename
   and falls back to `_v3.pt`; the Cohere trainers read `_v3.pt` directly.
   If using a replacement split, report its provenance and scores separately.
2. Supply `shard_r0.pt` through `shard_r{N-1}.pt` for `N` processes. Each
   contains a list of the same kind of records with `domain` added. Use
   `pcm16`, especially for Cohere and the audit. V3 also reads model-specific
   draft transcripts (`h_stage`, `h_fluid`, `h_oruk`/`h_musci`), teacher WERs,
   `tag` and `from_clean36k`; Cohere uses `cohere_err_wer`,
   `opt_clean_alpha` and, for V5 filtering, `h_cohere_verb`/`h_cohere_clean`.
   Omitting these changes filtering, targets or weights.
   For a new V3 dataset without teacher annotations, use `v3_merged` and
   supply the shards directly. Verify sizes and train/dev/test separation
   before training.
3. Supply `checkpoints/cached_rir_noise_bank_v16.pt` (or `RIR_BANK_PATH`),
   a dict with `rirs` and `noises` lists of waveforms. The WHAM! loader reads
   `/dev/shm/wham_2000_cache_v3.pt`, **not** the restored file in
   `checkpoints/`. Stage that file in an isolated job's empty shared memory
   with the same name, or point `WHAM_NOISE_GLOB` to WHAM! `train-*.parquet`
   shards. Leave the glob nonempty to enable WHAM! even with a cache.
   Supply `checkpoints/musan_1000_cache.pt` separately. V3 can build it from
   `MUSAN_WAV_GLOB`, but missing WAVs can silently yield an empty cache.
   Shared-memory RIR and WHAM! copies take precedence. A new bank is not the
   paper noise realization.

The [V3 loader](../paper_release/models/train_v3_transfer.py) selects paths
by **world size**, not by the number of files it happens to find:

* `--corpus_mode v3_merged` reads `v3_merged_144k_wsN/` (audited: `ws4`).
  `v3_merged_clean` and `rover_native_verified` filter existing merged
  shards using teacher WERs. Prebuild **all** rank files; the missing-shard
  path can fall through to a different selection or attempt a distributed
  barrier before initialization.
* The default `v2_clean_80k` reads `v2_clean_80k_wsN/` or combines
  `openasr_v2_rover_hardmined_44k/rover_v2_rank*.pt` (minimum of Stage,
  Oruk and Fluid WER ≤ 0.20) with `clean_openasr_v2_train_36k/clean_train_rank*.pt`.
  The name is not an exact row count. Missing source folders can produce
  empty or partial cached shards.
* `unified_v10_clean` prefers `cohere_v10_verified_clean0_wsN/` and then
  `cohere_v10_verified_wsN/` (audited: `ws3`). `unified_v11_scaled` first
  tries `cohere_v11_scaled_verified_wsN/`. Both can fall back to the merged
  pool. These flags do not set the Cohere trainer's `--corpus_dir`.

### Whisper, Distil-Whisper, Parakeet and Qwen3-ASR

These are example launches with fresh names, not a claim that the current
defaults match the historical jobs. The first uses the four-rank merged
layout. The second uses a three-rank V2 subset and the Qwen seed-101 settings.
Use global batches divisible by `N × micro_batch_size`; accumulation rounds
down. The trainers evaluate Dev before the first update.

```bash
torchrun --standalone --nproc_per_node=4 -m paper_release.models.train_v3_transfer \
  --arch whisper --base_model_id openai/whisper-large-v3-turbo \
  --model_slug new_turbo --ablation_modes full_cdr_ppc --corpus_mode v3_merged \
  --max_enc_loops 3 --max_dec_loops 1 --steps 800 --eval_every 400 \
  --global_batch_size 128 --micro_batch_size 8 --dca_lr 1.2e-3 --lora_lr 7e-4 \
  --backbone_lr 8e-6 --ctc_weight 0.12 --denoise_weight 0.30 --clarity_tau 0.14

torchrun --standalone --nproc_per_node=3 -m paper_release.models.train_v3_transfer \
  --arch qwen_asr --base_model_id Qwen/Qwen3-ASR-0.6B-hf \
  --model_slug new_qwen --ablation_modes full_cdr_ppc --corpus_mode v2_clean_80k \
  --seed 101 --base_enc_lora_layers 8 --max_enc_loops 2 --max_dec_loops 1 \
  --steps 400 --eval_every 200 --global_batch_size 96 --micro_batch_size 8 \
  --backbone_lr 6e-6 --l2sp_wd 0.12 --dca_lr 9e-4 --lora_lr 4.5e-4 \
  --denoise_weight 1.15 --ctc_weight 0.25 --clarity_tau 0.36 --ema_decay 0.990
```

For Parakeet use `--arch parakeet_tdt --base_model_id nvidia/parakeet-tdt-0.6b-v3`
and a new slug; the corresponding four-rank campaign used `--dca_lr 1e-3
--lora_lr 6e-4`. For Distil use `--arch whisper --base_model_id
distil-whisper/distil-large-v3.5`. The historical full-model reports record
best steps [400 for Whisper](../results/v3_transfer_openai_whisper_turbo_abl.json),
[400 for Parakeet](../results/v3_transfer_parakeet_0p6b_v3.json),
[900 for Distil](../results/v3_transfer_distil_whisper_v3p5_v34.json) and
[400 for Qwen](../results/v3_transfer_qwen06b_v11_s101.json).
Best step is not the training schedule: stopping there changes the cosine decay.

For new controls set `--ablation_modes data_only,vanilla_dca_loop,full_cdr_ppc`.
`data_only` disables DCA and looping; use `--backbone_lr 0` to freeze the
backbone. Positive values can update pretrained weights too. With positive
backbone LR and no clean teacher the current trainer zeros the denoising term
even if `--denoise_weight` is supplied. `vanilla_dca_loop` is the scalar
control. `cdr_dca_only` trains another model; the paper's one-pass and
conditional columns instead decode **one full checkpoint** two ways.
Table III has no Qwen control measurements.

V3 saves `checkpoints/best_v3_<slug>_<mode>.pt` and
`results/v3_transfer_<slug>.json`. It compares EMA checkpoints by Dev-7,
then Dev-10. `--eval_full_openasr` invokes an older evaluation, not the
matched paper comparison. The [augmentation code](../paper_release/data/multicond_dataset.py)
mixes wall-clock time into its RNG, so a seed alone cannot replay training.

### Cohere and community models

The selected Cohere path is [V9](../paper_release/models/cohere_v9_hollow_biloop.py).
It trains an encoder stage, freezes it, then trains a decoder that can reconsider
uncertain transcripts. Save **both** `best_cohere_v9_stage1_enc_pure_<tag>.pt`
and `best_cohere_v9_<tag>.pt`. `--stage1_ckpt` supplies an existing first
stage; otherwise a same-tag first stage is reused unless `--retrain_stage1`
is set. The example explicitly uses the verified V10 pool. The V9 default
is `cohere_v7_aligned_ws3`, so the audit does not establish the exact V9
training subset. V9 drops records with `cohere_err_wer > 0.20` and filters
more strictly for stage 1.

```bash
torchrun --standalone --nproc_per_node=3 -m paper_release.models.cohere_v9_hollow_biloop \
  --run_tag new_v9 --corpus_dir checkpoints/cohere_v10_verified_ws3 \
  --stage1_steps 450 --steps 1800 --eval_every 450 --global_batch_size 72 --micro_batch_size 12

torchrun --standalone --nproc_per_node=3 -m paper_release.models.train_cohere_v5_dca_loop \
  --run_tag new_controls --corpus_dir checkpoints/cohere_v10_verified_ws3 \
  --ablation_modes data_only,vanilla_dca_loop --max_enc_loops 2 --max_dec_loops 1 \
  --steps 400 --eval_every 200 --global_batch_size 96 --micro_batch_size 8
```

V5 provides the separate controls, not V9 decoder looping. Its parser does
not take `--eval_batch_size` as passed by the older shell wrapper.
[Building V10](../paper_release/data/build_cohere_v10_verified_corpus.py)
already requires aligned V7 shards, a Cohere model and additional raw
Parquet sources. It is not a raw-to-training-data recipe.

For Appendix B, use V3 `--all_layer_dca --seed 101 --max_enc_loops 2`
for the dense adaptations:

* [TheStageAI](../results/v3_transfer_stageai_all_dca_s101.json):
  `--arch whisper --base_model_id TheStageAI/thewhisper-large-v3-turbo`.
  The model ID also selects the leading-space behavior. The recorded best
  step was 130.
* [Musci](../results/v3_transfer_musci2b_all_dca_s101.json):
  `--arch qwen_asr --base_model_id Musci-research/Musci-ASR-qwen-1019-hf`.
  Add `--protect_decoder_lm --clean_teacher_id self` and a positive
  `--clean_kd_weight` for clean-audio distillation. The best step was 100;
  the report does not specify a complete optimizer/teacher recipe.
* [Oruk](../results/ablation_ladder_oruk_fourier_2b.json) used
  [Qwen V2](../paper_release/models/qwen_asr_v2.py) stage 2, repeating part
  of the language model. The staged trainer and configs are not included;
  running V3 with the Oruk base is not equivalent.

The separate fine-tuning-only numbers come from
`stages.stage0.openasr_public.1_1.public_7_avg` in the unsuffixed
`results/ablation_ladder_{musci_qwen_2b,thewhisper_v3_turbo,oruk_fourier_2b}.json`
files (4.95%, 4.98%, 4.97% after rounding).

## Table V: Whisper threshold sweep

Use the original **three-pass-capable** Whisper checkpoint from the probe
section (`model_cfg.max_enc_loops >= 3`), not a new two-pass run. Supply
`checkpoints/openasr_faithful_dev10_clean.pt`. The harness falls back to the
earlier `_v3.pt` if the clean file is missing.

```bash
CUDA_VISIBLE_DEVICES=0 python -m paper_release.eval.eval_all_unified_benchmarks \
  --arch whisper --mode ours \
  --target checkpoints/best_v3_openai_whisper_turbo_abl_full_cdr_ppc.pt \
  --dev_only --batch_size 32 --loops 1,3 --clarity_tau 0.30 \
  --tau_sweep_dev 0.45,0.30,0.12 --out_json "$EXP_WORK/whisper-dev.json"
```

Read `clean_dev10.1_1` for one pass and `tau_pareto_dev10.tau_0.300` etc.
for the sweep. The sweep uses the maximum of `--loops`. The evaluator
averages rounded per-set WERs and pools timing over **Dev-7**. The
[released two-pass log](../results/unified_bench_whisper_turbo_ours.json)
reports 7.001/5.703 at 0.30; Table V reports 7.009/5.712 at that threshold.
The command above is a fresh comparison, not recovery of the missing log.

The paper reports 4.2%, 11.8% and 41.5% repeated, respectively. The harness
does not log this fraction. To measure it, count first-pass
`utt_uncert >= clarity_gate_tau` decisions per utterance in
`WhisperCorticalV3.encode_cortical`, excluding warmup. `--loops 3` still
decodes only once. It cannot produce the all-utterance **three decodes**
row (88.0 RTFx). Reconstructing that row requires the original unfused
decoder procedure and timing records.

The Cohere comparison in the same section uses V9 and its stage-1 checkpoint
on Treble10 at 5 dB, batch 64 ([3.66% vs 3.60% WER](../results/treble_recovery/decoder.json)).
After the Treble `prepare` step, compare one and two allowed decoder passes:

```bash
python -m paper_release.eval.treble_decoder "$work" "$EXP_WORK/decoder.json"
```

## Table VI: Appendix A disagreement

The source is the [four-model aggregate](../results/openasr_76443_reference_noise_floor.json).
This separate experiment uses stock TheStageAI and Oruk, adapted Parakeet
and the **Cohere V9 stage-1** model, all with `num_loops=1`. The batch sizes
in that order are 80, 64, 96 and 80. Do not substitute the matched-table WERs.

```bash
python - <<'PY'
import json
from pathlib import Path
r = json.loads(Path("results/openasr_76443_reference_noise_floor.json").read_text())
for key, row in r["per_dataset"].items():
    print(key, *(row[k] for k in ("num_recordings", "total_ref_words", "mean_4family_wer",
        "mean_pairwise_inter_family_wer", "oracle_4family_achievable_wer", "mom_irreducible_floor_wer")))
for n in (7, 10):
    print(n, "estimate", r[f"public_{n}_mom_floor_avg"], "oracle", r[f"public_{n}_oracle_4fam_avg"])
PY
```

For a fresh run, export `PUBLIC_CACHE` pointing to the complete, trusted `--cache`
directory from the README's `prepare_eval` step. Place
`best_v3_parakeet_0p6b_v3_full_cdr_ppc.pt` and
`best_cohere_v9_stage1_enc_pure_r1_hollow.pt` in `checkpoints/`.
The [original launcher](../paper_release/eval/estimate_reference_noise_floor.py)
overrides GPU visibility with indices 1, 2 and 3, reuses `/dev/shm/oasr_floor_cache`
without checking revisions and overwrites the tracked aggregate. This
single-GPU alternative calls the same workers serially in a fresh private
directory and prints the two macro averages without overwriting it:

```bash
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import json, os
from pathlib import Path
import torch
from paper_release.eval import estimate_reference_noise_floor as a

a.SHM_DIR = Path(os.environ["EXP_WORK"]) / "agreement"
a.SHM_DIR.mkdir()
cache = Path(os.environ["PUBLIC_CACHE"])
for name, _, _ in a.ALL_10_TEST_SPECS:
    source = (cache / f"ws1_r0_{name}.pt").resolve(strict=True)
    (a.SHM_DIR / f"{name}.pt").symlink_to(source)
models = ("stageai", "parakeet", "oruk2b", "cohere2")
for key in models:
    a.run_worker(key)
pred = [torch.load(a.SHM_DIR / f"preds_{k}.pt", map_location="cpu", weights_only=False) for k in models]
rows = {}
for name, _, _ in a.ALL_10_TEST_SPECS:
    manifests = [p[name] for p in pred]
    ids = [[(r["audio_filepath"], r["text"]) for r in m] for m in manifests]
    assert all(seq == ids[0] for seq in ids)
    rows[name] = a.compute_split_floor_metrics(manifests)
assert sum(r["num_recordings"] for r in rows.values()) == 76108
(a.SHM_DIR / "per_dataset.json").write_text(json.dumps(rows, indent=2))
for keys in (a.LIVE_PUBLIC_7_KEYS, list(rows)):
    for metric in ("mom_irreducible_floor_wer", "oracle_4family_achievable_wer"):
        print(len(keys), metric, round(sum(rows[k][metric] for k in keys) / len(keys), 2))
PY
```

Scoring merges 341 Earnings-22 segments into six calls, giving 76,108
recordings. Within each set, average the four reference WERs (`W`) and
the six pairwise disagreements (`D`, pooling edits and lengths in both
directions). The code reports `max(0, W − D/2)`. The oracle selects the
fewest reference edits for each recording, then divides summed edits by
total reference words. Average the set percentages equally. The published
estimate/oracle are 3.16/3.39% on Public-7 and 2.74/2.87% on Public-10.
Shared model errors can reduce disagreement. Neither measure is a lower
bound, and aggregate WERs alone cannot regenerate per-recording choices.
