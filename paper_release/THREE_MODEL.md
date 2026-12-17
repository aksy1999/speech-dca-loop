# One-run DCA and Looping experiment

The question is whether changing how the model uses earlier layers and when it
repeats the top six encoder blocks can lower Public-7 WER by **one absolute
percentage point per model**. This experiment does not replace the paper tables.
For example, a change from 4.96% to 4.91% is a 0.05-point improvement, not a
one-point improvement.

## Inputs and training

Use the release environment with one free H100 per process. Set `HF_HOME` to the
local model cache and `SPEECH_DCA_DATA_DIR` to the downloaded benchmark root.
`checkpoints/` must contain the clean single-rank training and development files
below, the noise and room-response banks, and these existing weights:

| Model | Start | Matched two-pass reference | Reference threshold | Matched batch |
|---|---|---|---:|---:|
| StageAI | `best_v3_stageai_all_dca_s101_full_cdr_ppc.pt` | Same | 0.24 | 64 |
| Musci | `best_v3_musci2b_all_dca_s101_full_cdr_ppc.pt` | Same | 0.62 | 48 |
| Oruk | `best_oruk_fourier_2b_stage0.pt` | `best_oruk_fourier_2b_stage2.pt` | 0.25 | 48 |

Build a **new** index in a clean results directory. Run from the repository root:

```bash
mkdir -p results
python -m paper_release.data.prepare_three_model \
  --source checkpoints/v2_clean_80k_ws1/shard_r0.pt \
  --dev checkpoints/openasr_faithful_dev10_clean.pt \
  --out results/training-index.json
```

`--cache DIR` can read an already decoded, trusted, single-rank OpenASR cache
(`ws1_r0_<split>.pt`). The index checks all ten test splits and the development
bundle. It excludes matching full PCM16 recordings and matching rounded
three-second prefixes from training, then removes exact training duplicates.
This does not rule out all partial overlaps or establish the pretraining history
of the starting checkpoints. The trainer verifies the retained audio and text
hash in order. Original files are not modified.

```bash
# Set CUDA_VISIBLE_DEVICES to one free GPU and PYTHON to the release interpreter.
bash paper_release/run_three_model.sh stageai
bash paper_release/run_three_model.sh musci
bash paper_release/run_three_model.sh oruk
```

The default mode trains and evaluates. Use `fit` as the second argument to
train only, or `evaluate` to select and score saved weights without retraining.
Do not reuse a training output name. The tests run with
`python -m unittest discover -s tests -v`.

There is one optimization trajectory per model (seed 3830, effective batch 24).
StageAI and Musci use 360 steps; Oruk starts without trained encoder routes
and uses 480. The sampler visits a subset of the eligible training pool.
Only DCA, its acoustic sensor, the loop prediction head and the second-pass
adapters are trainable. Base weights and shared adapters are fixed. The same
frozen model supplies clean-audio targets. There is no external language model.

Each step uses one layer mask: all eligible layers, late, middle, evenly
spaced, early or output only. StageAI alternates cycles with and without
decoder cross-attention DCA. The decoder runs once. Per head and frame,
half of the routing weight is uniform and half is a softmax over source
layers. The resulting weights scale signed residuals. Looping ranks each
utterance by the mean uncertainty of its four most uncertain valid frames
(fewer for short inputs). Feedback is weighted by the maximum uncertainty
within two frames on either side. Padded frames do not receive feedback.

## Selection and reporting

1. Every third of training, compare averaged weights on a fixed sample of up
   to 128 examples per development split. Rank by the unrounded seven-split
   mean; use the ten-split development mean only to break ties. Step zero is
   recorded separately, so a losing trained candidate is still evaluated.
2. On sampled Dev-7, score each placement with one and two passes. Also record a
   one-pass diagnostic with the DCA residuals disabled. This is **not** the
   original unadapted model. Keep the best layout at each depth. If they
   coincide, include a second layout from the fastest group.
3. On full Dev-7, compare both layouts at one pass, always looping, and with
   thresholds set to the sample median and 85th percentile. For each layout
   also try 20% and 85% second-pass mixing at its best gate. Compare tied
   refinement at the learned mixing weight with always-on, best and 85th
   percentile gates. Tied refinement removes only the extra second-pass
   adapters, so the second pass reuses the same projections and still receives
   acoustic feedback. This comparison was added after step 120 showed
   higher two-pass WER on sampled Dev-7, before Public-7 decoding. Select the lowest
   two-pass WER with at least 90% of the measured reference speed; if none
   qualify, mark the miss and use the fastest. A one-pass win remains visible.
4. Save the checkpoint hashes, placements, gate, loop mix, tying, counts and timing to
   `results/routes_<model>_s3830_dev.json` **before** decoding Public-7.
   `evaluate` reuses the lock. Score the prior checkpoint and the locked
   candidate with the same corrected decoder, data, batch size and machine.
   The candidate also gets a one-pass comparison at the same placement.
   Oruk compares legacy decoder deliberation against encoder looping, not
   two identical starting models.

`results/routes_<model>_s3830_dev_public7.json` contains the lock digest,
the reference (`1_2`), and candidate (`1_1`, `1_2`). Public-7 WER is the mean
of the seven unrounded split percentages, not a pooled error ratio. The
69,884 inputs correspond to 69,549 recordings after reassembling Earnings22.
RTFx is total audio duration divided by total synchronized inference time
(higher is faster); RTF is its reciprocal. Loading, warmup and scoring are
excluded. Report the two-pass reference minus candidate WER, the one-pass
comparison, both speeds and any regressions. Single-seed comparisons cannot
establish stability across seeds.
