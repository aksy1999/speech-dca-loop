# Does Cohere retain speech features when we add background noise?

We used the same 3,085 Treble10 recordings in three conditions. The reference is
the **unmodified room recording**. It already contains reverberation. For the
other two conditions, we added MUSAN background noise at signal-to-noise ratios
of 10 and 5 dB. At 5 dB the background noise is louder relative to the speech.
We did not retrain any speech recognizer.

For Whisper Turbo and Parakeet, see the [matched layer study](acoustic_depth.md).
It compares acoustic and character prediction on the same recordings, reports
word error rates separately and tests what changes when we switch encoder
DCA off in the same checkpoint.

**Recommendation:** use the [drop under noise](noise_cost.pdf) for the Cohere
example. Keep the earlier three-model figure for the discussion of depth. Use
the [individual features](acoustic_detail.pdf) and [controls](controls.pdf) to
explain which measurements improved and what can be attributed to DCA or Looping.

![Increase in WER and drops in prediction scores relative to each system's unmodified recordings](noise_cost.png)

**Suggested caption.** We added background noise to the same Treble10 recordings
at two signal-to-noise ratios. We show the increase in word error rate and the
drop in acoustic and character prediction scores relative to the recordings
without added noise. Smaller changes are better. We measured WER on all 3,085
recordings and prediction scores on 753 recordings from 18 held-out speakers.
The two prediction scores use the same scale but measure different tasks.

At 5 dB, the acoustic score dropped by 7.73 points for the original model and
2.74 for the adapted model. The adapted model lost 4.99 fewer points
[4.29, 5.60]. Its character score also dropped less: 1.49 instead of 4.44
points, a difference of 2.95 [2.35, 3.66]. This comparison accounts for the
small initial differences between the two systems. It shows that adaptation
helps preserve both kinds of information under noise. It does not establish
that better acoustic prediction caused the reduction in WER.

## All eight models

[Eight-model figure (PDF)](eight_models.pdf) · [WER data](../clean_gt_and_treble10_robustness.json) ·
[Distil-Whisper counts and intervals](distil.json)

![Word error rates for original and adapted models on both noisy conditions](eight_models.png)

At 10 dB, word error rate (WER) decreased by 0.18 to 2.99 percentage points
across the eight models. At 5 dB, it decreased by 0.47 to 7.79 points.
The unweighted mean reductions were 1.33 and 2.75 points, respectively,
using the displayed WERs. The seven existing pairs are unchanged.

For Distil-Whisper 3.5, each condition contains 58,889 normalized reference words.
Positive reductions below mean fewer errors. Brackets give 95% intervals from
10,000 paired resamples of recordings. The point estimates use total word edits
divided by total reference words, not the average of individual recording WERs.

* No added noise: 4.94% to 4.62%, a reduction of 0.32 points [0.16, 0.48].
* 10 dB: 10.41% to 8.04%, a reduction of 2.37 points [2.00, 2.76].
* 5 dB: 18.30% to 12.47%, a reduction of 5.83 points [5.12, 6.58].

## What the acoustic experiment tests

In the [earlier study](../aligned_probes/README.md), the target was computed from
the same audio the encoder received. If the recording contains noise, predicting
the noise can also improve that score. Cohere's change of +0.36 points
[−0.07, +0.80] was measured on 90 held-out development recordings, not Treble10.
It cannot be directly compared with the 7.79-point WER reduction.

Here we ask whether a linear predictor can recover features of the **original
room recording from the noisy recording**. We keep the targets fixed as we add
noise. The acoustic score averages four measurements: upper versus lower
frequency bands, change between consecutive frames, middle versus outer bands,
and energy above each recording's tenth percentile. They are summaries of the
spectrum, not direct measurements of pitch or individual consonants.
We also predict all 80 frequency bands separately and identify letters at times
estimated by an independent speech recognizer on the unmodified recordings.

All prediction scores use `100 × (1 − squared error / constant predictor error)`.
The constant is learned from the fitting speakers. A score of zero matches it;
100 means perfect prediction. Negative scores are allowed. For acoustic targets
we average the per-feature scores. For characters we sum the errors over the 26
letters before computing the score. These scores are not WER or percent correct.

## Cohere results

[Absolute scores (PDF)](noise_recovery.pdf) · [Output measurements](outputs.json) ·
[Intermediate blocks](layers.json)

* **No added noise:** acoustic 53.01 to 53.57 (+0.56); character 23.52 to 24.22 (+0.70).
* **10 dB:** acoustic 47.79 to 51.63 (+3.84); character 21.85 to 23.54 (+1.69).
* **5 dB:** acoustic 45.27 to 50.83 (+5.55 [4.89, 6.14]); character 19.08 to
  22.74 (+3.66 [3.06, 4.35]). Differences use unrounded values.

![Acoustic scores at the sampled blocks and improvements for each feature at 5 dB](acoustic_detail.png)

All four features were easier to predict at the output at 5 dB. Relative
energy showed the largest change (+7.35 points), followed by the balance
between upper and lower frequency bands (+5.25), frame-to-frame change
(+5.11) and the balance between middle and outer bands (+4.49). The dots show
paired differences and the lines show 95% intervals. The change was not
uniform across depth: at block 36 the estimate was negative with a wide interval
(−1.25 [−19.93, +8.45]). “Out” is the projection after block 48, not another block.

Two other tests support the same conclusion. At 5 dB, prediction of the
80 log-Mel bands improved from 62.62 to 69.39 (+6.77 [6.15, 7.32]).
When the four-feature predictor saw **no added noise during fitting**, the
score rose from 37.33 to 46.87 (+9.54 [8.50, 10.65]). This is a different,
harder test. We recommend reporting it as a check, not substituting its larger
gain for the main result. Both acoustic and character gains at 5 dB remain
positive for each of the four predictor settings.

## How much does DCA explain?

![Score differences at 10 and 5 dB with paired speaker intervals for each control](controls.png)

The first four rows compare the models used in the Cohere study. The rows
below the dotted line use a different checkpoint that can repeat encoder
blocks. Points to the right of zero favor the first setting named on the
left. The lines are paired 95% intervals. These are separate comparisons,
not components to add together.

At 5 dB, fine-tuning alone raised the acoustic score from 45.27 to 50.22.
The adapted encoder reached 50.83, another 0.60 points [0.39, 0.83].
Without added noise, it scored 0.20 points **below** the fine-tuning control.
The 5 dB character difference over fine-tuning was +0.09 [−0.004, +0.20].

With weights held fixed, switching the encoder DCA updates on changed the
5 dB acoustic score by just +0.018 [−0.013, +0.043]. We therefore attribute
the larger gains to the adapted system as a whole. This test cannot exclude
an effect of DCA during training.

## Does repeating encoder blocks help?

We also tested an earlier Cohere checkpoint (V7) that can repeat the last
12 encoder blocks. At 5 dB, the acoustic score was 48.805 with both encoder
mechanisms off, 48.801 with DCA alone, 49.352 with Looping alone and 49.334
with both. The difference between both and Looping alone was −0.018
[−0.035, +0.001]. In this experiment, the improvement came mainly from
allowing the second pass.

With DCA enabled, the second pass changed the output for 687 of the 753
held-out recordings at 5 dB. Across all 753, it improved the acoustic score
by 0.53 points [0.36, 0.70] and the character score by 0.28 [0.25, 0.31].
At 10 dB the corresponding changes were +0.59 and +0.27. These results
are for **encoder** Looping, not the system that obtained 3.60% WER.

## What did the second decoder pass change?

At 5 dB, we reproduced the adapted system's 3.60% WER. Disabling the second
decoder pass on the **same checkpoint** gave 3.66%. The second pass removed
38 net word errors (2,157 to 2,119), a reduction of 0.065 points [0.009, 0.127].
Of the 3,085 recordings, 29 had fewer errors and 16 had more. The remaining
3,040 had the same error count. Most of the difference from the original
11.39% WER was already present before the second pass.

## Controls and limitations

* **Original vs. adapted** compares complete encoders, including fine-tuning.
  The original uses its native encoder with the same input spectrogram as the
  adapted model. The reported output is the projected speech sequence passed to
  the decoder. The decoder can also receive intermediate features.
* **Fine-tuning only** is a separately trained control using the additional data
  without DCA. Comparing it with the adapted model does not isolate a single
  operation. **DCA on vs. off** bypasses only the encoder's cross-layer updates
  in the same trained checkpoint. This tests inference-time dependence, not
  what would happen if we trained that checkpoint without the updates.
* **Decoder pass:** the Cohere V9 system that produced the paper's WER uses one
  frozen speech encoder. An optional second pass reconsiders candidate transcripts.
  It does not produce new speech features. [Decoder scores](decoder.json) compare
  one and two allowed passes on this checkpoint at batch size 64. The
  [older ablation](../table3_ablation_treble10_significance.json) used batches
  of 48 and a separate one-pass decoding path. Do not combine the two as if
  they were one experiment.
* **Encoder pass:** [a separate checkpoint](loop.json) can repeat its final 12
  encoder blocks. We compare the first pass to the actual gated output, with
  and without the encoder DCA updates. “Neither” means a single pass with
  those updates bypassed, not an untrained or original model. All four
  settings share the same trained weights. When we allow a second pass, the
  model decides whether to use it for each input. This checkpoint is not the
  V9 model and does not explain its WER.
* **Noise controls:** `transfer_` rows fit the predictor only on unmodified
  recordings, then test it on noisy ones. Other rows fit a separate predictor
  for each input condition. `stability` subtracts cosine similarity half a clip
  away from the similarity at the same time in the two recordings. Constant
  outputs would score zero. This measures time-specific similarity, not how
  much acoustic detail can be reconstructed.

The split separates speakers within each LibriSpeech source split using a
deterministic ordering of hashed speaker IDs. It applies to the predictors, not
the original training of the recognizers. Of 73 speakers, 18 were held out.
We used 1,863 recordings for fitting, 469 for validation and 753 for testing
(72,177 frames and 59,659 letters). Each source recording appears once;
all three versions stay together. Rooms and noise clips can recur across splits.
The two recordings longer than 35 seconds are split near the midpoint at the
same 80 ms boundary for every encoder and condition. We retain all samples,
remove padding and assign each letter to its nearest available encoder frame.
For WER we use the release transcription routines, including their handling
of long recordings.

We standardize encoder features on fitting data only. We select one common
ridge penalty (0.01, 0.1, 1, or 10) for each comparison set by mean validation
score, then refit on the fitting and validation speakers. The JSON reports
also give independently selected scores and all four fixed settings.
`change_from_unmodified` subtracts the corresponding model difference without
added noise. Positive values mean the second model lost less of its score under
noise; they do not imply that adding noise improved either model.
For the prediction scores, we resample held-out **speakers** within each
source split 5,000 times. The same draws apply to both sides of every
comparison. The 95% intervals are conditional on the fitted predictors, data
split, alignment, checkpoints and noise realization. They do not account for
choosing among multiple exploratory diagnostics.

## Reproduce

Run from the code repository root with the release dependencies, including
Python 3.12, PyTorch and TorchAudio 2.8, Transformers 5.28.0.dev0 and the
OpenASR normalizer. The reference aligner is TorchAudio's `WAV2VEC2_ASR_BASE_960H`.
Use trusted local checkpoints from the JSON reports. The cached Treble10
dataset revision is `ecbe24d87ac4225e4da0cffa598c3cdd9a7a9de9`. The SHA-256 of
`checkpoints/musan_1000_cache.pt` is
`b37abb69960b9a2597c7f7cae909b60b6187c17b792f142e25173d9532b7638d`.
Use the released noise function and shard order; it can select a different
segment of the same noise recording at each SNR. Verify the paired hashes in
the JSON files. A new random noise bank is not the same evaluation.

Use a private scratch directory with room for the audio, timings and encoder
outputs. Only aggregate results are needed for plotting. The commands below
assume the selected model revisions and aligner are already cached.

```bash
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/pydeps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d)
out="$PWD/results/treble_recovery"
python -m unittest -v paper_release.eval.test_treble_recovery paper_release.eval.test_encoder_probes
python -m paper_release.eval.treble_paired prepare "$work"
python -m paper_release.eval.treble_paired base "$work"
python -m paper_release.eval.treble_paired ours "$work"
python -m paper_release.eval.treble_paired summarize "$work" --output "$out/distil.json"
python -m paper_release.eval.treble_reference "$work" --workers 16
python -m paper_release.eval.treble_states "$work" paper finetune bypass loop loop_bypass
python -m paper_release.eval.treble_decoder "$work" "$out/decoder.json"
for study in outputs layers loop; do
    python -m paper_release.eval.score_treble_recovery "$work" "$study" "$out/$study.json"
done
python paper_release/eval/plot_treble_recovery.py results
```

`eight_models` uses the rounded benchmark JSON, including the Distil-Whisper
row. The Cohere WER series in `noise_recovery` and `noise_cost` is from that
same benchmark. The other panels use the new paired measurements. The plots
can be regenerated with just Python and Matplotlib from the saved JSON files.
