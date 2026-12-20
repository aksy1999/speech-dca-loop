# What happens to acoustic features and characters after adaptation?

We gave Whisper Turbo and Parakeet the same Treble10 recordings with background
noise added at 5 dB. We then asked how well a simple linear predictor could
recover four acoustic features of the corresponding recordings **before** we
added noise. The reference recordings still contain room reverberation.
We also checked how well we could predict the corresponding letters from
the same encoder states. We did not retrain either speech recognizer.

**At the encoder output, both acoustic and character scores increased after
adaptation.** We saw the largest gains near the end of each encoder. Both
models also made fewer word errors. These are results for the adapted
systems as a whole, not for DCA alone.

[Compact Figure 3 (PDF)](figure3_compact.pdf) · [Detailed comparison with tables (PDF)](figure3_matched.pdf) ·
[Acoustic-only version (PDF)](figure3_acoustic.pdf) · [Two-panel version (PDF)](depth_changes.pdf) ·
[Original and adapted scores (PDF)](depth_scores.pdf)

![Acoustic and character score changes by encoder block and at the output, with WER reductions above each model](figure3_compact.png)

**Suggested caption.** Changes in acoustic and character scores after
adaptation on Treble10 at 5 dB. Zero denotes the original model at each
block. The curves show the first pass. The shaded areas compare the same
adapted encoder with DCA off and on at inference. We measured both scores on
753 held-out recordings and the reduction in word error rate (WER) on all
3,085 recordings.

The labels next to the filled output markers are **gains over the original
model**, not gains over DCA off. The slope between the two output markers
shows what switching DCA on changes. Inside the encoder, the two settings
differ by less than 0.07 points at every block for both scores, so only the
full adapted model is shown there. WER compares the original and fully
adapted recognizers. The tables below give the paired intervals.

## Acoustic prediction

The original model's score peaked at block 12 for Whisper Turbo (65.34)
and block 5 for Parakeet (63.70). At the output, giving the predictor access
to the first block as well raised the score from 46.45 to 61.70 for Whisper
and from 41.02 to 62.39 for Parakeet. These larger differences motivate
reusing early features. The real encoders did **not** achieve these scores.

The table uses only actual encoder outputs. Brackets give paired 95% intervals
for differences in score points, calculated before rounding.

| Model | Original | Adapted, DCA off | Adapted, DCA on | Adapted − original | DCA on − off |
|---|---:|---:|---:|---:|---:|
| [Whisper Turbo](depth_whisper.json) | 46.45 | 49.36 | 49.42 | +2.97 [2.63, 3.28] | +0.057 [0.034, 0.082] |
| [Parakeet](depth_parakeet.json) | 41.02 | 42.53 | 43.65 | +2.63 [2.36, 2.92] | +1.12 [0.98, 1.25] |

* **Whisper Turbo.** The adapted score was slightly lower in blocks 1–20.
  It increased relative to the original in blocks 21–32, reaching a difference
  of +3.04 points at block 32. Most of the output gain remained with DCA off.
* **Parakeet.** The adapted score fell slightly at several middle blocks,
  including −0.08 at block 17. It rose by 1.50 points at block 24. The
  clearest direct effect of DCA came **after** block 24: adding the final
  cross-layer update raised the first-pass score by 1.12 points [0.98, 1.25].
  Before that update, the effect of enabling DCA inside the blocks was
  −0.0003 [−0.009, 0.008] at the top of the encoder.

With DCA on, allowing the optional second pass changed the encoder output
on 7 of the 753 held-out recordings for Whisper and 670 for Parakeet.
Across all held-out recordings, the acoustic score changed by only +0.001
and +0.011 points, respectively. The output gains over the original models
remained positive at all four predictor settings. These tests do not
separate the effects of training with DCA or Looping, measure the decoder,
or explain what caused the reduction in word error rate.

## Did the character score drop?

No, not at the encoder output. We evaluated the same 59,659 letters from
753 recordings by 18 held-out speakers. The character score increased
for both models at all four predictor settings. The table shows the
validation-selected setting and paired 95% intervals for the changes.

| Model | Original | Adapted, DCA off | Adapted, DCA on | Adapted − original | DCA on − off |
|---|---:|---:|---:|---:|---:|
| [Whisper Turbo](character_whisper.json) | 29.56 | 32.11 | 32.07 | +2.51 [2.27, 2.74] | −0.036 [−0.073, +0.003] |
| [Parakeet](character_parakeet.json) | 12.25 | 12.94 | 13.40 | +1.15 [1.06, 1.22] | +0.462 [0.426, 0.497] |

Switching encoder DCA on in the same adapted checkpoint helped character
prediction in Parakeet. For Whisper Turbo the estimated change was small
and the interval includes zero. The overall gains do not mean that every
block improved. For example, the character score fell by 0.037 points at
Whisper block 13 and by 0.006 points at Parakeet block 15.

The corresponding WERs fell from 16.16% to 12.56% for Whisper Turbo and
from 19.54% to 17.41% for Parakeet. The figure reports WER changes in
percentage points and prediction changes in score points.

## What the comparisons mean

* **Early features.** We first gave the predictor the output of one block of
  the original encoder. We then gave it the output of block 1 as well. Only the
  predictor gets the extra inputs, doubling its input width. This asks whether
  the first block still has useful information that is hard to recover from a
  later block alone. It is not a DCA result. At block 1 we show one score.
* **Adapted minus original.** We compared the actual outputs of the two models
  at each block, with no extra features given to either predictor. This
  difference includes the effects of fine-tuning and all other changes.
* **DCA on minus off.** We ran the adapted encoder twice with the same weights,
  once with its cross-layer updates and once without them. We disabled the
  updates in both the blocks and the final combination of layers. We kept the
  front end, normalization, learned adapters and rule for repeating blocks.
  This measures the effect of turning on the updates at inference. It does not
  compare two independently trained systems. The rule may select different
  recordings for a second pass.

Block numbers refer to the first pass. Both models apply DCA at every fourth
block and again when combining layers at the output. **Output** is the final
encoder representation after the optional second pass, not another block.
We use Whisper's normalized encoder output and Parakeet's output before its
transducer projection. The reports also compare the first pass immediately
before and after the final DCA update, retaining Whisper's normalization on
both sides, and compare the first pass with the final gated output.

## Measurement and uncertainty

We used the [same recordings, added noise, and speaker split](README.md) as
in the Cohere noise experiment. Of the 3,085 recordings, we used 1,863 to fit
the predictors, 469 to select settings and 753 from 18 other speakers for
testing. The split concerns the predictors, not pretraining. We split the 14
recordings longer than Whisper's 30-second input window near their midpoint
at an 80 ms boundary for both encoders. Both pieces stay with their original
speaker. We retained all samples, excluded padding and checked the valid
frame counts against the original encoder. We used each model's own frame
spacing (20 ms for Whisper and 80 ms for Parakeet). Compare scores **within**
each model, not across models.

We measured the balance of high and low frequencies, change between adjacent
frames, the balance of middle and outer frequency bands, and energy above the
recording's tenth percentile. These are summaries of the log-Mel spectrum,
not labels for speech sounds or a direct estimate of pitch. We averaged
`100 × (1 − squared error / constant predictor error)` across the four
features. A higher score means lower prediction error. It is not recognition
accuracy or word error rate.

For the **character score**, we estimated the time of each letter in the
reference transcript using an independent speech model (Wav2Vec2) on the
room recording **without** added noise. We reused the same times for both
models and all three encoder settings. We used the nearest valid frame of
the noisy input to predict which of the 26 letters occurred at each time.
We retained repeated letters and letters that fell in the same frame.
The score uses the same error reduction as above, summing squared errors
over the 26 letters before taking the ratio. The constant predictor uses
the letter frequencies of the fitting set. The character score measures
how easily letters can be predicted from an encoder state, not the character
error rate of a transcript. We never gave the character predictor an extra
early block.

Both prediction scores use the same 753 test recordings. Word error rate
(WER) comes from the [existing transcription evaluation](../clean_gt_and_treble10_robustness.json)
on all 3,085 recordings at 5 dB. It measures word insertions, deletions and
substitutions relative to the number of reference words. Lower WER is better.
It is a separate check on the complete recognizer, not a substitute for
measuring character prediction.

At each block we used one common ridge penalty for the model comparisons.
We chose it by mean validation score from 0.01, 0.1, 1 and 10, then refit on
the fitting and validation data. We used this same setting for the extra
block-1 input in the detailed comparison. `access_control` also reports a separate choice
optimized for just the two early-access predictors. The JSON includes the
scores for every fixed setting and for independently selected settings.
Intervals use 5,000 paired resamples of held-out speakers within each source
split. They are pointwise, with fitted predictors and checkpoints fixed.
They do not account for training seeds, other noise samples or the number
of layers examined.

## Reproduce

Use the [release environment and the same noise bank](README.md#reproduce).
From the repository root, set `HF_HOME`, `HF_HUB_OFFLINE` and `PYTHONPATH`
as in that recipe. Choose a private scratch folder. The Whisper run holds
one model variant's unpadded states in host memory at a time and needs over
100 GB of host RAM. The reported runs used an 80 GB H100 per model.

```bash
work=$(mktemp -d)
out=results/treble_recovery
python -m unittest paper_release.eval.test_treble_recovery paper_release.eval.test_encoder_probes
python -m paper_release.eval.treble_paired prepare "$work"
python -m paper_release.eval.treble_reference "$work" --workers 16
for model in whisper parakeet; do
    python -m paper_release.eval.treble_acoustic_depth "$work" "$model" "$out/depth_$model.json"
    python -m paper_release.eval.treble_acoustic_depth "$work" "$model" "$out/character_$model.json" --task character
done
python -m paper_release.eval.plot_acoustic_depth results
python -m paper_release.eval.plot_acoustic_depth results --matched
python -m paper_release.eval.plot_acoustic_depth results --compact
```

Only the last command is needed to draw the compact figure from the
published aggregates. It checks the model revisions, checkpoint and recording
hashes, alignment, split sizes and block counts against the other reports.
Use `--matched` for the detailed comparison or omit both flags for the
acoustic-only figures. No recordings,
transcripts, speaker identifiers or hidden states are included.
