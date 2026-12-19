# Can we predict acoustic features and letters from the adapted encoder?

We tested the three encoders in the original layer study on the same 360 development
recordings. We fitted simple linear predictors (probes) on frozen model outputs.
On the H100, the final output of each adapted encoder gave a higher estimate on
both tasks. The clearest changes were in letter prediction for Whisper and Cohere
and acoustic prediction for Parakeet. The results do not establish a general
trade-off, or a benefit from the second pass alone.

[Main figure (PDF)](independent.pdf) · [Same predictor settings for each pair (PDF)](matched.pdf)

![Acoustic and character prediction at the sampled encoder blocks and the output](independent.png)

## What the scores mean

For each task we measure how much a linear predictor reduces squared error relative
to a constant prediction learned from the fitting recordings. Zero means no improvement
over the constant, and 100 means perfect prediction. Negative values are possible; we
do not clip scores. The two tasks now have a common scale, but differ in difficulty.
Compare encoders **within a task**. These scores are neither word error rates nor
estimates of information in bits.

* **Acoustic features.** We compute an 80-band log-Mel spectrogram for each recording
  with a 25 ms window and 10 ms step. We measure the difference between upper and lower
  bands, the absolute change across consecutive frames, middle versus outer bands, and
  frame energy above the recording's tenth percentile (limited to 6 log units). We
  pool each feature to the number of valid encoder frames and average the four
  percentages. These quantities do not measure pitch or label individual speech sounds.
* **Characters.** We use a separate speech recognizer (Wav2Vec2) to estimate where
  each reference letter occurs in the audio. This is forced alignment: the transcript
  is given, but the times are estimated. Each A–Z letter contributes once, at the
  nearest available frame. We retain repeated letters, even if they share a frame.
  We predict a vector with a one for the correct letter and zeros elsewhere. We
  sum squared errors over all 26 entries and compare with a constant vector of
  training letter frequencies. The linear scores are not constrained to be probabilities.

The previous layer study paired a representation with an extra early feature stream
and applied a random projection. It spread transcript characters evenly over frames,
split by concatenated frame order, and used different formulas for the two scores.
Here the original model is loaded separately, and each probe sees only the actual
state being evaluated. The numbers are not directly comparable to the old figure.

## Results

The curves show the first pass. **Out** shows the final encoder output used for
recognition, including any selected second pass. For Whisper this is the normalized
readout, for Parakeet the readout before the transducer projection, and for Cohere
the projected speech features. Each comparison uses the corresponding representation
of the original model. The models may also use other inputs for decoding.

Changes below are adapted minus original, in score points. Brackets give 95% paired
intervals from 2,000 resamples of the 90 held-out recordings within their six sources.
The fitted predictors stay fixed. Intervals do not capture the choice of development
sample, training seed, or timing errors, and are not adjusted for multiple comparisons.

* **Whisper:** acoustic 33.95 to 34.90 (+0.95 [−0.05, +2.20]); character 37.58
  to 40.99 (+3.41 [+3.08, +3.74]).
* **Parakeet:** acoustic 13.81 to 16.71 (+2.90 [+1.59, +4.10]); character 11.76
  to 12.11 (+0.35 [+0.01, +0.67]).
* **Cohere:** acoustic 23.35 to 23.71 (+0.36 [−0.07, +0.80]); character 18.05
  to 18.56 (+0.51 [+0.42, +0.61]).

The **last block** and **Out** answer different questions. At the last block,
the acoustic and character changes were +1.14 and +3.63 for Whisper, +0.26 and
−0.14 for Parakeet, and +1.19 and +0.28 for Cohere. Parakeet's small character
decrease at that block has an interval of [−0.47, +0.18]. Character prediction
is better at the last block than at the first in the original encoders, but does
not improve steadily with depth. Among the sampled blocks, the highest character
scores occur at block 25 of 32 for Whisper, 18 of 24 for Parakeet and 12 of 48
for Cohere, both before and after adaptation.

## Checks on interpretation

* **Timing.** With the same letters evenly distributed in time, the adapted
  predictors identified 13.65%, 14.27% and 13.56% of letters correctly. With
  audio-based timing the corresponding accuracies were 67.84%, 30.21% and 41.13%
  (Whisper, Parakeet, Cohere). These are top-choice accuracies given the times,
  not transcription accuracies. The aligner may misplace letters; its training
  data and the evaluation speech need not be independent.
* **Predictor settings.** The main figure selects the ridge penalty separately
  for each predictor using validation data. The [matched figure](matched.png)
  uses the same penalty for both predictors, maximizing their mean validation
  score. In this check, the Parakeet acoustic change is +2.00 instead of +2.90.
  The other five output changes are unchanged. Some large differences inside
  Cohere shrink substantially when the settings are matched. Both versions,
  including changes for every fixed penalty, are in the JSON files.
* **Device.** We repeated extraction on CPU with the same sample and model files.
  With independently selected penalties, Cohere's acoustic change switches to
  −1.21 [−2.47, +0.32]. With matched settings it is +0.36 on both devices.
  Parakeet's CPU character interval includes zero. We would not claim a reliable
  improvement on both tasks for every model.
* **Second pass.** With the thresholds from the paired ASR evaluation, the second
  pass changed 0 of 90 held-out Whisper outputs and 68 of 90 Parakeet outputs
  on the H100. For Parakeet the score changes relative to the adapted first pass
  were below 0.01 point on both tasks. Cohere used the single-pass checkpoint.
  Comparing the original and adapted encoders therefore measures the full
  adaptation, including fine-tuning, not the separate effect of DCA or Looping.

## Reproduction

Run from the repository root with the release model dependencies. We used Python
3.12, PyTorch and TorchAudio 2.8.0, Transformers 5.28.0.dev0 and num2words 0.5.14.
Use TorchAudio 2.8 for `forced_align`; the API was deprecated in that release.
Plotting requires only Matplotlib and the three `*-gpu.json` files.

Place `openasr_faithful_dev10_clean.pt` and the three trusted release checkpoints
listed in `paper_release/eval/probe_states.py` in `checkpoints/`. The Hugging Face
cache is `hf_cache/`; each report records the local model revision and checkpoint
SHA-256. The alignment script uses TorchAudio's `WAV2VEC2_ASR_BASE_960H` bundle.
Use the recorded revisions in an offline cache for exact model selection. Use
private temporary storage for timings and states; neither belongs in Git.

```bash
python -m unittest -v paper_release.eval.test_encoder_probes
work=$(mktemp -d)
python -m paper_release.eval.probe_alignment "$work/timings.json"
for device in gpu cpu; do
    target=cpu
    if [ "$device" = gpu ]; then target=cuda:0; fi
    for name in whisper parakeet cohere; do
        python -m paper_release.eval.probe_states "$name" "$work/$name.pt" --device "$target"
        python -m paper_release.eval.score_encoder_probes "$work/$name.pt" "$work/timings.json" "$work/$name-$device.json"
    done
done
python paper_release/eval/plot_encoder_probes.py "$work"
```

We split unique waveforms by hash within each source: 215 for fitting, 55 for
selecting the penalty (0.01, 0.1, 1 or 10) and 90 for evaluation. We refit on the
first 270 recordings and evaluate only on the remaining 90 (7,255 letters).
The split is by recording, not necessarily by speaker, and applies to the probes,
not the original ASR training or checkpoint selection. Whisper uses 20 ms frames;
Parakeet and Cohere use 80 ms frames. No padded frames are scored.

In each JSON file, integer keys are one-based block numbers, `output` is the
first-pass readout, and `gated` is the readout after the optional second pass.
`gate_vs_first_pass` uses the adapted first pass as its reference. For an
independent check, compare `metadata.alignment_sha256` across all six files.
