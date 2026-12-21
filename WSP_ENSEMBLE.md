# English WSP ensemble: Cohere + TheStageAI

This is a **two-model ensemble**, separate from the single-model paper. The
[frozen recipe](results/wsp_public7_policy.json) retains **3,172,837,758
parameters**: 2,286,267,986 for Cohere and 886,569,772 for TheStageAI. Both stay
resident. The parameter count includes the second model even on clips it skips.
The 13.31B Ishiki-ASR-1.0 model is not loaded.

## Public-7 results

The [locked run](results/wsp_public7.json) scored **4.2856% mean WER** versus
**4.3308%** for its adapted Cohere first stream. The gain is **0.0452 percentage
points**, short of the 3.5% target. The ensemble made 517 fewer errors in total.
Of 69,549 scored recordings, 896 improved and 564 got worse. We routed 5,330 of
69,884 input clips (7.63%) to TheStageAI.

The [2,986,615,550-parameter export](results/wsp_compact_public7.json) scored
**4.3040%** at **438.9× pooled RTFx** (362.2× mean RTFx). Its own packed
Cohere control scored 4.3369%; this is a separate run, not the full model's
baseline. The compact ensemble avoided 327 errors and routed 5,302 clips.
The paired interval for its WER change is −0.055 to −0.011 percentage points.
The difference from the full ensemble is only 0.0185 points, so the compact
export is a reasonable choice for a strict 3B budget. Neither reaches 3.5%.

| Public set | Full Cohere WER (%) | Full pair WER (%) | Full RTFx | Compact pair WER (%) | Compact RTFx |
|---|---:|---:|---:|---:|---:|
| AMI | 6.407 | 6.364 | 224.6 | 6.335 | 222.4 |
| Earnings-22 | 4.365 | 4.261 | 285.3 | 4.313 | 285.8 |
| GigaSpeech | 7.082 | 7.067 | 368.8 | 7.078 | 373.4 |
| SPGISpeech | 1.808 | 1.769 | 512.9 | 1.789 | 521.3 |
| URGENT-24 | 6.508 | 6.438 | 313.5 | 6.492 | 320.4 |
| Monsoon | 2.711 | 2.670 | 471.8 | 2.687 | 480.5 |
| VoxPopuli | 1.434 | 1.428 | 324.1 | 1.434 | 331.9 |
| Equal-weight mean | 4.331 | 4.286 | 357.3 | 4.304 | 362.2 |

We use the repository's OpenASR English normalization and compound-aware
alignment, join the 341 Earnings-22 chunks into six calls, and average the
seven **unrounded** WERs equally. Independently rescoring both pairs and their control
transcripts with `normalizer.eval_utils.score_manifests` reproduced every
two-decimal split WER. The 95% paired interval for the full ensemble minus its
primary is −0.084 to −0.006 percentage points (10,000 within-set bootstrap
resamples; sampling calls for Earnings-22). It describes variation over
recordings, not the choice of checkpoints. The new fusion policy was selected
on development data. The source models were previously benchmarked on these
public sets, which are not a new blind test.

Three H100 80GB replicas each ran the whole ensemble on disjoint batches.
**433.4× pooled RTFx** is 556,449.9 seconds of audio divided by 1,284.0 summed
batch seconds, not wall-clock speed across three GPUs. The equal-weight mean
of the seven rates is 357.3×. The timer includes feature extraction, decoding,
routing, word alignment and fusion, but excludes loading, synthetic warmup
and scoring. Batches contain up to 320 clips, decoded in groups of at most
64 per stream, with further length-based subdivision by Cohere. The paired
control reuses Cohere predictions from these batches; no separate control
speed was measured.

## What changed

The starting checkpoints had already been adapted for ASR, including DCA. This
experiment adds **no training, gradients, additional passes through encoder
blocks, or external language model**. For compatible projections the weight-space
edit is `W + s * (alpha / rank) * B @ A`. TheStageAI's encoder update is stored
in its weights, with the factors and unused repeat-pass modules removed. Cohere
uses its existing merged projection cache. Both use `s=1` in the selected recipe.
The encoders and tokenizers differ, so we do not average their matrices across
architectures.

Cohere transcribes each clip once. We sum negative log token probabilities within
each word. If any word costs at least 0.70, we also run TheStageAI. We align the
two word sequences, preserving original spelling and punctuation. For each
disagreement we compare the highest cost in the span (including the next word)
plus a quarter of the utterance mean. We use TheStageAI's span only when it is
better by more than 0.12 and the length difference is at most three words.
If word confidence cannot be aligned, we retain the primary text unless it is
empty. There is no dataset identity, reference text, or domain prompt in this
decision. For audio over 30 seconds the underlying recognizers' native
long-recording paths return no word trace, so the primary normally wins.

## Development comparison

[Sweep results](results/wsp_dev7.json) report each policy's equal-weight mean
WER over the seven **development** subsets. In each subset the even-indexed
examples calibrate one global confidence threshold and margin; odd-indexed
examples compare candidate systems (1,973 clips in each half). The grid is
`{0, 0.2, 0.45, 0.7}` × `{0, 0.12, 0.3, 0.55}`. Within 0.02 WER points of
the lowest calibration error we prefer fewer secondary calls. Development
replay uses cached independent hypotheses; actual gated batches can differ.
These results are for selection, not an unbiased benchmark estimate.

- Cohere alone: 5.2945%. Cohere + corrected StageAI: **5.2065%**, with the
  second stream requested for 14.0% of validation clips.
- Cohere + corrected Musci: 5.241% at 4.374B. StageAI + Musci: 5.791% at 2.974B.
- The 2.987B compressed pair used packed skew-symmetric rotations, folded
  encoder weights and removal of 896 of 5,120 feed-forward channels per
  Whisper block. Replacing the removed channels only by their mean severely
  degraded StageAI by itself. This initial pair did not beat Cohere alone.
- The 4.950B three-stream variant (packed Cohere, English Musci, pruned StageAI
  as a tiebreaker) scored 5.269%. Pruning Musci to 24,576 tokens was much worse
  than retaining all ASCII tokens plus byte fallback, prompt and special IDs.

`stage` and `musci` are earlier adapted models, `_new` denotes the corrected
adaptations, `cohere0.6` and `cohere1.35` scale only the encoder update.
`_pack` denotes the structural edits, `short` the 24,576-token control, and
`musci_en` the English vocabulary. Third streams are consulted only for
disagreements between the first two. The sweep did not test every possible
ordering or combination.

We selected the 3.173B model from the first 36 configurations. In four
additional development checks we replaced mean-only compensation with a
covariance-based weight edit (`stage_cov_pack`). We measured channel means
and covariance on 56 unlabeled clips from the calibration half, including
padded frames because Whisper attends to them. We projected the removed
channels onto retained channels using a regularized covariance solve, folded
the projection into the output weights, and corrected the bias to retain the
mean. The standalone corrected StageAI stream went from 65.52% WER with
mean-only pruning to 6.37% with covariance compensation, versus 6.12%
unpruned. The [compact pair](results/wsp_compact_policy.json) scored 5.256%
and the updated 4.950B triple scored 5.226% with Musci as tiebreaker.
The compact pair's replacement margin is 0.55, also selected on development
data. Neither compact policy was used to revise the main model.

The [routing diagnostic](results/wsp_dev7_diagnostic.json) asks how much a
perfect choice between the two complete transcripts could recover on the
same validation examples. With access to the references, choosing the
lower-error transcript on routed clips would score 4.989%, or 4.657% if both
models always ran. Neither is a deployable result or a bound for word-level
fusion. The comparison suggests that both the routing decision and the choice
of words limit the gain. References never enter the deployed decision.

## Reproduction

Use trusted internal checkpoint and cache files, not arbitrary pickle downloads.
The measured environment used Python 3.12, PyTorch 2.8.0+cu128,
Transformers 5.28.0.dev0 (`98325f8f055b4d0b50c61cdb7e32db5c6809ac57`),
safetensors 0.8.0, tokenizers 0.23.3 and kaldialign 0.12.0. `HF_HOME` points
to the directory containing the pinned `models--...` repositories. The tested
backbone revisions are listed in [the loader](paper_release/eval/wsp_bundle.py).

Required private inputs to rebuild from the authors' checkpoints:

- `checkpoints/best_cohere_v9_stage1_enc_pure_r1_hollow.pt` (SHA-256
  `31f904c6f67235f606b28e37059c7ad1565d815bf3bd5ac023db9f18312d00b4`)
- `checkpoints/best_v3_routes_stageai_s3830_full_cdr_ppc.pt` (SHA-256
  `ccc6b99c0d055933cecf5d25276a364508ed6f50a094a5577440b4b5797d08ee`)
- `checkpoints/openasr_faithful_dev10_clean.pt` for calibration and export
  verification, not needed to run an exported ensemble.

```bash
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1
python -m unittest discover -s paper_release/eval -p 'test_*.py'
python -m paper_release.eval.wsp_stream cohere --out wsp_private/cohere.json
python -m paper_release.eval.wsp_stream stage_new --out wsp_private/stage_new.json
python -m paper_release.eval.wsp_select wsp_private/cohere.json wsp_private/stage_new.json \
  --out wsp_private/selected.json
python -m paper_release.eval.wsp_bundle results/wsp_public7_policy.json wsp_private/model
python -m paper_release.eval.wsp_bundle results/wsp_compact_policy.json wsp_private/compact
```

To evaluate, provide cached `ws1_r0_<split>.pt` files from
`evaluate_openasr_pdf_table` containing the complete ordered audio, references
and Earnings-22 call/chunk metadata. Use a new private work directory per run.
The following runs one replica. For the three-replica run, set `--workers 3`
for inference and scoring, pass `--rank 0`, `1`, and `2` to separate inference
processes, each on a different visible GPU, and score only once all finish.

```bash
python -m paper_release.eval.wsp_public7 results/wsp_public7_policy.json \
  wsp_private/public7 --batch 320 --cache /dev/shm/oasr_v118_eval_cache
python -m paper_release.eval.wsp_public7 results/wsp_public7_policy.json \
  wsp_private/public7 --batch 320 --score
python -m paper_release.eval.wsp_public7 results/wsp_compact_policy.json \
  wsp_private/compact-test --batch 320 --bundle wsp_private/compact
python -m paper_release.eval.wsp_public7 results/wsp_compact_policy.json \
  wsp_private/compact-test --batch 320 --score
```

Only share the summary, never the intermediate references, raw predictions
or development traces. The export is a directory with `ensemble.json`,
safetensors weights and third-party notices. SHA-256 checksums identify the
exact private [full](results/wsp_ensemble.sha256) and [compact](results/wsp_compact.sha256)
exports. Both streams in each model returned identical
transcripts and word costs before and after reload on 30 development clips.
Reload on a GPU with the same software and pinned upstream assets:

```python
from paper_release.eval.wsp_bundle import load_bundle

model = load_bundle("wsp_private/model")
print(sum(p.numel() for p in model.parameters()))
texts = model.transcribe(wavs)  # list of 16 kHz, mono float32 arrays
```

## Attribution and submission

Credit [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(Apache 2.0), [TheStageAI](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo)
(CC BY 4.0) and [OpenAI Whisper](https://huggingface.co/openai/whisper-large-v3-turbo)
(MIT). Include the [modification notices and license texts](paper_release/notices/)
with any release. The Musci comparison uses Apache-2.0 weights, not included in
the selected export. [Oruk Fourier](https://huggingface.co/oruk/oruk-fourier-2b)
is CC BY-NC 4.0. Attribution alone does not remove the noncommercial condition;
it was excluded, including from weight averaging. Model licenses do not settle
redistribution rights in prior training data or other agreements.

This is a local Public-7 evaluation, **not a leaderboard submission**. The
[Open ASR checklist](https://github.com/huggingface/open_asr_leaderboard/blob/main/.github/PULL_REQUEST_TEMPLATE.md)
requires disclosure of ensembles, total parameters, public weights with a
pinned revision for the open-weights track, a reproducible HF Jobs Space,
the current public suite including VoiceCodeBench WER and CTEM, and measured
speed. Retain the same decoding policy on every dataset. Before release,
review the upstream terms and the data provenance of the original adaptations.
