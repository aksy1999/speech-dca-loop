# Weight-space ASR ensemble — attribution and changes

This is an **ensemble** of adapted ASR checkpoints, not an upstream product.
The configuration and specific models in this export are listed in `ensemble.json`.
Source terms apply to their respective components. No upstream endorsement is implied.

## Cohere Transcribe 2.0

Credit: [Cohere Labs](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/tree/e7a14c47621a0b2f905fe22e42f601ac0e218201).
License: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0), included as `Apache-2.0.txt`.
See Mack et al., [cohere-transcribe-2.0: robust speech recognition with timestamps](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07) (2026).
Changes: Ishiki Labs Speech Research's prior ASR adaptation (including low-rank
updates and cross-layer attention), single-pass inference, and token confidence
extraction for routing and word selection.

## TheStageAI TheWhisper large-v3-turbo

Credit: [TheStageAI, thewhisper-large-v3-turbo](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/tree/6990767a4b1c15bd7d3a77ba6953236bc8acdb1d),
derived from [OpenAI Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo).
TheStageAI checkpoint: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
OpenAI Whisper: MIT, included as `Whisper-MIT.txt`.
Changes: prior English ASR adaptation with cross-layer attention, low-rank encoder
updates folded into the projections, removal of unused repeat-pass weights, and
conditional use as a second recognizer. No TheStageAI SDK, hosted inference
service, or proprietary runtime is redistributed.

## Optional development variants

Only configurations with a `musci` stream include weights from
[Musci-research, Musci-ASR-qwen-1019-hf](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf/tree/90caacb67144e9f105dc1b66964789ae803b6b29)
and its Qwen3-ASR base (Apache 2.0). Changes include prior English ASR adaptation,
single-pass encoder folding and, where indicated, vocabulary pruning. Packed
variants store independent rotation coefficients and may prune feed-forward channels.
The selected Cohere + TheStageAI export does not contain Musci, Oruk Fourier,
or Ishiki-ASR-1.0 model weights.
