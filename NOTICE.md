# Speech DCA and Looping — licenses and attribution

Copyright 2026 Ishiki Labs Speech Research

The project's code is licensed under the [Apache License 2.0](LICENSE).
This notice credits the authors of the code and models we used. It does not
change their terms or grant rights to any weights, checkpoint deltas or data.

## Base models

Each model name links to the model card at the exact revision in
[`reproduction/restore.json`](reproduction/restore.json). The permissions
below apply to the **base weights**, subject to the linked licenses.

| Model and credit | License text | Noncommercial research | Commercial use |
|---|---|---|---|
| [OpenAI — Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo/blob/41f01f3fe87f28c78e2fbf8b568835947dd65ed9/README.md) | [MIT](licenses/MIT-Whisper.txt) | Yes | Yes |
| [Hugging Face — Distil-Whisper large-v3.5](https://huggingface.co/distil-whisper/distil-large-v3.5/blob/728a7691f3ff1d3d971528d3203a6e9559165d41/README.md) | [MIT](licenses/MIT-Distil-Whisper.txt) | Yes | Yes |
| [NVIDIA — Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/blob/541d1f99c6b0c3cd0b11a95167540bb8edefd82b/README.md) | [CC BY 4.0](licenses/CC-BY-4.0.txt) | Yes | Yes |
| [Qwen team — Qwen3-ASR 0.6B HF](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/blob/7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c/README.md) | [Apache 2.0](LICENSE) | Yes | Yes |
| [Cohere Labs — Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0/blob/e7a14c47621a0b2f905fe22e42f601ac0e218201/README.md) | [Apache 2.0](LICENSE) | Yes | Yes |
| [Musci-research — Musci-ASR-qwen-1019-hf](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019-hf/blob/90caacb67144e9f105dc1b66964789ae803b6b29/README.md) | [Apache 2.0](LICENSE) | Yes | Yes |
| [TheStageAI — thewhisper-large-v3-turbo](https://huggingface.co/TheStageAI/thewhisper-large-v3-turbo/blob/6990767a4b1c15bd7d3a77ba6953236bc8acdb1d/README.md) | [CC BY 4.0](licenses/CC-BY-4.0.txt) | Yes | Yes |
| [Oruk — Fourier 2B](https://huggingface.co/oruk/oruk-fourier-2b/blob/f6380e78e53e25c29f011548dcb86fee7548e10a/README.md) | [CC BY-NC 4.0](licenses/CC-BY-NC-4.0.txt) | Yes | **No general commercial grant** |

**Oruk Fourier 2B.** Credit [Oruk](https://oruk.ai). Oruk's model card requires
a separate license for hosted or API serving and other commercial uses.
Its exceptions for local workplace dictation in Hex and VocaPhone do not
cover this project. Under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en),
the purpose must not be primarily commercial advantage or monetary compensation.
Calling a project research does not by itself meet that test.

## Adaptations and upstream credits

We fine-tuned the models and evaluated Deep Cross-Layer Attention and
conditional Looping. The [checkpoint table](README.md#adapted-checkpoints-and-results)
identifies which configurations use a second pass. These are our modifications,
not official releases or endorsements by the original authors.

- Distil-Whisper is distilled from OpenAI Whisper. TheStageAI fine-tuned
  OpenAI Whisper Turbo. We use TheStageAI's Transformers weights, not its
  separately licensed SDK or compiled engines. Retain the OpenAI MIT notice.
- Musci-research converted its [fine-tuned checkpoint](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019/blob/0fdbc84b7dcccba011158700bf0860125e5de40a/README.md)
  to Transformers. Retain credit to both Musci-research and the
  [Qwen3-ASR 1.7B HF team](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf).
- Oruk credits [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)
  and Musci-ASR-qwen-1019-hf. Both are Apache 2.0; Oruk's own release is not.

## Before sharing

The repository contains code and measurements, not model weights or training
audio. Check the terms for the actual checkpoint and its training data, even
when sharing deltas. Access to an archive is not permission to redistribute it.

- **MIT:** Include the original copyright and permission notices with all
  copies or substantial portions. The [Whisper](https://github.com/openai/whisper/blob/main/LICENSE)
  and [Distil-Whisper](https://github.com/huggingface/distil-whisper/blob/main/LICENSE)
  notices have different authors.
- **Apache 2.0:** Include the license, mark modified files prominently and
  retain applicable copyright, patent, trademark, attribution and NOTICE material.
- **[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en) and CC BY-NC 4.0:**
  Credit the creators, link the source and license, keep supplied notices and
  disclaimers, and identify changes, including prior modifications. Do not imply
  endorsement or impose restrictions that prevent exercise of the licensed rights.
  The noncommercial condition also applies to adaptations of Oruk's weights.

**Training data:** Both [training pools](results/unified_zero_leakage_audit.json)
include SPGISpeech. Its [published terms, §1.1](https://huggingface.co/datasets/kensho/spgispeech)
limit use to internal academic research and require prior written consent to
redistribute the content or derivative versions. Check the applicable agreements
for [each source](docs/experiments.md#where-the-training-and-development-data-came-from)
before sharing prepared data or releasing or commercializing a trained model.

## Bundled evaluation code

[`normalizer/`](normalizer/) comes from the [Hugging Face Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard/tree/859159c64c84a9569426cfcfd5bb956b127c86bc/normalizer)
([Apache 2.0](https://github.com/huggingface/open_asr_leaderboard/blob/859159c64c84a9569426cfcfd5bb956b127c86bc/LICENSE),
Copyright 2024 The HuggingFace Inc. team). `model_ids.py` adds `ishiki-labs`
to the organization names. `normalizer.py` credits the OpenAI team and the
HuggingFace Team (Copyright 2022) and incorporates code from
[Whisper](licenses/MIT-Whisper.txt), Copyright (c) 2022 OpenAI.
