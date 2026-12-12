"""Unified Speech DCA + Uncertainty-Gated Encoder Looping Models Across All 4 Backbone Families."""
from .cohere_v5_dca_loop import CohereHDDCALoopModel, CohereV5Config
from .parakeet_tdt_v3 import ParakeetCorticalV3, ParakeetTDTV3Config
from .primitives_v3 import (
    CayleyWienerDeRevDCA,
    LoRADelta,
    ParallelPredictiveCodingHead,
    PhysicalAcousticSensor12D,
)
from .qwen_asr_v3 import QwenASRCorticalV3, QwenASRV3Config
from .whisper_v3 import WhisperCorticalV3, WhisperV3Config

__all__ = [
    "PhysicalAcousticSensor12D",
    "CayleyWienerDeRevDCA",
    "ParallelPredictiveCodingHead",
    "LoRADelta",
    "WhisperV3Config",
    "WhisperCorticalV3",
    "QwenASRV3Config",
    "QwenASRCorticalV3",
    "ParakeetTDTV3Config",
    "ParakeetCorticalV3",
    "CohereV5Config",
    "CohereHDDCALoopModel",
]
