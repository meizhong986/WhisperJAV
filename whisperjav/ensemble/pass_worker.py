"""Subprocess helpers for ensemble pass execution."""
from __future__ import annotations

import os
import warnings

# Suppress transformers warnings BEFORE any imports that might trigger them
# These must be set early in subprocess workers (spawn context = fresh process)
warnings.filterwarnings("ignore", message=".*chunk_length_s.*is very experimental.*")

import shutil
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from whisperjav.modules.audio_integrity import AudioIntegrityStop
from whisperjav.config.chronosjav_vad import (anime_whisper_group_defaults, apply_chronosjav_segmenter_defaults,
                                              chronosjav_end_pad_default)
from whisperjav.config.chronosjav_timing import (PASS_START as CHRONOSJAV_PASS_START,
                                                 TIMING_KEYS as CHRONOSJAV_TIMING_KEYS,
                                                 apply_aligner_choice as chronosjav_apply_aligner_choice,
                                                 pass_timing as chronosjav_pass_timing)
from whisperjav.config.legacy import resolve_legacy_pipeline, apply_balanced_vad_defaults
from whisperjav.pipelines.balanced_pipeline import BalancedPipeline
from whisperjav.pipelines.fast_pipeline import FastPipeline
from whisperjav.pipelines.faster_pipeline import FasterPipeline
from whisperjav.pipelines.fidelity_pipeline import FidelityPipeline
from whisperjav.pipelines.transformers_pipeline import TransformersPipeline
from whisperjav.pipelines.qwen_pipeline import QwenPipeline
from whisperjav.pipelines.parakeet_crispasr_pipeline import ParakeetCrispASRPipeline
from whisperjav.pipelines.cohere_crispasr_pipeline import CohereCrispASRPipeline
from whisperjav.pipelines.reazonspeech_crispasr_pipeline import ReazonSpeechCrispASRPipeline
from whisperjav.pipelines.kotoba_crispasr_pipeline import KotobaCrispASRPipeline
from whisperjav.pipelines.whisper_turbo_crispasr_pipeline import WhisperTurboCrispASRPipeline
from whisperjav.pipelines.whisper_large_crispasr_pipeline import WhisperLargeCrispASRPipeline
from whisperjav.pipelines.moss_crispasr_pipeline import MossCrispASRPipeline
from whisperjav.pipelines.haas_crispasr_pipeline import HaasCrispASRPipeline
from whisperjav.pipelines.qwen3_asr_crispasr_pipeline import Qwen3AsrCrispASRPipeline
from whisperjav.pipelines.crispasr_pipeline import (METADATA_SUFFIX as CRISPASR_METADATA_SUFFIX,
                                                    METADATA_WARNING as CRISPASR_METADATA_WARNING)
from whisperjav.crispasr.errors import FAILURE_PREFIX as CRISPASR_FAILURE_PREFIX, CrispASRRunError, CrispASRSetupError
from whisperjav.modules.qwen_errors import QwenModelUnusable
from whisperjav.crispasr.manifest import CRISPASR_PIPELINES
from whisperjav.crispasr.pass_settings import (ignored_hardware_message, ignored_hardware_settings,
                                               speech_pad_ignored as crispasr_speech_pad_ignored,
                                               unused_by_other_pipelines, unused_pass_settings,
                                               unused_settings_message)
from whisperjav.utils.device_detector import pass_device
from whisperjav.utils.logger import logger, quiet_library_loggers, setup_logger
from whisperjav.utils.parameter_tracer import create_tracer, NullTracer

from .utils import resolve_language_code

PIPELINE_CLASSES = {
    "balanced": BalancedPipeline,
    "fast": FastPipeline,
    "faster": FasterPipeline,
    "fidelity": FidelityPipeline,
    "transformers": TransformersPipeline,
    "qwen": QwenPipeline,  # Dedicated Qwen3-ASR pipeline (ADR-004)
    # CrispASR through its Python binding, Ensemble passes only (1.10.0; route B, W176). They
    # replace the 1.9.x "crispasr" pipeline, whose name main.py now stops (exit status 2).
    "parakeet-crispasr": ParakeetCrispASRPipeline,
    "cohere-crispasr": CohereCrispASRPipeline,
    # 1.10.1 (owner W397, W401).
    "reazonspeech-crispasr": ReazonSpeechCrispASRPipeline,
    "kotoba-crispasr": KotobaCrispASRPipeline,
    "whisper-turbo-crispasr": WhisperTurboCrispASRPipeline,
    "whisper-large-crispasr": WhisperLargeCrispASRPipeline,
    "moss-crispasr": MossCrispASRPipeline,
    # 1.10.2 (owner W574).
    "haas-crispasr": HaasCrispASRPipeline,
    "qwen3-asr-crispasr": Qwen3AsrCrispASRPipeline,
}

# Pipelines whose constructors never read enhance_for_vad. Verified against their
# source on 2026-09-17, not against their docstrings. The two CrispASR pipelines read it
# since 1.10.0 (design 22.9.1, owner W232 8). Kept in step by
# tests/test_speech_enhancer_spec.py, which greps the pipeline modules.
ENHANCE_FOR_VAD_IGNORED_BY = frozenset({
    "fast", "faster", "transformers",
})

DEFAULT_HF_PARAMS = {
    "hf_model_id": "kotoba-tech/kotoba-whisper-bilingual-v1.0",
    "hf_chunk_length": 15,
    "hf_stride": None,
    "hf_batch_size": 16,
    "hf_scene": "none",
    "hf_beam_size": None,
    "hf_temperature": None,
    "hf_attn": "sdpa",
    "hf_timestamps": "segment",
    "hf_language": "ja",
    "hf_task": "transcribe",
    "hf_device": "auto",
    "hf_dtype": "auto",
}

# =============================================================================
# Parameter Category Constants
# These define explicit routing rules for custom parameters
# =============================================================================

# Model-level params (handled separately, always valid)
MODEL_PARAMS = {
    "model_name",
    "device",
}

# Decoder params - common across all Whisper backends
DECODER_PARAMS = {
    "task",
    "language",
    "beam_size",
    "best_of",
    "patience",
    "length_penalty",
    "prefix",
    "suppress_tokens",
    "suppress_blank",
    "without_timestamps",
    "max_initial_timestamp",
}

# Segmenter params and the backend→YAML tool-name map live in the light module
# whisperjav.config.segmenter_presets (v1.9.2) so main.py can resolve presets on the
# single-pass path without importing every pipeline. Re-exported here under the
# names this module and its tests have always used.
from whisperjav.config.segmenter_presets import (  # noqa: E402
    SEGMENTER_PARAMS,
    BALANCED_DEFAULT_SEGMENTER,
    DEFAULT_SCENE_DETECTOR,
    SEGMENTER_TOOL_NAMES as _SEGMENTER_TOOL_NAMES,
    resolve_segmenter_sensitivity as resolve_qwen_sensitivity,
    effective_segmenter_for_pass,
    segmenter_accepts,
)
from whisperjav.modules.silero_vad_adapter import DEFAULT_VAD_VERSION  # noqa: E402

# Provider params - common transcriber options shared by all backends
PROVIDER_PARAMS_COMMON = {
    "temperature",
    "compression_ratio_threshold",
    "logprob_threshold",
    "logprob_margin",
    "no_speech_threshold",
    "drop_nonverbal_vocals",
    "condition_on_previous_text",
    "initial_prompt",
    "word_timestamps",
    "prepend_punctuations",
    "append_punctuations",
    "clip_timestamps",
}

# Provider params specific to faster-whisper backend
PROVIDER_PARAMS_FASTER_WHISPER = {
    "chunk_length",
    "repetition_penalty",
    "no_repeat_ngram_size",
    "prompt_reset_on_temperature",
    "hotwords",
    "multilingual",
    "max_new_tokens",
    "language_detection_threshold",
    "language_detection_segments",
    "log_progress",
    "hallucination_silence_threshold",
}

# Provider params specific to openai-whisper backend
PROVIDER_PARAMS_OPENAI_WHISPER = {
    "verbose",
    "carry_initial_prompt",
    "prompt",
    "fp16",
    "hallucination_silence_threshold",
}

# Provider params specific to stable-ts backend
PROVIDER_PARAMS_STABLE_TS = {
    "stream",
    "mel_first",
    "split_callback",
    "suppress_ts_tokens",
    "gap_padding",
    "only_ffmpeg",
    "max_instant_words",
    "avg_prob_threshold",
    "nonspeech_skip",
    "progress_callback",
    "ignore_compatibility",
    "extra_models",
    "dynamic_heads",
    "nonspeech_error",
    "only_voice_freq",
    "min_word_dur",
    "min_silence_dur",
    "regroup",
    "ts_num",
    "ts_noise",
    "suppress_silence",
    "suppress_word_ts",
    "suppress_attention",
    "use_word_position",
    "q_levels",
    "k_size",
    "time_scale",
    "denoiser",
    "denoiser_options",
    "demucs",
    "demucs_options",
    "vad",
    "vad_threshold",
}

# Feature params - handled at pipeline level, NOT passed to ASR modules
# These should be discarded from custom params with a warning
FEATURE_PARAMS = {
    "scene_detection_method",
    "scene_detection",
    "post_processing",
}

# Scene detection params - routed to features.scene_detection for SceneDetectorFactory
# These match the kwargs expected by SceneDetectorFactory.safe_create_from_legacy_kwargs()
SCENE_DETECTION_PARAMS = {
    # Core options
    "max_duration_s",
    "min_duration_s",
    "target_sr",
    "force_mono",
    "preserve_original_sr",
    "verbose_summary",
    # Pass 1: Coarse segmentation (auditok)
    "pass1_min_duration_s",
    "pass1_max_duration_s",
    "pass1_max_silence_s",
    "pass1_energy_threshold",
    # Pass 2: Fine segmentation (auditok)
    "pass2_min_duration_s",
    "pass2_max_duration_s",
    "pass2_max_silence_s",
    "pass2_energy_threshold",
    # Audio preprocessing
    "bandpass_low_hz",
    "bandpass_high_hz",
    "drc_threshold_db",
    "drc_ratio",
    "drc_attack_ms",
    "drc_release_ms",
    # Fallback options
    "brute_force_fallback",
    "brute_force_chunk_s",
    "pad_edges_s",
    # fade_ms: REMOVED — dead feature, not implemented by any backend
    # Silero VAD options (for silero scene detection)
    "silero_threshold",
    "silero_neg_threshold",
    "silero_min_silence_ms",
    "silero_min_speech_ms",
    "silero_max_speech_s",
    "silero_min_silence_at_max",
    "silero_speech_pad_ms",
    # Semantic clustering options (for semantic scene detection)
    "min_duration",
    "max_duration",
    "snap_window",
    "clustering_threshold",
    "sample_rate",
    "visualize",
}

# Map pipeline names to their ASR backends for param validation
PIPELINE_BACKENDS = {
    "balanced": "faster_whisper",
    "fast": "stable_ts",
    "faster": "stable_ts",
    "fidelity": "openai_whisper",
}


def get_valid_provider_params(pipeline_name: str) -> set:
    """
    Return the set of valid provider params for a given pipeline.

    Args:
        pipeline_name: Name of the pipeline (e.g., 'balanced', 'fidelity')

    Returns:
        Set of valid provider parameter names for the pipeline's backend
    """
    backend = PIPELINE_BACKENDS.get(pipeline_name, "faster_whisper")

    valid = PROVIDER_PARAMS_COMMON.copy()

    if backend == "faster_whisper":
        valid.update(PROVIDER_PARAMS_FASTER_WHISPER)
    elif backend == "openai_whisper":
        valid.update(PROVIDER_PARAMS_OPENAI_WHISPER)
    elif backend == "stable_ts":
        valid.update(PROVIDER_PARAMS_STABLE_TS)

    return valid


@dataclass
class WorkerPayload:
    pass_number: int
    media_files: List[Dict[str, Any]]
    pass_config: Dict[str, Any]
    output_dir: str
    temp_dir: str
    keep_temp_files: bool
    subs_language: str
    extra_kwargs: Dict[str, Any]
    language_code: str
    log_level: str = "INFO"  # Propagate log level to subprocess workers
    trace_file_path: Optional[str] = None  # Path for parameter tracer output
    log_file: Optional[str] = None  # this pass's log file beside the run's --log-file (owner W509, way B)
    pass_total: int = 1  # Total number of ensemble passes (for the GUI pass label)
    emit_file_progress: bool = False  # Worker emits per-file GUI markers (parallel mode)


@dataclass
class FileResult:
    basename: str
    status: str
    # The file's path exactly as the Ensemble sent it (media_info["path"]): the Ensemble files each result under it,
    # so two inputs of one name in two folders keep their own results (1.10.3, owner W808-W811, D2). Required.
    path: str
    srt_path: Optional[str] = None
    subtitles: int = 0
    processing_time: float = 0.0
    error: Optional[str] = None
    # Anything that quietly fell short in this pass, in plain language -- today,
    # scenes a chosen clean-up could not clean. A pass runs in its own process,
    # so without carrying these back the run summary would never learn of them
    # and the user would be told nothing (agreed error-handling table,
    # 2026-09-17, cross-cutting rule 1).
    degradations: List[str] = field(default_factory=list)
    # Routine notes from this pass, in plain language (owner Q21, CrispASR master plan
    # 2.6): printed in the run summary, and they change nothing -- no state, no exit
    # status. Carried back the same way as degradations, but kept apart from them,
    # because any degradation makes the file "suspect".
    notes: List[str] = field(default_factory=list)


def prepare_transformers_params(pass_config: Dict[str, Any]) -> Dict[str, Any]:
    """Return hf_* parameters for the Transformers pipeline with overrides applied."""

    params = DEFAULT_HF_PARAMS.copy()

    hf_params = pass_config.get("hf_params") or {}
    mapping = {
        "model_id": "hf_model_id",
        "chunk_length_s": "hf_chunk_length",
        "stride_length_s": "hf_stride",
        "batch_size": "hf_batch_size",
        "scene": "hf_scene",
        "beam_size": "hf_beam_size",
        "temperature": "hf_temperature",
        "attn_implementation": "hf_attn",
        "timestamps": "hf_timestamps",
        "language": "hf_language",
        "task": "hf_task",
        "device": "hf_device",
        "dtype": "hf_dtype",
    }

    # Track which hf_* keys were explicitly set by user (via primary mapping)
    user_set_keys = set()

    for key, value in hf_params.items():
        if key in mapping:
            params[mapping[key]] = value
            user_set_keys.add(mapping[key])
        elif key.startswith("hf_"):
            params[key] = value
            user_set_keys.add(key)

    # Handle legacy param name mappings (for backward compatibility)
    # Users might pass legacy names like "scene_detection_method" instead of "scene"
    # Only apply if the standard key wasn't already set by user
    legacy_to_hf = {
        "scene_detection_method": "hf_scene",
    }
    for legacy_key, hf_key in legacy_to_hf.items():
        if legacy_key in hf_params and hf_key not in user_set_keys:
            params[hf_key] = hf_params[legacy_key]
            logger.debug("Mapped legacy param '%s' to '%s'", legacy_key, hf_key)

    overrides = pass_config.get("overrides") or {}
    override_mapping = {
        "language": "hf_language",
        "device": "hf_device",
        "dtype": "hf_dtype",
        "task": "hf_task",
    }
    for key, hf_key in override_mapping.items():
        if key in overrides:
            params[hf_key] = overrides[key]

    return params


# Default Qwen3-ASR parameters
DEFAULT_QWEN_PARAMS = {
    "qwen_model_id": "Qwen/Qwen3-ASR-1.7B",
    "qwen_device": "auto",
    "qwen_dtype": "auto",
    "qwen_batch_size": 1,
    "qwen_max_tokens": 4096,
    "qwen_language": "Japanese",  # WhisperJAV is purpose-built for Japanese
    # qwen_timestamps, qwen_aligner, qwen_timing_model, qwen_timestamp_mode: the shared 1.10.0 values (owner W254),
    # still taken by the dormant Cohere-in-ChronosJAV; Qwen3-ASR and anime-whisper get vad_only and no timing model
    # (W498 D1). Kept in config/chronosjav_timing.py PASS_START, the one place that decides a pass's files (1.10.2).
    **CHRONOSJAV_PASS_START,
    "qwen_scene": "semantic",
    "qwen_context": "",
    "qwen_context_file": None,
    "qwen_attn": "auto",
    "qwen_enhancer": "none",
    "qwen_enhancer_model": None,
    "qwen_segmenter": "whisperseg",  # v1.8.13: was "silero-v6.2"
    "qwen_sensitivity": "balanced",
    "qwen_japanese_postprocess": False,
    "qwen_postprocess_preset": "high_moan",
    "qwen_input_mode": "assembly",
    "qwen_framer": "vad-grouped",  # Preserve previous VAD_SLICING behavior for ensemble
    "qwen_safe_chunking": True,
    "qwen_assembly_cleaner": True,
    "qwen_repetition_penalty": 1.1,
    "qwen_max_tokens_per_second": 20.0,
    "qwen_stepdown": False,  # 1.10.0: off (owner W266 1); a collapsed scene takes the VAD groups' times
    "qwen_generator_backend": "qwen3",
    "qwen_regroup_mode": "off",
    # NOTE: qwen_max_group_duration, qwen_chunk_threshold,
    # qwen_stepdown_initial_group, and qwen_stepdown_fallback_group are
    # intentionally OMITTED here.  QwenPipeline.__init__ owns these
    # defaults.  Only include them in ensemble config when you want to
    # override the pipeline's defaults.
}


def prepare_qwen_params(pass_config: Dict[str, Any]) -> Dict[str, Any]:
    """Return qwen_* parameters for the Qwen3-ASR pipeline with overrides applied."""

    params = DEFAULT_QWEN_PARAMS.copy()

    qwen_params = pass_config.get("qwen_params") or {}
    mapping = {
        "model_id": "qwen_model_id",
        "device": "qwen_device",
        "dtype": "qwen_dtype",
        "batch_size": "qwen_batch_size",
        "max_new_tokens": "qwen_max_tokens",
        "language": "qwen_language",
        # timestamps, aligner_id, use_aligner, aligner_backend, timing_model, timestamp_mode (1.10.2: from the one
        # place, config/chronosjav_timing.py TIMING_KEYS; use_aligner and aligner_backend: apply_aligner_choice below)
        **CHRONOSJAV_TIMING_KEYS,
        "scene": "qwen_scene",
        "context": "qwen_context",
        "context_file": "qwen_context_file",
        "attn_implementation": "qwen_attn",
        "japanese_postprocess": "qwen_japanese_postprocess",
        "postprocess_preset": "qwen_postprocess_preset",
        "input_mode": "qwen_input_mode",
        "sensitivity": "qwen_sensitivity",
        "framer": "qwen_framer",
        "safe_chunking": "qwen_safe_chunking",
        "scene_min_duration": "qwen_scene_min_duration",
        "scene_max_duration": "qwen_scene_max_duration",
        "scene_clustering_threshold": "qwen_scene_clustering_threshold",  # v1.9.2 CFF2
        "assembly_cleaner": "qwen_assembly_cleaner",
        "repetition_penalty": "qwen_repetition_penalty",
        "max_tokens_per_audio_second": "qwen_max_tokens_per_second",
        "max_group_duration": "qwen_max_group_duration",
        "stepdown": "qwen_stepdown",
        "stepdown_initial_group": "qwen_stepdown_initial_group",
        "stepdown_fallback_group": "qwen_stepdown_fallback_group",
        "regroup_mode": "qwen_regroup_mode",
        "chunk_threshold": "qwen_chunk_threshold",
        "generator_backend": "qwen_generator_backend",
        "vad_threshold": "qwen_vad_threshold",
        "vad_padding": "qwen_vad_padding",        # legacy symmetric padding (back-compat)
        "vad_start_pad": "qwen_vad_start_pad",     # v1.9.0 asymmetric: pad before onset
        "vad_end_pad": "qwen_vad_end_pad",         # v1.9.0 asymmetric: pad after offset
        "vad_decoder": "qwen_vad_decoder",         # v1.9.0 offline decoder: hysteresis|offline
        "vad_grow_floor": "qwen_vad_grow_floor",   # v1.9.0 offline decoder: edge-growth floor
        "vad_gap_merge_ms": "qwen_vad_gap_merge_ms",  # v1.9.0 offline decoder: dialog-cut gap (ms)
        "max_speech_duration": "qwen_max_speech_duration",  # v1.9.0: single-segment ceiling (s)
        "leading_silence_ms": "qwen_leading_silence_ms",  # v1.9.4: anime-whisper lead-in silence (0 = off)
    }

    # Track which qwen_* keys were explicitly set by user
    user_set_keys = set()

    for key, value in qwen_params.items():
        if key in mapping:
            params[mapping[key]] = value
            user_set_keys.add(mapping[key])
        elif key.startswith("qwen_"):
            params[key] = value
            user_set_keys.add(key)

    # use_aligner / aligner_backend (1.10.2: the one place, config/chronosjav_timing.py; moved there unchanged):
    # "none" or use_aligner false turn the aligner off; "crispasr" / "qwen3" take that backend with its default
    # model when the aligner named is not one of its own; absent, the backend follows from qwen_aligner.
    chronosjav_apply_aligner_choice(params, qwen_params)

    # Handle assembly_cleaner string values (GUI sends "qwen3"/"passthrough",
    # CLI sends bool via store_true/store_false)
    ac = params.get("qwen_assembly_cleaner")
    if isinstance(ac, str):
        params["qwen_assembly_cleaner"] = ac != "passthrough"

    return params


def partial_result_file(result_file: str) -> str:
    """Where the worker writes the results of the files finished so far (owner W462, W463 step 3)."""
    return result_file + ".partial"


def save_point_name(basename: str, position: int) -> str:
    """The name ChronosJAV's save-point of the file at ``position`` (1, 2, ...) of a pass's list takes in the pass's
    working folder: ``<name>.<position>``, so two inputs of one name in one pass keep their own (1.10.3, D2 1b). The
    pass worker gives it to the pipeline; the Ensemble, which made the list, reads the same name."""
    return f"{basename}.{position}"


# The pass pipeline's own output folder inside the pass's working folder (1.10.3, owner W811 Q1 (i)): a pass never
# writes into a user's folder; the worker moves the pass file and the file's side files out after each file.
PASS_OUTPUT_FOLDER = "output"


def _side_file_target(name: str, basename: str, language_code: str, pass_number: int, pipeline: str,
                      in_raw_subs: bool) -> Optional[str]:
    """The name a side file of ``basename`` takes in the file's own folder, with the pass in it (owner W811 Q1 (i)),
    or None when the file is not one of this file's side files. In ``raw_subs``: ``<name>_<rest>`` becomes
    ``<name>.pass<N>.<pipeline>_<rest>`` and ``<name>.<rest>`` becomes ``<name>.pass<N>.<rest>`` (the names of
    ChronosJAV's and the GGUF passes' raw copies, crispasr/cleanup.py: file_stem); beside the subtitle file:
    ``<name>.<lang>.whisperjav.<rest>`` becomes ``<name>.<lang>.pass<N>.<rest>``."""
    tag = f"pass{pass_number}"
    if not name.startswith(basename):
        return None
    rest = name[len(basename):]
    if in_raw_subs:
        if rest.startswith("_"):
            return f"{basename}.{tag}.{pipeline}{rest}"
        if rest.startswith(f".{tag}."):
            return name
        if rest.startswith("."):
            return f"{basename}.{tag}{rest}"
        return None
    prefix = f".{language_code}.whisperjav."
    if rest.startswith(prefix) and not rest.endswith(".whisperjav.srt"):
        return f"{basename}.{language_code}.{tag}.{rest[len(prefix):]}"
    return None


def _move_side_files(pipeline_output_dir: Path, file_output_dir: Path, basename: str, language_code: str,
                     pass_number: int, pipeline: str) -> int:
    """Move one file's side files from the pass pipeline's own output folder into the file's own output folder,
    named with the pass (owner W811 Q1 (i)): the raw copies, the sanitizer's artifacts file, the English clean-up's
    log, the GGUF passes' group record (``raw_subs``), ChronosJAV's analytics file (beside the pass file). Moved, not
    copied, so nothing of this file is left for a later file of the same name in the pass. A file that cannot be moved
    stays in the working folder; nothing here stops the run. Returns how many were moved."""
    moved = 0
    places = ((pipeline_output_dir / "raw_subs", Path(file_output_dir) / "raw_subs", True),
              (pipeline_output_dir, Path(file_output_dir), False))
    for source_dir, target_dir, in_raw_subs in places:
        if not source_dir.is_dir():
            continue
        for item in list(source_dir.iterdir()):
            if not item.is_file():
                continue
            target_name = _side_file_target(item.name, basename, language_code, pass_number, pipeline, in_raw_subs)
            if target_name is None:
                continue
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / target_name
                if target.exists():
                    target.unlink()     # an earlier run's copy of the same name is replaced
                shutil.move(str(item), str(target))
                moved += 1
            except OSError as e:
                logger.debug("[Worker %s] Pass %s: side file %s not moved to %s: %s",
                             os.getpid(), pass_number, item, target_dir, e)
                if not in_raw_subs and item.name.endswith(f".{CRISPASR_METADATA_SUFFIX}"):
                    # --save-metadata (owner W834 safeguard 3): the record stays in the working folder, which is
                    # deleted at the end of the pass; the user is told. The other side files keep today's behaviour.
                    logger.warning(CRISPASR_METADATA_WARNING.format(filename=target_name, reason=e))
    return moved


def _set_aside_output(pipeline_output_dir: Path, position: int) -> None:
    """After a file the pass did not finish: what it left in the pass pipeline's own output folder goes into
    ``<pass working folder>/output_file<position>`` (kept with the working folder), and the output folder starts empty
    for the next file. Nothing here stops the run."""
    try:
        if not pipeline_output_dir.is_dir() or not any(pipeline_output_dir.iterdir()):
            return
        aside = pipeline_output_dir.parent / f"{PASS_OUTPUT_FOLDER}_file{position}"
        if aside.exists():
            shutil.rmtree(aside, ignore_errors=True)
        pipeline_output_dir.rename(aside)
        pipeline_output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.debug("[Worker %s] The pass output folder could not be set aside: %s", os.getpid(), e)


def _write_partial_results(result_file: str, results: List["FileResult"]) -> None:
    """Each file's result as soon as it is known, so that a crash later in the pass (a native abort, which no
    Python handler sees) does not lose the files already done. Written whole, then renamed; a failure to write it
    is logged and changes nothing else."""
    import pickle

    target = partial_result_file(result_file)
    try:
        tmp = target + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"results": [r.__dict__ for r in results], "worker_error": None}, f)
        os.replace(tmp, target)
    except Exception as e:  # noqa: BLE001 -- a safety copy only
        logger.debug("[Worker %s] Could not write the per-file results: %s", os.getpid(), e)


def _write_dropbox_and_exit(result_file: str, result: Dict[str, Any], tracer, exit_code: int) -> None:
    """
    Write result to Drop-Box file and perform Nuclear Exit.

    This helper function:
    1. Flushes the tracer (if active)
    2. Flushes all logging handlers
    3. Writes the result to the Drop-Box file
    4. Calls os._exit() to skip Python's shutdown sequence

    The Nuclear Exit prevents ctranslate2 C++ destructors from running
    during Python interpreter shutdown, which crashes on Windows.

    Args:
        result_file: Path to write the pickled result
        result: Dictionary to pickle (results + worker_error)
        tracer: Parameter tracer to flush
        exit_code: Exit code (0=success, 1=error)
    """
    import pickle
    import logging

    try:
        # 1. Flush tracer (JSONL file handler)
        if tracer is not None:
            try:
                tracer.close()
            except Exception:
                pass  # Non-critical

        # 2. Flush all logging handlers
        # This ensures we see all logs before the process dies
        try:
            logging.shutdown()
        except Exception:
            pass  # Non-critical

        # 3. Write result to Drop-Box
        with open(result_file, 'wb') as f:
            pickle.dump(result, f)

        logger.debug("[Worker %s] Drop-Box written: %s", os.getpid(), result_file)

    except Exception as e:
        # If we can't write the Drop-Box, log and exit with error
        try:
            logger.error("[Worker %s] Failed to write Drop-Box: %s", os.getpid(), e)
            logging.shutdown()
        except Exception:
            pass
        exit_code = 1

    # 4. NUCLEAR EXIT - Skip Python shutdown sequence
    # This prevents ctranslate2 C++ destructor from crashing
    os._exit(exit_code)


def run_pass_worker(payload: WorkerPayload, result_file: str) -> None:
    """
    Entry point executed in a separate process for a single pass.

    IMPORTANT: This function uses the "Drop-Box + Nuclear Exit" pattern.
    - Results are written to `result_file` (pickle format) instead of returned
    - Process exits via os._exit(0) to skip Python's shutdown sequence
    - This prevents ctranslate2 C++ destructor crashes on Windows

    Args:
        payload: WorkerPayload with all processing configuration
        result_file: Path where results will be pickled (the "Drop-Box")
    """
    import pickle
    import logging

    # Mark this as a subprocess worker - cleanup routines can check this
    # to skip risky CUDA operations that can crash on Windows
    os.environ['WHISPERJAV_SUBPROCESS_WORKER'] = '1'

    # Apply HuggingFace Hub network resilience patch (#204)
    # Spawned workers get a fresh interpreter — patch must be re-applied
    from whisperjav.utils.model_loader import patch_hf_hub_downloads
    patch_hf_hub_downloads()

    # Reconfigure logger with the log level from main process
    # (subprocess starts fresh with default INFO level due to 'spawn' context)
    setup_logger("whisperjav", payload.log_level, payload.log_file)
    quiet_library_loggers(debug=payload.log_level.upper() == "DEBUG")   # owner W509, console item 4

    # Create parameter tracer if trace file path is provided
    # Use append=True since the main process already created the file
    # JSONL format allows concurrent writers with line-buffered output
    tracer = create_tracer(payload.trace_file_path, append=True) if payload.trace_file_path else NullTracer()

    # Ensure clean GPU state in spawned worker process.
    # This is defensive - 'spawn' gives us a fresh Python interpreter,
    # but explicit cleanup prevents any edge cases with residual GPU state.
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass  # Non-critical, continue with processing

    results: List[FileResult] = []
    pass_config = payload.pass_config
    pass_number = payload.pass_number
    media_files = payload.media_files
    language_code = payload.language_code or resolve_language_code(pass_config, payload.subs_language)
    # 1.10.3 subtitle sanitization gate (owner W799 6): its console lines in this process name the pass.
    from whisperjav.modules import subs_sanitization_gate
    subs_sanitization_gate.set_pass(pass_number)

    logger.info(
        "Starting pass %s for %s file(s)",
        pass_number,
        len(media_files),
        extra={'color': 'blue'},
    )

    if not media_files:
        # Write empty result to Drop-Box and exit
        _write_dropbox_and_exit(result_file, {"results": [], "worker_error": None}, tracer, 0)

    pass_temp_dir = Path(payload.temp_dir) / f"pass{pass_number}_worker"

    # --passN-word-timestamps is used by the CrispASR pipelines only (1.10.1, Part B; owner W413): for any
    # other pipeline, XXL included, the same "does not use" line the CrispASR passes log names it.
    _other_unused = unused_by_other_pipelines(pass_config, pass_number)
    if _other_unused:
        # e.g. "The balanced pipeline does not use: --pass1-word-timestamps"
        logger.info(unused_settings_message(f"The {pass_config.get('pipeline')} pipeline", _other_unused))

    # =========================================================================
    # BYOP XXL: External subprocess — bypasses _build_pipeline() entirely.
    # Produces FileResult objects in the same format as normal pipelines,
    # then writes to Drop-Box and exits.
    # =========================================================================
    if pass_config.get("pipeline") == "xxl":
        _run_xxl_pass(
            payload=payload,
            pass_number=pass_number,
            media_files=media_files,
            language_code=language_code,
            pass_temp_dir=pass_temp_dir,
            results=results,
            result_file=result_file,
            tracer=tracer,
        )
        # _run_xxl_pass calls _write_dropbox_and_exit → os._exit() → never returns
        # This line should never be reached, but guard against it
        return  # pragma: no cover

    # A speech enhancer WhisperJAV does not offer stops the pass here, before any audio is read (owner W603, rule
    # (i)). main.py checks the command line; this covers whatever else builds a pass configuration.
    unknown = _unknown_enhancer_in_pass(pass_config, pass_number)
    if unknown:
        logger.error("[Worker %s] Pass %s: %s", os.getpid(), pass_number, unknown)
        _write_dropbox_and_exit(result_file, {
            "results": [
                FileResult(basename=info["basename"], status="failed", path=info["path"], error=unknown).__dict__
                for info in media_files
            ],
            "worker_error": unknown,
        }, tracer, 1)

    # The pass pipeline's own output folder is inside the pass's working folder, in every output mode (1.10.3, owner
    # W811 Q1 (i)): what it writes first under the file's name (its subtitle file, its side files) never lands in a
    # user's folder, where it replaced, and then moved away, a subtitle file of that name already there. The worker
    # moves the pass file and the file's side files into the file's own output folder after each file.
    pipeline_output_dir = pass_temp_dir / PASS_OUTPUT_FOLDER
    try:
        pipeline = _build_pipeline(
            pass_config=pass_config,
            pass_number=pass_number,
            output_dir=str(pipeline_output_dir),
            keep_temp_files=payload.keep_temp_files,
            subs_language=payload.subs_language,
            extra_kwargs=payload.extra_kwargs,
            pass_temp_dir=pass_temp_dir,
            tracer=tracer,
        )
        # 1.9.4 (REQ1): both passes read the same file; only pass 1 names a
        # damaged audio track in the run summary (the stop switch acts in both).
        if pass_number != 1:
            pipeline.audio_integrity_in_summary = False
    except Exception:  # pragma: no cover - fatal config issues propagated
        logger.exception("[Worker %s] Failed to initialize pipeline", os.getpid())
        if not payload.keep_temp_files and pass_temp_dir.exists():
            shutil.rmtree(pass_temp_dir, ignore_errors=True)
        # Write error to Drop-Box and exit
        error_result = {
            "results": [
                FileResult(
                    basename=info["basename"],
                    status="failed",
                    path=info["path"],
                    error="Pipeline initialization failure",
                ).__dict__
                for info in media_files
            ],
            "worker_error": traceback.format_exc(),
        }
        _write_dropbox_and_exit(result_file, error_result, tracer, 1)

    try:
        from whisperjav.utils.progress_markers import emit_marker, transcribe_marker

        for idx, media_info in enumerate(media_files, 1):
            basename = media_info["basename"]
            if payload.emit_file_progress:
                _name = Path(media_info.get("path", basename)).name
                emit_marker(transcribe_marker(_name, idx, len(media_files),
                                              pass_number=pass_number,
                                              pass_total=payload.pass_total))
            logger.info(
                "Pass %s processing %s",
                pass_number,
                basename,
                extra={'color': 'blue'},
            )
            logger.debug(
                "[Worker %s] Pass %s: File details - path=%s, basename_len=%d",
                os.getpid(), pass_number, media_info.get("path"), len(basename)
            )
            # #394 per-scene telemetry goes beside this file's pass output,
            # tagged with the pass number so two Balanced passes do not
            # overwrite each other. Pipelines that do not record it ignore it.
            # The CrispASR pipelines' raw copy and artifacts file, and ChronosJAV's raw copy (1.10.1, R-RAW), go to
            # the same folder.
            _configure_trace(pipeline, pass_number, Path(media_info.get('output_dir', payload.output_dir)))
            # --save-metadata (GGUF and ChronosJAV passes, 1.10.4): the pipeline names its metadata file with this
            # worker's language code, which _move_side_files matches ("en" with direct-to-english), and records the
            # pass settings.
            if getattr(pipeline, "metadata_output", False):
                pipeline.metadata_language_code = language_code
                pipeline.metadata_pass_config = pass_config
            # An Ensemble pass keeps its save-points (owner W462, W463 C1); pipelines without them ignore this. Named
            # by the file's position in this pass's list (1.10.3, D2 1b), as the Ensemble reads them.
            if hasattr(pipeline, "save_points"):
                pipeline.save_points = True
                pipeline.save_point_name = save_point_name(basename, idx)
            _configure_telemetry(
                pipeline, pass_config, pass_number,
                Path(media_info.get('output_dir', payload.output_dir)),
            )
            try:
                result = pipeline.process({
                    **media_info,
                    "path": Path(media_info["path"]),
                })

                # Debug log: pipeline result summary
                logger.debug(
                    "[Worker %s] Pass %s: Pipeline returned - output_files=%s, summary=%s",
                    os.getpid(), pass_number,
                    list(result.get("output_files", {}).keys()),
                    {k: v for k, v in result.get("summary", {}).items() if k in [
                        "final_subtitles_refined", "total_scenes_detected", "total_processing_time_seconds"
                    ]}
                )

                # Defensive check: ensure final_srt path exists in result
                final_srt_path = result.get("output_files", {}).get("final_srt")
                if not final_srt_path:
                    raise ValueError("Pipeline did not return final_srt path in output_files")

                final_srt = Path(final_srt_path)
                # Per-file output dir (source mode) takes precedence over payload default
                file_output_dir = Path(media_info.get('output_dir', payload.output_dir))
                # The pipeline no longer writes there itself (PASS_OUTPUT_FOLDER), so the folder is made here, as the
                # XXL pass does.
                file_output_dir.mkdir(parents=True, exist_ok=True)
                pass_output = file_output_dir / f"{basename}.{language_code}.pass{pass_number}.srt"

                if not final_srt.exists():
                    # BUG FIX: Previously this case silently fell through and marked as "completed"
                    # even though no file was created. Now we properly fail.
                    raise FileNotFoundError(
                        f"Pipeline completed but output file not found: {final_srt}"
                    )

                # Use atomic move instead of copy+delete to prevent orphan files
                # This ensures exactly one output file exists after the operation,
                # regardless of --keep-temp-files flag or filesystem errors.
                # shutil.move() handles cross-filesystem moves internally (copy+delete).
                try:
                    # Remove destination if it exists (from a previous run)
                    if pass_output.exists():
                        pass_output.unlink()
                    shutil.move(str(final_srt), str(pass_output))
                    logger.debug(
                        "Pass %s: Moved %s -> %s",
                        pass_number,
                        final_srt.name,
                        pass_output.name,
                    )
                except OSError as move_err:
                    # Fallback: if move fails (e.g., cross-device, permissions),
                    # copy and attempt delete. This handles edge cases like
                    # network drives or permission-restricted directories.
                    logger.debug(
                        "Pass %s: Move failed (%s), falling back to copy",
                        pass_number,
                        move_err,
                    )
                    shutil.copy2(final_srt, pass_output)
                    try:
                        final_srt.unlink()
                    except OSError:
                        # Log at warning level since this leaves an orphan file
                        logger.warning(
                            "Pass %s: Could not remove %s (orphan file may remain)",
                            pass_number,
                            final_srt.name,
                        )

                # Verify the output file was actually created before marking as completed
                if not pass_output.exists():
                    raise FileNotFoundError(
                        f"File operation succeeded but output file not found: {pass_output}"
                    )

                # This file's side files, from the pass's own output folder into the file's own folder, named
                # with the pass (1.10.3, owner W811 Q1 (i)).
                _move_side_files(pipeline_output_dir, file_output_dir, basename, language_code, pass_number,
                                 str(pass_config.get("pipeline") or "pass"))

                results.append(
                    FileResult(
                        basename=basename,
                        status="completed",
                        path=media_info["path"],
                        srt_path=str(pass_output),
                        subtitles=result["summary"].get("final_subtitles_refined", 0),
                        processing_time=result["summary"].get("total_processing_time_seconds", 0.0),
                        # From the metadata this file's run returned, so the
                        # worker reads the same channel everything else does.
                        degradations=list(
                            result.get("summary", {}).get("degradations") or []),
                        notes=list(result.get("summary", {}).get("notes") or []),
                    )
                )
                logger.debug(
                    "[Worker %s] Pass %s: SUCCESS - %s -> %d subtitles in %.1fs",
                    os.getpid(), pass_number, basename,
                    result["summary"].get("final_subtitles_refined", 0),
                    result["summary"].get("total_processing_time_seconds", 0.0)
                )
            except AudioIntegrityStop as stop:
                # --fail-on suspect: a requested stop, not a crash.
                logger.error("[Worker %s] Pass %s: %s: %s", os.getpid(), pass_number, basename, stop)
                results.append(FileResult(basename=basename, status="failed", path=media_info["path"],
                                          error=str(stop)))
            except QwenModelUnusable as stop:
                # The pass's Qwen3-ASR model cannot give real text for any file (R-QFT, #494; owner W491 2): the pass
                # stops here, and every file not yet done fails with the same plain reason, without a new load.
                logger.error("[Worker %s] Pass %s: %s: %s", os.getpid(), pass_number, basename, stop)
                position = next(k for k, m in enumerate(media_files) if m is media_info)
                results.extend(FileResult(basename=m["basename"], status="failed", path=m["path"], error=str(stop))
                               for m in media_files[position:])
                _write_partial_results(result_file, results)
                break
            except (CrispASRRunError, CrispASRSetupError) as failure:
                # CrispASR or its model failed, with the reason in plain words: the run summary
                # shows it, prefixed, instead of a traceback.
                logger.error("[Worker %s] Pass %s: %s: %s", os.getpid(), pass_number, basename, failure)
                results.append(FileResult(basename=basename, status="failed", path=media_info["path"],
                                          error=f"{CRISPASR_FAILURE_PREFIX}{failure}"))
            except Exception:
                logger.exception(
                    "[Worker %s] Pass %s failed for %s", os.getpid(), pass_number, basename
                )
                results.append(
                    FileResult(
                        basename=basename,
                        status="failed",
                        path=media_info["path"],
                        error=traceback.format_exc(),
                    )
                )
            # A file this pass did not finish leaves its side files in the pass's own output folder; they are set
            # aside in the working folder (kept with it), so a later file of a similar name cannot take them.
            if results and results[-1].status != "completed":
                _set_aside_output(pipeline_output_dir, idx)
            # Step 3 (owner W462, W463): this file's result is on disk before the next file starts.
            _write_partial_results(result_file, results)
    finally:
        # Defensive cleanup: Use BaseException to catch more error types.
        # On Windows, CUDA driver crashes during cleanup can terminate the process
        # before Python exception handling kicks in. Since this is a subprocess that
        # will be terminated after returning, GPU memory is automatically freed by
        # the OS - explicit CUDA cleanup is optional and we shouldn't crash trying.
        try:
            pipeline.cleanup()
        except SystemExit:
            # Re-raise SystemExit to allow clean process termination
            raise
        except BaseException as e:
            # Catch ALL other exceptions including KeyboardInterrupt, MemoryError, etc.
            # Log but don't crash - the process will exit anyway and free resources
            logger.warning(
                "[Worker %s] Pipeline cleanup failed (non-fatal, resources will be freed on exit): %s",
                os.getpid(), e
            )

        # Temp directory cleanup - also make defensive. Not when a file failed (owner W462, W463 step 1): the
        # Ensemble keeps that file's save-point and the pass's working files (ensemble/orchestrator.py).
        if (not payload.keep_temp_files and pass_temp_dir.exists()
                and not any(r.status == "failed" for r in results)):
            try:
                shutil.rmtree(pass_temp_dir, ignore_errors=True)
            except BaseException:
                pass  # Non-critical, OS will clean up if needed

    # Log pass completion summary for user feedback
    completed_count = sum(1 for r in results if r.status == 'completed')
    failed_count = sum(1 for r in results if r.status == 'failed')
    total_subs = sum(r.subtitles for r in results if r.status == 'completed')
    total_time = sum(r.processing_time for r in results if r.status == 'completed')

    if completed_count > 0:
        logger.debug(
            "[Worker %s] Pass %s completed: %d file(s), %d subtitles, %.1fs",
            os.getpid(), pass_number, completed_count, total_subs, total_time
        )
    if failed_count > 0:
        logger.warning(
            "[Worker %s] Pass %s had %d failed file(s)",
            os.getpid(), pass_number, failed_count
        )

    logger.debug("[Worker %s] Worker exiting via Nuclear Exit", os.getpid())

    # Write result to Drop-Box and Nuclear Exit
    final_result = {"results": [r.__dict__ for r in results], "worker_error": None}
    _write_dropbox_and_exit(result_file, final_result, tracer, 0)


def _run_xxl_pass(
    payload: WorkerPayload,
    pass_number: int,
    media_files: List[Dict[str, Any]],
    language_code: str,
    pass_temp_dir: Path,
    results: List[FileResult],
    result_file: str,
    tracer,
) -> None:
    """
    BYOP XXL pass: call faster-whisper-xxl as subprocess for each file.

    This function handles the complete lifecycle for an XXL pass:
    process all files, collect FileResult objects, write Drop-Box, and
    Nuclear Exit.  It never returns (os._exit is called).

    The orchestrator sees identical FileResult dicts regardless of whether
    a pass used a WhisperJAV pipeline or XXL — the merge step just needs
    SRT file paths filed by the input file's path (1.10.3).
    """
    import time as _time

    from whisperjav.byop.xxl_runner import (DEFAULT_XXL_MODEL, failure_note, failure_reason,
                                            model_override_note, run_xxl)

    pass_config = payload.pass_config
    xxl_exe = pass_config.get("xxl_exe") if pass_config else None
    if not xxl_exe:
        error_msg = (
            "BYOP XXL requires --xxl-exe path. "
            "Pass 'xxl_exe' in pass_config or use --xxl-exe on the CLI."
        )
        logger.error("[Worker %s] %s", os.getpid(), error_msg)
        error_result = {
            "results": [
                FileResult(
                    basename=info["basename"],
                    status="failed",
                    path=info["path"],
                    error=error_msg,
                ).__dict__
                for info in media_files
            ],
            "worker_error": error_msg,
        }
        _write_dropbox_and_exit(result_file, error_result, tracer, 1)

    pass_temp_dir.mkdir(parents=True, exist_ok=True)
    xxl_extra_args = pass_config.get("xxl_args", "")
    xxl_model = pass_config.get("model") or DEFAULT_XXL_MODEL
    asr_task = "translate" if payload.subs_language == "direct-to-english" else "transcribe"

    logger.info(
        "Pass %s: BYOP XXL (exe=%s, model=%s)",
        pass_number, xxl_exe, xxl_model,
    )

    # A model named in the extra arguments is not used (#272); say so once per pass worker --
    # once per pass, or once per file and pass with --ensemble-serial (owner W271 4).
    override_note = model_override_note(pass_number, xxl_model, xxl_extra_args, xxl_exe)
    if override_note:
        logger.warning(override_note)

    for media_info in media_files:
        basename = media_info["basename"]
        logger.info(
            "Pass %s [XXL] processing %s",
            pass_number, basename,
            extra={'color': 'blue'},
        )
        file_start = _time.monotonic()
        try:
            srt_path = run_xxl(
                input_file=str(media_info["path"]),
                exe_path=xxl_exe,
                model=xxl_model,
                language=language_code,
                output_dir=str(pass_temp_dir),
                extra_args=xxl_extra_args,
                task=asr_task,
            )

            # Move SRT to standard pass output location (same convention as
            # normal pipelines: {basename}.{lang}.pass{N}.srt)
            file_output_dir = Path(media_info.get('output_dir', payload.output_dir))
            file_output_dir.mkdir(parents=True, exist_ok=True)
            pass_output = file_output_dir / f"{basename}.{language_code}.pass{pass_number}.srt"

            if pass_output.exists():
                pass_output.unlink()
            shutil.move(str(srt_path), str(pass_output))

            if not pass_output.exists():
                raise FileNotFoundError(
                    f"File move succeeded but output not found: {pass_output}"
                )

            # Count subtitles (index lines are standalone integers)
            subtitle_count = 0
            for line in pass_output.read_text(encoding="utf-8").splitlines():
                if line.strip().isdigit():
                    subtitle_count += 1

            elapsed = _time.monotonic() - file_start
            results.append(
                FileResult(
                    basename=basename,
                    status="completed",
                    path=media_info["path"],
                    srt_path=str(pass_output),
                    subtitles=subtitle_count,
                    processing_time=elapsed,
                )
            )
            logger.info(
                "Pass %s [XXL] %s -> %d subtitles in %.1fs",
                pass_number, basename, subtitle_count, elapsed,
            )
        except Exception as xxl_error:
            elapsed = _time.monotonic() - file_start
            # An XXL failure is never silent (owner W92); see failure_note.
            failure_line = failure_note(pass_number, basename, xxl_error)
            logger.error(failure_line)
            logger.exception(
                "[Worker %s] Pass %s [XXL] failed for %s (%.1fs)",
                os.getpid(), pass_number, basename, elapsed,
            )
            results.append(
                FileResult(
                    basename=basename,
                    status="failed",
                    path=media_info["path"],
                    # The plain reason first: the Ensemble summary shows the start of the first line.
                    error=f"{failure_reason(xxl_error)}\n{traceback.format_exc()}",
                )
            )

    # Cleanup temp dir (no pipeline to clean up — just the temp directory)
    if not payload.keep_temp_files and pass_temp_dir.exists():
        try:
            shutil.rmtree(pass_temp_dir, ignore_errors=True)
        except BaseException:
            pass

    # Summary
    completed_count = sum(1 for r in results if r.status == 'completed')
    failed_count = sum(1 for r in results if r.status == 'failed')
    total_subs = sum(r.subtitles for r in results if r.status == 'completed')
    logger.info(
        "Pass %s [XXL] done: %d completed, %d failed, %d subtitles",
        pass_number, completed_count, failed_count, total_subs,
    )

    # Write Drop-Box and Nuclear Exit (same pattern as normal passes)
    final_result = {"results": [r.__dict__ for r in results], "worker_error": None}
    _write_dropbox_and_exit(result_file, final_result, tracer, 0)


def _configure_trace(pipeline: Any, pass_number: int, file_output_dir: Path) -> None:
    """Point a CrispASR pipeline's raw copy and artifacts file, and ChronosJAV's raw copy (1.10.1, requirement R-RAW;
    crispasr/cleanup.py, qwen_pipeline.py: _keep_raw_copy) at this file's pass output folder, named with the pass. As for the telemetry below: the pipeline's own
    ``output_dir`` is inside the pass's working folder (PASS_OUTPUT_FOLDER, 1.10.3). The other pipelines' side files
    are moved out by _move_side_files after each file."""
    if hasattr(pipeline, "raw_subs_dir") and hasattr(pipeline, "pass_tag"):
        pipeline.raw_subs_dir = str(Path(file_output_dir) / "raw_subs")
        pipeline.pass_tag = f"pass{pass_number}"


def _configure_telemetry(pipeline: Any, pass_config: Dict[str, Any],
                         pass_number: int, file_output_dir: Path) -> None:
    """Point the pipeline's #394 telemetry at this file's pass output folder.

    The pipeline resolves the final path itself (see
    ``whisperjav.utils.asr_telemetry.resolve_telemetry_path``): with no user
    override it is ``<file_output_dir>/raw_subs/<name>.pass<N>.asr_telemetry.jsonl``.
    The pipeline's own ``output_dir`` cannot be used for this: it is inside the
    pass's working folder (PASS_OUTPUT_FOLDER, 1.10.3).
    """
    enabled = bool(pass_config.get("asr_telemetry_enabled", True))
    override = pass_config.get("asr_telemetry")
    setattr(pipeline, "asr_telemetry_enabled", enabled)
    setattr(pipeline, "asr_telemetry_tag", f"pass{pass_number}")
    # No override: a directory, so the pipeline names the file; the pass tag
    # is applied by the pipeline in both cases.
    setattr(pipeline, "asr_telemetry_path",
            override if override else str(Path(file_output_dir) / "raw_subs"))


def _build_pipeline(
    pass_config: Dict[str, Any],
    pass_number: int,
    output_dir: str,
    keep_temp_files: bool,
    subs_language: str,
    extra_kwargs: Dict[str, Any],
    pass_temp_dir: Path,
    tracer=None,
):
    pipeline_name = pass_config["pipeline"]
    pipeline_class = PIPELINE_CLASSES.get(pipeline_name)
    if not pipeline_class:
        raise ValueError(f"Unknown pipeline: {pipeline_name}")
    is_crispasr = pipeline_name in CRISPASR_PIPELINES

    # Pass enhance_for_vad flag to all pipelines via extra_kwargs.
    #
    # What each pipeline then does with it, read from the code on 2026-11-08:
    #   qwen (and the decoupled pipeline behind it), fidelity, and the GGUF
    #     (*-crispasr) pipelines (since 1.10.0, design 22.9.1, owner W232 8) -- the
    #     dual track: the enhanced audio goes to the speech segmenter, the original
    #     to the ASR model (fidelity_pipeline.py process(), crispasr_pipeline.py
    #     _enhance()). Since 1.10.2 it is on by default whenever a speech enhancer
    #     runs in these pipelines (owner W596 3; main.py apply_enhance_for_vad_default).
    #   balanced -- refused before the run (main.py validate_balanced_vad_options):
    #     faster-whisper finds the speech inside its own transcribe call, on the
    #     audio it transcribes; balanced_pipeline.py only warns if it still arrives.
    #   fast, faster, transformers (ENHANCE_FOR_VAD_IGNORED_BY) -- never read; the
    #     owner accepted that on 2026-09-17. It is stated here and in --help so it
    #     is not mistaken for an oversight; the default leaves it off for them.
    #
    # A user who asked for it and is getting nothing is told so once, rather than
    # being left to infer it from the absence of any mention.
    if pass_config.get("enhance_for_vad"):
        extra_kwargs = {**extra_kwargs, "enhance_for_vad": True}
        if pipeline_name in ENHANCE_FOR_VAD_IGNORED_BY and not is_crispasr:
            logger.info(
                "Pass %s: --pass%s-enhance-for-vad has no effect on the %s pipeline, "
                "which does not run a separate speech segmenter. The audio clean-up "
                "still runs, and the ASR model hears the cleaned-up audio.",
                pass_number, pass_number, pipeline_name)

    pass_temp_dir.mkdir(parents=True, exist_ok=True)

    # Diagnostic: Log full pass_config for debugging Pass 2 issues
    logger.debug(
        "[Worker %s] Pass %s: Building pipeline '%s' with config keys: %s",
        os.getpid(), pass_number, pipeline_name, list(pass_config.keys())
    )
    logger.debug(
        "[Worker %s] Pass %s: pass_config details - model=%s, sensitivity=%s, scene_detector=%s, speech_segmenter=%s",
        os.getpid(), pass_number,
        pass_config.get("model"),
        pass_config.get("sensitivity"),
        pass_config.get("scene_detector"),
        pass_config.get("speech_segmenter"),
    )

    # Derive ASR task from subs_language
    asr_task = "translate" if subs_language == "direct-to-english" else "transcribe"
    logger.debug(
        "[Worker %s] Pass %s: subs_language=%s -> asr_task=%s",
        os.getpid(), pass_number, subs_language, asr_task
    )

    if pipeline_name == "transformers":
        hf_defaults = prepare_transformers_params(pass_config)
        # Override task based on subs_language
        hf_defaults["hf_task"] = asr_task
        logger.debug(
            "[Worker %s] Pass %s: Transformers defaults BEFORE overrides - hf_model_id=%s, hf_task=%s",
            os.getpid(), pass_number, hf_defaults.get("hf_model_id"), hf_defaults.get("hf_task")
        )
        # Apply GUI-specified overrides for transformers pipeline
        if pass_config.get("model"):
            hf_defaults["hf_model_id"] = pass_config["model"]
            logger.debug("Pass %s: Override hf_model_id = %s", pass_number, pass_config["model"])
        if pass_config.get("scene_detector") and pass_config["scene_detector"] != "none":
            hf_defaults["hf_scene"] = pass_config["scene_detector"]
            logger.debug("Pass %s: Override hf_scene = %s", pass_number, pass_config["scene_detector"])
        elif pass_config.get("scene_detector") == "none":
            hf_defaults["hf_scene"] = "none"
        # Apply source language override for transformers pipeline (fixes Issue #104)
        # The language code (e.g., 'en', 'ja') is set in main.py from --language argument
        if pass_config.get("language"):
            hf_defaults["hf_language"] = pass_config["language"]
            logger.debug("Pass %s: Override hf_language = %s", pass_number, pass_config["language"])
        # Apply speech enhancer override for transformers pipeline
        if pass_config.get("speech_enhancer"):
            enhancer_backend, enhancer_model = _parse_speech_enhancer(pass_config["speech_enhancer"])
            hf_defaults["hf_speech_enhancer"] = enhancer_backend
            if enhancer_model:
                hf_defaults["hf_speech_enhancer_model"] = enhancer_model
            logger.debug("Pass %s: Override hf_speech_enhancer = %s, model = %s", pass_number, enhancer_backend, enhancer_model)
        # --device governs every pipeline (design 22.3.1, owner W237 1); --device cpu is absolute.
        hf_defaults["hf_device"] = pass_device(pass_config.get("device"), hf_defaults.get("hf_device"))
        logger.debug(
            "[Worker %s] Pass %s: Creating TransformersPipeline with hf_model_id=%s, hf_task=%s, hf_language=%s",
            os.getpid(), pass_number,
            hf_defaults.get("hf_model_id"),
            hf_defaults.get("hf_task"),
            hf_defaults.get("hf_language"),
        )
        try:
            pipeline = TransformersPipeline(
                output_dir=output_dir,
                temp_dir=str(pass_temp_dir),
                keep_temp_files=keep_temp_files,
                progress_display=None,
                subs_language=subs_language,
                parameter_tracer=tracer,
                **hf_defaults,
            )
            logger.debug(
                "[Worker %s] Pass %s: TransformersPipeline created successfully",
                os.getpid(), pass_number
            )
            return pipeline
        except Exception as e:
            logger.error(
                "[Worker %s] Pass %s: FAILED to create TransformersPipeline - %s: %s",
                os.getpid(), pass_number, type(e).__name__, e
            )
            raise

    # Qwen3-ASR pipeline (uses TransformersPipeline with asr_backend="qwen")
    if pipeline_name == "qwen":
        qwen_defaults = prepare_qwen_params(pass_config)
        logger.debug(
            "[Worker %s] Pass %s: Qwen defaults BEFORE overrides - qwen_model_id=%s, qwen_scene=%s",
            os.getpid(), pass_number, qwen_defaults.get("qwen_model_id"), qwen_defaults.get("qwen_scene")
        )
        # Apply GUI-specified overrides for qwen pipeline
        if pass_config.get("model"):
            qwen_defaults["qwen_model_id"] = pass_config["model"]
            logger.debug("Pass %s: Override qwen_model_id = %s", pass_number, pass_config["model"])
        if pass_config.get("scene_detector") and pass_config["scene_detector"] != "none":
            qwen_defaults["qwen_scene"] = pass_config["scene_detector"]
            logger.debug("Pass %s: Override qwen_scene = %s", pass_number, pass_config["scene_detector"])
        elif pass_config.get("scene_detector") == "none":
            qwen_defaults["qwen_scene"] = "none"
        # Apply source language override for qwen pipeline
        if pass_config.get("language"):
            qwen_defaults["qwen_language"] = pass_config["language"]
            logger.debug("Pass %s: Override qwen_language = %s", pass_number, pass_config["language"])
        # Apply speech enhancer override for qwen pipeline
        if pass_config.get("speech_enhancer"):
            enhancer_backend, enhancer_model = _parse_speech_enhancer(pass_config["speech_enhancer"])
            qwen_defaults["qwen_enhancer"] = enhancer_backend
            if enhancer_model:
                qwen_defaults["qwen_enhancer_model"] = enhancer_model
            logger.debug("Pass %s: Override qwen_enhancer = %s, model = %s", pass_number, enhancer_backend, enhancer_model)
        # Apply speech segmenter override for qwen pipeline (post-ASR VAD filter)
        if pass_config.get("speech_segmenter"):
            qwen_defaults["qwen_segmenter"] = pass_config["speech_segmenter"]
            logger.debug("Pass %s: Override qwen_segmenter = %s", pass_number, pass_config["speech_segmenter"])
        # anime-whisper: v1.8.13 default flipped TEN -> WhisperSeg (must
        # override BEFORE sensitivity resolution). Only fires when user did
        # not pass --pass{N}-speech-segmenter.
        _aw_gen = qwen_defaults.get("qwen_generator_backend", "qwen3")
        if _aw_gen in ("anime-whisper", "cohere") and not pass_config.get("speech_segmenter"):
            qwen_defaults["qwen_segmenter"] = "whisperseg"
            logger.debug("Pass %s: %s default qwen_segmenter = whisperseg", pass_number, _aw_gen)
        # Resolve sensitivity preset into segmenter_config
        # Layering: YAML spec < sensitivity preset < user custom overrides
        qwen_sensitivity = (
            pass_config.get("sensitivity")
            or qwen_defaults.get("qwen_sensitivity")
            or "balanced"
        )
        # Extract user segmenter overrides from custom params
        user_segmenter_overrides = {}
        if pass_config.get("params"):
            for key, value in pass_config["params"].items():
                if key in SEGMENTER_PARAMS:
                    user_segmenter_overrides[key] = value
                    logger.debug("Pass %s: Qwen user segmenter override[%s] = %s", pass_number, key, value)
        # VAD slider overrides from Qwen GUI (take priority over sensitivity preset)
        _vad_thr = qwen_defaults.get("qwen_vad_threshold")
        if _vad_thr is not None:
            user_segmenter_overrides["threshold"] = float(_vad_thr)
            logger.debug("Pass %s: VAD threshold slider override = %s", pass_number, _vad_thr)
        # v1.9.0: VAD padding (legacy symmetric qwen_vad_padding + new asymmetric
        # start/end) is routed to the pipeline scalars after qwen_pipeline_params is
        # built — the pipeline injects start_pad_ms/end_pad_ms at clobber time, so it
        # must NOT go into segmenter_config here (it would be overwritten anyway).
        # CLI pass-level overrides (--pass1-vad-threshold, --pass1-speech-pad-ms)
        # Highest priority — overrides both GUI sliders and sensitivity presets
        _cli_vad_thr = pass_config.get("vad_threshold")
        if _cli_vad_thr is not None:
            user_segmenter_overrides["threshold"] = max(0.0, min(1.0, float(_cli_vad_thr)))
            logger.debug("Pass %s: CLI vad_threshold override = %s", pass_number, _cli_vad_thr)
        # v1.9.0 offline-decoder levers from the GUI Customize modal (mapped to
        # qwen_* by prepare_qwen_params). Routed into segmenter_config as user
        # overrides so they win over the anime table defaults below.
        for _qk, _sk, _cast in (
            ("qwen_vad_decoder", "segmentation_decoder", str),
            ("qwen_vad_grow_floor", "grow_floor", float),
            ("qwen_vad_gap_merge_ms", "gap_merge_ms", int),
            ("qwen_max_speech_duration", "max_speech_duration_s", float),
        ):
            _qv = qwen_defaults.get(_qk)
            if _qv is not None and _qv != "":
                user_segmenter_overrides[_sk] = _cast(_qv)
                logger.debug("Pass %s: GUI segmenter override %s = %s", pass_number, _sk, _qv)
        # v1.9.0 JAV retune: default the segmenter config when the user set none
        # via slider/CLI. DEFAULT only — the GUI slider / CLI override above wins.
        #   anime-whisper -> per-sensitivity values from the owner table
        #                    (config/anime_whisper_vad.py). The GUI Ensemble tab
        #                    exposes a per-pass sensitivity selector for anime,
        #                    so this gradient is live.
        #   qwen3         -> flat threshold 0.25 (gradient scoped to anime only).
        # Cohere excluded (keeps its sensitivity-resolved threshold). Layered as a
        # user-override so it sits above the sensitivity preset.
        # v1.9.0 fix (code-review): the anime table and the flat 0.25 are
        # WhisperSeg-scale values — inject them ONLY when the segmenter
        # actually is whisperseg. Injected as user-overrides they ride ABOVE
        # the backend's own per-sensitivity YAML presets in
        # resolve_qwen_sensitivity, so on the default GUI ensemble config
        # (pass 2 = qwen + TEN) the flat 0.25 silently replaced TEN's tuned
        # 0.42/0.32/0.22 gradient and made the sensitivity selector inert.
        segmenter_backend = qwen_defaults.get("qwen_segmenter", "whisperseg")
        # One decision for every entry point (config/chronosjav_vad.py): for
        # WhisperSeg only, inject ALL anime-table segmenter_config defaults
        # (threshold, neg_threshold, min_silence_duration_ms, max_speech_duration_s,
        # decoder, grow floor ...) or the Qwen3-ASR values (threshold 0.25, longest
        # segment 4.0 s since v1.9.4; for TEN and FireRedVAD only that 4.0 s,
        # owner 2026-10-08), so they reach the Phase-4 segmenter AND the
        # vad-grouped framer. setdefault semantics: GUI custom params / sliders /
        # CLI collected above always win.
        apply_chronosjav_segmenter_defaults(
            user_segmenter_overrides, _aw_gen, segmenter_backend, qwen_sensitivity)
        # NOTE: --passN-speech-pad-ms (pass_config["speech_pad_ms"]) is applied to the
        # pipeline padding scalars below, not to segmenter_config (see v1.9.0 note above).
        segmenter_config = resolve_qwen_sensitivity(
            segmenter_backend, qwen_sensitivity, user_segmenter_overrides or None
        )
        logger.debug(
            "Pass %s: Resolved qwen sensitivity '%s' for '%s' -> %d config keys",
            pass_number, qwen_sensitivity, segmenter_backend, len(segmenter_config),
        )

        # Map qwen_* prefixed params to QwenPipeline's parameter names
        qwen_pipeline_params = {
            "model_id": qwen_defaults.get("qwen_model_id", "Qwen/Qwen3-ASR-1.7B"),
            # --device governs every pipeline (design 22.3.1, owner W237 1); --device cpu is absolute.
            "device": pass_device(pass_config.get("device"), qwen_defaults.get("qwen_device")),
            "dtype": qwen_defaults.get("qwen_dtype", "auto"),
            "batch_size": qwen_defaults.get("qwen_batch_size", 1),
            "max_new_tokens": qwen_defaults.get("qwen_max_tokens", 4096),
            "language": (lambda _l: None if _l in (None, "null", "") else _l)(qwen_defaults.get("qwen_language", "Japanese")),
            # timestamps, aligner_id, aligner_backend, timing_model, timestamp_mode: added below from the one place
            # (config/chronosjav_timing.py pass_timing; 1.10.2, owner W624 C)
            "scene_detector": qwen_defaults.get("qwen_scene", "none"),
            "context": qwen_defaults.get("qwen_context", ""),
            "context_file": qwen_defaults.get("qwen_context_file", None),
            "attn_implementation": qwen_defaults.get("qwen_attn", "auto"),
            "speech_enhancer": qwen_defaults.get("qwen_enhancer", "none"),
            "speech_enhancer_model": qwen_defaults.get("qwen_enhancer_model", None),
            "enhance_for_vad": pass_config.get("enhance_for_vad", False),
            "speech_segmenter": qwen_defaults.get("qwen_segmenter", "whisperseg"),
            "japanese_postprocess": qwen_defaults.get("qwen_japanese_postprocess", False),
            "postprocess_preset": qwen_defaults.get("qwen_postprocess_preset", "high_moan"),
            "qwen_input_mode": qwen_defaults.get("qwen_input_mode", "assembly"),
            "qwen_framer": qwen_defaults.get("qwen_framer", "vad-grouped"),
            "qwen_safe_chunking": qwen_defaults.get("qwen_safe_chunking", True),
            "assembly_cleaner": qwen_defaults.get("qwen_assembly_cleaner", True),
            "repetition_penalty": qwen_defaults.get("qwen_repetition_penalty", 1.1),
            "max_tokens_per_audio_second": qwen_defaults.get("qwen_max_tokens_per_second", 20.0),
            "stepdown_enabled": qwen_defaults.get("qwen_stepdown", False),
            "generator_backend": qwen_defaults.get("qwen_generator_backend", "qwen3"),
            "regroup_mode": qwen_defaults.get("qwen_regroup_mode", "standard"),
            "segmenter_config": segmenter_config if segmenter_config else None,
        }
        # When anime-whisper generator is selected, override model defaults
        # unless ensemble config explicitly set them
        _gen_backend = qwen_pipeline_params.get("generator_backend", "qwen3")
        # The pass's timing settings, from the one place that also tells main's start-of-run check and --dump-params
        # which files the pass uses (1.10.2, owner W624 C, W626; config/chronosjav_timing.py). For Qwen3-ASR and
        # anime-whisper it applies the 1.10.1 defaults: VAD Only with no timing model unless the pass names a
        # timestamp mode or a timing model itself; a named aligner without a timestamp mode brings
        # aligner_vad_fallback (owner W498 D1, W501 1). The Cohere branch below sets its own mode, as before.
        qwen_pipeline_params.update(
            chronosjav_pass_timing(qwen_defaults, pass_config.get("qwen_params") or {}, _gen_backend))
        if _gen_backend == "anime-whisper":
            _user_qwen = pass_config.get("qwen_params") or {}
            # The gap, longest group and pads: with WhisperSeg the per-sensitivity anime-whisper table (v1.9.0, owner
            # table), with any other segmenter that segmenter's own preset (1.10.3, owner W753 CL3: before it the
            # WhisperSeg table applied whatever the segmenter; config/chronosjav_vad.py). Balanced is the fallback for
            # an unknown sensitivity. Each still gated on the user NOT having set it explicitly, so GUI sliders / CLI
            # (applied below via qwen_defaults) win.
            _aw_vad = anime_whisper_group_defaults(segmenter_backend, qwen_sensitivity)
            if "model_id" not in _user_qwen and not pass_config.get("model"):
                qwen_pipeline_params["model_id"] = "litagin/anime-whisper"
            # The timestamp mode and timing model follow the same defaults as Qwen3-ASR (since 1.10.1
            # vad_only and none, owner W498 D1; in 1.10.0 the aligner and timing model, W254 Q6).
            if "assembly_cleaner" not in _user_qwen:
                qwen_pipeline_params["assembly_cleaner"] = False
            if "chunk_threshold" not in _user_qwen and "chunk_threshold_s" in _aw_vad:
                qwen_pipeline_params["segmenter_chunk_threshold"] = _aw_vad["chunk_threshold_s"]
            if "max_group_duration" not in _user_qwen and "max_group_duration_s" in _aw_vad:
                qwen_pipeline_params["segmenter_max_group_duration"] = _aw_vad["max_group_duration_s"]
            if "vad_padding" not in _user_qwen and "vad_start_pad" not in _user_qwen and "start_pad_ms" in _aw_vad:
                qwen_pipeline_params["segmenter_start_pad_ms"] = int(_aw_vad["start_pad_ms"])
            if "vad_padding" not in _user_qwen and "vad_end_pad" not in _user_qwen and "end_pad_ms" in _aw_vad:
                qwen_pipeline_params["segmenter_end_pad_ms"] = int(_aw_vad["end_pad_ms"])
        elif _gen_backend == "qwen3":
            # Qwen3-ASR + WhisperSeg: end pad 0 ms at every sensitivity (owner, 2026-10-09);
            # config/chronosjav_vad.py. GUI sliders / qwen-params / speech_pad_ms (below) win.
            _user_qwen = pass_config.get("qwen_params") or {}
            _end_pad_default = chronosjav_end_pad_default(_gen_backend, qwen_pipeline_params["speech_segmenter"])
            if _end_pad_default is not None and "vad_padding" not in _user_qwen and "vad_end_pad" not in _user_qwen:
                qwen_pipeline_params["segmenter_end_pad_ms"] = _end_pad_default
        elif _gen_backend == "cohere":
            # Cohere Transcribe defaults (D7: aligner ON by default; since 1.10.0 the
            # CrispASR aligner wav2vec2-ja, as for every ChronosJAV model, owner W254 Q6).
            # User can disable aligner via Customize Parameters; the customize
            # handler must triple-flip aligner+timestamp_mode+stepdown atomically.
            _user_qwen = pass_config.get("qwen_params") or {}
            if "model_id" not in _user_qwen and not pass_config.get("model"):
                qwen_pipeline_params["model_id"] = "CohereLabs/cohere-transcribe-03-2026"
            if "timestamp_mode" not in _user_qwen:
                qwen_pipeline_params["timestamp_mode"] = "aligner_vad_fallback"
            if "assembly_cleaner" not in _user_qwen:
                qwen_pipeline_params["assembly_cleaner"] = False  # D3: passthrough
            # step-down: off by default as for every ChronosJAV model (owner W266 1); qwen_defaults drive it
            if "chunk_threshold" not in _user_qwen:
                qwen_pipeline_params["segmenter_chunk_threshold"] = 1.0
            if "max_group_duration" not in _user_qwen:
                qwen_pipeline_params["segmenter_max_group_duration"] = 6.0
            # v1.9.0: Cohere keeps pre-v1.9.0 SYMMETRIC padding (~300ms). The new
            # asymmetric 100/200 default applies ONLY to qwen3 + anime-whisper, so
            # pin cohere's pad scalars here (explicit user sliders still override below).
            if "vad_padding" not in _user_qwen and "vad_start_pad" not in _user_qwen:
                qwen_pipeline_params["segmenter_start_pad_ms"] = 300
            if "vad_padding" not in _user_qwen and "vad_end_pad" not in _user_qwen:
                qwen_pipeline_params["segmenter_end_pad_ms"] = 300
        # Pipeline-owned defaults: only forward when ensemble config explicitly overrides
        if "qwen_scene_min_duration" in qwen_defaults:
            qwen_pipeline_params["scene_min_duration"] = qwen_defaults["qwen_scene_min_duration"]
        if "qwen_scene_max_duration" in qwen_defaults:
            qwen_pipeline_params["scene_max_duration"] = qwen_defaults["qwen_scene_max_duration"]
        if qwen_defaults.get("qwen_scene_clustering_threshold") is not None:
            qwen_pipeline_params["scene_clustering_threshold"] = qwen_defaults["qwen_scene_clustering_threshold"]
        if "qwen_max_group_duration" in qwen_defaults:
            qwen_pipeline_params["segmenter_max_group_duration"] = qwen_defaults["qwen_max_group_duration"]
        _chunk_thr = qwen_defaults.get("qwen_chunk_threshold")
        if _chunk_thr is not None:
            qwen_pipeline_params["segmenter_chunk_threshold"] = float(_chunk_thr)
        # v1.9.0: asymmetric VAD padding → pipeline scalars (qwen owns default 100/200).
        # Precedence (low→high): legacy symmetric (GUI vad_padding / CLI speech_pad_ms)
        # applied to BOTH sides, then explicit start/end pad sliders win per-side.
        _legacy_pad = qwen_defaults.get("qwen_vad_padding")
        if _legacy_pad is None:
            _legacy_pad = pass_config.get("speech_pad_ms")
        if _legacy_pad is not None:
            qwen_pipeline_params["segmenter_start_pad_ms"] = max(0, int(_legacy_pad))
            qwen_pipeline_params["segmenter_end_pad_ms"] = max(0, int(_legacy_pad))
        _start_pad = qwen_defaults.get("qwen_vad_start_pad")
        if _start_pad is not None:
            qwen_pipeline_params["segmenter_start_pad_ms"] = max(0, int(_start_pad))
        _end_pad = qwen_defaults.get("qwen_vad_end_pad")
        if _end_pad is not None:
            qwen_pipeline_params["segmenter_end_pad_ms"] = max(0, int(_end_pad))
        if "qwen_stepdown_initial_group" in qwen_defaults:
            qwen_pipeline_params["stepdown_initial_group"] = qwen_defaults["qwen_stepdown_initial_group"]
        if "qwen_stepdown_fallback_group" in qwen_defaults:
            qwen_pipeline_params["stepdown_fallback_group"] = qwen_defaults["qwen_stepdown_fallback_group"]
        if qwen_defaults.get("qwen_leading_silence_ms") is not None:
            # v1.9.4: anime-whisper lead-in silence from the GUI dialog / qwen-params (0 = off)
            qwen_pipeline_params["anime_leading_silence_ms"] = max(0, int(qwen_defaults["qwen_leading_silence_ms"]))
        logger.debug(
            "[Worker %s] Pass %s: Creating QwenPipeline with model_id=%s, scene=%s, segmenter=%s",
            os.getpid(), pass_number,
            qwen_pipeline_params["model_id"],
            qwen_pipeline_params["scene_detector"],
            qwen_pipeline_params["speech_segmenter"],
        )
        try:
            pipeline = QwenPipeline(
                output_dir=output_dir,
                temp_dir=str(pass_temp_dir),
                keep_temp_files=keep_temp_files,
                progress_display=None,
                subs_language=subs_language,
                # --save-metadata and the run's identifier (1.10.4, ChronosJAV Ensemble passes, owner W842, W843): as
                # the GGUF passes get them; in extra_kwargs only when the switch is on.
                metadata_output=bool(extra_kwargs.get("save_metadata", False)),
                run_id=extra_kwargs.get("metadata_run_id"),
                **qwen_pipeline_params,
            )
            logger.debug(
                "[Worker %s] Pass %s: QwenPipeline created successfully",
                os.getpid(), pass_number
            )
            return pipeline
        except Exception as e:
            logger.error(
                "[Worker %s] Pass %s: FAILED to create QwenPipeline - %s: %s",
                os.getpid(), pass_number, type(e).__name__, e
            )
            raise

    # The CrispASR pipelines (1.10.0; route B design 4.1): Ensemble passes that run CrispASR
    # through its Python binding. Built from the pass settings they use -- model, speech
    # segmenter, sensitivity, source language, device -- and returned here, before resolve_legacy_pipeline(),
    # which raises for any name outside LEGACY_PIPELINES (config/legacy.py). main.py has
    # already refused a model they do not know and a language other than Japanese
    # (whisperjav/crispasr/pass_settings.py); the segmenter "none" is accepted (owner W457, W458:
    # each scene goes to the model whole). The pass settings they do
    # not use are named in one line and otherwise left alone: the GUI and saved Ensemble
    # presets carry them for every pipeline.
    if is_crispasr:
        unused = unused_pass_settings(pass_config, pass_number)
        if unused:
            logger.info(unused_settings_message(
                getattr(pipeline_class, "LABEL", pipeline_name), unused))
        # --compute-type is not used, with a logged warning; --device is (W194 1). The GUI sends
        # neither for an Ensemble pass.
        hardware = ignored_hardware_settings(pass_config)
        if hardware:
            logger.warning(ignored_hardware_message(
                getattr(pipeline_class, "LABEL", pipeline_name), hardware))
        crispasr_kwargs = {
            "output_dir": output_dir,
            "temp_dir": str(pass_temp_dir),
            "keep_temp_files": keep_temp_files,
            # --debug. The worker carries it in extra_kwargs (the orchestrator's own
            # settings); pass_config never holds it.
            "save_metadata_json": bool(extra_kwargs.get("save_metadata_json", False)),
            # --save-metadata and the run's identifier (1.10.4, owner W833): in extra_kwargs only when it is on.
            "metadata_output": bool(extra_kwargs.get("save_metadata", False)),
            "run_id": extra_kwargs.get("metadata_run_id"),
            "progress_display": None,
            # None: the pipeline's default model (whisperjav/crispasr/manifest.py).
            "model_name": pass_config.get("model") or None,
            # The pipeline's default when the pass names none (TEN VAD for Parakeet, W344; FireRedVAD
            # for Cohere, W202 3): the one rule main.py's start-up check uses.
            "speech_segmenter": effective_segmenter_for_pass(
                pipeline_name, pass_config.get("speech_segmenter")),
            "language": pass_config.get("language") or "ja",
            "subs_language": subs_language,
            # Picks the speech segmenter's preset, as the fidelity or the qwen pipeline does
            # (W199 DIR1, W202). main.py fills in balanced when the pass names none.
            "sensitivity": pass_config.get("sensitivity"),
            # --device (W194 1: A + Metal); None when the user gave none, as the GUI does.
            "device": pass_config.get("device"),
            # --passN-vad-threshold, --passN-speech-pad-ms, applied as fidelity (Parakeet) or the
            # qwen pipeline (Cohere) applies them (W208; pass_settings.segmenter_settings).
            "vad_threshold": pass_config.get("vad_threshold"),
            "speech_pad_ms": pass_config.get("speech_pad_ms"),
            # D3 (design 22.9.1; owner W212 D3, W214 2, W232 8): the scene detector (semantic when
            # the pass names none), the speech enhancer, Enhance for VAD only, and the Customize
            # values of the Segmenter and Scene tabs.
            "scene_detector": pass_config.get("scene_detector") or None,
            "enhance_for_vad": bool(pass_config.get("enhance_for_vad", False)),
            # --passN-word-timestamps (1.10.1; owner W411-W414): "model", "aligner", or None for the pipeline's
            # own default (manifest.word_timestamps_for).
            "word_timestamps": pass_config.get("word_timestamps") or None,
        }
        if pass_config.get("speech_enhancer"):
            enhancer_backend, enhancer_model = _parse_speech_enhancer(pass_config["speech_enhancer"])
            crispasr_kwargs["speech_enhancer"] = enhancer_backend
            crispasr_kwargs["speech_enhancer_model"] = enhancer_model
        custom = pass_config.get("params") or {}
        crispasr_kwargs["segmenter_overrides"] = {k: v for k, v in custom.items() if k in SEGMENTER_PARAMS}
        # R-SCN's settings travel as rscn_<name> keys (owner W450 1; rscn/settings.py); the other scene detectors
        # do not take them.
        crispasr_kwargs["scene_params"] = {k: v for k, v in custom.items()
                                           if k in SCENE_DETECTION_PARAMS or str(k).startswith("rscn_")}
        # The model's own Customize values (1.10.1; MOSS-CrispASR's MOSS tab, owner W428 I1 4): the pipeline's
        # MODEL_SETTINGS takes its keys from the whole dict; a pipeline without it ignores them.
        crispasr_kwargs["model_params"] = dict(custom)
        if crispasr_speech_pad_ignored(pipeline_name, crispasr_kwargs["speech_segmenter"],
                                       crispasr_kwargs["speech_pad_ms"]):
            # Fidelity's own warning, below, for the same case.
            logger.warning(
                "Pass %s: the speech pad of %dms is ignored -- the '%s' speech "
                "segmenter has no speech-pad setting. It pads the start and end of "
                "each segment separately, at the values this pass's sensitivity chose.",
                pass_number, max(0, int(crispasr_kwargs["speech_pad_ms"])), crispasr_kwargs["speech_segmenter"],
            )
        logger.debug(
            "[Worker %s] Pass %s: Creating %s with model=%s, speech_segmenter=%s, sensitivity=%s",
            os.getpid(), pass_number, pipeline_class.__name__,
            crispasr_kwargs["model_name"] or "(default)", crispasr_kwargs["speech_segmenter"],
            crispasr_kwargs["sensitivity"],
        )
        try:
            pipeline = pipeline_class(**crispasr_kwargs)
        except Exception as e:
            logger.error(
                "[Worker %s] Pass %s: FAILED to create %s - %s: %s",
                os.getpid(), pass_number, pipeline_class.__name__, type(e).__name__, e
            )
            raise
        return pipeline

    # v1.9.2: resolve the scene detector BEFORE the config. The resolved parameter NAMES
    # depend on the backend that will run — semantic reads min_duration / max_duration,
    # auditok and silero read the _s spellings — so choosing the backend afterwards (as
    # _apply_gui_overrides does for the "method" key) is too late to fix the names. Same
    # default as main.py's single-pass path, for the same reason the speech-segmenter
    # default is mirrored below: the same pipeline+sensitivity must resolve identically
    # at all three entry points. An explicit --passN-scene-detector still wins.
    _scene_method = pass_config.get("scene_detector") or DEFAULT_SCENE_DETECTOR
    if not pass_config.get("scene_detector"):
        logger.debug(
            "Pass %s: no scene detector passed; defaulting to %s",
            pass_number, _scene_method,
        )

    # --device governs this pass as every other (design 22.3.1, 22.13 detail 15): --device cpu
    # is absolute; otherwise the pass's Customize Device stands. Taken out of the Customize
    # values here so apply_custom_params cannot put it back over --device cpu (review P7 finding 2),
    # and given to the resolver so the CTranslate2 rule and the compute type follow it.
    custom_params = dict(pass_config.get("params") or {})
    legacy_device = pass_device(pass_config.get("device"), custom_params.pop("device", None))

    resolved_config = resolve_legacy_pipeline(
        pipeline_name=pipeline_name,
        sensitivity=pass_config.get("sensitivity", "balanced"),
        task=asr_task,  # Derived from subs_language above
        overrides=pass_config.get("overrides"),
        device=legacy_device,  # "auto" = auto-detect
        compute_type=pass_config.get("compute_type"),  # None = auto
        scene_method=_scene_method,
    )

    # Apply source language from pass_config (fixes Issue #104)
    # The language code (e.g., 'en', 'ja') is set in main.py from --language argument
    if pass_config.get("language"):
        resolved_config["language"] = pass_config["language"]
        # Also update decoder params so ASR uses correct language
        if "params" in resolved_config and "decoder" in resolved_config["params"]:
            resolved_config["params"]["decoder"]["language"] = pass_config["language"]
        logger.debug("Pass %s: Applied source language = %s", pass_number, pass_config["language"])

    # Apply GUI-specified overrides for legacy pipelines
    _apply_gui_overrides(resolved_config, pass_config, pass_number)

    if custom_params:
        unknown_params = apply_custom_params(
            resolved_config=resolved_config,
            custom_params=custom_params,
            pass_number=pass_number,
            pipeline_name=pipeline_name,
        )
        if unknown_params:
            logger.warning(
                "Pass %s: %d unrecognized parameter(s) were ignored: %s",
                pass_number,
                len(unknown_params),
                ", ".join(sorted(unknown_params)),
            )

    pipeline = pipeline_class(
        output_dir=output_dir,
        temp_dir=str(pass_temp_dir),
        keep_temp_files=keep_temp_files,
        subs_language=subs_language,
        resolved_config=resolved_config,
        progress_display=None,
        parameter_tracer=tracer,
        **extra_kwargs,
    )
    return pipeline


def apply_custom_params(
    resolved_config: Dict[str, Any],
    custom_params: Dict[str, Any],
    pass_number: int,
    pipeline_name: str,
) -> List[str]:
    """
    Apply custom parameters to resolved config with explicit category routing.

    This function routes custom parameters to the correct config section based on
    explicit category membership, not key existence. Feature params are discarded
    (not passed to ASR), and unknown params are rejected with warnings.

    Args:
        resolved_config: The resolved configuration from resolve_legacy_pipeline()
        custom_params: User-provided custom parameters
        pass_number: Pass number (1 or 2) for logging
        pipeline_name: Pipeline name for backend-specific param validation

    Returns:
        List of unknown parameter names that were not applied
    """
    model_config = resolved_config["model"]
    params = resolved_config["params"]

    # Determine config structure (V3 vs legacy)
    is_v3_config = "asr" in params

    # Track results
    unknown_params: List[str] = []
    discarded_params: List[str] = []

    # Get valid provider params for this pipeline's backend
    valid_provider_params = get_valid_provider_params(pipeline_name)

    # Ensure features.scene_detection exists for scene param routing
    if "features" not in resolved_config:
        resolved_config["features"] = {}
    if "scene_detection" not in resolved_config["features"]:
        resolved_config["features"]["scene_detection"] = {}
    if resolved_config["features"]["scene_detection"] is None:
        resolved_config["features"]["scene_detection"] = {}

    for key, value in custom_params.items():
        # 1. Model-level params (always handled first)
        if key in MODEL_PARAMS:
            model_config[key] = value
            logger.debug("Pass %s: Set model.%s = %s", pass_number, key, value)
            continue

        # 2. Feature params - discard with info log (not applicable to ASR)
        if key in FEATURE_PARAMS:
            discarded_params.append(key)
            logger.debug(
                "Pass %s: Discarding feature param '%s' (not applicable to ASR)",
                pass_number, key
            )
            continue

        # 3. Scene detection params - route to features.scene_detection
        if key in SCENE_DETECTION_PARAMS:
            resolved_config["features"]["scene_detection"][key] = value
            logger.debug("Pass %s: Set scene_detection.%s = %s", pass_number, key, value)
            continue

        # 4. Route based on config structure
        if is_v3_config:
            # V3 structure: params["asr"] contains all ASR params
            asr_params = params["asr"]
            if key in SEGMENTER_PARAMS:
                # Route segmenter params based on backend type.
                # Silero backends read from params["vad"] (legacy path).
                # Non-Silero backends read from params["speech_segmenter"].
                seg_backend = params.get("speech_segmenter", {}).get("backend", "silero-v4.0")
                # v1.9.2: "faster-whisper" is the recognizer's BUILT-IN VAD and its
                # parameters ARE faster-whisper VadOptions, which FasterWhisperProASR
                # reads from params["vad"] -- the same place the silero backends use.
                # Routing them to params["speech_segmenter"] silently dropped every
                # Customize > Segmenter edit on a balanced pass.
                if seg_backend.startswith("silero") or seg_backend == "faster-whisper":
                    if "vad" not in params:
                        params["vad"] = {}
                    params["vad"][key] = value
                    logger.debug("Pass %s: Set vad.%s", pass_number, key)
                else:
                    if "speech_segmenter" not in params:
                        params["speech_segmenter"] = {}
                    params["speech_segmenter"][key] = value
                    logger.debug("Pass %s: Set speech_segmenter.%s", pass_number, key)
            elif key in DECODER_PARAMS or key in valid_provider_params:
                asr_params[key] = value
                logger.debug("Pass %s: Set asr.%s", pass_number, key)
            else:
                # Unknown param in V3 - track but don't add
                unknown_params.append(key)
                logger.warning(
                    "Pass %s: Unknown param '%s' not applied (not valid for %s)",
                    pass_number, key, pipeline_name
                )
        else:
            # Legacy structure: params has decoder/provider/vad
            decoder_params = params.get("decoder", {})
            provider_params = params.get("provider", {})
            vad_params = params.get("vad", {})

            if key in DECODER_PARAMS:
                decoder_params[key] = value
                logger.debug("Pass %s: Set decoder.%s", pass_number, key)
            elif key in SEGMENTER_PARAMS:
                # Route segmenter params based on backend type.
                seg_backend = params.get("speech_segmenter", {}).get("backend", "silero-v4.0")
                # v1.9.2: "faster-whisper" is the recognizer's BUILT-IN VAD and its
                # parameters ARE faster-whisper VadOptions, which FasterWhisperProASR
                # reads from params["vad"] -- the same place the silero backends use.
                # Routing them to params["speech_segmenter"] silently dropped every
                # Customize > Segmenter edit on a balanced pass.
                if seg_backend.startswith("silero") or seg_backend == "faster-whisper":
                    vad_params[key] = value
                    logger.debug("Pass %s: Set vad.%s", pass_number, key)
                else:
                    if "speech_segmenter" not in params:
                        params["speech_segmenter"] = {}
                    params["speech_segmenter"][key] = value
                    logger.debug("Pass %s: Set speech_segmenter.%s", pass_number, key)
            elif key in valid_provider_params:
                provider_params[key] = value
                logger.debug("Pass %s: Set provider.%s", pass_number, key)
            else:
                # Unknown param - do NOT add to provider, just track it
                unknown_params.append(key)
                logger.warning(
                    "Pass %s: Unknown param '%s' not applied (not valid for %s)",
                    pass_number, key, pipeline_name
                )

    # Log summary of discarded feature params
    if discarded_params:
        logger.info(
            "Pass %s: Discarded %d feature param(s): %s",
            pass_number, len(discarded_params), ", ".join(sorted(discarded_params))
        )

    return unknown_params


# Map GUI speech enhancer values to factory-compatible backend names
# Supports two formats:
#   1. Legacy: "mini-bs-roformer" -> uses default model
#   2. New:    "mini-bs-roformer:vocals" -> backend + specific model
#   3. FFmpeg DSP: "ffmpeg-dsp:loudnorm,denoise" -> backend + comma-separated effects
SPEECH_ENHANCER_MAP = {
    "": "none",                 # Empty string -> disabled
    "ffmpeg-dsp": "ffmpeg-dsp", # FFmpeg DSP audio filters
    "none": "none",             # Explicit disable
    "zipenhancer": "zipenhancer",       # ZipEnhancer 16kHz (recommended, lightweight)
}


def _unknown_enhancer_in_pass(pass_config: Dict[str, Any], pass_number: int) -> Optional[str]:
    """The stop message when this pass names a speech enhancer WhisperJAV does not offer, else None (owner W603)."""
    from whisperjav.modules.speech_enhancement.factory import unknown_backend_in_pass

    return unknown_backend_in_pass(pass_config, pass_number)


def _parse_speech_enhancer(enhancer_value: str) -> tuple:
    """
    Parse speech enhancer value into (backend, model).

    Supports formats:
        - "none" -> ("none", None)
        - "mini-bs-roformer" -> ("mini-bs-roformer", None)  # Uses factory default
        - "mini-bs-roformer:vocals" -> ("mini-bs-roformer", "vocals")
        - "ffmpeg-dsp:loudnorm,denoise" -> ("ffmpeg-dsp", "loudnorm,denoise")

    Returns:
        Tuple of (backend_name, model_name or None)
    """
    if not enhancer_value or enhancer_value == "none":
        return ("none", None)

    if ":" in enhancer_value:
        parts = enhancer_value.split(":", 1)
        backend = parts[0]
        model = parts[1] if len(parts) > 1 else None
        return (backend, model)

    # Legacy format without model
    backend = SPEECH_ENHANCER_MAP.get(enhancer_value, enhancer_value)
    return (backend, None)

# Map GUI speech segmenter values to factory-compatible backend names
# IMPORTANT: The factory extracts version/variant from the name itself (e.g., "silero-v3.1" -> version="v3.1")
# DO NOT strip version/variant suffixes - pass them through so the factory can process them correctly
# This map is primarily for:
#   1. Handling empty string default
#   2. Normalizing legacy/alias names
#   3. Validation via .get() fallback
SPEECH_SEGMENTER_MAP = {
    "": "silero",           # Empty string -> default silero (factory defaults to v4.0)
    "silero": "silero",     # Base silero -> factory defaults to v4.0
    "silero-v4.0": "silero-v4.0",   # Preserve version for factory extraction
    "silero-v3.1": "silero-v3.1",   # Preserve version for factory extraction
    "nemo": "nemo-lite",    # Base nemo -> default to nemo-lite variant
    "nemo-lite": "nemo-lite",       # Preserve variant for factory
    "nemo-diarization": "nemo-diarization",  # Preserve variant for factory
    "whisper-vad": "whisper-vad",   # Preserve for factory variant extraction
    "whisper-vad-tiny": "whisper-vad-tiny",
    "whisper-vad-base": "whisper-vad-base",
    "whisper-vad-small": "whisper-vad-small",
    "whisper-vad-medium": "whisper-vad-medium",
    "ten": "ten",
    "silero-v6.2": "silero-v6.2",
    "firered-vad": "firered-vad",  # v1.9.0; installed by default since v1.9.2
    "none": "none",
}


def _apply_gui_overrides(
    resolved_config: Dict[str, Any],
    pass_config: Dict[str, Any],
    pass_number: int,
) -> None:
    """
    Apply GUI-specified overrides to resolved config for legacy pipelines.

    This function handles the new GUI fields (model, scene_detector, speech_segmenter)
    that are passed at the top level of pass_config, not in the 'params' dict.

    Args:
        resolved_config: The resolved configuration from resolve_legacy_pipeline()
        pass_config: Pass configuration from GUI/CLI with new override fields
        pass_number: Pass number (1 or 2) for logging
    """
    # Override model name if specified
    if pass_config.get("model"):
        model_name = pass_config["model"]
        if "model" in resolved_config:
            resolved_config["model"]["model_name"] = model_name
            logger.debug("Pass %s: Override model_name = %s", pass_number, model_name)

    # Override scene detection method if specified
    scene_detector = pass_config.get("scene_detector")
    if scene_detector:
        if "features" not in resolved_config:
            resolved_config["features"] = {}

        if scene_detector == "none":
            # Route through NullSceneDetector — the "method" key is what
            # SceneDetectorFactory.safe_create_from_legacy_kwargs() pops to select
            # the backend.  Without it, the factory defaults to "auditok".
            resolved_config["features"]["scene_detection"] = {"method": "none"}
            if "workflow" in resolved_config and "features" in resolved_config["workflow"]:
                resolved_config["workflow"]["features"]["scene_detection"] = False
            logger.debug("Pass %s: Disabled scene detection", pass_number)
        else:
            # Set scene detection method (auditok or silero)
            if "scene_detection" not in resolved_config["features"]:
                resolved_config["features"]["scene_detection"] = {}
            if resolved_config["features"]["scene_detection"] is None:
                resolved_config["features"]["scene_detection"] = {}
            resolved_config["features"]["scene_detection"]["method"] = scene_detector
            logger.debug("Pass %s: Override scene_detector = %s", pass_number, scene_detector)

    # Override speech segmenter if specified
    # Note: ASR modules read from params["speech_segmenter"]["backend"], not params["vad"]["backend"]
    speech_segmenter = pass_config.get("speech_segmenter")
    # v1.9.0 fix (code-review): CLI ensemble (--passN-pipeline balanced with no
    # --passN-speech-segmenter) previously skipped this whole block, leaving the
    # resolver's external-whisperseg default — while `--mode balanced` and the
    # GUI (which always sends an explicit segmenter) both default to
    # faster-whisper's NATIVE VAD since the v1.9.0 throughput retune, and
    # apply_balanced_vad_defaults below keyed off the wrong backend. Default it
    # here so the same mode+sensitivity resolves identically at all three entry
    # points. An explicit --passN-speech-segmenter still wins.
    if pass_config.get("pipeline") == "balanced":
        # v1.9.2 (S2/S9): a balanced pass has NO external speech segmenter. It runs
        # faster-whisper's built-in VAD, and the user's choice is which Silero build
        # that VAD uses (vad_version, below). main.py rejects an external segmenter
        # for a balanced pass at parse time; this normalisation is what makes the
        # behaviour true at the point it derives from, including for a stale saved
        # preset or a hand-written pass_config that never went through argparse.
        if speech_segmenter and speech_segmenter != BALANCED_DEFAULT_SEGMENTER:
            logger.warning(
                "Pass %s: speech segmenter '%s' is not available on the balanced "
                "pipeline since v1.9.2 -- using faster-whisper's built-in VAD. "
                "Select the Silero build with the VAD version option.",
                pass_number, speech_segmenter,
            )
        speech_segmenter = BALANCED_DEFAULT_SEGMENTER
        logger.debug(
            "Pass %s: balanced pipeline uses %s (built-in VAD)",
            pass_number, speech_segmenter,
        )
    elif effective_segmenter_for_pass(pass_config.get("pipeline"), speech_segmenter) \
            != speech_segmenter:
        # Owner, 2026-09-12: a fidelity pass defaults to FireRedVAD.
        # Without this the block below was skipped entirely, resolve_legacy_pipeline
        # leaves params["speech_segmenter"] unset, and WhisperProASR's own fallback
        # decided the backend -- so an ensemble fidelity pass and `--mode fidelity`
        # resolved to different segmenters. Setting it here also means the pass gets
        # its per-sensitivity preset resolved below, which the fallback path never
        # did. An explicit --passN-speech-segmenter still wins.
        #
        # The rule itself lives in config/segmenter_presets.effective_segmenter_for_pass
        # so main.py's start-up model check cannot disagree with what runs here.
        speech_segmenter = effective_segmenter_for_pass(
            pass_config.get("pipeline"), speech_segmenter
        )
        logger.debug(
            "Pass %s: fidelity pipeline uses %s (no segmenter specified)",
            pass_number, speech_segmenter,
        )

    if speech_segmenter is not None:  # Allow empty string for default
        segmenter_backend = SPEECH_SEGMENTER_MAP.get(speech_segmenter, speech_segmenter)

        # Ensure params structure exists
        if "params" not in resolved_config:
            resolved_config["params"] = {}
        if "speech_segmenter" not in resolved_config["params"]:
            resolved_config["params"]["speech_segmenter"] = {}

        if segmenter_backend == "none":
            # Disable speech segmentation
            resolved_config["params"]["speech_segmenter"]["backend"] = "none"
            if "workflow" in resolved_config:
                resolved_config["workflow"]["vad"] = "none"
            logger.debug("Pass %s: Disabled speech segmentation (backend = none)", pass_number)
        else:
            # Resolve sensitivity preset for this backend from YAML config.
            # Uses the same resolution as Qwen pipeline: YAML spec → sensitivity preset → user overrides.
            # resolve_qwen_sensitivity() returns only SEGMENTER_PARAMS keys, filtered and safe.
            sensitivity = pass_config.get("sensitivity", "balanced")
            segmenter_params = resolve_qwen_sensitivity(
                segmenter_backend, sensitivity, None
            )
            # Set backend name + all resolved sensitivity params
            resolved_config["params"]["speech_segmenter"] = {
                "backend": segmenter_backend,
                **segmenter_params,
            }
            if "workflow" in resolved_config:
                resolved_config["workflow"]["vad"] = segmenter_backend
            logger.debug(
                "Pass %s: Override speech_segmenter = %s, resolved %d sensitivity params (%s)",
                pass_number, segmenter_backend, len(segmenter_params), sensitivity,
            )

    # v1.9.0: apply the SHARED balanced VAD defaults so the ensemble path matches
    # the single-pass path — native faster_whisper_vad preset (scale-correct 0.40,
    # not the silero 0.28 scale), or Test-D fine-grained grouping for an external
    # segmenter on the balanced pipeline. Runs AFTER the segmenter backend is set
    # above and BEFORE the explicit vad_threshold / speech_pad_ms overrides below
    # (and apply_custom_params later), all of which still win.
    apply_balanced_vad_defaults(
        resolved_config,
        sensitivity=pass_config.get("sensitivity", "balanced"),
        is_balanced=(pass_config.get("pipeline") == "balanced"),
    )

    # v1.9.2 (S6-S8): which Silero build the built-in VAD runs for this pass.
    # apply_balanced_vad_defaults above already put the preset's version
    # (DEFAULT_VAD_VERSION, 4.0 since 2026-09-12) into
    # params["vad"]; an explicit --passN-vad-version / GUI choice wins. Runs after
    # that call for exactly that reason. FasterWhisperProASR reads it and installs
    # the adapter inside the process that hosts the model.
    vad_version = pass_config.get("vad_version")
    if vad_version and pass_config.get("pipeline") == "balanced":
        # Balanced ONLY. For any other pipeline params["vad"] is the external Silero
        # segmenter's parameter block, which is merged into that segmenter's
        # constructor config (whisper_pro_asr.py) -- and SileroSpeechSegmenter has a
        # constructor parameter of its own literally called `version`. Writing a
        # built-in-VAD key into a shared block is how that kind of collision starts.
        resolved_config.setdefault("params", {}).setdefault("vad", {})["version"] = vad_version
        logger.debug("Pass %s: Override vad_version = Silero v%s", pass_number, vad_version)

    # Override speech enhancer if specified
    speech_enhancer = pass_config.get("speech_enhancer")
    if speech_enhancer is not None:  # Allow empty string for default
        enhancer_backend, enhancer_model = _parse_speech_enhancer(speech_enhancer)

        # Ensure params structure exists
        if "params" not in resolved_config:
            resolved_config["params"] = {}
        if "speech_enhancer" not in resolved_config["params"]:
            resolved_config["params"]["speech_enhancer"] = {}

        if enhancer_backend == "none":
            # Disable speech enhancement
            resolved_config["params"]["speech_enhancer"]["backend"] = "none"
            logger.debug("Pass %s: Disabled speech enhancement (backend = none)", pass_number)
        else:
            # Set speech enhancer backend and model
            resolved_config["params"]["speech_enhancer"]["backend"] = enhancer_backend
            if enhancer_model:
                resolved_config["params"]["speech_enhancer"]["model"] = enhancer_model
            logger.debug("Pass %s: Override speech_enhancer = %s, model = %s", pass_number, enhancer_backend, enhancer_model)

    # Override VAD threshold if specified
    vad_threshold = pass_config.get("vad_threshold")
    if vad_threshold is not None:
        vad_threshold = max(0.0, min(1.0, float(vad_threshold)))
        if "params" not in resolved_config:
            resolved_config["params"] = {}
        if "vad" not in resolved_config["params"]:
            resolved_config["params"]["vad"] = {}
        resolved_config["params"]["vad"]["threshold"] = vad_threshold
        if "speech_segmenter" not in resolved_config["params"]:
            resolved_config["params"]["speech_segmenter"] = {}
        resolved_config["params"]["speech_segmenter"]["threshold"] = vad_threshold
        logger.debug("Pass %s: Override vad_threshold = %s", pass_number, vad_threshold)

    # Override speech padding if specified
    speech_pad_ms = pass_config.get("speech_pad_ms")
    if speech_pad_ms is not None:
        speech_pad_ms = max(0, int(speech_pad_ms))
        if "params" not in resolved_config:
            resolved_config["params"] = {}
        if "vad" not in resolved_config["params"]:
            resolved_config["params"]["vad"] = {}
        resolved_config["params"]["vad"]["speech_pad_ms"] = speech_pad_ms
        if "speech_segmenter" not in resolved_config["params"]:
            resolved_config["params"]["speech_segmenter"] = {}
        resolved_config["params"]["speech_segmenter"]["speech_pad_ms"] = speech_pad_ms
        # Same check as main.py: the factory silently drops speech_pad_ms for a
        # backend whose schema has no such key (firered-vad, ten), so a pass that
        # carries the GUI's "Speech pad" value must say when it will not be used.
        _seg_backend = (resolved_config["params"].get("speech_segmenter") or {}).get("backend")
        if segmenter_accepts(_seg_backend, "speech_pad_ms"):
            logger.debug("Pass %s: Override speech_pad_ms = %s", pass_number, speech_pad_ms)
        else:
            logger.warning(
                "Pass %s: the speech pad of %dms is ignored -- the '%s' speech "
                "segmenter has no speech-pad setting. It pads the start and end of "
                "each segment separately, at the values this pass's sensitivity chose.",
                pass_number, speech_pad_ms, _seg_backend,
            )

    # C11 (owner): ONE INFO line per pass naming the VAD that will run. Same reason as
    # main.py -- the recognizer is rebuilt on every model refresh, so the line belongs at
    # the entry point, not in the recognizer's constructor. Last in this function, so it
    # reports the values after every override above.
    if (resolved_config.get("params", {}).get("speech_segmenter") or {}).get("backend") == "faster-whisper":
        _v = resolved_config.get("params", {}).get("vad") or {}
        _thr = _v.get("threshold")
        logger.info(
            "Pass %s VAD: Silero v%s, threshold %s",
            pass_number,
            _v.get("version", DEFAULT_VAD_VERSION),
            f"{_thr:.2f}" if isinstance(_thr, (int, float)) else "default",
        )

