#!/usr/bin/env python3
"""
Dedicated Qwen3-ASR Pipeline for WhisperJAV.

A single-purpose pipeline for Qwen3-ASR transcription following the
"redundancy over reuse" principle. No backend switching, no conditionals
for other ASR types.

9-Phase Flow:
    1. Audio Extraction (48kHz)
    2. Scene Detection (default: semantic, safe chunking 12-48s)
    3. Speech Enhancement (optional, VRAM Block 1)
    4. Speech Segmentation / VAD (default: Silero v6.2)
    5. ASR Transcription (VRAM Block 2, DecoupledSubtitlePipeline)
    6. Scene SRT Generation (micro-subs)
    7. SRT Stitching
    8. Sanitisation (skipped — no Qwen-specific sanitizer)
    9. Analytics

Since Phase 4 (Strangulation), only the assembly mode code path exists.
Legacy mode names (context_aware, vad_slicing) map to assembly with
appropriate framer overrides.

See: docs/architecture/ADR-004-dedicated-qwen-pipeline.md
See: docs/architecture/QWEN-PIPELINE-REFERENCE.md
"""

import json
import os
import shutil
import time
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import stable_whisper

from whisperjav.modules.audio_extraction import AudioExtractor
from whisperjav.config.anime_whisper_vad import anime_leading_silence_default
from whisperjav.modules.audio_integrity import apply_to_run as apply_audio_integrity
from whisperjav.modules.analytics import report as report_audio_analytics
from whisperjav.modules.speech_enhancement import (
    create_enhancer_direct,
    enhance_scenes,
    get_extraction_sample_rate,
    is_passthrough_backend,
    resample_scenes,
)
from whisperjav.modules.srt_postprocessing import normalize_language_code
from whisperjav.modules.srt_stitching import SRTStitcher
from whisperjav.modules.subtitle_pipeline.types import TimestampMode
from whisperjav.pipelines.base_pipeline import BasePipeline
from whisperjav.utils.device_detector import pass_device
from whisperjav.utils.logger import logger
from whisperjav.utils.output_naming import transcription_name

# Lazy imports to avoid loading heavy modules until needed:
#   - SceneDetectorFactory (from whisperjav.modules.scene_detection_backends)
#   - SpeechSegmenterFactory (from whisperjav.modules.speech_segmentation)
#   - DecoupledSubtitlePipeline (from whisperjav.modules.subtitle_pipeline.orchestrator)

# --save-metadata (1.10.4, ChronosJAV Ensemble passes; owner W841-W843; design
# docs/plans/design/2026-11-29-chronosjav-metadata-output-design.md). The warning is the owner's text (W834 decision 3),
# the same as crispasr_pipeline.METADATA_WARNING (tests/test_chronosjav_metadata_output.py checks it); kept here so it
# is printed even when that module cannot be imported.
_METADATA_WARNING = "Could not save metadata to {filename}: {reason}. Subtitle output is unaffected."
# anime-whisper's Whisper processor reads this much audio at most (transformers WhisperFeatureExtractor: chunk_length
# 30, truncation on by default).
ANIME_WHISPER_WINDOW_S = 30.0
_METADATA_UNAVAILABLE = (
    "the user's typed pass settings (pass_settings.pass_config holds them after main.py filled its defaults)",
    "speech segment confidences (the framer keeps each segment's start and end only)",
    "what the ASR model's library does inside a call, beyond speech_segmentation.model_input",
)
# Outside the MVP (owner W841; W843 D1, D2, D4).
_METADATA_NOT_RECORDED = (
    "the clean-up's (Phase 8) results, beyond the counts the existing record already holds",
    "the aligner's and the timing model's output",
    "Phase 4's speech segmenter run: its speech segments can shape subtitle times after the model, but are not "
    "what the model is given",
    "a step-down retry's VAD groups: a scene marked stepdown_retried took its subtitles from a second framing",
    "VAD groups given to the model again one by one after a failed batch call (then with the full token limit)",
)


class InputMode(Enum):
    """
    Audio input mode for Qwen3-ASR pipeline.

    Since Phase 4 (strangulation), only ASSEMBLY is the active code path.
    CONTEXT_AWARE and VAD_SLICING are retained as enum values for backward
    compatibility — they are mapped to ASSEMBLY with appropriate framer
    overrides in QwenPipeline.__init__.

    Modes:
        ASSEMBLY: The sole active mode. Decoupled text generation + forced
            alignment via DecoupledSubtitlePipeline orchestrator.
        CONTEXT_AWARE: Deprecated. Maps to ASSEMBLY + full-scene framer.
        VAD_SLICING: Deprecated. Maps to ASSEMBLY + vad-grouped framer.
    """
    ASSEMBLY = "assembly"
    CONTEXT_AWARE = "context_aware"
    VAD_SLICING = "vad_slicing"


class QwenPipeline(BasePipeline):
    """
    Dedicated pipeline for Qwen3-ASR transcription.

    Orchestrates the 9-phase flow using existing modules.
    Follows the "redundancy over reuse" principle — no backend switching.
    """

    def __init__(
        self,
        # Standard pipeline params (passed to BasePipeline)
        output_dir: str = "./output",
        temp_dir: str = "./temp",
        keep_temp_files: bool = False,
        progress_display=None,

        # === Input Mode Configuration ===
        # Controls audio input strategy for Qwen3-ASR (LALM)
        qwen_input_mode: str = "assembly",  # "assembly" (default), "context_aware", or "vad_slicing"
        qwen_safe_chunking: bool = True,  # Enforce 12-48s scene boundaries for ForcedAligner
        scene_min_duration: Optional[float] = None,  # Override min scene duration (default: 12s)
        scene_max_duration: Optional[float] = None,  # Override max scene duration (default: 48s)
        scene_clustering_threshold: Optional[float] = None,  # v1.9.2: semantic clustering distance (None = the engine default, 22 since O1)

        # Temporal framing for assembly mode (GAP-5)
        qwen_framer: str = "vad-grouped",  # "vad-grouped", "full-scene", "srt-source"
        framer_srt_path: Optional[str] = None,  # SRT file path (for srt-source framer)

        # Scene detection (Phase 2)
        # Default to "semantic" - it has true MERGE logic to guarantee
        # min_duration is met (unlike auditok/silero which only filter)
        scene_detector: str = "semantic",

        # Speech enhancement (Phase 3)
        speech_enhancer: str = "none",
        speech_enhancer_model: Optional[str] = None,
        enhance_for_vad: bool = False,  # Dual-track: enhanced audio for VAD, original for ASR

        # Speech segmentation / VAD (Phase 4)
        # v1.8.13: default flipped silero-v6.2 -> whisperseg (system-wide default flip).
        speech_segmenter: str = "whisperseg",
        segmenter_max_group_duration: float = 3.0,  # v1.9.0 JAV retune (300/3.0 grouping, owner Option B). CLI: --qwen-max-group-duration
        segmenter_chunk_threshold: float = 0.3,  # v1.9.0 JAV retune: group only if gap < 0.3s/300ms
        segmenter_start_pad_ms: int = 100,  # v1.9.0 asymmetric pad before speech onset
        segmenter_end_pad_ms: int = 100,    # v1.9.0 JAV retune: symmetric 100/100 (owner-validated end pad)
        segmenter_config: Optional[Dict[str, Any]] = None,  # GUI/CLI custom segmenter params

        # Qwen ASR (Phase 5)
        model_id: str = "Qwen/Qwen3-ASR-1.7B",
        device: str = "auto",
        dtype: str = "auto",
        batch_size: int = 1,
        max_new_tokens: int = 4096,
        language: str = "Japanese",
        timestamps: str = "word",
        # 1.10.0 (item 12, C1): a CrispASR aligner short name (manifest.ALIGNER_MODELS; wav2vec2-ja the
        # default) or a PyTorch model ID (Qwen/Qwen3-ForcedAligner-0.6B). aligner_backend None follows
        # from the value ("crispasr" / "qwen3"); "none" loads no aligner.
        aligner_id: str = "wav2vec2-ja",
        aligner_backend: Optional[str] = None,
        # Whisper small through CrispASR, step 8 of the orchestrator (1.10.0, item 12, C3); "none" = off.
        # The run's value always comes from the caller: main.py and ensemble/pass_worker.py pass it (since 1.10.1
        # "none" for Qwen3-ASR and anime-whisper, owner W498 D1). This constructor default is read by no caller;
        # it stays at 1.10.0's value, with which tests/test_cohere_generator.py builds the pipeline directly.
        timing_model: str = "whisper-small",
        context: str = "",
        context_file: Optional[str] = None,
        attn_implementation: str = "auto",

        # Timestamp resolution (bridges Phase 4 VAD and Phase 5 ASR)
        # 1.10.0 (item 12, design note 2026-10-28 section 7, owner W254 Q6): aligner_vad_fallback — the 230 MB
        # CrispASR aligner times the text; a VAD group it cannot align keeps its VAD times. The run's value always
        # comes from the caller: main.py and ensemble/pass_worker.py pass it (since 1.10.1 vad_only for Qwen3-ASR
        # and anime-whisper, owner W498 D1: no aligner, no timing model). This constructor default is read by no
        # caller; it stays at 1.10.0's value, with which tests/test_cohere_generator.py builds the pipeline
        # directly. vad_only loads no aligner.
        timestamp_mode: str = "aligner_vad_fallback",

        # Japanese post-processing — DISABLED for Qwen3 (C2 fix, ADR-006).
        # Qwen3 uses AssemblyTextCleaner, not the Whisper-era JapanesePostProcessor.
        # Parameter kept for backward compatibility; value is always overridden to False.
        japanese_postprocess: bool = False,
        postprocess_preset: str = "high_moan",

        # Subtitle regrouping (Step 9 — reconstruction)
        regroup_mode: str = "off",  # "standard", "sentence_only", "off"

        # Assembly text cleaner (Step 4 of assembly mode)
        assembly_cleaner: bool = True,  # Enable/disable pre-alignment text cleaning

        # v1.9.0: Phase-8 nonverbal single-token line filter (all Qwen backends).
        # Drops lone ASR-artifact lines ("あ。", "は。", "え。", "切。" ...) that the
        # sensitive VAD/decoding captures. Whole-line exact match — safe. CLI:
        # --qwen-drop-nonverbal-lines / --no-qwen-drop-nonverbal-lines.
        drop_nonverbal_lines: bool = True,
        anime_leading_silence_ms: Optional[int] = None,  # None: 200 ms, 0 with Silero

        # v1.9.0: Phase-8 scene-overlap timestamp resolver. Semantic scene
        # detection extracts scenes with a ±0.35s buffer (~0.7s overlap between
        # adjacent scenes), which surfaces as overlapping / nested-duplicate
        # subtitle timestamps at scene boundaries after stitching. This resolver
        # drops nested-duplicate fragments and clips partial overlaps. No-op when
        # scenes don't overlap. Default on for all qwen backends.
        resolve_scene_overlaps: bool = True,

        # Adaptive Step-Down: off by default since 1.10.0 (owner W266 1). A collapsed scene
        # under aligner_vad_fallback takes the aligner-free times instead of a retry.
        stepdown_enabled: bool = False,
        stepdown_initial_group: float = 6.0,
        stepdown_fallback_group: float = 6.0,

        # Generation safety controls
        repetition_penalty: float = 1.1,              # Pipeline default: conservative penalty for JAV
        max_tokens_per_audio_second: float = 20.0,    # Pipeline default: dynamic scaling enabled

        # Generator backend selection (v1.8.6+)
        # "qwen3" (default) uses Qwen3-ASR text-only mode.
        # "anime-whisper" uses litagin/anime-whisper (HF Whisper fine-tune).
        generator_backend: str = "qwen3",

        # Output
        subs_language: str = "native",

        # --save-metadata (1.10.4, ChronosJAV Ensemble passes; owner W841-W843): write this file's metadata record
        # beside its subtitle file (ensemble/pass_worker.py passes both; main.py's single pass does not, W842 INPUT1).
        metadata_output: bool = False,
        run_id: Optional[str] = None,

        **kwargs,
    ):
        """Initialize QwenPipeline with Qwen-specific configuration."""
        # --save-metadata: the arguments as received, a shallow copy taken before anything changes them (the params
        # dump, design section 5). Read only by the metadata record.
        _arguments = {k: v for k, v in locals().items() if k not in ("self", "kwargs", "__class__")}
        _arguments.update(kwargs)
        super().__init__(
            output_dir=output_dir,
            temp_dir=temp_dir,
            keep_temp_files=keep_temp_files,
            **kwargs,
        )

        # Progress display
        self.progress_display = progress_display

        # --save-metadata. The pass worker sets the two below for any pipeline with metadata_output (its language
        # code, which the side-file move matches, and the pass settings; pass_worker.py, before process()).
        self.metadata_output = bool(metadata_output)
        self.run_id = run_id
        self.metadata_language_code: Optional[str] = None
        self.metadata_pass_config: Optional[Dict[str, Any]] = None
        self._metadata_arguments: Optional[Dict[str, Any]] = _arguments if self.metadata_output else None
        self._framer_kwargs: Dict[str, Any] = {}

        # === Input Mode Configuration ===
        # Parse input mode — legacy modes are mapped to assembly configs
        try:
            self.input_mode = InputMode(qwen_input_mode)
        except ValueError:
            logger.warning(
                "Unknown qwen_input_mode '%s', defaulting to 'assembly'",
                qwen_input_mode,
            )
            self.input_mode = InputMode.ASSEMBLY

        # Legacy mode mapping: both coupled modes → assembly with appropriate framer
        if self.input_mode == InputMode.CONTEXT_AWARE:
            logger.warning(
                "input_mode='context_aware' is deprecated and now maps to "
                "assembly mode with full-scene framer. "
                "Use --qwen-framer full-scene instead."
            )
            self.input_mode = InputMode.ASSEMBLY
            qwen_framer = "full-scene"  # Override framer to match legacy behavior
        elif self.input_mode == InputMode.VAD_SLICING:
            logger.warning(
                "input_mode='vad_slicing' is deprecated and now maps to "
                "assembly mode with vad-grouped framer. "
                "Use --qwen-framer vad-grouped instead."
            )
            self.input_mode = InputMode.ASSEMBLY
            qwen_framer = "vad-grouped"  # Override framer to match legacy behavior

        # Safe chunking: when True, enforces scene boundaries to stay
        # within ForcedAligner's 180s architectural limit
        self.safe_chunking = qwen_safe_chunking
        self.scene_min_override = scene_min_duration  # None = use default (12s)
        self.scene_max_override = scene_max_duration  # None = use default (48s)
        self.scene_clustering_threshold = scene_clustering_threshold  # None = the engine default (22 since O1)

        # Temporal framing for assembly mode (GAP-5)
        self.framer_backend = qwen_framer
        self.framer_srt_path = framer_srt_path

        # Scene detection config
        self.scene_method = scene_detector

        # Speech enhancement config
        self.enhancer_backend = speech_enhancer
        self.enhancer_model = speech_enhancer_model
        self._enhance_for_vad = enhance_for_vad

        # Speech segmentation config
        self.segmenter_backend = speech_segmenter
        self.segmenter_max_group_duration = segmenter_max_group_duration
        self.segmenter_chunk_threshold = segmenter_chunk_threshold
        self.segmenter_start_pad_ms = segmenter_start_pad_ms
        self.segmenter_end_pad_ms = segmenter_end_pad_ms
        self.segmenter_config = segmenter_config or {}

        # Adaptive Step-Down config
        self.stepdown_enabled = stepdown_enabled
        self.stepdown_initial_group = stepdown_initial_group
        self.stepdown_fallback_group = stepdown_fallback_group

        # Timestamp resolution mode
        try:
            self.timestamp_mode = TimestampMode(timestamp_mode)
        except ValueError:
            logger.warning(
                "Unknown timestamp_mode '%s', defaulting to 'aligner_vad_fallback'",
                timestamp_mode,
            )
            self.timestamp_mode = TimestampMode.ALIGNER_WITH_VAD_FALLBACK

        # Deprecation warning: japanese_postprocess is always False for Qwen3
        if japanese_postprocess:
            logger.warning(
                "japanese_postprocess=True has no effect for QwenPipeline. "
                "Qwen3-ASR uses AssemblyTextCleaner, not JapanesePostProcessor. "
                "This parameter is deprecated and will be removed in a future version."
            )

        # Subtitle regrouping mode (O1)
        from whisperjav.modules.subtitle_pipeline.types import RegroupMode
        try:
            self.regroup_mode = RegroupMode(regroup_mode)
        except ValueError:
            logger.warning(
                "Unknown regroup_mode '%s', defaulting to 'off'",
                regroup_mode,
            )
            self.regroup_mode = RegroupMode.OFF

        # Assembly text cleaner toggle (for --qwen-assembly-cleaner on|off)
        self.assembly_cleaner_enabled = assembly_cleaner

        # v1.9.0: Phase-8 nonverbal single-token line filter toggle.
        self.drop_nonverbal_lines = drop_nonverbal_lines
        # v1.9.4: silence before every anime-whisper window (0 = off); see config/anime_whisper_vad.py.
        # Not set by the user: 200 ms, or 0 with Silero (owner, 2026-10-09).
        if anime_leading_silence_ms is None:
            anime_leading_silence_ms = anime_leading_silence_default(speech_segmenter)
        self.anime_leading_silence_ms = max(0, int(anime_leading_silence_ms or 0))

        # v1.9.0: Phase-8 scene-overlap timestamp resolver toggle.
        self.resolve_scene_overlaps = resolve_scene_overlaps

        # Generator backend selection (v1.8.6+)
        self.generator_backend = generator_backend

        # anime-whisper preset: passthrough cleaner. Until 1.10.0 it was also forced
        # to vad_only with step-down off (43f60d1: skip the ~1 GB ForcedAligner; no
        # aligner, no collapse). Neither reason holds for the 230 MB CrispASR aligner,
        # so anime-whisper now takes the same timing as Qwen3-ASR (design note
        # 2026-10-28 section 7, owner W254 Q6).
        #
        # v1.8.13 (post-acceptance test): segmenter_backend is NO LONGER
        # overridden here. Earlier versions hard-stamped "ten" (or after
        # commit 3dbcd00, "whisperseg") regardless of caller choice. This
        # silently broke explicit-choice cases (e.g., user A/B-testing
        # ten vs whisperseg in pass1 vs pass2 — both ran the override).
        # The system-wide default chain (main.py + pass_worker.py) ensures
        # that anime-whisper takes whisperseg by default when the user
        # doesn't pass an explicit segmenter, so removing this override
        # preserves the default behavior while honoring explicit choices.
        # The anime-whisper cleaner preset remains because it is tightly coupled
        # to the anime-whisper generator's expectations.
        #
        # v1.9.0: the chunk_threshold/max_group override that used to live here
        # (0.5/5.0) was REMOVED. It unconditionally clobbered the constructor
        # kwarg AFTER lines 232-233 assigned it, silently defeating the GUI
        # "Frame Gap"/"Max Group" sliders, the --qwen-chunk-threshold/
        # --qwen-max-group-duration CLI flags, and the ensemble anime-branch
        # default — anime-whisper always grouped at 0.5/5.0 regardless of input.
        # Those two values now flow purely from the constructor kwargs (default
        # 0.3/3.0, lines 119-120), so upstream config finally takes effect.
        # Cohere keeps its override below (its standalone path has no CLI branch
        # to supply the value, and the owner scoped this retune to qwen3+anime).
        if generator_backend == "anime-whisper":
            self.assembly_cleaner_enabled = False
        elif generator_backend == "cohere":
            # Cohere has no native timestamps (HF discussion #19): the aligner times
            # its text, as for every ChronosJAV model since 1.10.0 (aligner_vad_fallback
            # is the default). User can disable via Customize Parameters → aligner=none,
            # which also flips timestamp_mode and stepdown atomically (triple-flip);
            # that vad_only is honoured here.
            self.assembly_cleaner_enabled = False  # D3: passthrough cleaner
            self.segmenter_chunk_threshold = 1.0    # Cohere prefers fewer cuts
            self.segmenter_max_group_duration = 6.0

        # Qwen ASR config (stored as dict for deferred construction)
        self._asr_config = {
            "model_id": model_id,
            "device": device,
            "dtype": dtype,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "language": language,
            "timestamps": timestamps,
            "use_aligner": timestamps == "word",
            "aligner_id": aligner_id,
            "aligner_backend": self._aligner_backend_for(aligner_backend, aligner_id),
            "timing_model": timing_model or "none",
            "context": self._resolve_context(context, context_file),
            "attn_implementation": attn_implementation,
            "japanese_postprocess": False,  # C2 fix: Qwen3 uses AssemblyTextCleaner, not JapanesePostProcessor
            "postprocess_preset": postprocess_preset,
            "repetition_penalty": repetition_penalty,
            "max_tokens_per_audio_second": max_tokens_per_audio_second,
        }
        self.model_id = model_id

        # Output config
        self.subs_language = subs_language
        self.lang_code = normalize_language_code(language or "ja")
        # The raw copy (requirement R-RAW, owner W334 D1, W514 6): the joined subtitles before Phase 8, kept in
        # raw_subs/ as the GGUF pipelines keep theirs. An Ensemble pass points both at its own output folder and
        # names the pass (ensemble/pass_worker.py: _configure_trace).
        self.raw_subs_dir: Optional[str] = None
        self.pass_tag: Optional[str] = None

        # Shared modules (lightweight, safe to create in __init__)
        # v1.8.5+: Extract at 16kHz when enhancer is "none", 48kHz for real enhancers
        extraction_sr = get_extraction_sample_rate(self.enhancer_backend)
        self.audio_extractor = AudioExtractor(sample_rate=extraction_sr)
        self.stitcher = SRTStitcher()

        # Decoupled Subtitle Pipeline (ADR-006) — always constructed
        # Components are lightweight — no model loading until process() time
        self._subtitle_pipeline = self._build_subtitle_pipeline()
        if self.metadata_output:
            self._subtitle_pipeline.keep_framing = True  # --save-metadata only (orchestrator.framing_entry)

        logger.debug(
            "Initialized (model=%s, input_mode=%s, safe_chunking=%s, "
            "scene=%s, enhancer=%s, segmenter=%s, timestamps=%s)",
            model_id, self.input_mode.value, self.safe_chunking,
            scene_detector, speech_enhancer, speech_segmenter, self.timestamp_mode.value,
        )

    def cleanup(self):
        """Release pipeline resources including the subtitle pipeline orchestrator."""
        # Clean up DecoupledSubtitlePipeline components
        if self._subtitle_pipeline is not None:
            try:
                self._subtitle_pipeline.cleanup()
            except Exception as e:
                logger.warning("Subtitle pipeline cleanup failed (non-fatal): %s", e)
            self._subtitle_pipeline = None

        # Delegate to base class (handles scene_detector, enhancer, asr, CUDA)
        super().cleanup()

    def get_mode_name(self) -> str:
        return "qwen"

    @staticmethod
    def _aligner_backend_for(aligner_backend: Optional[str], aligner_id: Optional[str]) -> str:
        """Which aligner backend runs (config/chronosjav_timing.py aligner_backend_for, the one rule since 1.10.2)."""
        from whisperjav.config.chronosjav_timing import aligner_backend_for
        return aligner_backend_for(aligner_backend, aligner_id)

    # ------------------------------------------------------------------
    # Context resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_context(context: str, context_file: Optional[str]) -> str:
        """Resolve context from inline string and/or file path."""
        parts = []
        if context:
            parts.append(context)
        if context_file:
            try:
                file_content = Path(context_file).read_text(encoding="utf-8").strip()
                if file_content:
                    parts.append(file_content)
                    logger.info(f"Loaded context from file: {context_file} ({len(file_content)} chars)")
            except Exception as e:
                logger.warning(f"Failed to load context file '{context_file}': {e}")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # Decoupled Subtitle Pipeline construction (ADR-006)
    # ------------------------------------------------------------------

    def _build_subtitle_pipeline(self):
        """
        Construct the DecoupledSubtitlePipeline for assembly mode.

        Components are lightweight wrappers — no models are loaded until
        the orchestrator calls load() during process_scenes().  This is
        safe to call in __init__().
        """
        from whisperjav.modules.assembly_text_cleaner import AssemblyCleanerConfig
        from whisperjav.modules.subtitle_pipeline.aligners.factory import TextAlignerFactory
        from whisperjav.modules.subtitle_pipeline.cleaners.factory import TextCleanerFactory
        from whisperjav.modules.subtitle_pipeline.framers.factory import TemporalFramerFactory
        from whisperjav.modules.subtitle_pipeline.generators.factory import TextGeneratorFactory
        from whisperjav.modules.subtitle_pipeline.orchestrator import DecoupledSubtitlePipeline, line_filter_test
        from whisperjav.modules.subtitle_pipeline.types import HardeningConfig, StepDownConfig

        cfg = self._asr_config

        # TemporalFramer: selected by --qwen-framer (default: full-scene)
        framer_kwargs = {}
        if self.framer_backend == "vad-grouped":
            _framer_segmenter_config = dict(self.segmenter_config or {})
            # v1.9.0: under VAD_ONLY the framer's OWN segmenter (built inside
            # VadGroupedFramer._ensure_segmenter) produces the binding subtitle
            # boundaries, and it reads padding from segmenter_config only. The
            # pipeline's start/end pad SCALARS are injected into the Phase-4 segmenter
            # (process(), Phase 4) but do NOT reach the framer segmenter — so without
            # this forward, the per-sensitivity Start/End Pad would silently use the
            # backend's speech_pad_ms fallback instead of the tuned values.
            # v1.9.0 fix (code-review): originally anime-scoped; with vad_only now
            # the DEFAULT for qwen3 too, the same forward must apply to qwen3 —
            # otherwise --qwen-vad-start-pad/--qwen-vad-end-pad and the GUI pad
            # sliders have zero effect on qwen3 subtitle timing (a silent
            # regression of the v1.8.15 100/100ms pad retune). Cohere stays
            # excluded: it runs aligner-first and was scoped out of the retune.
            if self.generator_backend in ("anime-whisper", "qwen3"):
                _framer_segmenter_config["start_pad_ms"] = self.segmenter_start_pad_ms
                _framer_segmenter_config["end_pad_ms"] = self.segmenter_end_pad_ms
            framer_kwargs = {
                "segmenter_backend": self.segmenter_backend,
                "max_group_duration_s": self.segmenter_max_group_duration,
                "chunk_threshold_s": self.segmenter_chunk_threshold,
                "segmenter_config": _framer_segmenter_config,
            }
        elif self.framer_backend == "srt-source":
            if not self.framer_srt_path:
                raise ValueError(
                    "--qwen-framer srt-source requires --qwen-framer-srt-path"
                )
            framer_kwargs = {"srt_path": self.framer_srt_path}
        elif self.framer_backend == "manual":
            raise ValueError(
                "--qwen-framer manual is only available via the Python API "
                "(requires timestamps argument)"
            )
        framer = TemporalFramerFactory.create(self.framer_backend, **framer_kwargs)
        self._framer_kwargs = {"framer": self.framer_backend, **framer_kwargs}  # read by --save-metadata only

        # TextGenerator: selected by generator_backend (v1.8.6+)
        if self.generator_backend == "anime-whisper":
            # Whisper max_target_positions=448, minus 4 special tokens = 444.
            # Do NOT forward the Qwen3 default of 4096 — it crashes Whisper.
            aw_max_tokens = min(cfg.get("max_new_tokens", 444), 444)
            generator = TextGeneratorFactory.create(
                "anime-whisper",
                model_id=cfg.get("model_id", "litagin/anime-whisper"),
                device=cfg["device"],
                dtype=cfg["dtype"],
                no_repeat_ngram_size=cfg.get("no_repeat_ngram_size", 0),
                max_new_tokens=aw_max_tokens,
                # v1.9.4 (owner, 2026-10-06): silence before every window, 200 ms by
                # default (anime-whisper only; it lowered the character error rate on
                # the reference clips, Qwen3-ASR got worse); 0 with Silero (owner,
                # 2026-10-09). Window edges and so the subtitle start/end do not move.
                # 0 turns it off (CLI, ensemble, GUI).
                leading_silence_ms=self.anime_leading_silence_ms,
            )
        elif self.generator_backend == "cohere":
            # Cohere Transcribe-03-2026 — gated HF repo, AutoModel + trust_remote_code.
            # Output is text only (no native timestamps); word-level timing comes
            # from the Qwen3 ForcedAligner downstream (D7 default).
            generator = TextGeneratorFactory.create(
                "cohere",
                model_id=cfg.get("model_id", "CohereLabs/cohere-transcribe-03-2026"),
                device=cfg["device"],
                dtype=cfg["dtype"],
                language=cfg.get("language", "ja"),
                max_new_tokens=cfg.get("max_new_tokens", 512),
            )
        else:
            # Default: Qwen3 text-only mode (existing behavior)
            generator = TextGeneratorFactory.create(
                "qwen3",
                model_id=cfg["model_id"],
                device=cfg["device"],
                dtype=cfg["dtype"],
                batch_size=cfg["batch_size"],
                max_new_tokens=cfg["max_new_tokens"],
                language=cfg["language"],
                repetition_penalty=cfg["repetition_penalty"],
                max_tokens_per_audio_second=cfg["max_tokens_per_audio_second"],
                attn_implementation=cfg["attn_implementation"],
            )

        # TextCleaner: auto-selected based on generator backend
        if self.generator_backend == "anime-whisper":
            cleaner = TextCleanerFactory.create("anime-whisper")
        elif self.generator_backend == "cohere":
            # D3: passthrough cleaner for Cohere until v1.8.14 benchmark
            # surfaces JAV-specific artifacts that warrant a dedicated cleaner.
            cleaner = TextCleanerFactory.create("passthrough")
        elif self.assembly_cleaner_enabled:
            cleaner_config = AssemblyCleanerConfig(enabled=True)
            cleaner = TextCleanerFactory.create(
                "qwen3",
                config=cleaner_config,
                language=cfg.get("language", "ja"),
            )
        else:
            cleaner = TextCleanerFactory.create("passthrough")

        # Which aligner and timing model this pass uses: ONE rule, also read by main's start-of-run check (which
        # downloads their files before any audio is read) and by --dump-params (1.10.2, owner W624 C, W626;
        # config/chronosjav_timing.py chronosjav_files). No aligner in vad_only (Branch B, aligner-free, in the
        # orchestrator's _step9_reconstruct_and_harden; no collapse, so step-down is irrelevant), with the backend
        # "none" or with timestamps other than "word"; else the CrispASR aligner (wav2vec2-ja by default) or the
        # Qwen3 ForcedAligner (PyTorch). The timing model (step 8: where speech starts in each VAD group and where a
        # new sentence starts, design note 2026-10-28 section 5) also runs without an aligner: then it moves the
        # subtitle's start only (rule T5).
        from whisperjav.config.chronosjav_timing import chronosjav_files
        files = chronosjav_files(timestamps=cfg["timestamps"], aligner_id=cfg["aligner_id"],
                                 aligner_backend=cfg["aligner_backend"], timing_model=cfg["timing_model"],
                                 timestamp_mode=self.timestamp_mode)
        aligner = None
        if files.aligner_backend == "crispasr":
            aligner = TextAlignerFactory.create(
                "crispasr",
                model=files.aligner,
                device=cfg["device"],
                language=cfg["language"] or "ja",
                temp_dir=self.temp_dir,
            )
        elif files.aligner_backend is not None:
            aligner = TextAlignerFactory.create(
                "qwen3",
                aligner_id=files.aligner,
                device=cfg["device"],
                dtype=cfg["dtype"],
                language=cfg["language"],
            )

        timer = None
        if files.timing_model:
            from whisperjav.modules.subtitle_pipeline.timers.crispasr import CrispASRTimer
            timer = CrispASRTimer(model=files.timing_model, device=cfg["device"], temp_dir=self.temp_dir)

        # Step-down retry config (uses existing Qwen pipeline params)
        # Disabled when aligner is None (no alignment = no collapse = nothing to step-down)
        stepdown_cfg = None
        if self.stepdown_enabled and aligner is not None:
            stepdown_cfg = StepDownConfig(
                enabled=True,
                fallback_max_group_s=self.stepdown_fallback_group,
            )

        return DecoupledSubtitlePipeline(
            framer=framer,
            generator=generator,
            cleaner=cleaner,
            aligner=aligner,
            hardening_config=HardeningConfig(
                timestamp_mode=self.timestamp_mode,
                regroup_mode=self.regroup_mode,
            ),
            language=cfg.get("language", "ja"),
            context=cfg.get("context", ""),
            stepdown_config=stepdown_cfg,
            timer=timer,
            # T9 (owner W296 2, W300 3): the Phase 8 line filters this run applies.
            line_filter=line_filter_test(
                ellipsis_filter=self.generator_backend == "anime-whisper",
                nonverbal_filter=self.drop_nonverbal_lines,
            ),
        )

    # ------------------------------------------------------------------
    # Main processing
    # ------------------------------------------------------------------

    SAVE_POINT_SUFFIX = ".savepoint.srt"
    SAVE_POINT_STAGE_SUFFIX = ".savepoint.json"   # {"stage": ..., "subtitles": n}, read by the Ensemble
    # Set by the Ensemble pass worker (owner W462, W463 C1): only an Ensemble pass keeps a failed pass's save-point.
    save_points = False
    # Set by the Ensemble pass worker before each file: the save-point's name, <name>.<position in the pass's list>
    # (1.10.3, D2 1b; pass_worker.save_point_name), so two inputs of one name in one pass keep their own.
    save_point_name: Optional[str] = None

    def _save_point_stem(self, media_basename: str) -> str:
        return self.save_point_name or media_basename

    def _clear_save_point(self, media_basename: str) -> None:
        """No earlier save-point may pass for this run's (a cancelled or crashed run, --keep-temp)."""
        for suffix in (self.SAVE_POINT_SUFFIX, self.SAVE_POINT_STAGE_SUFFIX):
            (self.temp_dir / f"{self._save_point_stem(media_basename)}{suffix}").unlink(missing_ok=True)

    def _write_save_point(self, draft: list, scene_paths: list, media_basename: str, stage: str) -> None:
        """The save-point SRT (owner W462, W463 C1): the orchestrator's scene results (``stage``: before the timing
        model, or after it and before Phases 6-8), as scene SRTs stitched into ``<temp>/<basename>.savepoint.srt``,
        each replacing the one before. Not cleaned (Phase 8 has not run)."""
        out_dir = self.temp_dir / "savepoint_srts"
        out_dir.mkdir(parents=True, exist_ok=True)
        scene_srt_info: List[Tuple[Path, float]] = []
        for idx, (result, _diag) in enumerate(draft):
            if result is None or not result.segments:
                continue
            scene_srt_path = out_dir / f"{media_basename}_scene_{idx:04d}.srt"
            try:
                # The text, written here: stable-ts prints "Saved: <path>" for every file it writes (owner
                # W509, console item 5).
                scene_srt_path.write_text(result.to_srt_vtt(word_level=False, segment_level=True, strip=True),
                                          encoding="utf-8")
            except Exception as e:  # noqa: BLE001 -- one scene less in the safety copy
                logger.debug(f"Save-point: scene {idx + 1} SRT not written: {e}")
                continue
            if scene_srt_path.exists() and scene_srt_path.stat().st_size > 0:
                scene_srt_info.append((scene_srt_path, scene_paths[idx][1]))
        target = self.temp_dir / f"{self._save_point_stem(media_basename)}{self.SAVE_POINT_SUFFIX}"
        if scene_srt_info:
            count = self.stitcher.stitch(scene_srt_info, target)
        else:
            target.write_text("", encoding="utf-8")
            count = 0
        import json as _json
        (self.temp_dir / f"{self._save_point_stem(media_basename)}{self.SAVE_POINT_STAGE_SUFFIX}").write_text(
            _json.dumps({"stage": stage, "subtitles": count}), encoding="utf-8")
        logger.info("Save-point (%s): %d subtitles in %s", stage, count, target)

    def _keep_raw_copy(self, stitched: Path, media_basename: str) -> Optional[Path]:
        """Copy the joined subtitles, before Phase 8 cleans them in place, to raw_subs/ (requirement R-RAW, owner
        W334 D1, W514 6): <name>.qwen_stitched.original.srt, in an Ensemble pass <name>.pass<N>.qwen_stitched
        .original.srt beside the pass's file -- the GGUF pipelines' names (crispasr/cleanup.py: file_stem). An
        earlier run's copy of the same name is replaced. A copy that cannot be written never stops the run."""
        from whisperjav.crispasr.cleanup import RAW_SUBS, file_stem

        folder = Path(self.raw_subs_dir) if self.raw_subs_dir else self.output_dir / RAW_SUBS
        target = folder / f"{file_stem(media_basename, 'qwen', self.pass_tag)}.original.srt"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stitched, target)
        except OSError as e:
            logger.warning("Phase 8: the copy of the subtitles before clean-up could not be saved (%s)", e)
            return None
        logger.info("Phase 8: saving a copy of the original to %s", target)
        return target

    # ------------------------------------------------------------------
    # --save-metadata (1.10.4, ChronosJAV Ensemble passes; owner W840-W843; design
    # docs/plans/design/2026-11-29-chronosjav-metadata-output-design.md, section 5). The GGUF record's shape and
    # names (W843 D3); what the ASR model was given, per VAD group, and the params dump; no clean-up results added
    # (W841, W843 D4). Built and written after the subtitle file, in _write_metadata's own guard.
    # ------------------------------------------------------------------

    def _metadata_names(self, basename: str, final_srt: Path) -> Tuple[str, str, str]:
        """(the name written here, the name the record ends up with, the subtitle file it describes), with the pass
        worker's language code, which its side-file move matches (pass_worker._side_file_target), as the GGUF
        pipelines name theirs (crispasr_pipeline._metadata_names)."""
        from whisperjav.pipelines.crispasr_pipeline import METADATA_SUFFIX

        code = self.metadata_language_code or self.lang_code
        written = f"{basename}.{code}.whisperjav.{METADATA_SUFFIX}"
        if self.pass_tag:
            stem = f"{basename}.{code}.{self.pass_tag}"
            return written, f"{stem}.{METADATA_SUFFIX}", f"{stem}.srt"
        return written, written, final_srt.name

    def _metadata_record(self, md: Dict, final_srt: Path, srt_name: str, scene_paths: list,
                         orch_results: list) -> Dict[str, Any]:
        """This file's record: the existing per-file record (a deep copy; the returned one is unchanged) with the
        sections metadata_output, pass_settings, scene_detection and speech_segmentation."""
        import copy
        import hashlib
        from whisperjav.__version__ import __version__
        from whisperjav.modules.model_audio import MIN_MODEL_AUDIO_S
        from whisperjav.pipelines.crispasr_pipeline import (METADATA_STRUCTURE_VERSION, _same_value,
                                                            _segmenter_basis, _without_left_out)

        record = copy.deepcopy(md)
        record["metadata_master"]["structure_version"] = METADATA_STRUCTURE_VERSION
        orch = self._subtitle_pipeline
        framing = getattr(orch, "framing_record", None)
        problems = list(framing["problems"]) if framing is not None else ["the frames were not captured"]
        unavailable = list(_METADATA_UNAVAILABLE)

        # The params dump (design section 5): the pass settings, and the arguments the pipeline received.
        pass_config, left_out = (_without_left_out(self.metadata_pass_config, "pass_config")
                                 if self.metadata_pass_config is not None else (None, []))
        if pass_config is None:
            unavailable.append("the pass's settings (not handed over by an Ensemble pass worker)")
        arguments = dict(self._metadata_arguments or {})
        if "progress_display" in arguments:
            arguments.pop("progress_display")
            left_out.append("pipeline_arguments.progress_display")
        arguments, left_args = _without_left_out(arguments, "pipeline_arguments")
        left_out.extend(left_args)

        def name(part: Any) -> Optional[str]:
            return None if part is None else type(part).__name__

        anime = self.generator_backend == "anime-whisper"
        stepdown = getattr(orch, "stepdown_config", None)
        resolved = {
            "pipeline_arguments": arguments,
            "framer": self.framer_backend,
            "asr_model": {"generator_backend": self.generator_backend, "model_id": self.model_id,
                          "generator": name(getattr(orch, "generator", None))},
            "text_cleaner": name(getattr(orch, "cleaner", None)),
            "aligner": name(getattr(orch, "aligner", None)),
            "aligner_id": self._asr_config.get("aligner_id") if getattr(orch, "aligner", None) is not None else None,
            "timing_model": name(getattr(orch, "timer", None)),
            "timestamp_mode": getattr(self.timestamp_mode, "value", self.timestamp_mode),
            "regroup_mode": getattr(self.regroup_mode, "value", self.regroup_mode),
            "stepdown": bool(stepdown is not None and getattr(stepdown, "enabled", False)),
            "context": self._asr_config.get("context", ""),
            "anime_leading_silence_ms": self.anime_leading_silence_ms if anime else None,
            "speech_enhancer": {"backend": self.enhancer_backend, "model": self.enhancer_model},
            "enhance_for_vad": self._enhance_for_vad,
            "extraction_sample_rate_hz": getattr(self.audio_extractor, "sample_rate", None),
        }

        # The scenes: their times in the media file's audio, and the file the ASR model read.
        scene_detection = {
            "configured": self.scene_method,
            "times": "seconds in the media file's extracted audio",
            "scenes": [{"scene_id": i, "start_s": sp[1], "end_s": sp[2], "wav": Path(sp[0]).name}
                       for i, sp in enumerate(scene_paths)],
        }

        # What the ASR model was given, per VAD group (orchestrator.framing_entry), first framing pass only.
        retried = {i for i, item in enumerate(orch_results or [])
                   if isinstance(item, (tuple, list)) and len(item) > 1 and isinstance(item[1], dict)
                   and (item[1].get("stepdown") or {}).get("attempted")}
        lead_s = self.anime_leading_silence_ms / 1000.0 if anime else None
        scenes = []
        captured = copy.deepcopy(framing["scenes"]) if framing is not None else []
        reported = next((sc["_reported"] for sc in captured if "_reported" in sc), None)
        for sc in captured:
            own = sc.pop("_reported", None)
            index = sc.pop("scene_index", None)
            entry = {"scene_id": index, **sc}
            if own is not None and not _same_value(own, reported):
                entry["backend_reported"] = own
            if index in retried:
                entry["stepdown_retried"] = True
            if lead_s is not None:
                for group in entry.get("vad_groups_sent", []):
                    group["model_read_s"] = min(group["end_s"] - group["start_s"], ANIME_WHISPER_WINDOW_S - lead_s)
            scenes.append(entry)
        if anime:
            model_input = (f"anime-whisper: {self.anime_leading_silence_ms} ms of silence before every VAD group, "
                           f"then its Whisper processor reads {ANIME_WHISPER_WINDOW_S:g} s at most (a shorter window "
                           f"padded, a longer one cut); model_read_s is the part of each VAD group it reads")
        elif self.generator_backend == "qwen3":
            model_input = ("Qwen3-ASR: each VAD group's audio whole (the qwen_asr package divides only audio over "
                           "1200 s), with the context text (pass_settings.resolved.context)")
        else:
            model_input = f"{self.generator_backend}: what the model does inside a call is not checked"
        vad_grouped = self.framer_backend == "vad-grouped"
        speech = {
            "configured": self.segmenter_backend,
            "framer": self.framer_backend,
            "as_handed_to_factory": copy.deepcopy(self._framer_kwargs),
            "model_minimum_s": MIN_MODEL_AUDIO_S,
            "backend_reported": reported,
            "basis": (_segmenter_basis(self.segmenter_backend) if vad_grouped else
                      {"note": f"the {self.framer_backend} framer: the frames are not made by a speech segmenter"}),
            "times": "scene time, seconds; add the scene's start_s (scene_detection.scenes) for media-file time",
            "samples": ("int(seconds x wav_sample_rate_hz), the cutter's own expression; an end can lie past the "
                        "audio actually cut (a slice stops at the audio's end); with dual track the frames are found "
                        "on framing_wav and cut from wav_read, taken as the same length"),
            "model_input": model_input,
            "scenes": scenes,
        }
        if self.enhancer_backend not in ("", "none", None):
            speech["enhanced_audio"] = ("the framer read the enhanced scene audio; that it keeps the original's time "
                                        "alignment is the chain's assumption, not established")

        record["metadata_output"] = {
            "whisperjav_version": __version__,
            "run_id": self.run_id,
            "pass": self.pass_tag,
            "status": "incomplete" if problems else "complete",
            "problems": problems,
            "subtitle_file": {"name": srt_name, "sha256": hashlib.sha256(final_srt.read_bytes()).hexdigest(),
                              "subtitles": md.get("summary", {}).get("final_subtitles_refined"),
                              "note": ("the SRT as this pass wrote it; a later step of the run (--output-format vtt) "
                                       "can convert and remove it")},
            "units": {"seconds": "float, unrounded", "samples": "integer index at the stated sample rate"},
            "converted_values": [],
            "unavailable": unavailable,
            "not_recorded": list(_METADATA_NOT_RECORDED),
        }
        record["pass_settings"] = {
            "pass_config": pass_config,
            "pass_config_is": ("the pass's settings as the pass worker received them, after main.py filled its "
                               "defaults"),
            "left_out": left_out,
            "resolved": resolved,
        }
        record["scene_detection"] = scene_detection
        record["speech_segmentation"] = speech
        return record

    def _write_metadata(self, md: Dict, final_srt: Path, basename: str, scene_paths: list,
                        orch_results: list) -> None:
        """--save-metadata: this file's record, as strict JSON, beside its subtitle file, written to a temporary name
        that does not start with the media file's name, then renamed (the GGUF rules, design section 5). Any failure
        gives one warning; the subtitle file, the returned record and the exit status are untouched."""
        temporary: Optional[Path] = None
        shown = f"{basename} metadata"
        try:
            from whisperjav.pipelines.crispasr_pipeline import METADATA_INCOMPLETE, METADATA_WARNING, _json_safe

            written, shown, srt_name = self._metadata_names(basename, final_srt)
            converted: List[Dict[str, str]] = []
            record = _json_safe(self._metadata_record(md, final_srt, srt_name, scene_paths, orch_results), "",
                                converted)
            record["metadata_output"]["converted_values"] = converted
            text = json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.output_dir / f".metadata-{os.getpid()}-{time.time_ns()}.tmp"
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, self.output_dir / written)
            temporary = None
            problems = record["metadata_output"]["problems"]
            if problems:
                logger.warning(METADATA_INCOMPLETE.format(filename=shown, reason=problems[0]))
        except Exception as e:  # noqa: BLE001 - the subtitles are already written and must stay as they are
            logger.warning(_METADATA_WARNING.format(filename=shown, reason=e))
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def process(self, media_info: Dict) -> Dict:
        """
        Process media file through the 9-phase Qwen pipeline.

        Args:
            media_info: Dict with 'path', 'basename', 'type', 'duration', etc.

        Returns:
            Master metadata dictionary with paths, stats, quality metrics.
        """
        # Cross-cutting rule of the agreed error-handling table (2026-09-17):
        # anything that quietly fell short is reported in the run summary rather
        # than only in the log. Reset per file -- the pipeline object is reused
        # across the whole run.
        self.degradations = []
        # Routine notes, printed under the file's row in the run summary; they never change its state (main.py,
        # "Routine notes from the passes"). 1.10.2 (#501): the aligner events go here, as in the GGUF pipelines.
        self.notes = []
        # 1.10.3 subtitle sanitization gate: this file's count of lines kept for the pass-through words starts at 0
        # (the text cleaner and Phase 8 add to it; said at the end of Phase 8, with relaxed).
        from whisperjav.modules import subs_sanitization_gate as gate
        gate.reset_file()
        input_file = Path(media_info["path"])
        media_basename = media_info["basename"]
        pipeline_start = time.time()

        logger.info(
            "Processing: %s (model=%s)",
            input_file.name, self.model_id,
        )

        master_metadata = {
            "metadata_master": {
                "structure_version": "1.0.0",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "input_file": str(input_file),
            "basename": media_basename,
            "pipeline": "qwen",
            "model_id": self.model_id,
            "stages": {},
            "output_files": {},
            "summary": {},
        }

        # ==============================================================
        # PHASE 1: AUDIO EXTRACTION
        # ==============================================================
        if self.save_points:
            self._clear_save_point(media_basename)
        logger.info("Phase 1: Extracting audio from %s", input_file.name)
        phase1_start = time.time()

        audio_path = self.temp_dir / f"{media_basename}_extracted.wav"
        extracted_audio, duration = self.audio_extractor.extract(input_file, audio_path)
        # 1.9.4 (REQ1): a damaged audio track makes this file 'suspect', or
        # stops it here with --fail-on suspect.
        apply_audio_integrity(self.audio_extractor.last_integrity, self.degradations,
                              in_summary=self.audio_integrity_in_summary)

        master_metadata["duration_seconds"] = duration
        master_metadata["stages"]["extraction"] = {
            "audio_path": str(extracted_audio),
            "duration": duration,
            "sample_rate": self.audio_extractor.sample_rate,
            "time_sec": time.time() - phase1_start,
        }
        logger.info("Phase 1: Complete (%.1fs audio)", duration)

        # ==============================================================
        # PHASE 2: SCENE DETECTION (optional, default: none)
        # ==============================================================
        # When safe_chunking is enabled, enforce scene boundaries
        # to stay within the ForcedAligner's 180s architectural limit.
        logger.info(
            "Phase 2: Scene detection (method=%s, safe_chunking=%s)",
            self.scene_method, self.safe_chunking,
        )
        phase2_start = time.time()

        scenes_dir = self.temp_dir / "scenes"
        scenes_dir.mkdir(exist_ok=True)

        from whisperjav.modules.scene_detection_backends import SceneDetectorFactory

        # Configure scene detector parameters
        scene_detector_kwargs = {"method": self.scene_method}

        # === Safe Chunking Override ===
        # When safe_chunking is True, enforce scene boundaries to keep
        # scenes within the Qwen ASR + ForcedAligner sweet spot.
        # Tight scenes (12-48s) reduce timestamp drift and give the
        # aligner shorter, more manageable audio to align.
        # 1.10.3 (owner W808 D1, W813 Q4): the minimum for every scene detector; each joins a shorter piece to its
        # neighbour (auditok and silero too since 1.10.3; before, they dropped it with its speech).
        if self.safe_chunking:
            max_dur = self.scene_max_override if self.scene_max_override is not None else 48
            min_dur = self.scene_min_override if self.scene_min_override is not None else 12
            scene_detector_kwargs["max_duration"] = max_dur
            scene_detector_kwargs["min_duration"] = min_dur
            logger.info(
                "Phase 2: Safe chunking "
                "(min=%ss, max=%ss)",
                min_dur, max_dur,
            )

        # v1.9.2 (CFF2): semantic clustering threshold, independent of safe chunking.
        if self.scene_clustering_threshold is not None:
            scene_detector_kwargs["clustering_threshold"] = float(self.scene_clustering_threshold)

        scene_detector = SceneDetectorFactory.safe_create_from_legacy_kwargs(**scene_detector_kwargs)
        result = scene_detector.detect_scenes(extracted_audio, scenes_dir, media_basename)
        scene_paths = result.to_legacy_tuples()

        # Tell the user which scenes look acoustically difficult. vad_threshold is
        # None because this pipeline segments with WhisperSeg by default, not with
        # Silero at a threshold -- so the quiet check, and the setting it would
        # recommend, do not apply here. Reads and prints only; never raises.
        _analytics = report_audio_analytics(
            extracted_audio,
            [(i, s.start_sec, s.end_sec) for i, s in enumerate(result.scenes)],
            scene_method=result.method,
            vad_threshold=None,
        )
        if _analytics is not None:
            master_metadata.setdefault("audio_analytics", _analytics.to_dict())

        scene_detector.cleanup()
        logger.info(
            "Phase 2: Detected %d scenes (method=%s)",
            len(scene_paths), self.scene_method,
        )

        # Scene duration statistics
        if scene_paths:
            durations = [sp[3] for sp in scene_paths]
            logger.info(
                "Phase 2: Scene durations — "
                "total %.0fs, range %.0f–%.0fs, mean %.0fs",
                sum(durations),
                min(durations),
                max(durations),
                sum(durations) / len(durations),
            )

        # Store full scene detection metadata (matching balanced/fidelity pattern)
        detection_meta = result.to_metadata_dict()
        master_metadata["stages"]["scene_detection"] = {
            "method": self.scene_method,
            "scenes_detected": len(scene_paths),
            "time_sec": time.time() - phase2_start,
        }
        # Include structured per-scene data for diagnostics/benchmarking
        if detection_meta.get("scenes_detected"):
            master_metadata["scenes_detected"] = detection_meta["scenes_detected"]
        if detection_meta.get("coarse_boundaries"):
            master_metadata["coarse_boundaries"] = detection_meta["coarse_boundaries"]

        # ==============================================================
        # PHASE 3: SPEECH ENHANCEMENT (optional, VRAM Block 1)
        # When enhancer is "none" (passthrough), scenes are already at
        # 16kHz from extraction — skip this phase entirely.
        #
        # Dual-track mode (--enhance-for-vad): enhanced audio is used
        # only for VAD (Phase 4) and framing (Phase 5 orchestrator).
        # ASR reads from the original audio resampled to 16kHz.
        # ==============================================================
        logger.info("Phase 3: Speech enhancement (backend=%s)", self.enhancer_backend)
        phase3_start = time.time()

        # Dual-track paths (populated only when --enhance-for-vad is active)
        _vad_scene_paths = None   # Phase 4 VAD iterates these (enhanced)
        _orch_vad_paths = None    # Phase 5 orchestrator framer uses these (enhanced)

        if is_passthrough_backend(self.enhancer_backend):
            # v1.8.5+: Scenes already at 16kHz — skip enhancement entirely
            if self._enhance_for_vad:
                logger.warning(
                    "Phase 3: --enhance-for-vad ignored — "
                    "no speech enhancer configured (backend=%s)",
                    self.enhancer_backend,
                )
            logger.debug(
                "Phase 3: Passthrough — %d scenes at 16kHz, skipping enhancement",
                len(scene_paths),
            )
        elif self._enhance_for_vad:
            # Dual-track: enhanced audio → VAD/framing, original → ASR
            logger.info(
                "Phase 3: Dual-track mode — "
                "enhanced audio for VAD/framing, original for ASR",
                )
            enhancer = create_enhancer_direct(
                backend=self.enhancer_backend,
                model=self.enhancer_model,
                device=pass_device(self._asr_config.get("device")),  # --device, as every part (22.3.1)
            )

            def _enhancement_progress(scene_num, total, scene_name):
                logger.debug(f"Enhancing scene {scene_num}/{total}: {scene_name}")

            try:
                enhanced_paths = enhance_scenes(
                    scene_paths, enhancer, self.temp_dir,
                    progress_callback=_enhancement_progress,
                    degradations=self.degradations,
                )
                original_16k_paths = resample_scenes(scene_paths, self.temp_dir)
            except BaseException:
                # 1.10.3 (owner W776; model-memory inspection, section 3): the enhancer is released also when
                # enhancing fails. A failure of the release itself is logged only, so the run's own error goes on.
                try:
                    enhancer.cleanup()
                except Exception:  # noqa: BLE001
                    logger.debug("Speech enhancer release after a failed enhancement failed", exc_info=True)
                raise

            # VRAM Block 1 cleanup — release enhancer before loading ASR
            enhancer.cleanup()
            del enhancer
            from whisperjav.utils.gpu_utils import safe_cuda_cleanup
            safe_cuda_cleanup()

            # VAD and framer use enhanced; ASR uses original
            _vad_scene_paths = enhanced_paths
            _orch_vad_paths = enhanced_paths
            scene_paths = original_16k_paths
        else:
            # Single-track (current behavior): enhanced audio → both VAD and ASR
            enhancer = create_enhancer_direct(
                backend=self.enhancer_backend,
                model=self.enhancer_model,
                device=pass_device(self._asr_config.get("device")),  # --device, as every part (22.3.1)
            )

            def _enhancement_progress(scene_num, total, scene_name):
                logger.debug(f"Enhancing scene {scene_num}/{total}: {scene_name}")

            try:
                scene_paths = enhance_scenes(
                    scene_paths, enhancer, self.temp_dir,
                    progress_callback=_enhancement_progress,
                    degradations=self.degradations,
                )
            except BaseException:
                # 1.10.3 (owner W776; model-memory inspection, section 3): the enhancer is released also when
                # enhancing fails. A failure of the release itself is logged only, so the run's own error goes on.
                try:
                    enhancer.cleanup()
                except Exception:  # noqa: BLE001
                    logger.debug("Speech enhancer release after a failed enhancement failed", exc_info=True)
                raise

            # VRAM Block 1 cleanup — release enhancer before loading ASR
            enhancer.cleanup()
            del enhancer
            from whisperjav.utils.gpu_utils import safe_cuda_cleanup
            safe_cuda_cleanup()

        # Phase 4 VAD paths: enhanced (dual-track) or same as scene_paths (single-track)
        if _vad_scene_paths is None:
            _vad_scene_paths = scene_paths

        master_metadata["stages"]["enhancement"] = {
            "backend": self.enhancer_backend,
            "dual_track": _orch_vad_paths is not None,
            "time_sec": time.time() - phase3_start,
        }
        logger.info("Phase 3: Complete (%.1fs)", time.time() - phase3_start)

        # ==============================================================
        # PHASE 4: SPEECH SEGMENTATION / VAD (optional)
        # ==============================================================
        speech_regions_per_scene = {}  # scene_idx -> SegmentationResult

        if self.segmenter_backend != "none":
            logger.info("Phase 4: Speech segmentation (backend=%s)", self.segmenter_backend)
            phase4_start = time.time()

            from whisperjav.modules.speech_segmentation import SpeechSegmenterFactory
            segmenter_kwargs = dict(self.segmenter_config or {})
            segmenter_kwargs["max_group_duration_s"] = self.segmenter_max_group_duration
            # v1.8.12: forward chunk_threshold_s so the constructor value (GUI
            # slider / CLI flag / ensemble default / default 0.3) reaches the
            # factory. Injected AFTER copying segmenter_config so the scalar wins
            # over any chunk_threshold_s that rode in via the YAML/sensitivity.
            # (v1.9.0: the old anime 0.5 clobber that fed this was removed — see
            # the __init__ note near the generator_backend branch.)
            segmenter_kwargs["chunk_threshold_s"] = self.segmenter_chunk_threshold
            # v1.9.0: asymmetric padding — the pipeline owns the qwen/anime defaults
            # (start 100 / end 200 ms). Same scalar-injection pattern as group/chunk:
            # GUI/CLI overrides populate these scalars, segmenter_config carries only
            # threshold/min-duration. Backends that lack start/end_pad_ms strip them
            # via the factory's _sanitize_params; whisperseg consumes them.
            segmenter_kwargs["start_pad_ms"] = self.segmenter_start_pad_ms
            segmenter_kwargs["end_pad_ms"] = self.segmenter_end_pad_ms
            segmenter = SpeechSegmenterFactory.create(
                self.segmenter_backend,
                **segmenter_kwargs,
            )

            for idx, (scene_path, start_sec, end_sec, dur_sec) in enumerate(_vad_scene_paths):
                try:
                    seg_result = segmenter.segment(scene_path, sample_rate=16000)
                    speech_regions_per_scene[idx] = seg_result
                    logger.debug(
                        "Phase 4: Scene %d/%d — %d speech segments (coverage=%.1f%%)",
                        idx + 1, len(_vad_scene_paths),
                        len(seg_result.segments),
                        seg_result.speech_coverage_ratio * 100,
                    )
                except Exception as e:
                    logger.warning(f"Phase 4: Scene {idx + 1} segmentation failed: {e}, will transcribe full scene")

            segmenter.cleanup()
            del segmenter

            master_metadata["stages"]["segmentation"] = {
                "backend": self.segmenter_backend,
                "scenes_with_vad": len(speech_regions_per_scene),
                "time_sec": time.time() - phase4_start,
            }
            logger.info("Phase 4: Complete (%.1fs)", time.time() - phase4_start)
        else:
            logger.info("Phase 4: Skipped (segmenter=none)")

        # ==============================================================
        # PHASE 5: ASR TRANSCRIPTION (VRAM Block 2)
        # ==============================================================
        logger.info("Phase 5: ASR transcription (model=%s, mode=%s)",
                    self.model_id, self.input_mode.value)
        phase5_start = time.time()

        # Debug artifacts directory (master text, timestamps, merged words)
        # One folder per file: the run summary (Phase 9) reads every scene record in it, and
        # a batch shares temp_dir, so one shared folder made the second and later files count
        # the scenes of the files before them (since 1.9.5; owner W300 2).
        raw_subs_dir = self.temp_dir / "raw_subs" / media_basename
        raw_subs_dir.mkdir(parents=True, exist_ok=True)
        for stale in raw_subs_dir.glob("scene_*_diagnostics.json"):
            stale.unlink(missing_ok=True)

        scene_results: List[Tuple[Optional[stable_whisper.WhisperResult], int]] = []

        # ==============================================================
        # ASSEMBLY MODE via DecoupledSubtitlePipeline (ADR-006)
        # ==============================================================
        # Orchestrator handles the full decoupled flow:
        #   Frame → Generate → Clean → VRAM Swap → Align → Sentinel
        #   → Reconstruct → Harden
        # ==============================================================

        # Set artifacts directory for debug output
        self._subtitle_pipeline.artifacts_dir = raw_subs_dir
        # The save-points (owner W462, W463 C1), in an Ensemble pass only (the pass worker sets save_points): the
        # subtitles after the ASR, after the aligner and after the timing model, each written over the one before as
        # <temp>/<basename>.savepoint.srt; the Ensemble keeps the last one when this pass does not finish.
        self._subtitle_pipeline.save_point = (
            (lambda draft, stage: self._write_save_point(draft, scene_paths, media_basename, stage))
            if self.save_points else None)

        # Prepare orchestrator inputs from scene_paths tuples
        orch_audio_paths = [Path(sp[0]) for sp in scene_paths]
        orch_durations = [sp[3] for sp in scene_paths]

        # Convert Phase 4 speech regions: {idx: SegmentationResult} → List[List[Tuple]]
        orch_speech_regions = None
        if speech_regions_per_scene:
            orch_speech_regions = []
            for idx in range(len(scene_paths)):
                if idx in speech_regions_per_scene:
                    seg_result = speech_regions_per_scene[idx]
                    orch_speech_regions.append(
                        [(s.start_sec, s.end_sec) for s in seg_result.segments]
                    )
                else:
                    orch_speech_regions.append([])

        # Dual-track: orchestrator framer uses enhanced audio for framing
        orch_vad_paths = (
            [Path(sp[0]) for sp in _orch_vad_paths]
            if _orch_vad_paths else None
        )

        # Run orchestrator
        orch_results = self._subtitle_pipeline.process_scenes(
            scene_audio_paths=orch_audio_paths,
            scene_durations=orch_durations,
            scene_speech_regions=orch_speech_regions,
            vad_audio_paths=orch_vad_paths,
        )

        # A failed aligner load no longer ends the job (#436); say so in the summary: the file is "suspect".
        if getattr(self._subtitle_pipeline, "alignment_unavailable", None):
            self.degradations.append(self._subtitle_pipeline.alignment_unavailable)
        # The aligner loaded but gave no times for some VAD groups (1.10.0, item 12). 1.10.2 (#501, owner W563): when
        # it timed at least one VAD group, this is a note and the file stays "done" (before, 6 of 1,624 groups made a
        # full film "suspect"); the groups concerned keep their text, timed from their VAD group. When it timed none,
        # the aligner did not work at all, as when it cannot be loaded: still "suspect". Where between "some" and
        # "all" a file should become "suspect" is the owner's open decision (review action 9).
        if getattr(self._subtitle_pipeline, "alignment_partial", None):
            if getattr(self._subtitle_pipeline, "alignment_none", False):
                self.degradations.append(self._subtitle_pipeline.alignment_partial)
            else:
                self.notes.append(self._subtitle_pipeline.alignment_partial)
        # 1.10.3 (owner W751 B1 3; the GGUF pipelines' words, W764 2 texts sheet item 2): scenes whose speech segmenter
        # failed are named in the run summary.
        _failed = getattr(self._subtitle_pipeline, "segmenter_failed_scenes", 0)
        if _failed:
            self.notes.append(f"ChronosJAV: the speech segmenter failed on {_failed} scene(s); their speech was not "
                              f"transcribed.")
        # The timing model (1.10.0, item 12): the subtitles are kept, unsplit; a degradation, as before.
        if getattr(self._subtitle_pipeline, "timing_unavailable", None):
            self.degradations.append(self._subtitle_pipeline.timing_unavailable)
        # 1.10.3 (owner W776, text approved): the timing model failed on some VAD groups: a note; the file stays done.
        if getattr(self._subtitle_pipeline, "timing_partial", None):
            self.notes.append(self._subtitle_pipeline.timing_partial)

        # The last save-point (owner W462, W463 C1): the subtitles before the clean-up (Phases 6-8), so a failure
        # there keeps them too. It replaces the earlier ones.
        if self.save_points:
            try:
                self._write_save_point(orch_results, scene_paths, media_basename,
                                       stage="before the clean-up" + (", after the timing model"
                                                                      if self._subtitle_pipeline.timer else ""))
            except Exception:  # noqa: BLE001 -- a safety copy, never a reason to stop
                logger.warning("[QwenPipeline] Save-point could not be written; the run goes on", exc_info=True)

        # Convert to Phase 6 format: (WhisperResult, scene_idx)
        for idx, (result, _diag) in enumerate(orch_results):
            scene_results.append((result, idx))

        # Map orchestrator sentinel stats → existing format
        orch_stats = self._subtitle_pipeline.sentinel_stats
        self._sentinel_stats = {
            "alignment_collapses": orch_stats.get("collapsed_scenes", 0),
            "alignment_recoveries": orch_stats.get("recovered_scenes", 0),
        }

        # Save per-scene diagnostics JSON
        for idx, (_result, diag) in enumerate(orch_results):
            try:
                diag_path = raw_subs_dir / f"scene_{idx:04d}_diagnostics.json"
                diag_path.write_text(
                    json.dumps(diag, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

        # Phase 5 summary
        n_success = sum(1 for r, _ in orch_results if r is not None and r.segments)
        n_empty = sum(1 for r, _ in orch_results if r is not None and not r.segments)
        n_failed = sum(1 for r, _ in orch_results if r is None)
        _total_segs = sum(len(r.segments) for r, _ in orch_results if r is not None and r.segments)
        logger.info("Phase 5 assembly summary:")
        logger.info(
            "  Scenes:    %d success, %d empty, %d failed (of %d)",
            n_success, n_empty, n_failed, len(orch_results),
        )
        logger.info(
            "  Segments:  %d total (%.1f avg/scene)",
            _total_segs, _total_segs / max(n_success, 1),
        )
        logger.info(
            "  Sentinel:  %d collapses, %d recoveries",
            orch_stats.get("collapsed_scenes", 0),
            orch_stats.get("recovered_scenes", 0),
        )
        # Sentinel stats (populated by assembly mode orchestrator)
        sentinel_stats = getattr(self, "_sentinel_stats", {})

        master_metadata["stages"]["asr"] = {
            "model_id": self.model_id,
            "input_mode": self.input_mode.value,
            "timestamp_mode": self.timestamp_mode.value,
            "aligner": (f"{self._asr_config['aligner_backend']}:{self._asr_config['aligner_id']}"
                        if self._subtitle_pipeline is not None and self._subtitle_pipeline.aligner is not None
                        else "none"),
            "timing_model": self._asr_config["timing_model"],
            "safe_chunking": self.safe_chunking,
            "scenes_transcribed": sum(1 for r, _ in scene_results if r is not None and r.segments),
            "scenes_empty": sum(1 for r, _ in scene_results if r is not None and not r.segments),
            "scenes_failed": sum(1 for r, _ in scene_results if r is None),
            "alignment_collapses": sentinel_stats.get("alignment_collapses", 0),
            "alignment_recoveries": sentinel_stats.get("alignment_recoveries", 0),
            "time_sec": time.time() - phase5_start,
        }
        logger.info("Phase 5: Complete (%.1fs)", time.time() - phase5_start)

        # ==============================================================
        # PHASE 6: SCENE SRT GENERATION (micro-subs)
        # ==============================================================
        logger.info("Phase 6: Generating scene SRT files")

        scene_srts_dir = self.temp_dir / "scene_srts"
        scene_srts_dir.mkdir(exist_ok=True)
        scene_srt_info: List[Tuple[Path, float]] = []

        for result, idx in scene_results:
            if result is None or not result.segments:
                continue

            scene_path, start_sec, end_sec, dur_sec = scene_paths[idx]
            scene_srt_path = scene_srts_dir / f"{media_basename}_scene_{idx:04d}.srt"

            try:
                # The text, written here: stable-ts prints "Saved: <path>" for every file it writes (owner
                # W509, console item 5).
                scene_srt_path.write_text(
                    result.to_srt_vtt(word_level=False, segment_level=True, strip=True),
                    encoding="utf-8",
                )

                if scene_srt_path.exists() and scene_srt_path.stat().st_size > 0:
                    scene_srt_info.append((scene_srt_path, start_sec))
                    logger.debug(f"Phase 6: Generated {scene_srt_path.name}")
                else:
                    logger.warning(f"Phase 6: Scene {idx + 1} SRT is empty after generation")
            except Exception as e:
                logger.warning(f"Phase 6: Failed to generate SRT for scene {idx + 1}: {e}")

        # ==============================================================
        # PHASE 7: STITCHING
        # ==============================================================
        logger.info("Phase 7: Stitching %d scene SRTs", len(scene_srt_info))

        stitched_srt_path = self.temp_dir / f"{media_basename}_stitched.srt"

        if scene_srt_info:
            num_subtitles = self.stitcher.stitch(scene_srt_info, stitched_srt_path)
            logger.info("Phase 7: Stitched %d subtitles", num_subtitles)
        else:
            # No valid scene SRTs — create empty file
            stitched_srt_path.write_text("", encoding="utf-8")
            num_subtitles = 0
            logger.warning("Phase 7: No scene SRTs to stitch (0 subtitles)")

        master_metadata["stages"]["stitching"] = {
            "total_subtitles": num_subtitles,
            "scenes_contributed": len(scene_srt_info),
        }

        # The raw copy before Phase 8 cleans the joined file in place (requirement R-RAW, owner W514 6).
        if num_subtitles > 0:
            raw_copy = self._keep_raw_copy(stitched_srt_path, media_basename)
            if raw_copy:
                master_metadata["stages"]["stitching"]["original_srt"] = str(raw_copy)

        # ==============================================================
        # PHASE 8: SANITISATION
        # ==============================================================
        # NOTE: The legacy WhisperJAV sanitizer (SubtitleSanitizer + TimingAdjuster)
        # was designed for Whisper's artefacts and hallucination patterns.
        # For Qwen pipeline, Phase 8 is bypassed until a Qwen-specific
        # sanitizer is implemented.  The stitched SRT from Phase 7 is used
        # as the final output directly.
        #
        # v1.8.12.post2: For anime-whisper generator, additionally apply the
        # AnimeWhisperCleaner SRT filter to drop ellipsis-only artifact lines
        # ("…", "…?", "…」", etc.) and renumber surviving entries.
        phase8_start = time.time()

        # v1.8.12.post2: anime-whisper-specific SRT filter.
        # Operates IN PLACE on stitched_srt_path BEFORE the copy to final.
        anime_filter_stats = None
        if self.generator_backend == "anime-whisper" and num_subtitles > 0:
            from whisperjav.modules.subtitle_pipeline.cleaners.anime_whisper import (
                AnimeWhisperCleaner,
            )
            anime_filter_stats = AnimeWhisperCleaner().filter_srt_file(stitched_srt_path)
            num_subtitles = anime_filter_stats["final_count"]
            logger.debug(
                "Phase 8: anime SRT filter — %d → %d entries "
                "(-%d ellipsis-only, -%d empty)",
                anime_filter_stats["original_count"],
                anime_filter_stats["final_count"],
                anime_filter_stats["dropped_ellipsis"],
                anime_filter_stats["dropped_empty"],
            )

        # v1.9.0: nonverbal single-token line filter — ALL Qwen backends
        # (qwen3 / cohere / anime-whisper). Drops lone ASR-artifact lines
        # ("あ。", "は。", "え。", "切。" ...) produced by the sensitive VAD/
        # decoding. Runs IN PLACE on stitched_srt_path (after the anime filter,
        # if any) BEFORE the copy to final. Owner-curated, whole-line exact
        # match (see NonverbalLineFilter for the token set + validation).
        nonverbal_filter_stats = None
        if self.drop_nonverbal_lines and num_subtitles > 0:
            from whisperjav.modules.subtitle_pipeline.cleaners.nonverbal_line_filter import (
                NonverbalLineFilter,
            )
            nonverbal_filter_stats = NonverbalLineFilter().filter_srt_file(stitched_srt_path)
            num_subtitles = nonverbal_filter_stats["final_count"]
            logger.debug(
                "Phase 8: nonverbal line filter - %d -> %d entries "
                "(-%d nonverbal, -%d empty)",
                nonverbal_filter_stats["original_count"],
                nonverbal_filter_stats["final_count"],
                nonverbal_filter_stats["dropped_nonverbal"],
                nonverbal_filter_stats["dropped_empty"],
            )
        elif anime_filter_stats is None:
            logger.info(
                "Phase 8: no SRT filter applied "
                "(nonverbal filter disabled, legacy sanitizer N/A for Qwen)",
                )

        # v1.9.0: non-linguistic utterance filter — ALL Qwen backends.
        # Two-layer evidence+sound-kana check drops subtitle entries composed
        # solely of moaning/breathing/sucking kana with no real dialogue.
        # Runs after the single-token NonverbalLineFilter for broader coverage.
        nonlinguistic_stats = None
        if num_subtitles > 0:
            from whisperjav.modules.subtitle_pipeline.cleaners.nonlinguistic_utterance_filter import (
                NonlinguisticUtteranceFilter,
            )
            nonlinguistic_stats = NonlinguisticUtteranceFilter().filter_srt_file(stitched_srt_path)
            num_subtitles = nonlinguistic_stats["final_count"]
            if nonlinguistic_stats["dropped_nonlinguistic"] or nonlinguistic_stats["dropped_empty"]:
                logger.debug(
                    "Phase 8: non-linguistic utterance filter - %d -> %d entries "
                    "(-%d non-linguistic, -%d empty)",
                    nonlinguistic_stats["original_count"],
                    nonlinguistic_stats["final_count"],
                    nonlinguistic_stats["dropped_nonlinguistic"],
                    nonlinguistic_stats["dropped_empty"],
                )

        # v1.9.0: CPS-anomaly start retimer — ALL Qwen backends. Qwen sometimes
        # emits subtitles whose duration is far too long for their text (start
        # smeared backwards over non-speech; end correct). Ports the legacy
        # TimingAdjuster rule: end fixed, start moved to end - expected duration
        # (text length at language reading speed). Starts only move LATER, so
        # this creates no overlaps and must run BEFORE SceneOverlapResolver.
        retime_stats = None
        if num_subtitles > 0:
            from whisperjav.modules.subtitle_pipeline.cleaners.cps_start_retimer import (
                CpsStartRetimer,
            )
            retime_stats = CpsStartRetimer(language=self.lang_code).retime_srt_file(
                stitched_srt_path
            )
            if retime_stats["retimed_total"]:
                logger.debug(
                    "Phase 8: CPS start retimer - %d/%d entries "
                    "retimed (%d duration hallucination, %d slow CPS; ends unchanged)",
                    retime_stats["retimed_total"],
                    retime_stats["original_count"],
                    retime_stats["retimed_long_duration"],
                    retime_stats["retimed_slow_cps"],
                )

        # v1.9.0: scene-overlap timestamp resolver — ALL Qwen backends. Semantic
        # scene detection extracts scenes with a ±0.35s buffer (~0.7s overlap
        # between adjacent scenes), so stitched subs collide at scene boundaries:
        # nested-duplicate fragments (a scene's trailing pad catching only an
        # utterance onset) and partial ~0.7s tail overlaps. Runs LAST in Phase 8
        # (after the line-drop filters, so it resolves the final entry set) IN
        # PLACE on stitched_srt_path. No-op when scenes don't overlap.
        overlap_stats = None
        if self.resolve_scene_overlaps and num_subtitles > 0:
            from whisperjav.modules.subtitle_pipeline.cleaners.scene_overlap_resolver import (
                SceneOverlapResolver,
            )
            overlap_stats = SceneOverlapResolver().resolve_srt_file(stitched_srt_path)
            num_subtitles = overlap_stats["final_count"]
            logger.debug(
                "Phase 8: scene-overlap resolver - %d -> %d entries "
                "(-%d nested duplicate, %d starts shifted)",
                overlap_stats["original_count"],
                overlap_stats["final_count"],
                overlap_stats["dropped_nested"],
                overlap_stats["shifted_starts"],
            )

        final_srt_path = self.output_dir / transcription_name(media_basename, self.lang_code)
        gate.report_file()   # 1.10.3 subtitle sanitization gate (relaxed): the file's line

        if num_subtitles > 0:
            shutil.copy2(stitched_srt_path, final_srt_path)
            stats = {"total_subtitles": num_subtitles, "sanitizer_skipped": True}
            if anime_filter_stats:
                # Surface anime-filter counters into the per-pass stats so the
                # quality_metrics block below can report them.
                stats["anime_ellipsis_dropped"] = anime_filter_stats["dropped_ellipsis"]
                stats["anime_empty_dropped"] = anime_filter_stats["dropped_empty"]
            if nonverbal_filter_stats:
                # v1.9.0: surface nonverbal-filter counters (feeds nonverbal_filtered).
                stats["nonverbal_dropped"] = nonverbal_filter_stats["dropped_nonverbal"]
                stats["nonverbal_empty_dropped"] = nonverbal_filter_stats["dropped_empty"]
            if nonlinguistic_stats and nonlinguistic_stats["dropped_nonlinguistic"]:
                stats["nonlinguistic_dropped"] = nonlinguistic_stats["dropped_nonlinguistic"]
            if retime_stats and retime_stats["retimed_total"]:
                # v1.9.0: surface CPS-retimer tally (feeds duration_adjustments).
                stats["duration_adjustments"] = retime_stats["retimed_total"]
            if overlap_stats:
                # v1.9.0: surface scene-overlap resolver counters.
                stats["scene_overlap_nested_dropped"] = overlap_stats["dropped_nested"]
                stats["scene_overlap_shifted"] = overlap_stats["shifted_starts"]
            processed_path = final_srt_path
            logger.info(
                "Phase 8: %d subtitles in final output",
                num_subtitles,
            )
        else:
            # Copy empty stitched file as final output
            final_srt_path.write_text("", encoding="utf-8")
            stats = {"total_subtitles": 0}
            processed_path = final_srt_path

        master_metadata["stages"]["sanitisation"] = {
            "stats": stats,
            "time_sec": time.time() - phase8_start,
        }
        master_metadata["srt_path"] = str(processed_path)

        # Metadata contract: keys expected by main.py's aggregate_subtitle_metrics()
        master_metadata["output_files"]["final_srt"] = str(final_srt_path)
        master_metadata["output_files"]["stitched_srt"] = str(stitched_srt_path)
        master_metadata["summary"]["final_subtitles_refined"] = (
            stats.get("total_subtitles", 0) - stats.get("empty_removed", 0)
        )
        master_metadata["summary"]["final_subtitles_raw"] = num_subtitles
        master_metadata["summary"]["quality_metrics"] = {
            "hallucinations_removed": stats.get("removed_hallucinations", 0),
            "repetitions_removed": stats.get("removed_repetitions", 0),
            "duration_adjustments": stats.get("duration_adjustments", 0),
            "empty_removed": stats.get("empty_removed", 0),
            "cps_filtered": stats.get("cps_filtered", 0),
            "logprob_filtered": 0,       # N/A for Qwen pipeline
            "nonverbal_filtered": stats.get("nonverbal_dropped", 0),  # v1.9.0 nonverbal line filter
        }

        # ==============================================================
        # PHASE 9: ANALYTICS
        # ==============================================================
        try:
            from whisperjav.modules.pipeline_analytics import (
                compute_analytics,
                print_summary,
                save_analytics,
            )
            analytics = compute_analytics(
                raw_subs_dir, final_srt_path, title=media_basename,
                timestamp_mode=getattr(self.timestamp_mode, "value", self.timestamp_mode),
            )
            print_summary(analytics, title=media_basename)

            # Save analytics JSON alongside the final SRT
            analytics_path = final_srt_path.with_suffix(".analytics.json")
            save_analytics(analytics, analytics_path)
            master_metadata["output_files"]["analytics"] = str(analytics_path)
        except Exception as e:
            logger.debug("Phase 9: Analytics failed (non-fatal): %s", e)

        # ==============================================================
        # COMPLETE
        # ==============================================================
        total_time = time.time() - pipeline_start
        master_metadata["total_time_sec"] = total_time
        master_metadata["summary"]["total_processing_time_seconds"] = round(total_time, 2)
        # Carried out with the rest of the summary so every caller sees it
        # the same way: the plain path, the async path, and a pass running in
        # its own process (agreed error-handling table, 2026-09-17).
        master_metadata["summary"]["degradations"] = list(getattr(self, "degradations", None) or [])
        master_metadata["summary"]["notes"] = list(getattr(self, "notes", None) or [])

        logger.info(
            "Complete: %s (%d subtitles in %s)",
            final_srt_path.name,
            master_metadata["summary"]["final_subtitles_refined"],
            str(timedelta(seconds=int(total_time))),
        )

        # --save-metadata (1.10.4, ChronosJAV Ensemble passes): this file's record, after the subtitle file and the
        # summary, in its own guard; master_metadata, the subtitles and the exit status are not touched.
        if self.metadata_output:
            self._write_metadata(master_metadata, final_srt_path, media_basename, scene_paths, orch_results)

        # Save metadata JSON if debug mode
        if self.save_metadata_json:
            self.metadata_manager.save_master_metadata(master_metadata, media_basename)

        # Cleanup temp files
        self.cleanup_temp_files(media_basename)

        return master_metadata



