"""
Decoupled Subtitle Pipeline orchestrator.

Composes TemporalFramer, TextGenerator, TextCleaner, and TextAligner
protocol implementations into a working pipeline.  Handles the 9-step
processing flow defined in ADR-006 Section 9.2:

    1. Temporal framing (per scene)
    2. Audio slicing (per frame → temp WAV)
    3. Text generation (batch, with VRAM lifecycle)
    4. Text cleaning (batch, lightweight)
    5-7. Alignment (batch, with VRAM lifecycle)
    8. Timing model (optional, 1.10.0 item 12 C3): where speech starts in each
       frame and where a new sentence starts (timing_rules.py)
    9. Word merging (frame-relative → scene-relative), Sentinel +
       Reconstruction + Hardening (per scene)

VRAM swap pattern (1.10.3, owner W776: each model is released before the next loads, also in an Ensemble pass):
    framer.frame() for every scene → framer.cleanup() (the speech segmenter goes before the ASR model loads)
    → generator.load() → generate → generator.unload()
    → _safe_cuda_cleanup() (PyTorch's cached GPU memory given back)
    → aligner.load() → align → aligner.unload()
    → _safe_cuda_cleanup()
    → timer.load() → time → timer.unload()
"""

import copy
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from whisperjav.modules.subtitle_pipeline.hardening import harden_scene_result
from whisperjav.modules.subtitle_pipeline import timing_rules
from whisperjav.modules.subtitle_pipeline.protocols import (
    SpeechTimer,
    TemporalFramer,
    TextAligner,
    TextCleaner,
    TextGenerator,
)
from whisperjav.modules.subtitle_pipeline.reconstruction import (
    REGROUP_VAD_ONLY,
    reconstruct_frame_native,
    reconstruct_from_words,
    resolve_regroup,
    split_frame_to_words,
)
from whisperjav.modules.subtitle_pipeline.types import (
    HardeningConfig,
    RegroupMode,
    SceneDiagnostics,
    StepDownConfig,
    TemporalFrame,
    TimestampMode,
)
from whisperjav.utils.logger import logger
from whisperjav.modules.model_audio import MIN_MODEL_AUDIO_S

# What one frame is called in the progress lines, by the framer that made it (document B, "frame (ChronosJAV)"): a
# VAD group with the vad-grouped framer (the default), the whole scene with full-scene, a frame with the others.
_FRAME_NOUN = {"vad-grouped": "VAD groups", "full-scene": "scenes"}


def frame_noun(scene_frames) -> str:
    """The plural noun for the frames of this run's progress lines (review F4)."""
    for frames in scene_frames:
        for frame in frames:
            return _FRAME_NOUN.get(getattr(frame, "source", ""), "frames")
    return "frames"


class _StepProgress:
    """One console line at every tenth of a step's frames (owner W509, console item 1), worded as MOSS-CrispASR's
    progress line ("Text generation: 8 of 77 VAD groups transcribed (10%)"); the lines per scene are DEBUG (kept in
    the log file). The total counts only the frames the step works on (review F4): for text generation the frames
    sent to the ASR model, for alignment and the timing model the frames with text."""

    def __init__(self, label: str, verb: str, total: int, noun: str = "VAD groups"):
        self.label, self.verb, self.total, self.noun = label, verb, total, noun
        self.done = 0
        self.next = 10

    def advance(self, n: int) -> None:
        if self.total <= 0 or self.next > 100 or n <= 0:
            return
        self.done = min(self.total, self.done + n)
        percent = int(self.done * 100 / self.total)
        if percent >= self.next or self.done >= self.total:
            logger.info("%s: %d of %d %s %s (%d%%)", self.label, self.done, self.total, self.noun, self.verb,
                        percent)
            self.next = 101 if self.done >= self.total else (percent // 10 + 1) * 10

try:
    import soundfile as sf
except ImportError:
    sf = None  # type: ignore[assignment]


def line_filter_test(ellipsis_filter: bool = False, nonverbal_filter: bool = True) -> Callable[[str], bool]:
    """Rule T9 (owner W296 2, W300 3): a test of whether a line filter the run applies after this pipeline
    would remove a subtitle with this text, so a split never hands one a part to delete. The ChronosJAV
    Phase 8 filters' own tests, as the run has them: anime-whisper's ellipsis filter (``ellipsis_filter``),
    the non-verbal line filter with its punctuation-only rule (``nonverbal_filter``; off with
    --no-qwen-drop-nonverbal-lines) and the non-linguistic utterance filter (always). The defaults are
    Qwen3-ASR's."""
    from whisperjav.modules.subtitle_pipeline.cleaners.anime_whisper import AnimeWhisperCleaner
    from whisperjav.modules.subtitle_pipeline.cleaners.nonlinguistic_utterance_filter import (
        NonlinguisticUtteranceFilter,
    )
    from whisperjav.modules.subtitle_pipeline.cleaners.nonverbal_line_filter import (
        NonverbalLineFilter,
        _normalizes_to_nothing,
    )

    def removed(text: str) -> bool:
        text = text.strip()
        if not text:
            return True
        if ellipsis_filter and AnimeWhisperCleaner._is_ellipsis_only(text):
            return True
        if nonverbal_filter and (_normalizes_to_nothing(text) or NonverbalLineFilter.is_nonverbal_line(text)):
            return True
        return NonlinguisticUtteranceFilter.is_nonlinguistic(text)

    return removed

# The run-summary lines when a part could not be loaded (#436; item 12). Texts
# approved by the owner as drafted (W268); design note 2026-10-28, section 9. The timing model's line departs from the section 9
# draft ("keep their VAD group edges"), which is untrue when the aligner worked.
ALIGNER_FALLBACK_TEXT = "subtitle times come from the VAD groups, and no subtitle was split; the text is kept."
ALIGNER_NOT_LOADED_TEXT = "ChronosJAV's aligner ({name}) could not be loaded ({error}): " + ALIGNER_FALLBACK_TEXT
TIMING_NOT_LOADED_TEXT = ("ChronosJAV's timing model ({name}) could not be loaded ({error}): no subtitle was "
                          "split, and subtitle times come from the aligner or the VAD groups; the text is kept.")
GROUPS_NOT_ALIGNED_TEXT = ("ChronosJAV's aligner ({name}) gave no times for {n} of {m} VAD group(s): each keeps "
                           "its text as one unsplit subtitle, timed from its VAD group (the timing model may "
                           "still move its start).")
# 1.10.3 (owner W776, approved as drafted): the timing model loaded but failed on some VAD groups. A failed group gets
# no timed segment, so it is not split and its start is not moved (timing_rules.pieces: no segment counts).
TIMING_FAILED_TEXT = ("ChronosJAV's timing model ({name}) failed on {n} of {m} VAD group(s): those subtitles are not "
                      "split, and their start times come from the aligner or the VAD group; the text is kept.")


def _is_full_scene(frames: list, scene_s: float) -> bool:
    """True when the scene's one frame covers it whole (the full-scene framer): its audio is the scene's file as it is.
    A single frame that starts at 0 but ends earlier is cut like any other (owner W461: the model minimum widens a
    short first VAD group back to 0.0, and before that a VAD group starting at 0.0 was given the whole scene)."""
    return len(frames) == 1 and frames[0].start <= 0.0 and frames[0].end >= scene_s - 0.01


def framing_entry(scene_idx: int, frames: list, framing_meta: dict, audio_path: Any, framing_path: Any,
                  dual_track: bool, framing_samples: int, sr: int) -> dict:
    """--save-metadata (1.10.4, ChronosJAV Ensemble passes; owner W841-W843; design
    docs/plans/design/2026-11-29-chronosjav-metadata-output-design.md, section 5): what one scene's frames gave the ASR
    model, with the expressions _step1_frame_and_slice() cuts with and the test _step2_4_generate_and_clean() sends
    with. Reads only; the frames and the framer's dictionary are copied, never changed."""
    meta = copy.deepcopy(dict(framing_meta or {}))
    reported = meta.pop("segmenter_params", None)
    error = meta.pop("segmenter_error", None)
    entry: dict = {"scene_index": scene_idx, "wav_read": Path(audio_path).name if audio_path is not None else None}
    if dual_track:
        entry["framing_wav"] = Path(framing_path).name if framing_path is not None else None
    entry.update(wav_sample_rate_hz=int(sr), input_samples=int(framing_samples))
    if error:
        entry["segmenter_error"] = error
    entry["framer"] = meta
    whole = _is_full_scene(frames, framing_samples / sr) if sr else False
    sent: list = []
    not_sent: list = []
    for frame in frames:
        item: dict = {"start_s": frame.start, "end_s": frame.end, "from_group": None}
        if whole:
            item.update(samples=[0, int(framing_samples)], whole_scene=True)
        else:
            item["samples"] = [int(frame.start * sr), int(frame.end * sr)]
        if frame.text is not None:
            item["not_sent"] = "carries its own text"
            not_sent.append(item)
        elif frame.duration < MIN_MODEL_AUDIO_S:
            item["not_sent"] = f"under {MIN_MODEL_AUDIO_S} s"
            not_sent.append(item)
        else:
            sent.append(item)
    entry["vad_groups_sent"] = sent
    if not_sent:
        entry["vad_groups_not_sent"] = not_sent
    if reported is not None:
        entry["_reported"] = reported
    return entry


class DecoupledSubtitlePipeline:
    """
    Model-agnostic subtitle generation pipeline.

    Composes protocol-based components into a working pipeline with
    explicit VRAM lifecycle management, alignment sentinel integration,
    and per-scene diagnostics.
    """

    def __init__(
        self,
        framer: TemporalFramer,
        generator: TextGenerator,
        cleaner: TextCleaner,
        aligner: Optional[TextAligner],
        hardening_config: HardeningConfig,
        artifacts_dir: Optional[Path] = None,
        language: str = "ja",
        context: str = "",
        stepdown_config: Optional[StepDownConfig] = None,
        timer: Optional[SpeechTimer] = None,
        line_filter: Optional[Callable[[str], bool]] = None,
    ):
        """
        Initialize the pipeline with protocol components.

        Args:
            framer: Produces temporal frames from scene audio.
            generator: Produces text from audio.
            cleaner: Cleans raw transcription text.
            aligner: Aligns text to audio for word-level timestamps.
                     None for aligner-free workflows.
            hardening_config: Timestamp resolution and boundary config.
            artifacts_dir: Directory for debug artifacts (None = no artifacts).
            language: Language code for generation and alignment.
            context: User-provided context for ASR (cast names, terminology).
            stepdown_config: Optional step-down retry config. When enabled
                and alignment collapses on a scene, the orchestrator re-frames
                with tighter grouping and retries generation + alignment.
            timer: Optional timing model (SpeechTimer). When given, step 8
                splits a frame where a new sentence starts and, where there
                are no aligner times, moves its start to where the speech
                starts (timing_rules.py).
                None = no timing step (the behaviour before 1.10.0).
            line_filter: The test of the line filters the caller runs after
                this pipeline (line_filter_test()); a split never leaves a
                part it would remove (rule T9). None = line_filter_test().
        """
        self.framer = framer
        self.generator = generator
        self.cleaner = cleaner
        self.aligner = aligner
        self.hardening_config = hardening_config
        self.artifacts_dir = artifacts_dir
        self.language = language
        self.context = context
        self.stepdown_config = stepdown_config
        self.timer = timer
        # The save-points (owner W462, W463 C1): when set, called with the scenes' subtitles as they are and the
        # stage's name, after the ASR (VAD times) and, with an aligner, after the aligner (before the timing model).
        # The caller writes them to disk, so a crash in the aligner, the timing model or later keeps the ASR's work.
        self.save_point: Optional[Callable[[list, str], None]] = None
        self.line_filter = line_filter if line_filter is not None else line_filter_test()

        # Sentinel stats accumulated across all scenes
        self.sentinel_stats: dict[str, Any] = {
            "total_scenes": 0,
            "collapsed_scenes": 0,
            "recovered_scenes": 0,
            "recovery_strategies": {"vad_guided": 0, "proportional": 0, "vad_fallback": 0},
        }

        # Set when the aligner could not be loaded for the current file and the
        # times came from the aligner-free path instead (#436). Reset per file.
        self.alignment_unavailable: Optional[str] = None
        # Set when the aligner loaded but gave no times for some VAD groups with text
        # (first pass only). Reset per file.
        self.alignment_partial: Optional[str] = None
        self._last_align_counts = (0, 0)
        # Set when the timing model could not be loaded for the current file: the
        # subtitles keep their times and no frame is split. Reset per file.
        self.timing_unavailable: Optional[str] = None
        # 1.10.3 (owner W776): set when the timing model loaded but failed on some VAD groups with text (first pass
        # only); the pipeline puts it in the run summary as a note. Reset per file.
        self.timing_partial: Optional[str] = None
        self._last_timing_counts = (0, 0)

        # --save-metadata (1.10.4, ChronosJAV Ensemble passes; owner W841-W843): set True only by QwenPipeline with
        # the switch on. Then process_scenes() starts framing_record afresh and the first framing pass adds one entry
        # per scene (framing_entry); off (the default), nothing is kept. A capture failure is kept in its problems and
        # never reaches the subtitles.
        self.keep_framing = False
        self.framing_record: Optional[dict[str, Any]] = None

        # Temp files for cleanup
        self._temp_files: list[Path] = []

    def process_scenes(
        self,
        scene_audio_paths: list[Path],
        scene_durations: list[float],
        scene_speech_regions: Optional[list[list[tuple[float, float]]]] = None,
        vad_audio_paths: Optional[list[Path]] = None,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """
        Process all scenes through the decoupled pipeline.

        When step-down retry is enabled, collapsed scenes are automatically
        retried with tighter temporal framing (Pass 2).

        Args:
            scene_audio_paths: Paths to per-scene audio files (WAV, 16kHz).
                Used for ASR generation and alignment.
            scene_durations: Duration of each scene in seconds.
            scene_speech_regions: Optional per-scene VAD speech regions
                (from Phase 4 or VadGroupedFramer metadata).
            vad_audio_paths: Optional per-scene audio files for VAD/framing
                only (dual-track ``--enhance-for-vad`` mode).  When provided,
                the framer uses these (enhanced) files for temporal framing
                while ASR slicing reads from *scene_audio_paths* (original).
                When None (default), framing and slicing use the same files.

        Returns:
            List of (WhisperResult_or_None, diagnostics_dict) per scene.
        """
        n_scenes = len(scene_audio_paths)
        if n_scenes != len(scene_durations):
            raise ValueError(f"scene_audio_paths ({n_scenes}) and scene_durations ({len(scene_durations)}) must match")
        if vad_audio_paths is not None and len(vad_audio_paths) != n_scenes:
            raise ValueError(f"vad_audio_paths ({len(vad_audio_paths)}) and scene_audio_paths ({n_scenes}) must match")

        self.alignment_unavailable = None
        self.alignment_partial = None
        # 1.10.2 (#501): True when the aligner gave times for no VAD group with text (it ran, but timed nothing).
        self.alignment_none = False
        self.timing_unavailable = None
        self.timing_partial = None
        # 1.10.3 (owner W751 B1 3): scenes whose speech segmenter failed (it caught its own error and returned no
        # groups, so the scene has no frame and its speech is not transcribed); the pipeline names them in the run
        # summary as the GGUF pipelines do. Counted in the first pass only, not in a step-down retry.
        self.segmenter_failed_scenes = 0
        self.framing_record = {"scenes": [], "problems": []} if self.keep_framing else None

        logger.info(
            "Processing %d scenes (aligner=%s, timer=%s, step-down=%s%s)",
            n_scenes,
            "yes" if self.aligner else "none",
            "yes" if self.timer else "none",
            "enabled" if (self.stepdown_config and self.stepdown_config.enabled) else "disabled",
            ", dual-track=yes" if vad_audio_paths else "",
        )

        # --- Pass 1: Normal processing ---
        self._last_align_counts = (0, 0)
        self._last_timing_counts = (0, 0)
        results = self._run_pass(
            scene_audio_paths, scene_durations, scene_speech_regions,
            vad_audio_paths=vad_audio_paths,
        )
        # From the first pass only, so a step-down retry does not count a VAD group twice.
        with_text, unaligned = self._last_align_counts
        if unaligned:
            self.alignment_partial = GROUPS_NOT_ALIGNED_TEXT.format(
                name=getattr(self.aligner, "display_name", "aligner"), n=unaligned, m=with_text)
            self.alignment_none = unaligned >= with_text
        # 1.10.3 (owner W776): the VAD groups the timing model failed on, from the first pass only, as the aligner's.
        timed, untimed = self._last_timing_counts
        if untimed:
            self.timing_partial = TIMING_FAILED_TEXT.format(
                name=getattr(self.timer, "display_name", "timing model"), n=untimed, m=timed)

        # --- Identify collapsed scenes ---
        collapsed_indices = [
            i for i, (_result, diag) in enumerate(results)
            if self._is_collapsed(diag)
        ]

        if not collapsed_indices:
            return results

        # --- Step-down decision ---
        can_reframe = hasattr(self.framer, "reframe")
        stepdown_enabled = (
            self.stepdown_config is not None
            and self.stepdown_config.enabled
            and can_reframe
        )

        if stepdown_enabled:
            logger.info(
                "Step-down: %d/%d scenes collapsed, "
                "retrying with tighter framing (%.1fs max group)",
                len(collapsed_indices), n_scenes,
                self.stepdown_config.fallback_max_group_s,
            )
            retry_results = self._run_stepdown_pass(
                collapsed_indices, scene_audio_paths,
                scene_durations, scene_speech_regions,
                vad_audio_paths=vad_audio_paths,
            )
            # The aligner loaded for pass 1 but not for the retry (#436 fallback):
            # the retry ran without alignment, which is not an improvement. Keep
            # the pass-1 results (already recovered) and say what happened.
            if self.alignment_unavailable:
                self.alignment_unavailable = self.alignment_unavailable.replace(
                    "could not be loaded",
                    "could not be reloaded for the step-down retry", 1,
                ).replace(
                    ALIGNER_FALLBACK_TEXT,
                    f"{len(collapsed_indices)} collapsed scene(s) keep their first-pass timing.", 1,
                )
                return results
            # Replace Pass 1 results for retried scenes with Pass 2 results
            for idx, retry_result in zip(collapsed_indices, retry_results):
                _pass1_diag = results[idx][1]
                _pass2_result, _pass2_diag = retry_result
                # Annotate step-down outcome
                improved = not self._is_collapsed(_pass2_diag)
                _pass2_diag["stepdown"] = {
                    "attempted": True,
                    "enabled": True,
                    "improved": improved,
                    "pass1_sentinel": _pass1_diag.get("sentinel_status", "N/A"),
                    "pass2_sentinel": _pass2_diag.get("sentinel_status", "N/A"),
                    "fallback_max_group_s": self.stepdown_config.fallback_max_group_s,
                }
                if improved:
                    results[idx] = retry_result
                    logger.info(
                        "Step-down: Scene %d improved (was COLLAPSED → %s)",
                        idx, _pass2_diag.get("sentinel_status", "?"),
                    )
                else:
                    # Pass 2 also collapsed — keep Pass 2 result anyway
                    # (proportional recovery was already applied in _step9)
                    results[idx] = retry_result
                    logger.warning(
                        "Step-down: Scene %d still collapsed after retry",
                        idx,
                    )
        else:
            # Step-down disabled or not available
            if self.stepdown_config and not self.stepdown_config.enabled:
                reason = "disabled by user configuration"
            elif not can_reframe:
                reason = "framer does not support reframing"
            else:
                reason = "not configured"
            logger.warning(
                "%d/%d scenes collapsed but step-down retry is %s. "
                "Proportional recovery applied.",
                len(collapsed_indices), n_scenes, reason,
            )
            # Annotate diagnostics for collapsed scenes
            for idx in collapsed_indices:
                results[idx][1]["stepdown"] = {
                    "attempted": False,
                    "enabled": False if (self.stepdown_config and not self.stepdown_config.enabled) else None,
                    "improved": False,
                }

        return results

    # -----------------------------------------------------------------------
    # Pass execution (shared by Pass 1 and step-down Pass 2)
    # -----------------------------------------------------------------------

    def _run_pass(
        self,
        scene_audio_paths: list[Path],
        scene_durations: list[float],
        scene_speech_regions: Optional[list[list[tuple[float, float]]]] = None,
        framer_override_max_group: Optional[float] = None,
        vad_audio_paths: Optional[list[Path]] = None,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """Execute a single pass of the pipeline (framing → generation → alignment → hardening).

        Args:
            scene_audio_paths: Per-scene audio file paths (used for ASR).
            scene_durations: Per-scene durations.
            scene_speech_regions: Optional per-scene VAD speech regions.
            framer_override_max_group: When set, calls framer.reframe()
                with this max group duration instead of framer.frame().
            vad_audio_paths: Optional per-scene audio for framing/VAD
                (dual-track mode).  When None, framing uses scene_audio_paths.
        """
        try:
            (
                scene_frames, frame_audio_paths, frame_speech_regions,
                frame_speech_starts,
            ) = self._step1_frame_and_slice(
                scene_audio_paths, scene_durations,
                framer_override_max_group=framer_override_max_group,
                vad_audio_paths=vad_audio_paths,
            )
            scene_texts = self._step2_4_generate_and_clean(scene_frames, frame_audio_paths, scene_durations)
            # Save-points (owner W462, W463 C1), not on a step-down pass, which redoes only the collapsed scenes.
            save = self.save_point is not None and framer_override_max_group is None
            if save and self.aligner is not None:
                # The ASR's text with the VAD groups' times: kept if the aligner (native CrispASR code) stops.
                self._write_save_point(
                    scene_frames, scene_texts, None, scene_audio_paths, scene_durations,
                    frame_speech_regions, scene_speech_regions, frame_speech_starts, stage="after the ASR",
                )
            scene_alignments = self._step5_7_align(scene_frames, frame_audio_paths, scene_texts, scene_durations)
            if save and self.timer is not None:
                self._write_save_point(
                    scene_frames, scene_texts, scene_alignments, scene_audio_paths, scene_durations,
                    frame_speech_regions, scene_speech_regions, frame_speech_starts,
                    # What actually ran (owner W485: the user is told how far the subtitles got).
                    stage=("after the aligner, before the timing model" if self.aligner is not None
                           else "after the ASR, before the timing model"),
                )
            scene_timings = self._step8_time(scene_frames, frame_audio_paths, scene_texts)
            results = self._step9_reconstruct_and_harden(
                scene_frames, scene_texts, scene_alignments,
                scene_audio_paths, scene_durations,
                frame_speech_regions, scene_speech_regions,
                frame_speech_starts=frame_speech_starts,
                scene_timings=scene_timings,
            )
        finally:
            self._cleanup_temp_files()
        return results

    def _write_save_point(self, scene_frames, scene_texts, scene_alignments, scene_audio_paths, scene_durations,
                          frame_speech_regions, scene_speech_regions, frame_speech_starts, stage: str) -> None:
        """A save-point (owner W462, W463 C1): step 9 without timings (and, after the ASR, without alignments), on
        copies (step 9 may change what it is given), handed to ``save_point`` with ``stage``. Its log lines are held
        back (the real step 9 prints them). A failure here is logged and the run goes on: the save-point is a safety
        copy, not a step."""
        # Step 9 counts its scenes in sentinel_stats and writes debug artifacts: neither may count twice.
        saved_stats, saved_artifacts_dir = copy.deepcopy(self.sentinel_stats), self.artifacts_dir
        self.artifacts_dir = None
        logger.info("Save-point: the subtitles %s", stage)
        was_disabled, logger.disabled = logger.disabled, True
        try:
            draft = self._step9_reconstruct_and_harden(
                copy.deepcopy(scene_frames), copy.deepcopy(scene_texts), copy.deepcopy(scene_alignments),
                scene_audio_paths, scene_durations,
                copy.deepcopy(frame_speech_regions), copy.deepcopy(scene_speech_regions),
                frame_speech_starts=copy.deepcopy(frame_speech_starts),
                scene_timings=None,
            )
        except Exception:
            logger.disabled = was_disabled
            logger.warning("Save-point could not be built; the run goes on", exc_info=True)
            return
        finally:
            logger.disabled = was_disabled
            self.sentinel_stats, self.artifacts_dir = saved_stats, saved_artifacts_dir
        try:
            self.save_point(draft, stage)
        except Exception:
            logger.warning("Save-point could not be written; the run goes on", exc_info=True)

    def _run_stepdown_pass(
        self,
        collapsed_indices: list[int],
        scene_audio_paths: list[Path],
        scene_durations: list[float],
        scene_speech_regions: Optional[list[list[tuple[float, float]]]] = None,
        vad_audio_paths: Optional[list[Path]] = None,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """Re-process collapsed scenes with tighter framing (step-down retry)."""
        retry_audio_paths = [scene_audio_paths[i] for i in collapsed_indices]
        retry_durations = [scene_durations[i] for i in collapsed_indices]
        retry_speech_regions = (
            [scene_speech_regions[i] for i in collapsed_indices]
            if scene_speech_regions else None
        )
        retry_vad_paths = (
            [vad_audio_paths[i] for i in collapsed_indices]
            if vad_audio_paths else None
        )
        # --save-metadata records the first framing only (owner W843 D1): the capture is held off for the retry, also
        # when its group length is None (a null typed into the qwen params), which would look like a first pass.
        kept, self.framing_record = self.framing_record, None
        try:
            return self._run_pass(
                retry_audio_paths, retry_durations, retry_speech_regions,
                framer_override_max_group=self.stepdown_config.fallback_max_group_s,
                vad_audio_paths=retry_vad_paths,
            )
        finally:
            self.framing_record = kept

    @staticmethod
    def _is_collapsed(diag: dict[str, Any]) -> bool:
        """Check if a scene's diagnostics indicate alignment collapse."""
        return diag.get("sentinel_status") == "COLLAPSED"

    # -----------------------------------------------------------------------
    # Step 1: Temporal framing + audio slicing
    # -----------------------------------------------------------------------

    def _step1_frame_and_slice(
        self,
        scene_audio_paths: list[Path],
        scene_durations: list[float],
        framer_override_max_group: Optional[float] = None,
        vad_audio_paths: Optional[list[Path]] = None,
    ) -> tuple[
        list[list[TemporalFrame]],
        list[list[Path]],
        list[Optional[list[list[tuple[float, float]]]]],
        list[Optional[list[Optional[float]]]],
    ]:
        """
        Frame each scene and slice audio per frame into temp WAV files.

        Args:
            framer_override_max_group: When set and the framer supports
                ``reframe()``, uses tighter grouping (step-down retry).
            vad_audio_paths: Optional per-scene audio for framing/VAD
                (dual-track ``--enhance-for-vad`` mode).  When provided,
                the framer runs on these (enhanced) files while audio
                slicing reads from *scene_audio_paths* (original quality).

        Returns:
            scene_frames: Per-scene list of TemporalFrame objects.
            frame_audio_paths: Per-scene, per-frame temp WAV paths.
            frame_speech_regions: Per-scene speech regions from framer metadata.
            frame_speech_starts: Per-scene, per-frame "3a" refined display
                starts from framer metadata (None entries fall back to the
                frame start; None per scene when the framer doesn't provide
                them). Audio slicing above always uses the RAW frame
                boundaries — the refined start affects display timing only.
        """
        n_scenes = len(scene_audio_paths)
        dual_track = vad_audio_paths is not None
        logger.info(
            "Step 1: Framing %d scenes%s%s", n_scenes,
            f" (reframe override={framer_override_max_group}s)" if framer_override_max_group else "",
            " (dual-track: enhanced→framer, original→ASR)" if dual_track else "",
        )

        scene_frames: list[list[TemporalFrame]] = []
        frame_audio_paths: list[list] = []  # Path entries, or np.ndarray in pathless mode
        frame_speech_regions: list[Optional[list[list[tuple[float, float]]]]] = []
        frame_speech_starts: list[Optional[list[Optional[float]]]] = []

        # v1.9.0 pathless mode: when the generator can consume in-memory arrays
        # AND there is no aligner (e.g. anime-whisper, which is vad_only), skip the
        # per-VAD-group temp WAV write entirely and pass numpy slices downstream.
        # Fail-safe: if either condition is unmet, fall back to the WAV path.
        pathless = getattr(self.generator, "accepts_array", False) and (
            self.aligner is None or getattr(self.aligner, "accepts_array", False)
        ) and (self.timer is None or getattr(self.timer, "accepts_array", False))
        if pathless:
            logger.debug(
                "Step 1: pathless mode — in-memory frame audio, no temp WAVs"
            )

        for scene_idx, audio_path in enumerate(scene_audio_paths):
            # Dual-track: framer runs on enhanced audio, slicing on original
            framing_path = vad_audio_paths[scene_idx] if dual_track else audio_path
            framing_audio, sr = self._load_audio(framing_path)

            # Run framer (or reframe for step-down)
            if framer_override_max_group is not None and hasattr(self.framer, "reframe"):
                framing_result = self.framer.reframe(
                    framing_audio, sr, max_group_duration_s=framer_override_max_group,
                )
            else:
                framing_result = self.framer.frame(framing_audio, sr)
                if framing_result.metadata.get("segmenter_error"):
                    self.segmenter_failed_scenes = getattr(self, "segmenter_failed_scenes", 0) + 1
            frames = framing_result.frames
            scene_frames.append(frames)

            # Extract speech regions from framer metadata (VadGroupedFramer provides these)
            regions = framing_result.metadata.get("speech_regions")
            frame_speech_regions.append(regions)
            # "3a" refined display starts (VadGroupedFramer; None elsewhere)
            frame_speech_starts.append(framing_result.metadata.get("speech_starts"))

            # --save-metadata: this scene's frames as the ASR model is given them, first framing pass only (owner
            # W843 D1: a step-down retry's frames are not recorded). Its own guard: nothing here reaches the frames.
            if self.framing_record is not None and framer_override_max_group is None:
                try:
                    self.framing_record["scenes"].append(framing_entry(
                        scene_idx, frames, framing_result.metadata, audio_path, framing_path, dual_track,
                        len(framing_audio), sr))
                except Exception as e:  # noqa: BLE001 - nothing of the metadata may reach the subtitles
                    self.framing_record["problems"].append(f"scene {scene_idx} framing: {type(e).__name__}: {e}")

            if pathless:
                # In-memory slicing — NO temp WAV. ASR always reads the ORIGINAL
                # audio (load it explicitly under dual-track, since framing_audio
                # is the enhanced track in that mode).
                if dual_track:
                    asr_audio, sr = self._load_audio(audio_path)
                else:
                    asr_audio = framing_audio
                frame_entries: list = []
                for frame in frames:
                    if _is_full_scene(frames, len(framing_audio) / sr):
                        frame_entries.append(asr_audio)  # full-scene frame
                    else:
                        start_sample = int(frame.start * sr)
                        end_sample = int(frame.end * sr)
                        # .copy() so the parent scene array can be freed after the
                        # scene loop — bounds peak RAM to the speech regions only.
                        frame_entries.append(asr_audio[start_sample:end_sample].copy())
                frame_audio_paths.append(frame_entries)
            else:
                # Load ASR audio (only needed if dual-track and we have frames to slice)
                if dual_track and not _is_full_scene(frames, len(framing_audio) / sr):
                    asr_audio, sr = self._load_audio(audio_path)
                else:
                    asr_audio = framing_audio  # same source, no extra load

                # Slice audio per frame → temp WAV (always from ASR audio)
                frame_paths = []
                for frame_idx, frame in enumerate(frames):
                    if _is_full_scene(frames, len(framing_audio) / sr):
                        # Full-scene frame — use original ASR audio path (no slicing needed)
                        frame_paths.append(audio_path)
                    else:
                        # Slice and write temp WAV from ASR audio
                        start_sample = int(frame.start * sr)
                        end_sample = int(frame.end * sr)
                        frame_audio = asr_audio[start_sample:end_sample]
                        temp_path = self._write_temp_wav(frame_audio, sr, scene_idx, frame_idx)
                        frame_paths.append(temp_path)

                frame_audio_paths.append(frame_paths)

            logger.debug(
                "Scene %d: %d frames (%.1fs)",
                scene_idx,
                len(frames),
                scene_durations[scene_idx],
            )

        total_frames = sum(len(f) for f in scene_frames)
        logger.info(
            "Step 1: Complete — %d scenes, %d total frames",
            n_scenes, total_frames,
        )
        # 1.10.3 (owner W764 "A model shall not be loaded into VRAM or RAM before it is needed", W776; inspection F2,
        # F7): the framer's speech segmenter is released once every scene is framed, before the ASR model loads. The
        # next file, or a step-down re-framing, builds it again, so the two never coexist. framer.cleanup() is the
        # framer's own release, safe to call twice (the end-of-run cleanup calls it again).
        self.framer.cleanup()

        return scene_frames, frame_audio_paths, frame_speech_regions, frame_speech_starts

    # -----------------------------------------------------------------------
    # Steps 2-4: Text generation + cleaning
    # -----------------------------------------------------------------------

    def _step2_4_generate_and_clean(
        self,
        scene_frames: list[list[TemporalFrame]],
        frame_audio_paths: list[list[Path]],
        scene_durations: list[float],
    ) -> list[list[str]]:
        """
        Generate text for each frame, then clean.

        VRAM lifecycle: generator.load() → generate all → generator.unload()

        Returns:
            scene_texts: Per-scene, per-frame cleaned text strings.
        """
        import time as _time

        n_scenes = len(scene_frames)
        logger.info(
            "Steps 2-4: Generating + cleaning text for %d scenes",
            n_scenes,
        )
        step24_start = _time.monotonic()

        # Collect frames that need generation (no pre-existing text)
        needs_generation = False
        for frames in scene_frames:
            for frame in frames:
                if frame.text is None:
                    needs_generation = True
                    break
            if needs_generation:
                break

        # Phase 1: Generation
        scene_raw_texts: list[list[str]] = []
        self._too_short_frames = 0

        if needs_generation:
            self.generator.load()
        # Counted: the frames sent to the ASR model -- not those that carry their own text, nor those under
        # MIN_MODEL_AUDIO_S, which are not sent (review F4).
        progress = (_StepProgress("Text generation", "transcribed",
                                  sum(1 for frames in scene_frames for f in frames
                                      if f.text is None and f.duration >= MIN_MODEL_AUDIO_S),
                                  frame_noun(scene_frames))
                    if needs_generation else None)

        try:
            for scene_idx in range(n_scenes):
                frames = scene_frames[scene_idx]
                audio_paths = frame_audio_paths[scene_idx]
                raw_texts = []

                logger.debug(
                    "Generating scene %d/%d (%.1fs audio)...",
                    scene_idx + 1, n_scenes, scene_durations[scene_idx],
                )

                # Separate framer-provided and needs-generation frames
                gen_indices = []
                gen_audio_paths = []
                for frame_idx, frame in enumerate(frames):
                    if frame.text is not None:
                        raw_texts.append(frame.text)
                    elif frame.duration < MIN_MODEL_AUDIO_S:
                        # The shortest audio a model is given (owner W461; modules/model_audio.py): a frame the
                        # framer could not widen to 0.2 s is not sent. Its text stays empty, so the aligner and the
                        # timing model skip it too. Counted, and named once at the end of this step. (A frame that
                        # carries its own text, from an SRT, keeps it.)
                        raw_texts.append("")
                        self._too_short_frames += 1
                    else:
                        raw_texts.append(None)  # placeholder
                        gen_indices.append(frame_idx)
                        gen_audio_paths.append(audio_paths[frame_idx])

                # Batch generate for frames without text
                if gen_indices:
                    try:
                        gen_contexts = [self.context] * len(gen_audio_paths) if self.context else None
                        gen_results = self.generator.generate_batch(
                            audio_paths=gen_audio_paths,
                            language=self.language,
                            contexts=gen_contexts,
                            audio_durations=[frames[i].duration for i in gen_indices],
                        )
                        for i, gen_idx in enumerate(gen_indices):
                            raw_texts[gen_idx] = gen_results[i].text
                    except Exception:
                        # Batch failed — fall back to per-frame
                        logger.warning(
                            "Batch generation failed for scene %d, falling back to per-frame",
                            scene_idx,
                            exc_info=True,
                        )
                        for i, gen_idx in enumerate(gen_indices):
                            try:
                                result = self.generator.generate(
                                    audio_path=gen_audio_paths[i],
                                    language=self.language,
                                    context=self.context if self.context else None,
                                )
                                raw_texts[gen_idx] = result.text
                            except Exception:
                                logger.error(
                                    "Generation failed for scene %d frame %d",
                                    scene_idx,
                                    gen_idx,
                                    exc_info=True,
                                )
                                raw_texts[gen_idx] = ""

                # Replace any remaining None with empty string
                raw_texts = [t if t is not None else "" for t in raw_texts]
                scene_raw_texts.append(raw_texts)
                if progress is not None:
                    progress.advance(len(gen_indices))

                # Per-scene generation result
                scene_chars = sum(len(t) for t in raw_texts)
                if scene_chars == 0:
                    logger.debug(
                        "  Scene %d/%d: empty (no text generated)",
                        scene_idx + 1, n_scenes,
                    )
                else:
                    logger.debug(
                        "  Scene %d/%d: %d chars",
                        scene_idx + 1, n_scenes, scene_chars,
                    )

                # Save raw text artifacts
                if self.artifacts_dir:
                    self._save_artifact(scene_idx, "raw", "\n---\n".join(raw_texts))

        finally:
            if needs_generation:
                self.generator.unload()
                self._safe_cuda_cleanup()

        if self._too_short_frames:
            logger.warning(
                "%d VAD group(s) shorter than %.1f s, with no room to widen them, were not "
                "transcribed", self._too_short_frames, MIN_MODEL_AUDIO_S,
            )

        # Phase 2: Cleaning
        logger.info("Cleaning %d scenes", n_scenes)
        scene_texts: list[list[str]] = []
        for scene_idx, raw_texts in enumerate(scene_raw_texts):
            clean_texts = self.cleaner.clean_batch(raw_texts)
            scene_texts.append(clean_texts)

            # Save clean text artifacts
            if self.artifacts_dir:
                self._save_artifact(scene_idx, "clean", "\n---\n".join(clean_texts))

        # Step summary
        total_raw_chars = sum(len(t) for texts in scene_raw_texts for t in texts)
        total_clean_chars = sum(len(t) for texts in scene_texts for t in texts)
        n_empty = sum(1 for texts in scene_texts if all(not t.strip() for t in texts))
        elapsed = _time.monotonic() - step24_start
        logger.info(
            "Steps 2-4: Complete — %d scenes, %d chars (%d removed by cleaning), %d empty (%.1fs)",
            n_scenes, total_clean_chars, total_raw_chars - total_clean_chars, n_empty, elapsed,
        )

        return scene_texts

    # -----------------------------------------------------------------------
    # Steps 5-7: Alignment
    # -----------------------------------------------------------------------

    def _step5_7_align(
        self,
        scene_frames: list[list[TemporalFrame]],
        frame_audio_paths: list[list[Path]],
        scene_texts: list[list[str]],
        scene_durations: list[float],
    ) -> Optional[list[list[list[dict[str, Any]]]]]:
        """
        Align text to audio for word-level timestamps.

        VRAM lifecycle: aligner.load() → align all → aligner.unload()

        Returns:
            None if no aligner, otherwise:
            scene_alignments[scene_idx][frame_idx] = list of word dicts
            Each word dict: {'word': str, 'start': float, 'end': float}
        """
        if self.aligner is None:
            return None

        import time as _time

        n_scenes = len(scene_frames)
        logger.info(
            "Steps 5-7: Aligning %d scenes", n_scenes,
        )
        step57_start = _time.monotonic()
        scene_alignments: list[list[list[dict[str, Any]]]] = []
        frames_with_text = frames_unaligned = 0

        # The aligner loads only now, after all text is generated. A failed load
        # (first use with an interrupted model download, out of memory) used to
        # end the job and throw that text away (#436). Keep the text and take the
        # aligner-free path (Branch B: times from the speech segments).
        try:
            self.aligner.load()
        except Exception as load_err:
            first_line = (str(load_err).strip().splitlines() or [""])[0][:200]
            self.alignment_unavailable = ALIGNER_NOT_LOADED_TEXT.format(
                name=getattr(self.aligner, "display_name", "aligner"),
                error=f"{type(load_err).__name__}: {first_line}",
            )
            logger.warning("%s", self.alignment_unavailable, exc_info=True)
            try:
                self.aligner.unload()
            except Exception:
                pass
            self._safe_cuda_cleanup()
            return None
        # "done", not "aligned": a frame sent to the aligner may come back without times (counted at the end of
        # this step, "The aligner gave no times for ...") (review F4).
        progress = _StepProgress("Alignment", "done",
                                 sum(1 for texts in scene_texts for t in texts if t.strip()),
                                 frame_noun(scene_frames))
        try:
            for scene_idx in range(n_scenes):
                frames = scene_frames[scene_idx]
                audio_paths = frame_audio_paths[scene_idx]
                texts = scene_texts[scene_idx]

                # Separate frames that need alignment from empty ones
                batch_indices: list[int] = []
                batch_audio_paths: list[Path] = []
                batch_texts: list[str] = []
                batch_durations: list[float] = []

                for frame_idx, (frame, audio_path, text) in enumerate(zip(frames, audio_paths, texts)):
                    if text.strip():
                        batch_indices.append(frame_idx)
                        batch_audio_paths.append(audio_path)
                        batch_texts.append(text)
                        batch_durations.append(frame.duration)

                scene_chars = sum(len(t) for t in texts if t.strip())
                logger.debug(
                    "Aligning scene %d/%d (%.1fs audio, %d chars)...",
                    scene_idx + 1, n_scenes, scene_durations[scene_idx], scene_chars,
                )

                # Initialize all frames as empty
                frame_alignments: list[list[dict[str, Any]]] = [[] for _ in frames]

                if batch_indices:
                    try:
                        # Batch align all non-empty frames for this scene
                        batch_results = self.aligner.align_batch(
                            audio_paths=batch_audio_paths,
                            texts=batch_texts,
                            language=self.language,
                            audio_durations=batch_durations,
                        )
                        # Unpack results back to per-frame positions
                        for i, frame_idx in enumerate(batch_indices):
                            word_dicts = [
                                {
                                    "word": w.word,
                                    "start": w.start,
                                    "end": w.end,
                                }
                                for w in batch_results[i].words
                            ]
                            frame_alignments[frame_idx] = word_dicts
                    except Exception:
                        # Batch failed — fall back to per-frame alignment
                        logger.warning(
                            "Batch alignment failed for scene %d, falling back to per-frame",
                            scene_idx,
                            exc_info=True,
                        )
                        for i, frame_idx in enumerate(batch_indices):
                            try:
                                align_result = self.aligner.align(
                                    audio_path=batch_audio_paths[i],
                                    text=batch_texts[i],
                                    language=self.language,
                                    audio_durations=[batch_durations[i]],
                                )
                                word_dicts = [
                                    {
                                        "word": w.word,
                                        "start": w.start,
                                        "end": w.end,
                                    }
                                    for w in align_result.words
                                ]
                                frame_alignments[frame_idx] = word_dicts
                            except Exception:
                                logger.error(
                                    "Alignment failed for scene %d frame %d",
                                    scene_idx,
                                    frame_idx,
                                    exc_info=True,
                                )

                scene_alignments.append(frame_alignments)
                # VAD groups with text that the aligner gave no times (it returns nothing when the
                # library cannot open the model, or the call fails): they keep their text over the
                # VAD group's time, and the run summary says how many (item 12).
                frames_with_text += len(batch_indices)
                progress.advance(len(batch_indices))
                frames_unaligned += sum(1 for i in batch_indices if not frame_alignments[i])

                scene_words = sum(len(fa) for fa in frame_alignments)
                logger.debug(
                    "  Scene %d/%d: %d words aligned",
                    scene_idx + 1, n_scenes, scene_words,
                )

                # Save alignment artifacts
                if self.artifacts_dir:
                    self._save_artifact(
                        scene_idx,
                        "aligned",
                        json.dumps(frame_alignments, ensure_ascii=False, indent=2),
                        ext=".json",
                    )

        finally:
            self.aligner.unload()
            self._safe_cuda_cleanup()

        total_words = sum(
            len(w) for fa_list in scene_alignments for w in fa_list
        )
        elapsed = _time.monotonic() - step57_start
        logger.info(
            "Steps 5-7: Complete — %d scenes aligned, %d total words (%.1fs)",
            n_scenes, total_words, elapsed,
        )
        self._last_align_counts = (frames_with_text, frames_unaligned)
        if frames_unaligned:
            logger.warning(
                "The aligner gave no times for %d of %d VAD group(s)",
                frames_unaligned, frames_with_text,
            )

        return scene_alignments

    # -----------------------------------------------------------------------
    # Step 8: Timing model (1.10.0, item 12 C3)
    # -----------------------------------------------------------------------

    def _step8_time(
        self,
        scene_frames: list[list[TemporalFrame]],
        frame_audio_paths: list[list[Path]],
        scene_texts: list[list[str]],
    ) -> Optional[list[list[Optional[list[timing_rules.TimedSegment]]]]]:
        """
        Run the timing model on every frame that has text.

        VRAM lifecycle: timer.load() → time all → timer.unload(), after the
        aligner is unloaded, so the three models never share memory.

        Returns:
            None if no timer (or it could not be loaded), otherwise
            scene_timings[scene_idx][frame_idx] = list of TimedSegment
            (onsets relative to the frame), or None for a frame without text.
        """
        if self.timer is None:
            return None

        import time as _time

        step8_start = _time.monotonic()
        try:
            self.timer.load()
        except Exception as load_err:
            first_line = (str(load_err).strip().splitlines() or [""])[0][:200]
            self.timing_unavailable = TIMING_NOT_LOADED_TEXT.format(
                name=getattr(self.timer, "display_name", "timing model"),
                error=f"{type(load_err).__name__}: {first_line}",
            )
            logger.warning("%s", self.timing_unavailable, exc_info=True)
            try:
                self.timer.unload()
            except Exception:
                pass
            return None

        scene_timings: list[list[Optional[list[timing_rules.TimedSegment]]]] = []
        progress = _StepProgress("Timing model", "done",
                                 sum(1 for texts in scene_texts for t in texts if t.strip()),
                                 frame_noun(scene_frames))
        try:
            for scene_idx, frames in enumerate(scene_frames):
                frame_timings: list[Optional[list[timing_rules.TimedSegment]]] = []
                for frame_idx, (audio, text) in enumerate(zip(frame_audio_paths[scene_idx], scene_texts[scene_idx])):
                    if not text.strip():
                        frame_timings.append(None)
                        continue
                    try:
                        frame_timings.append(list(self.timer.time(audio)))
                    except Exception:
                        logger.warning(
                            "Timing failed for scene %d frame %d; its times are kept",
                            scene_idx, frame_idx, exc_info=True,
                        )
                        frame_timings.append(None)
                scene_timings.append(frame_timings)
                progress.advance(sum(1 for t in scene_texts[scene_idx] if t.strip()))
                if self.artifacts_dir:
                    self._save_artifact(
                        scene_idx,
                        "timed",
                        json.dumps(
                            [None if ft is None else [asdict(s) for s in ft] for ft in frame_timings],
                            ensure_ascii=False, indent=2,
                        ),
                        ext=".json",
                    )
        finally:
            # 1.10.3 (owner W776): the model's count of failed calls (each logged at DEBUG), read before it closes.
            failed_calls = getattr(self.timer, "failed_calls", 0) or 0
            self.timer.unload()

        logger.info(
            "Step 8: Timing model done — %d scenes (%.1fs)",
            len(scene_timings), _time.monotonic() - step8_start,
        )
        # 1.10.3 (owner W776, text approved): one line per file for the VAD groups the timing model failed on, as the
        # aligner's "gave no times" line; the run summary's note is made in process_scenes.
        timed_groups = sum(1 for texts in scene_texts for t in texts if t.strip())
        self._last_timing_counts = (timed_groups, failed_calls)
        if failed_calls:
            logger.warning("The timing model failed on %d of %d VAD group(s)", failed_calls, timed_groups)
        return scene_timings

    def _timing_of(
        self,
        scene_timings: Optional[list[list[Optional[list[timing_rules.TimedSegment]]]]],
        scene_idx: int,
        frame_idx: int,
    ) -> Optional[list[timing_rules.TimedSegment]]:
        """The timed segments of one frame, or None."""
        if scene_timings is None or scene_idx >= len(scene_timings):
            return None
        frame_timings = scene_timings[scene_idx]
        return frame_timings[frame_idx] if frame_idx < len(frame_timings) else None

    # -----------------------------------------------------------------------
    # Step 9: Reconstruction + Sentinel + Hardening
    # -----------------------------------------------------------------------

    def _step9_reconstruct_and_harden(
        self,
        scene_frames: list[list[TemporalFrame]],
        scene_texts: list[list[str]],
        scene_alignments: Optional[list[list[list[dict[str, Any]]]]],
        scene_audio_paths: list[Path],
        scene_durations: list[float],
        frame_speech_regions: list[Optional[list[list[tuple[float, float]]]]],
        scene_speech_regions: Optional[list[list[tuple[float, float]]]],
        frame_speech_starts: Optional[list[Optional[list[Optional[float]]]]] = None,
        scene_timings: Optional[list[list[Optional[list[timing_rules.TimedSegment]]]]] = None,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """
        Per-scene: merge words → sentinel → reconstruct → harden.

        With ``scene_timings`` (step 8), each subtitle starts where the speech
        starts, and with word timestamps and regrouping off a frame is split
        where a new sentence starts (timing_rules.py).

        Returns list of (WhisperResult_or_None, diagnostics) per scene.
        """
        from whisperjav.modules.alignment_sentinel import (
            assess_alignment_quality,
            redistribute_collapsed_words,
        )

        n_scenes = len(scene_frames)
        logger.info(
            "Step 9: Reconstructing %d scenes", n_scenes,
        )

        results: list[tuple[Any, dict[str, Any]]] = []
        total_segments = 0
        total_collapses = 0

        vad_only_mode = self.hardening_config.timestamp_mode == TimestampMode.VAD_ONLY

        for scene_idx in range(n_scenes):
            frames = scene_frames[scene_idx]
            texts = scene_texts[scene_idx]
            duration = scene_durations[scene_idx]
            audio_path = scene_audio_paths[scene_idx]

            # "3a" refined display starts (vad_only display timing only). The
            # RAW frame boundaries already fed the ASR audio slices in Step 1;
            # this moves each subtitle's start to the first confident-speech
            # frame the segmenter recorded. Starts only move LATER, so this
            # cannot create overlaps or lose captured content.
            scene_starts = (
                frame_speech_starts[scene_idx]
                if (
                    vad_only_mode
                    and frame_speech_starts
                    and scene_idx < len(frame_speech_starts)
                )
                else None
            )
            display_starts: list[float] = []
            for fi, fr in enumerate(frames):
                ds = fr.start
                if scene_starts and fi < len(scene_starts):
                    s = scene_starts[fi]
                    if s is not None and fr.start < s < fr.end:
                        ds = s
                display_starts.append(ds)

            self.sentinel_stats["total_scenes"] += 1
            frame_timings = scene_timings[scene_idx] if scene_timings and scene_idx < len(scene_timings) else None
            timing_info: Optional[dict[str, Any]] = None

            try:
                word_count = 0
                assessment = None
                recovery_info = None
                vad_fallback_scene = False
                not_aligner = 0  # subtitles whose times are not the aligner's (the run summary)

                if scene_alignments is not None:
                    # Branch A: Aligned workflow — merge frame-relative → scene-relative
                    # Resolve regroup mode for Branch A
                    regroup_a = resolve_regroup(self.hardening_config.regroup_mode, is_branch_b=False)

                    if regroup_a is False:
                        # Frame-native path: one segment per frame (or per timed piece,
                        # step 8), skip sentinel recovery.
                        # User explicitly set regroup_mode=OFF — they want raw frame output.
                        # Sentinel assessment for diagnostics only (no recovery); a
                        # collapsed scene is not split by the timing model (rule T5).
                        flat_words = self._merge_frame_words(frames, scene_alignments[scene_idx], texts)
                        assessment = assess_alignment_quality(flat_words, duration)
                        sentinel_status = assessment["status"]
                        if sentinel_status == "COLLAPSED":
                            self.sentinel_stats["collapsed_scenes"] += 1
                            total_collapses += 1

                        if (sentinel_status == "COLLAPSED"
                                and self.hardening_config.timestamp_mode == TimestampMode.ALIGNER_WITH_VAD_FALLBACK):
                            # Owner W266 1: a collapsed scene takes the aligner-free times
                            # (Branch B below: VAD-group edges, the start moved by the timing
                            # model, no splits), as "Aligner + VAD Fallback" says; no retry.
                            vad_fallback_scene = True
                            self.sentinel_stats["recovered_scenes"] += 1
                            self.sentinel_stats["recovery_strategies"]["vad_fallback"] += 1
                            recovery_info = {"strategy": "vad_fallback", "words_redistributed": 0}
                            logger.warning(
                                "[SENTINEL] Scene %d/%d: Alignment Collapse — its subtitles take "
                                "the VAD groups' times instead of the aligner's",
                                scene_idx + 1, n_scenes,
                            )
                        else:
                            frame_word_groups, timing_info = self._timed_frame_groups(
                                frames, scene_alignments[scene_idx], texts, frame_timings,
                                allow_split=sentinel_status != "COLLAPSED",
                                aligner_start=sentinel_status != "COLLAPSED",
                                removable=self.line_filter,
                            )
                            not_aligner = self._text_only_frames(frames, scene_alignments[scene_idx], texts)
                            word_count = sum(len(g) for g in frame_word_groups)

                            result = reconstruct_frame_native(frame_word_groups, audio_path)
                    else:
                        # Standard merge-and-regroup path. The splits are the regrouping's;
                        # the start is the aligner's, so the timing model moves only the start
                        # of a frame without word times (T2; owner W296 1, W300 4).
                        frame_word_groups, timing_info = self._timed_frame_groups(
                            frames, scene_alignments[scene_idx], texts, frame_timings, allow_split=False,
                        )
                        # At most one subtitle per text-only frame; regrouping may join it to another.
                        not_aligner = self._text_only_frames(frames, scene_alignments[scene_idx], texts)
                        all_words = [w for g in frame_word_groups for w in g]
                        word_count = len(all_words)

                        # Sentinel assessment (always run for diagnostics visibility)
                        assessment = assess_alignment_quality(all_words, duration)
                        sentinel_status = assessment["status"]

                        # G3 fix: aligner_only mode wants raw aligner output —
                        # assess for diagnostics but skip recovery even if collapsed.
                        skip_recovery = (
                            self.hardening_config.timestamp_mode == TimestampMode.ALIGNER_ONLY
                        )

                        if sentinel_status == "COLLAPSED" and not skip_recovery:
                            # Standard recovery path (aligner_interpolation, aligner_vad_fallback)
                            self.sentinel_stats["collapsed_scenes"] += 1
                            total_collapses += 1
                            logger.warning(
                                "[SENTINEL] Scene %d/%d: Alignment Collapse — "
                                "coverage=%.1f%%, CPS=%.1f, %d chars in %.3fs span",
                                scene_idx + 1, n_scenes,
                                assessment["coverage_ratio"] * 100,
                                assessment["aggregate_cps"],
                                assessment["char_count"],
                                assessment["word_span_sec"],
                            )

                            # Get speech regions for recovery
                            regions = self._get_speech_regions(scene_idx, frame_speech_regions, scene_speech_regions)

                            corrected_words = redistribute_collapsed_words(all_words, duration, regions)
                            self.sentinel_stats["recovered_scenes"] += 1
                            strategy = "vad_guided" if regions else "proportional"
                            self.sentinel_stats["recovery_strategies"][strategy] += 1
                            recovery_info = {
                                "strategy": strategy,
                                "words_redistributed": len(corrected_words),
                            }

                            # Reconstruct with suppress_silence=False (H3 fix)
                            result = reconstruct_from_words(
                                corrected_words, audio_path, suppress_silence=False, regroup=regroup_a,
                            )

                        elif sentinel_status == "COLLAPSED" and skip_recovery:
                            # aligner_only: log collapse but keep raw aligner timestamps
                            self.sentinel_stats["collapsed_scenes"] += 1
                            total_collapses += 1
                            logger.info(
                                "[SENTINEL] Scene %d/%d: COLLAPSED but aligner_only mode "
                                "— keeping raw aligner timestamps (no recovery)",
                                scene_idx + 1, n_scenes,
                            )
                            result = reconstruct_from_words(
                                all_words, audio_path, suppress_silence=False, regroup=regroup_a,
                            )
                        else:
                            # OK path — ForcedAligner timestamps are already accurate.
                            # Don't let stable-ts's crude loudness quantizer shrink them.
                            result = reconstruct_from_words(
                                all_words, audio_path, suppress_silence=False, regroup=regroup_a,
                            )

                if scene_alignments is None or vad_fallback_scene:
                    # Branch B: Aligner-free (also a collapsed scene under aligner_vad_fallback
                    # with regrouping off, owner W266 1)
                    # The timing model (step 8) moves each frame's start to where the
                    # speech starts; without word times it splits nothing (rule T5).
                    if frame_timings is not None:
                        timing_info = {"frames_timed": 0, "starts_moved": 0, "splits": 0, "split_times": []}
                        for fi, frame in enumerate(frames):
                            segs = frame_timings[fi] if fi < len(frame_timings) else None
                            if segs is None:
                                continue
                            timing_info["frames_timed"] += 1
                            start = timing_rules.speech_start(segs, frame.duration)
                            if start is not None and frame.start + start > display_starts[fi]:
                                display_starts[fi] = frame.start + start
                                timing_info["starts_moved"] += 1
                    # Resolve regroup mode for Branch B (aligner-free)
                    regroup = resolve_regroup(self.hardening_config.regroup_mode, is_branch_b=True)

                    if regroup is False:
                        # Frame-native: one segment per frame, each frame = one word entry.
                        # User explicitly set regroup_mode=OFF — they want raw frame output.
                        frame_word_groups = []
                        for fi, (frame, text) in enumerate(zip(frames, texts)):
                            if text.strip():
                                frame_word_groups.append([{
                                    "word": text.strip(),
                                    "start": display_starts[fi],
                                    "end": frame.end,
                                }])
                        word_count = len(frame_word_groups)
                        result = reconstruct_frame_native(frame_word_groups, audio_path)
                        if not vad_fallback_scene:
                            sentinel_status = "N/A"
                    else:
                        # Standard split-and-regroup path
                        words = []
                        for fi, (frame, text) in enumerate(zip(frames, texts)):
                            if text.strip():
                                words.extend(
                                    split_frame_to_words(text, display_starts[fi], frame.end)
                                )
                        word_count = len(words)
                        # G1 complement: VAD_ONLY preserves exact frame boundaries —
                        # suppress_silence=False prevents stable-ts silence detection
                        # from shifting VAD group timing.
                        suppress = (
                            self.hardening_config.timestamp_mode != TimestampMode.VAD_ONLY
                        )
                        try:
                            result = reconstruct_from_words(
                                words, audio_path, suppress_silence=suppress, regroup=regroup,
                            )
                        except Exception as regroup_err:
                            logger.warning(
                                "Scene %d: regrouping failed (%s), "
                                "retrying without regrouping",
                                scene_idx, regroup_err,
                            )
                            result = reconstruct_from_words(
                                words, audio_path, suppress_silence=suppress, regroup=False,
                            )
                        if not vad_fallback_scene:
                            sentinel_status = "N/A"

                # Hardening (shared by all paths)
                # Resolve per-scene speech regions for VAD_ONLY mode
                per_scene_regions = self._get_speech_regions(
                    scene_idx, frame_speech_regions, scene_speech_regions,
                )
                config = HardeningConfig(
                    timestamp_mode=self.hardening_config.timestamp_mode,
                    scene_duration_sec=duration,
                    speech_regions=per_scene_regions,
                )
                hardening_diag = harden_scene_result(result, config)

                segment_count = len(result.segments) if result and result.segments else 0
                total_segments += segment_count

                # Per-scene progress
                # "N/A" (no aligner ran, the default since 1.10.1) is as ordinary as "OK": one line per scene
                # at INFO put 268 lines into the console for one film (owner W647 5). Anything else is shown.
                (logger.debug if sentinel_status in ("OK", "N/A") else logger.info)(
                    "Scene %d/%d: %d words → %d segments (sentinel: %s)",
                    scene_idx + 1, n_scenes, word_count, segment_count, sentinel_status,
                )

                # Canonical diagnostics (SceneDiagnostics v2.0.0). Aligner native counts
                # the subtitles whose times came from the aligner (owner W300 1): not those
                # of an aligner-free scene (vad_only, an aligner that could not be loaded,
                # a collapsed scene's VAD-group times) or of any collapsed scene, not a
                # text-only frame's (rule T3), not those hardening had to time.
                hardened = hardening_diag.interpolated_count + hardening_diag.fallback_count
                if scene_alignments is None or vad_fallback_scene or sentinel_status == "COLLAPSED":
                    not_aligner = segment_count
                not_aligner = min(max(0, segment_count - hardened), not_aligner)
                aligner_native_count = max(0, segment_count - hardened - not_aligner)

                # VAD regions for this scene (if available)
                vad_regions = None
                if per_scene_regions:
                    vad_regions = [
                        {"start": round(s, 3), "end": round(e, 3)}
                        for s, e in per_scene_regions
                    ]

                # "3a" audit trail: raw VAD frame boundaries (the audio fed to the ASR),
                # written in every run (F7, owner W307 1: before, only in vad_only runs),
                # and the refined display start where it is used (vad_only; else None).
                # internal_breaks reserved for the future "3b" splitter.
                frame_timing = [
                    {
                        "vad_start": round(fr.start, 3),
                        "vad_end": round(fr.end, 3),
                        "speech_start": round(display_starts[fi], 3) if scene_starts is not None else None,
                        "internal_breaks": [],
                    }
                    for fi, fr in enumerate(frames)
                ]

                scene_diag = SceneDiagnostics(
                    schema_version="2.0.0",
                    scene_index=scene_idx,
                    scene_duration_sec=duration,
                    framer_backend=frames[0].source if frames else "",
                    frame_count=len(frames),
                    word_count=word_count,
                    segment_count=segment_count,
                    sentinel_status=sentinel_status,
                    sentinel_triggers=assessment.get("triggers", []) if assessment else [],
                    sentinel_recovery=recovery_info,
                    timing_aligner_native=aligner_native_count,
                    timing_interpolated=hardening_diag.interpolated_count,
                    timing_vad_fallback=hardening_diag.fallback_count + not_aligner,
                    timing_total_segments=segment_count,
                    hardening_clamped=hardening_diag.clamped_count,
                    hardening_sorted=hardening_diag.sorted,
                    vad_regions=vad_regions,
                    frame_timing=frame_timing,
                    timing_model=timing_info,
                )
                diagnostics = asdict(scene_diag)

                # Save diagnostics artifact
                if self.artifacts_dir:
                    self._save_artifact(
                        scene_idx,
                        "diag",
                        json.dumps(diagnostics, ensure_ascii=False, indent=2),
                        ext=".json",
                    )

                results.append((result, diagnostics))

            except Exception as e:
                logger.error(
                    "Scene %d failed: %s",
                    scene_idx,
                    e,
                    exc_info=True,
                )
                error_diag = SceneDiagnostics(
                    scene_index=scene_idx,
                    scene_duration_sec=scene_durations[scene_idx] if scene_idx < len(scene_durations) else 0.0,
                    error=str(e),
                )
                results.append((None, asdict(error_diag)))

        logger.info(
            "Step 9: Complete — %d scenes, %d total segments, %d collapses",
            n_scenes, total_segments, total_collapses,
        )

        return results

    # -----------------------------------------------------------------------
    # Word merging: frame-relative → scene-relative
    # -----------------------------------------------------------------------

    @staticmethod
    def _frame_words_or_text(
        frame: TemporalFrame,
        word_list: list[dict[str, Any]],
        text: Optional[str],
    ) -> list[dict[str, Any]]:
        """A frame's aligned words; a frame whose text got no word times keeps its text as one
        word spanning the frame (frame-relative), so no text is lost (rule T3, 1.10.0)."""
        if word_list or not text or not text.strip():
            return list(word_list)
        return [{"word": text.strip(), "start": 0.0, "end": frame.duration}]

    @staticmethod
    def _merge_frame_words(
        frames: list[TemporalFrame],
        frame_word_lists: list[list[dict[str, Any]]],
        texts: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """
        Merge per-frame word lists into a single scene-relative word list.

        Each frame's words are in frame-relative coordinates.  We offset
        them by frame.start to convert to scene-relative coordinates.
        With ``texts``, a frame with text but no word times keeps its text.
        """
        all_words: list[dict[str, Any]] = []

        for fi, (frame, word_list) in enumerate(zip(frames, frame_word_lists)):
            offset = frame.start
            text = texts[fi] if texts and fi < len(texts) else None
            for w in DecoupledSubtitlePipeline._frame_words_or_text(frame, word_list, text):
                all_words.append(
                    {
                        "word": w["word"],
                        "start": w["start"] + offset,
                        "end": w["end"] + offset,
                    }
                )

        return all_words

    @staticmethod
    def _group_frame_words(
        frames: list[TemporalFrame],
        frame_word_lists: list[list[dict[str, Any]]],
    ) -> list[list[dict[str, Any]]]:
        """
        Group per-frame word lists into scene-relative word groups (one per frame).

        Like _merge_frame_words but keeps frame grouping instead of flattening.
        Each frame's words are offset by frame.start to convert from frame-relative
        to scene-relative coordinates.

        Returns:
            List of per-frame word groups (empty frames omitted).
        """
        groups: list[list[dict[str, Any]]] = []
        for frame, word_list in zip(frames, frame_word_lists):
            offset = frame.start
            frame_words = [
                {"word": w["word"], "start": w["start"] + offset, "end": w["end"] + offset}
                for w in word_list
            ]
            if frame_words:
                groups.append(frame_words)
        return groups

    @staticmethod
    def _text_only_frames(
        frames: list[TemporalFrame],
        frame_word_lists: list[list[dict[str, Any]]],
        texts: Optional[list[str]],
    ) -> int:
        """The frames with text but no word times (rule T3): each is one subtitle not timed by the aligner."""
        return sum(
            1 for fi, (_frame, word_list) in enumerate(zip(frames, frame_word_lists))
            if not word_list and texts and fi < len(texts) and texts[fi] and texts[fi].strip()
        )

    @staticmethod
    def _timed_frame_groups(
        frames: list[TemporalFrame],
        frame_word_lists: list[list[dict[str, Any]]],
        texts: Optional[list[str]],
        frame_timings: Optional[list[Optional[list[timing_rules.TimedSegment]]]],
        allow_split: bool = True,
        aligner_start: bool = True,
        removable: Optional[Callable[[str], bool]] = None,
    ) -> tuple[list[list[dict[str, Any]]], Optional[dict[str, Any]]]:
        """
        Scene-relative word groups: one per frame, or one per timed piece (step 8).

        A frame with text but no word times keeps its text (rule T3). With the
        frame's timed segments, timing_rules.pieces() splits it where a new
        sentence starts (when ``allow_split`` and the frame has word times). Each
        part starts at its first character's aligner time (T2, owner W296 1); a
        frame without word times, or with ``aligner_start`` off (a collapsed
        scene), moves its start to the Whisper onset instead. A split never leaves
        a part ``removable`` says a later line filter would remove (T9, W296 2).
        Without timings this is _group_frame_words() plus the kept text.

        Returns the groups and the timing counts for the diagnostics (None
        without timings).
        """
        groups: list[list[dict[str, Any]]] = []
        info: Optional[dict[str, Any]] = None
        if frame_timings is not None:
            info = {"frames_timed": 0, "starts_moved": 0, "splits": 0, "split_times": []}
        for fi, (frame, word_list) in enumerate(zip(frames, frame_word_lists)):
            text = texts[fi] if texts and fi < len(texts) else None
            words = DecoupledSubtitlePipeline._frame_words_or_text(frame, word_list, text)
            segs = frame_timings[fi] if frame_timings is not None and fi < len(frame_timings) else None
            if not words:
                continue
            if segs is None:
                parts = [[dict(w) for w in words]]
            else:
                parts = timing_rules.pieces(words, segs, frame.duration,
                                            allow_split=allow_split and bool(word_list),
                                            aligner_start=aligner_start and bool(word_list),
                                            removable=removable)
                info["frames_timed"] += 1
                if parts and parts[0][0]["start"] > words[0]["start"] + 1e-9:
                    info["starts_moved"] += 1
                info["splits"] += max(0, len(parts) - 1)
                info["split_times"].extend(round(frame.start + p[0]["start"], 3) for p in parts[1:])
            for part in parts:
                if part:
                    groups.append([
                        {"word": w["word"], "start": w["start"] + frame.start, "end": w["end"] + frame.start}
                        for w in part
                    ])
        return groups, info

    # -----------------------------------------------------------------------
    # Speech regions resolution
    # -----------------------------------------------------------------------

    @staticmethod
    def _get_speech_regions(
        scene_idx: int,
        frame_speech_regions: list[Optional[list[list[tuple[float, float]]]]],
        scene_speech_regions: Optional[list[list[tuple[float, float]]]],
    ) -> Optional[list[tuple[float, float]]]:
        """
        Get speech regions for a scene, preferring explicit over framer-derived.

        Priority:
            1. scene_speech_regions (passed by caller, e.g., from Phase 4 VAD)
            2. frame_speech_regions (from VadGroupedFramer metadata)
        """
        # Priority 1: Explicit scene-level regions
        if scene_speech_regions and scene_idx < len(scene_speech_regions):
            regions = scene_speech_regions[scene_idx]
            if regions:
                return regions

        # Priority 2: Framer-derived regions (flatten per-frame regions)
        if scene_idx < len(frame_speech_regions):
            per_frame_regions = frame_speech_regions[scene_idx]
            if per_frame_regions:
                flat: list[tuple[float, float]] = []
                for frame_regions in per_frame_regions:
                    flat.extend(frame_regions)
                return flat if flat else None

        return None

    # -----------------------------------------------------------------------
    # Audio I/O helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _load_audio(path: Path) -> tuple[np.ndarray, int]:
        """Load audio from file as numpy array."""
        if sf is None:
            raise ImportError("soundfile is required for audio loading")
        audio, sr = sf.read(str(path), dtype="float32")
        # Ensure mono
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio, sr

    def _write_temp_wav(
        self,
        audio: np.ndarray,
        sample_rate: int,
        scene_idx: int,
        frame_idx: int,
    ) -> Path:
        """Write audio slice to a temporary WAV file."""
        if sf is None:
            raise ImportError("soundfile is required for audio writing")

        temp_dir = self.artifacts_dir or Path(tempfile.gettempdir())
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"dsp_s{scene_idx:03d}_f{frame_idx:03d}.wav"
        sf.write(str(temp_path), audio, sample_rate)
        self._temp_files.append(temp_path)
        return temp_path

    def _cleanup_temp_files(self) -> None:
        """Delete temporary audio files."""
        cleaned = 0
        for path in self._temp_files:
            try:
                if path.exists():
                    path.unlink()
                    cleaned += 1
            except OSError:
                pass
        if cleaned > 0:
            logger.debug("Cleaned %d temp files", cleaned)
        self._temp_files.clear()

    # -----------------------------------------------------------------------
    # Artifact saving
    # -----------------------------------------------------------------------

    def _save_artifact(
        self,
        scene_idx: int,
        name: str,
        content: str,
        ext: str = ".txt",
    ) -> None:
        """Save a debug artifact to artifacts_dir."""
        if not self.artifacts_dir:
            return
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        path = self.artifacts_dir / f"scene{scene_idx:03d}_{name}{ext}"
        path.write_text(content, encoding="utf-8")

    # -----------------------------------------------------------------------
    # CUDA cleanup
    # -----------------------------------------------------------------------

    @staticmethod
    def _safe_cuda_cleanup() -> None:
        """Give PyTorch's cached GPU memory back after a model is released, before the next model loads.

        1.10.3 (owner W764, W776; model-memory inspection F1, F5): also in an Ensemble pass process, where the shared
        gpu_utils.safe_cuda_cleanup() skips it (issue #82, a Windows crash put down to PyTorch beside CTranslate2).
        Only this pipeline's release points call it; the shared function, which balanced, fast and faster use, is
        unchanged. Before ADR-006's audit item M5 these release points emptied the cache themselves, as the
        speech-enhancer helper still does after every scene in the same pass process. torch is not imported here:
        without it, nothing was cached.
        """
        import gc
        import sys

        gc.collect()
        torch = sys.modules.get("torch")
        if torch is None:
            return
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.debug("CUDA cache cleared (subtitle pipeline release point)")
        except Exception as e:  # noqa: BLE001 - a cache release never stops the run
            logger.debug(f"CUDA cache clear failed (non-fatal): {e}")

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    def cleanup(self) -> None:
        """Release all component resources."""
        self.framer.cleanup()
        self.generator.cleanup()
        if self.aligner:
            self.aligner.cleanup()
        self._cleanup_temp_files()
