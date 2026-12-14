#!/usr/bin/env python3
"""The shared chain of the CrispASR pipelines (1.10.0; route B, code structure S2, owner W175-W176).

Two pipelines for the user, Parakeet-CrispASR and Cohere-CrispASR (Ensemble passes only, W118 2), one
chain in the code. Each pipeline is a small subclass that names itself, its models and its row of the
per-model table (ENGINE); everything else is here (route B design, sections 3-4):

  1. readiness, once per pass: CrispASR, the device (--device, W194 1), the model file (downloaded by
     WhisperJAV, SHA-256 checked, staged under a plain-ASCII name when needed);
  2. a mono WAV of the film (16 kHz; 48 kHz for a speech enhancer);
  3. scenes: the pass's scene detector, semantic by default with ChronosJAV's 12-48 s (W202 5d,
     W214 2), auditok and silero with the same 12-48 s (since 1.10.3, W813 Q4); the audio analytics
     with semantic only (W202 5b, W211 C2, T55); then the pass's speech enhancer, if any, as the qwen
     pipeline runs it (one track, or enhanced audio for the speech segmenter only, W232 8);
  4. the speech segmenter, scene by scene, through ChronosJAV's VadGroupedFramer, with the settings of
     the pipeline the owner named (W199 DIR1, W202): fidelity's for Parakeet, the qwen pipeline's for
     Cohere (whisperjav/crispasr/pass_settings.py); it is released before the model runs;
  5. each VAD group's audio, cut from its scene's audio in memory, goes to CrispASR on its own, one
     call per group (Parakeet option P2, Cohere option C1); the model is opened once per pass (W202 5a);
  5b. with an aligner in the row (Cohere, W248 3, W249): each group's text is aligned to its audio by the
     CrispASR aligner (whisperjav/crispasr/aligner.py, wav2vec2-ja), loaded once per pass;
  6. each group's result is taken apart and its subtitles built by the row's line rule
     (whisperjav/crispasr/lines.py): Parakeet cut only at natural cues (W203, W204); Cohere's aligned
     groups at sentence-end marks only, with chained ends (W259), a group the aligner gives nothing for
     one subtitle;
  7. scene SRTs, stitched; post-processing by the row's clean-up (whisperjav/crispasr/cleanup.py, 1.10.1; owner
     W421 i1, W422): a raw copy, fidelity's duplicate merge, hallucination filter and repetition cleaner, then the
     three filters (nonverbal, nonlinguistic, scene overlap; W129 6), and fidelity's artifacts file; MOSS-CrispASR
     the duplicate merge, the three filters and its interjection rules (W505 2 b-d; before it the three filters
     only, W421 i3). Cohere-CrispASR's text is cleaned before the aligner (ChronosJAV's text cleaner);
     <name>.whisperjav.ja.srt.

Times: Parakeet's token times (W93 c5, W116); Cohere's from the aligner's character times, or the VAD group
edges where there are none (design note docs/plans/design/2026-10-28-chronosjav-timing-c3-c1.md, section 6).
Since 1.10.1 --passN-word-timestamps {model,aligner} switches the aligner on or off for one pass (owner W411-W414;
CrispASRPipeline.engine_row); the default is each pipeline's own (manifest.word_timestamps_for).
"""

import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from whisperjav.crispasr import cleanup as crispasr_cleanup
from whisperjav.crispasr import install, lines, manifest
from whisperjav.crispasr.aligner import CrispAligner
from whisperjav.crispasr.engine import MIN_NEW_TOKENS, SAMPLE_RATE, BindingEngine, CrispSegment, CrispToken
from whisperjav.crispasr.errors import CrispASRRunError, CrispASRSetupError
from whisperjav.crispasr.manifest import JAPANESE_NAMES, ModelFile, model_for
from whisperjav.modules.model_audio import MIN_MODEL_AUDIO_S
from whisperjav.crispasr.pass_settings import (NO_SEGMENTER, SegmenterSettings, scene_detector_for, scene_max_s_for,
                                               scene_min_s_for, segmenter_settings)
from whisperjav.pipelines.base_pipeline import BasePipeline
from whisperjav.utils.logger import logger
from whisperjav.utils.output_naming import transcription_name

# --save-metadata (1.10.4; owner W833, W834; design docs/plans/design/2026-11-29-metadata-output-assessment.md): one
# record per media file and pass, <name>.<code>.pass<N>.metadata.json beside the pass's subtitle file. Texts: the
# owner's (W834 decision 3, W837).
METADATA_SUFFIX = "metadata.json"
METADATA_STRUCTURE_VERSION = "1.1.0"
METADATA_WARNING = "Could not save metadata to {filename}: {reason}. Subtitle output is unaffected."
METADATA_INCOMPLETE = "Could not save all metadata to {filename}: {reason}. Subtitle output is unaffected."
# What the code does not establish or does not keep (design sections 2, 3, 9).
METADATA_UNAVAILABLE = (
    "the user's typed pass settings (pass_settings.pass_config holds them after main.py filled its defaults)",
    "frame-level speech probabilities",
    "sample-exact media-to-audio mapping (ffmpeg extracts with aresample=async=1)",
    "the speech segmenter backends' end-sample convention",
    "the clean-up stages' internal limits (constants in the code)",
    "the aligner's internal settings",
)
# How each speech segmenter backend gives sample numbers, seconds and confidence, and how much of its input is
# analysed (design sections 3 and 9). Looked up by the configured backend name.
_NOT_CHECKED = "not checked"
_HANDED_WHOLE = "handed whole to the library; the library's own coverage is not established"
SEGMENTER_BASIS = {
    "silero": {"samples": "the library's integers, at 16 kHz", "seconds": "samples / 16000",
               "confidence": "1.0, a placeholder", "coverage": _HANDED_WHOLE},
    "silero-v6.2": {"samples": "the library's integers", "seconds": "samples / rate",
                    "confidence": "1.0, a placeholder", "coverage": _HANDED_WHOLE},
    "ten": {"samples": "computed: int(seconds x 16000)", "seconds": "the backend's float",
            "confidence": "mean of TEN's frame probabilities",
            "coverage": "whole input analysed (every 256-sample step, the last zero-padded)"},
    "firered-vad": {"samples": "computed: int(seconds x 16000)", "seconds": "the backend's float",
                    "confidence": "FireRedVAD's value when given, else 1.0 (which of the two occurs is not checked)",
                    "coverage": _HANDED_WHOLE},
    "whisperseg": {"samples": "computed: int(seconds x 16000)", "seconds": "the backend's float",
                   "confidence": "mean probability, clipped to 0-1",
                   "coverage": "whole input analysed (30 s pieces, the last zero-padded)"},
    "whisper-vad": {"samples": "computed: int(seconds x 16000)", "seconds": "the backend's float",
                    "confidence": "1 + average log-probability, clipped; not a probability",
                    "coverage": _HANDED_WHOLE},
    "nemo": {"samples": "computed: int(seconds x 16000)", "seconds": "the backend's float",
             "confidence": "1.0, a placeholder", "coverage": _HANDED_WHOLE},
}
SEGMENTER_BASIS["silero-v3.1"] = SEGMENTER_BASIS["silero-v4.0"] = SEGMENTER_BASIS["silero"]
# How the scene detector's audio is cut (design section 2).
SCENE_CUT_RULES = {
    "auditok": "audio[int(start_s * rate):int(end_s * rate)] of the extracted audio",
    "silero": "audio[int(start_s * rate):int(end_s * rate)] of the extracted audio",
    "semantic": ("int(start_s * rate), the end clamped to the audio length; the times rounded to milliseconds by the "
                 "semantic module before the cut; buffered, so neighbouring scenes overlap"),
    "none": "the whole audio",
}
# Keys of the pass settings left out of the record: free text unrelated to a GGUF pass, and credential names.
_LEFT_OUT_KEYS = ("xxl_exe", "xxl_args")
_CREDENTIAL_KEY = re.compile(r"(^|_)(api_?key|token|secret|password|credentials?)$", re.IGNORECASE)


@dataclass(frozen=True)
class EngineRow:
    """A pipeline's row of the per-model table (route B design 6)."""
    line_rule: str          # lines.LINE_RULES: "tokens" (Parakeet, P2), "group" (Cohere, C1), "segments" (MOSS)
    audio_analytics: bool   # both pipelines today (Cohere W202 5b, Parakeet W211 C2)
    # The CrispASR aligner that times the model's text after the ASR step (manifest.ALIGNER_MODELS short name),
    # or None. Cohere-CrispASR: wav2vec2-ja (owner W248 3, W249; design note 2026-10-28, section 6); an aligned
    # group's subtitles are cut by the "tokens" rule for onset times (sentence-end marks only, chained ends;
    # W259), a group the aligner gives nothing for keeps ``line_rule``.
    aligner: Optional[str] = None
    # The model's own token times are starts only (no end times): the "tokens" rule then cuts at sentence-end
    # marks only and ends each subtitle where the next starts, the last at the VAD group's end (lines.tokens_rule
    # onsets=True, end_at_group=True). ReazonSpeech-CrispASR (owner W412: native starts with VAD ends).
    onsets: bool = False
    # False: the "tokens" rule cuts at sentence-end marks only, not at pauses (Kotoba, Whisper-Turbo, Whisper-Large
    # keep W401's cutting with their own times, W412). Parakeet-CrispASR cuts at pauses too (W203, W204).
    cut_at_pauses: bool = True
    # A limit on the tokens one call may write, per second of the VAD group's audio counting at most the piece
    # CrispASR decodes at a time (30 s; engine.BindingEngine.token_limit), and the fewest it may write; None for the
    # model's own limit. MOSS-CrispASR only (owner W406 i1; W505 2 a: 20 a second, at least 128): without it the
    # model can repeat a line to its own limit on non-speech.
    tokens_per_second: Optional[float] = None
    token_floor: int = MIN_NEW_TOKENS
    # Post-processing (1.10.1; owner W421 i1, W422; whisperjav/crispasr/cleanup.py): the stages on the stitched
    # subtitles, and the stages on each VAD group's text before the aligner (run only while the aligner is on).
    cleanup: Tuple[str, ...] = crispasr_cleanup.SRT_STAGES
    text_cleanup: Tuple[str, ...] = ()


@dataclass
class _Scene:
    index: int
    path: Path
    start: float  # media-file time, seconds: the scene detector's padded start
    end: float


@dataclass
class _Group:
    scene: int
    start: float  # scene time, seconds
    end: float


class CrispASRPipeline(BasePipeline):
    """The shared chain; subclasses set PIPELINE_NAME, LABEL and ENGINE."""

    PIPELINE_NAME = ""
    LABEL = ""
    ENGINE: EngineRow = EngineRow("group", False)
    # The row with --passN-word-timestamps model, for a pipeline whose ENGINE has an aligner; None means ENGINE
    # without the aligner. Cohere-CrispASR sets its own: its token times, cut at sentence-end marks only (owner
    # W413, W414).
    ENGINE_WITHOUT_ALIGNER: Optional[EngineRow] = None

    @classmethod
    def engine_row(cls, word_timestamps: Optional[str] = None) -> EngineRow:
        """This pipeline's row for --passN-word-timestamps (None: the pipeline's default, ENGINE).

        "aligner" on a pipeline without one adds the default aligner: a group the aligner times is cut as
        Cohere-CrispASR's aligned groups are; a group it gives nothing for keeps the pipeline's own rule.
        "model" on a pipeline with an aligner gives ENGINE_WITHOUT_ALIGNER.
        """
        choice = manifest.word_timestamps_for(cls.PIPELINE_NAME, word_timestamps)
        row = cls.ENGINE
        if choice == "aligner":
            return row if row.aligner else dataclasses.replace(row, aligner=manifest.DEFAULT_ALIGNER)
        if not row.aligner:
            return row
        return cls.ENGINE_WITHOUT_ALIGNER or dataclasses.replace(row, aligner=None)

    # The scenes (pass_settings.scene_detector_for, scene_min_s_for, scene_max_s_for): semantic with ChronosJAV's 12 s
    # minimum (qwen_pipeline.py, safe chunking; W202 5d) and a 48 s maximum; MOSS-CrispASR semantic with 90-240 s
    # (owner W482). auditok and silero the same minimum and maximum since 1.10.3 (owner W808 D1, W813 Q4): they join
    # a shorter piece to its neighbour; before, a 12 s minimum made them drop it (design 22.9.1; owner W232 14).
    # The model's own settings from the pass's Customize values (--passN-params), or None: a class with
    # from_params(params), prompt() and fixed_token_limit() (MOSS-CrispASR: crispasr/moss_prompt.MossSettings).
    MODEL_SETTINGS = None
    # T55 (design 22.10).
    ANALYTICS_NEED_SEMANTIC = ("{label}: audio analytics need the semantic scene detector; this pass uses "
                               "{method}, so they are not made.")
    MIN_GROUP_S = 0.1  # VadGroupedFramer drops shorter groups; nothing shorter is sent to CrispASR

    def __init__(self,
                 output_dir: str = "./output",
                 temp_dir: str = "./temp",
                 keep_temp_files: bool = False,
                 save_metadata_json: bool = False,
                 progress_display=None,
                 model_name: Optional[str] = None,
                 speech_segmenter: Optional[str] = None,
                 language: str = "ja",
                 subs_language: str = "native",
                 sensitivity: Optional[str] = None,
                 device: Optional[str] = None,
                 vad_threshold: Optional[float] = None,
                 speech_pad_ms: Optional[int] = None,
                 cues: Optional[lines.CueSettings] = None,
                 scene_detector: Optional[str] = None,
                 speech_enhancer: Optional[str] = None,
                 speech_enhancer_model: Optional[str] = None,
                 enhance_for_vad: bool = False,
                 scene_params: Optional[Dict[str, Any]] = None,
                 segmenter_overrides: Optional[Dict[str, Any]] = None,
                 word_timestamps: Optional[str] = None,
                 model_params: Optional[Dict[str, Any]] = None,
                 metadata_output: bool = False,
                 run_id: Optional[str] = None,
                 **kwargs):
        """
        Args:
            model_name: a short name from the manifest; None means this pipeline's default.
            speech_segmenter: the speech segmenter; None means this pipeline's default. "none" (owner W457,
                W458): no speech detection; each scene goes to the model whole, as one VAD group.
            language: the source language; Japanese only.
            subs_language: "direct-to-english" still writes Japanese, with one console line.
            sensitivity: the pass's sensitivity; None means the pipeline's own, aggressive for Parakeet and
                balanced for Cohere (CRISPASR_DEFAULT_SENSITIVITY; W344, W135 2).
            device: --device (None, auto, cuda, cpu; W194 1).
            vad_threshold, speech_pad_ms: --passN-vad-threshold and --passN-speech-pad-ms (W208), applied
                as fidelity or the qwen pipeline applies them (pass_settings.segmenter_settings).
            cues: the pause values of the "tokens" line rule (W208); None means lines.DEFAULT_CUES.
            scene_detector: auditok, silero, semantic or none; None means the pipeline's own: semantic (design
                22.9.1, W214 2; MOSS-CrispASR too since W482, before it silero, W426 4).
            speech_enhancer, speech_enhancer_model: the pass's speech enhancer; None or "none" means none.
            enhance_for_vad: the enhanced audio goes to the speech segmenter only, the original to
                CrispASR (W232 8), as the qwen pipeline's dual track.
            scene_params, segmenter_overrides: the pass's Customize values (Scene and Segmenter tabs).
            word_timestamps: --passN-word-timestamps, "model" or "aligner"; None means the pipeline's default
                (manifest.word_timestamps_for; owner W411-W414). Picks the pass's row (engine_row).
            model_params: the pass's Customize values for the model (MODEL_SETTINGS; MOSS-CrispASR's MOSS tab,
                owner W428 I1 4); ignored by a pipeline without MODEL_SETTINGS. A value that cannot be used raises
                ValueError, naming the key.
            metadata_output: --save-metadata (1.10.4, owner W833): write this file's metadata record beside its
                subtitle file (_write_metadata). Not --debug's save_metadata_json, which is unchanged.
            run_id: the run's identifier, written into each metadata record (main.py: metadata_run_id).
            **kwargs: pass settings this pipeline does not use arrive here and are not used.
        """
        super().__init__(output_dir=output_dir, temp_dir=temp_dir, keep_temp_files=keep_temp_files,
                         save_metadata_json=save_metadata_json, **kwargs)
        from whisperjav.utils.progress_display import DummyProgress

        self.progress = progress_display or DummyProgress()
        if str(language or "ja").strip().lower() not in JAPANESE_NAMES:
            raise ValueError(f"{self.LABEL} transcribes Japanese only; the source language is '{language}'.")
        self.lang_code = "ja"
        self.subs_language = subs_language
        if subs_language == "direct-to-english":
            logger.warning(f"{self.LABEL} cannot translate: it writes Japanese subtitles. Translate them "
                           f"afterwards with --translate or whisperjav-translate.")
        self.model: ModelFile = model_for(self.PIPELINE_NAME, model_name)
        # The pass's row: ENGINE, or with the aligner switched on or off by --passN-word-timestamps.
        self.word_timestamps: str = manifest.word_timestamps_for(self.PIPELINE_NAME, word_timestamps)
        self.engine: EngineRow = self.engine_row(self.word_timestamps)
        self.segmenter: SegmenterSettings = segmenter_settings(self.PIPELINE_NAME, speech_segmenter, sensitivity,
                                                               vad_threshold=vad_threshold,
                                                               speech_pad_ms=speech_pad_ms)
        if segmenter_overrides:
            # The Customize Segmenter tab, on top of the resolved settings (as the qwen branch does).
            overrides = dict(segmenter_overrides)
            self.segmenter = dataclasses.replace(
                self.segmenter,
                max_group_duration_s=overrides.pop("max_group_duration_s", self.segmenter.max_group_duration_s),
                chunk_threshold_s=overrides.pop("chunk_threshold_s", self.segmenter.chunk_threshold_s),
                config={**self.segmenter.config, **overrides})
        self.speech_segmenter = self.segmenter.backend
        self.model_settings = (self.MODEL_SETTINGS.from_params(model_params)
                               if self.MODEL_SETTINGS is not None else None)
        self.scene_detector = str(scene_detector or scene_detector_for(self.PIPELINE_NAME)).strip().lower()
        self.scene_min_s = scene_min_s_for(self.PIPELINE_NAME)
        self.scene_max_s = scene_max_s_for(self.PIPELINE_NAME)
        self.scene_params: Dict[str, Any] = dict(scene_params or {})
        self.enhancer_backend = str(speech_enhancer or "none").strip().lower()
        self.enhancer_model = speech_enhancer_model
        self.enhance_for_vad = bool(enhance_for_vad)
        self.sensitivity = self.segmenter.sensitivity
        self.device = device
        self.cues: lines.CueSettings = cues or lines.DEFAULT_CUES

        self.audio_extractor = None
        self.asr: Optional[BindingEngine] = None  # opened for each file's ASR step, closed after it (1.10.3, W776)
        self.aligner: Optional[CrispAligner] = None  # loaded for each file to align, unloaded after it (1.10.3, W776)
        self._aligner_error: Optional[str] = None
        self._runtime: Optional[install.RuntimeChoice] = None
        self._model_path: Optional[Path] = None
        self._setup_error: Optional[Exception] = None
        self._device_line_shown = False
        self.degradations: List[str] = []
        self.notes: List[str] = []
        # Post-processing (cleanup.py): built once per pass; the text cleaner's changes are kept per file.
        self._srt_cleanup = crispasr_cleanup.SrtCleanup(self.engine.cleanup, label=self.LABEL)
        self._text_cleaner: Optional[crispasr_cleanup.TextCleaner] = None
        self._text_changes: List[crispasr_cleanup.TextChange] = []
        self._model_texts: Dict[int, str] = {}
        # Where the raw copy and the artifacts file go, and the pass in their names: set per file by the Ensemble
        # pass worker (the raw_subs folder beside the pass's subtitle file); None = <output_dir>/raw_subs, no pass.
        self.raw_subs_dir: Optional[str] = None
        self.pass_tag: Optional[str] = None
        # --save-metadata: the switch and the run's identifier; the language code the pass worker names the pass's
        # files with, and the pass settings it received, set per file by the worker (None: this pipeline's own code,
        # no pass settings). _meta is this file's capture, None with the switch off.
        self.metadata_output = bool(metadata_output)
        self.run_id = run_id
        self.metadata_language_code: Optional[str] = None
        self.metadata_pass_config: Optional[Dict[str, Any]] = None
        self._meta: Optional[Dict[str, Any]] = None

        if self.speech_segmenter == NO_SEGMENTER:
            logger.info(f"{self.LABEL} ready: model {self.model.label}, no speech segmenter: each scene goes to "
                        f"the model whole")
        else:
            logger.info(f"{self.LABEL} ready: model {self.model.label}, speech segmenter {self.speech_segmenter} "
                        f"({self.sensitivity}), VAD groups of at most {self.segmenter.max_group_duration_s:g} s")

    def get_mode_name(self) -> str:
        return self.PIPELINE_NAME

    # -----------------------------------------------------------------------------------------------
    # The run
    # -----------------------------------------------------------------------------------------------

    def process(self, media_info: Dict) -> Dict:
        started = time.time()
        # The worker reuses one pipeline object for every file of the pass.
        self.degradations = []
        self.notes = []
        self._text_changes = []
        self._model_texts = {}
        self._meta = ({"problems": [], "scene_detection": None, "scenes": []} if self.metadata_output else None)
        # 1.10.3 subtitle sanitization gate: this file's count of lines kept for the pass-through words starts at 0
        # (the text cleaner adds to it; cleanup.SrtCleanup.run says it, with relaxed).
        from whisperjav.modules import subs_sanitization_gate as gate
        gate.reset_file()
        input_file = Path(media_info["path"])
        basename = media_info["basename"]
        md = self._new_metadata(input_file, basename)

        self.progress.set_current_step("Preparing CrispASR", 1, 6)
        runtime, model_path = self._ready()
        if not self._device_line_shown:
            logger.info(runtime.device_line(self.LABEL))
            self._device_line_shown = True
        if runtime.note_in_summary:
            self.notes.append(runtime.device_line(self.LABEL))
        md["config"]["crispasr"].update({"crispasr_version": runtime.version, "build": runtime.build,
                                         "device": runtime.device, "use_gpu": runtime.use_gpu,
                                         "model_path": str(model_path)})

        self.progress.set_current_step("Extracting audio", 2, 6)
        wav, duration = self._extract_audio(input_file, basename)
        md["input_info"] = {"processed_audio_file": str(wav), "audio_duration_seconds": duration}

        self.progress.set_current_step("Detecting scenes", 3, 6)
        scenes = self._detect_scenes(wav, basename, md)
        md["stages"]["scene_detection"] = {"scenes": len(scenes), "method": self.scene_detector}
        # The pass's speech enhancer (design 22.9.1): the scenes CrispASR reads, and the scenes the
        # speech segmenter reads (the enhanced ones with --passN-enhance-for-vad).
        scenes, vad_scenes = self._enhance(scenes, md)

        self.progress.set_current_step("Finding speech", 4, 6)
        groups, failed_scenes = self._speech_groups(vad_scenes)
        if failed_scenes:
            self.notes.append(f"{self.LABEL}: the speech segmenter failed on {failed_scenes} scene(s); "
                              f"their speech was not transcribed.")
        speech_s = sum(g.end - g.start for g in groups)
        md["stages"]["groups"] = {"count": len(groups), "seconds": round(speech_s, 2),
                                  "failed_scenes": failed_scenes}
        if self.speech_segmenter == NO_SEGMENTER:
            logger.info(f"{self.LABEL}: no speech segmenter: {len(groups)} of {len(scenes)} scenes go to the model "
                        f"whole, {speech_s:.0f} s of audio in {duration:.0f} s")
        else:
            # "the groups span", not "of speech": the figure is the summed length of the VAD groups, the pauses
            # inside a group included; the audio analytics' "Speech detected in N%" is a different measure
            # (text approved, owner W648 1).
            logger.info(f"{self.LABEL}: {len(groups)} VAD groups over {len(scenes)} scenes; "
                        f"the groups span {speech_s:.0f} s of {duration:.0f} s")

        self.progress.set_current_step("Transcribing with CrispASR", 5, 6)
        results: List[Tuple[_Group, List[CrispSegment]]] = []
        aligned: set = set()
        try:
            if groups:
                results = self._transcribe(scenes, groups, md)
                # 1.10.3 (owner W764, W776; model-memory inspection F4): the model is closed once its text is in,
                # before the aligner opens, so the two never hold GPU memory together.
                if self.asr is not None and self.asr.is_open:
                    self.asr.close()
                if self.engine.aligner and self.engine.text_cleanup:
                    self._clean_texts(scenes, results, md)
                if self.engine.aligner:
                    aligned = self._align(scenes, results, md)
            elif failed_scenes:
                # 1.10.3 (owner W752 5; wording W764 2, texts sheet item 3): not "no speech was found" when the
                # speech segmenter failed; its error is in the lines above.
                logger.info(f"{self.LABEL}: the speech segmenter failed on {failed_scenes} of {len(scenes)} scene(s) "
                            f"of {basename}; their speech was not transcribed (the error is above)")
            else:
                logger.info(f"{self.LABEL}: no speech was found in {basename}")
        finally:
            # The model is opened for each file's ASR step and closed after it, also when the step fails, and the
            # aligner goes with it, so the next file's speech enhancer and speech segmenter never share GPU memory
            # with them (W217 19; review P7 finding 15). 1.10.3 (owner W764, W776; inspection F4, F6): for every
            # file, with or without a speech enhancer; until 1.10.2, without one they stayed open for the whole pass
            # (W202 5a), at the cost of no reload per file.
            if self.asr is not None and self.asr.is_open:
                self.asr.close()
            if self.aligner is not None:
                self.aligner.unload()

        self.progress.set_current_step("Building subtitles", 6, 6)
        stitched, count_raw = self._build_subtitles(scenes, results, basename, md, aligned)
        if self.save_metadata_json:
            self._write_group_record(basename, scenes, results, aligned)
        stats, count = self._postprocess(stitched, count_raw, basename)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        final_srt = self.output_dir / transcription_name(basename, self.lang_code)
        if count > 0:
            shutil.copy2(stitched, final_srt)
        else:
            final_srt.write_text("", encoding="utf-8")

        total = time.time() - started
        md["output_files"] = {"final_srt": str(final_srt), "stitched_srt": str(stitched)}
        md["srt_path"] = str(final_srt)
        md["stages"]["postprocessing"] = stats
        md["summary"] = {
            "final_subtitles_refined": count,
            "final_subtitles_raw": count_raw,
            "quality_metrics": {"hallucinations_removed": stats.get("hallucinations_removed", 0),
                                "repetitions_removed": stats.get("repetitions_removed", 0),
                                "duration_adjustments": stats.get("overlap_shifted", 0),
                                "empty_removed": stats.get("empty_removed", 0), "cps_filtered": 0,
                                "logprob_filtered": 0, "nonverbal_filtered": stats.get("nonverbal_dropped", 0)},
            "total_processing_time_seconds": round(total, 2),
            "degradations": list(self.degradations),
            "notes": list(self.notes),
        }
        md["total_time_sec"] = round(total, 2)
        md["metadata_master"]["updated_at"] = datetime.now().isoformat() + "Z"

        if self.save_metadata_json:
            self.metadata_manager.save_master_metadata(md, basename)
        self.cleanup_temp_files(basename)
        self._write_metadata(md, final_srt, basename, count)
        logger.info(f"{self.LABEL}: {count} subtitles in {final_srt} ({total:.1f} s)")
        return md

    def _new_metadata(self, input_file: Path, basename: str) -> Dict:
        now = datetime.now().isoformat() + "Z"
        return {
            "metadata_master": {"structure_version": "1.0.0", "created_at": now, "updated_at": now},
            "input_file": str(input_file),
            "basename": basename,
            "pipeline": self.PIPELINE_NAME,
            "config": {"crispasr": {"model": self.model.name, "repo": self.model.repo_id,
                                    "revision": self.model.revision, "backend": self.model.backend,
                                    "word_timestamps": self.word_timestamps,
                                    "line_rule": self.engine.line_rule, "aligner": self.engine.aligner,
                                    "onsets": self.engine.onsets, "cut_at_pauses": self.engine.cut_at_pauses,
                                    "cleanup": list(self.engine.cleanup),
                                    "text_cleanup": list(self.engine.text_cleanup) if self.engine.aligner else [],
                                    "cues": self.cues.as_dict() if self.engine.line_rule == "tokens" else None,
                                    "speech_segmenter_settings": self.segmenter.as_dict(),
                                    "model_settings": (self.model_settings.as_dict()
                                                       if self.model_settings is not None else None),
                                    "threads": None}},
            "stages": {},
            "output_files": {},
            "summary": {},
        }

    # -----------------------------------------------------------------------------------------------
    # 1. Readiness, once per pass
    # -----------------------------------------------------------------------------------------------

    def _ready(self) -> Tuple[install.RuntimeChoice, Path]:
        """CrispASR, the device and the model file, made ready once per pass.

        A setup failure is kept and raised again for the pass's other files, so a failed 2.4 GB
        download is not repeated for every film.
        """
        if self._setup_error is not None:
            raise self._setup_error
        try:
            if self._runtime is None:
                self._runtime = install.prepare_runtime(self.device, self.model)
            if self._model_path is None or not Path(self._model_path).is_file():
                path = install.ensure_model(self.model)
                self._model_path = install.stage_model(path, self.temp_dir, self.model.sha256)
        except CrispASRSetupError as e:
            self._setup_error = e
            raise
        return self._runtime, self._model_path

    def _engine(self, md: Dict) -> BindingEngine:
        """The engine, opened at each file's ASR step (1.10.3, owner W776; kept for the pass until 1.10.2, W202 5a)."""
        if self._setup_error is not None:
            raise self._setup_error
        if self.asr is None:
            settings = self.model_settings
            self.asr = BindingEngine(self._model_path, self.model.backend, self._runtime.use_gpu,
                                     label=self.model.label, tokens_per_second=self.engine.tokens_per_second,
                                     token_floor=self.engine.token_floor,
                                     max_new_tokens=settings.fixed_token_limit() if settings is not None else None,
                                     ask=settings.prompt() if settings is not None else None,
                                     decoding=(settings.decoding() if settings is not None
                                               and hasattr(settings, "decoding") else None))
        if not self.asr.is_open:
            opened = time.time()
            try:
                self.asr.open()
            except CrispASRSetupError as e:
                self._setup_error = e
                self.asr = None
                raise
            md["stages"].setdefault("asr", {})["open_seconds"] = round(time.time() - opened, 2)
        md["config"]["crispasr"]["threads"] = self.asr.n_threads
        return self.asr

    # -----------------------------------------------------------------------------------------------
    # 2-4. Audio, scenes, speech
    # -----------------------------------------------------------------------------------------------

    def _extract_audio(self, input_file: Path, basename: str) -> Tuple[Path, float]:
        from whisperjav.modules.audio_extraction import AudioExtractor
        from whisperjav.modules.audio_integrity import apply_to_run as apply_audio_integrity

        if self.audio_extractor is None:
            # 16 kHz, or 48 kHz for a speech enhancer (it resamples its output to 16 kHz).
            from whisperjav.modules.speech_enhancement import get_extraction_sample_rate
            self.audio_extractor = AudioExtractor(sample_rate=get_extraction_sample_rate(self.enhancer_backend))
        wav, duration = self.audio_extractor.extract(input_file, self.temp_dir / f"{basename}_extracted.wav")
        apply_audio_integrity(self.audio_extractor.last_integrity, self.degradations,
                              in_summary=self.audio_integrity_in_summary)
        return Path(wav), float(duration)

    def scene_detector_kwargs(self) -> Dict[str, Any]:
        """The scene detector's settings for this pass (design 22.9.1): semantic, auditok and silero with the
        pipeline's shortest scene (ChronosJAV's 12 s; MOSS-CrispASR 90 s, owner W482) and longest scene (48 s;
        MOSS-CrispASR 240 s, W482); none, one scene per file; rscn (owner W448-W452; not offered in 1.10.1, W482), its
        preset for this pipeline (rscn/settings.py), its own lengths. The Customize Scene tab's values on top (rscn takes
        only its rscn_ keys). 1.10.3 (owner W808 D1, W813 Q4): auditok and silero get the minimum too, since they join a
        shorter piece to its neighbour; before (W232 14), they kept their own, because they dropped it."""
        kwargs: Dict[str, Any] = {"method": self.scene_detector}
        if self.scene_detector in ("semantic", "auditok", "silero"):
            kwargs.update(min_duration=self.scene_min_s, max_duration=self.scene_max_s)
        elif self.scene_detector == "rscn":
            kwargs.update(pipeline=self.PIPELINE_NAME)
        kwargs.update(self.scene_params)
        return kwargs

    def _media_record(self, basename: str, md: Dict) -> Optional[Any]:
        """rscn only (owner W450 2g): the media record of the file being transcribed (modules/media_record.py), saved
        as <basename>_media.json in the temp folder and passed to the scene detector, which reads the picture from
        it. None for the other scene detectors, which do not use it."""
        if self.scene_detector != "rscn" or not md.get("input_file"):
            return None
        from whisperjav.modules import media_record

        record = media_record.probe(Path(md["input_file"]))
        try:
            md["media_record"] = str(record.save(self.temp_dir / f"{basename}_media.json"))
        except OSError as e:
            logger.warning(f"{self.LABEL}: the media record could not be saved ({e})")
        return record

    def _detect_scenes(self, wav: Path, basename: str, md: Dict) -> List[_Scene]:
        """The pass's scenes (scene_detector_kwargs); the audio analytics with semantic scenes."""
        from whisperjav.modules.scene_detection_backends import SceneDetectorFactory

        scenes_dir = self.temp_dir / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)
        if self.scene_detector == "rscn":
            # No fall-back to auditok when rscn cannot be built (review finding 5; v6 11.6): a fall-back would give MOSS
            # 29 s scenes with only a warning. Whether a failed scene detector falls back is the owner's decision (D9).
            kwargs = self.scene_detector_kwargs()
            kwargs.pop("method")
            detector = SceneDetectorFactory.create("rscn", **kwargs)
        else:
            detector = SceneDetectorFactory.safe_create_from_legacy_kwargs(**self.scene_detector_kwargs())
        media = self._media_record(basename, md)
        extra = {"media": media} if media is not None else {}
        try:
            result = detector.detect_scenes(Path(wav), scenes_dir, basename, **extra)
            tuples = result.to_legacy_tuples()
            method = getattr(result, "method", self.scene_detector)
            # --save-metadata: before the detector's clean-up, which drops the semantic module's record.
            self._meta_capture("scene detection", self._capture_scene_detection, result, detector, wav)
        finally:
            detector.cleanup()
        scenes = [_Scene(i, Path(p), float(s), float(e)) for i, (p, s, e, _d) in enumerate(tuples)]
        if method == "rscn":
            # The run record (settings in force, cuts, marks) beside the scenes (rscn/backend.py), in the temp folder;
            # the settings in force and each scene's marks also go into the file's metadata, which outlives it.
            params = dict(result.parameters or {})
            md["rscn_record"] = params.pop("record", None)
            md["rscn"] = {"settings": params,
                          "scenes": [{"start_s": round(sc.start_sec, 3), "end_s": round(sc.end_sec, 3),
                                      **sc.metadata} for sc in result.scenes]}
        if self.engine.audio_analytics and self.scene_detector != "semantic":
            # The analytics need the semantic detector's scenes (design 21.4): one line per file (T55).
            logger.info(self.ANALYTICS_NEED_SEMANTIC.format(label=self.LABEL, method=self.scene_detector))
        elif self.engine.audio_analytics:
            # As the qwen pipeline: which scenes look acoustically difficult. Prints only; never raises.
            from whisperjav.modules.analytics import report as report_audio_analytics

            analytics = report_audio_analytics(wav, [(sc.index, sc.start, sc.end) for sc in scenes],
                                               scene_method=method, vad_threshold=None)
            if analytics is not None:
                md.setdefault("audio_analytics", analytics.to_dict())
        return scenes

    def _enhance(self, scenes: List[_Scene], md: Dict) -> Tuple[List[_Scene], List[_Scene]]:
        """The pass's speech enhancer, as the qwen pipeline runs it (qwen_pipeline.py, phase 3):
        (the scenes CrispASR reads, the scenes the speech segmenter reads), both at 16 kHz.

        One track: the enhanced scenes for both. --passN-enhance-for-vad: the enhanced scenes for the
        speech segmenter, the original scenes resampled to 16 kHz for CrispASR. The enhancer is
        released before the speech segmenter and the CrispASR model run (W217 19).
        """
        from whisperjav.modules.speech_enhancement import (create_enhancer_direct, enhance_scenes,
                                                           is_passthrough_backend, resample_scenes)

        if is_passthrough_backend(self.enhancer_backend):
            if self.enhance_for_vad:
                logger.warning(f"{self.LABEL}: --enhance-for-vad does nothing without a speech enhancer.")
            return scenes, scenes
        started = time.time()
        tuples = [(sc.path, sc.start, sc.end, sc.end - sc.start) for sc in scenes]
        from whisperjav.utils.device_detector import pass_device
        # The enhancer runs on PyTorch and follows --device as every part does (22.3.1; P7 finding 3).
        enhancer = create_enhancer_direct(backend=self.enhancer_backend, model=self.enhancer_model,
                                          device=pass_device(self.device))
        try:
            enhanced = enhance_scenes(tuples, enhancer, self.temp_dir, degradations=self.degradations)
        finally:
            enhancer.cleanup()
            del enhancer
            from whisperjav.utils.gpu_utils import safe_cuda_cleanup
            safe_cuda_cleanup()
        enhanced_scenes = [_Scene(sc.index, Path(t[0]), sc.start, sc.end) for sc, t in zip(scenes, enhanced)]
        asr_scenes = enhanced_scenes
        if self.enhance_for_vad:
            originals = resample_scenes(tuples, self.temp_dir)
            asr_scenes = [_Scene(sc.index, Path(t[0]), sc.start, sc.end) for sc, t in zip(scenes, originals)]
        md["stages"]["enhancement"] = {"backend": self.enhancer_backend, "dual_track": self.enhance_for_vad,
                                       "time_sec": round(time.time() - started, 2)}
        return asr_scenes, enhanced_scenes

    @staticmethod
    def _read_scene(path: Path):
        """A scene WAV as mono float32 at 16 kHz."""
        import numpy as np
        import soundfile as sf

        audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.float32)
        if rate != SAMPLE_RATE:
            raise CrispASRRunError(f"the scene audio {path.name} is at {rate} Hz, not {SAMPLE_RATE} Hz")
        return np.ascontiguousarray(audio, dtype=np.float32)

    def _speech_groups(self, scenes: List[_Scene]) -> Tuple[List[_Group], int]:
        """The VAD groups of every scene, in scene time; the segmenter is released before returning.

        Returns the groups and the number of scenes the segmenter failed on.
        With the speech segmenter "none" (owner W457, W458): each scene is one group, start to end.
        """
        if self.speech_segmenter == NO_SEGMENTER:
            return self._whole_scenes(scenes)
        from whisperjav.modules.subtitle_pipeline.framers.vad_grouped import VadGroupedFramer

        framer = VadGroupedFramer(segmenter_backend=self.segmenter.backend,
                                  max_group_duration_s=self.segmenter.max_group_duration_s,
                                  chunk_threshold_s=self.segmenter.chunk_threshold_s,
                                  min_frame_duration_s=self.MIN_GROUP_S,
                                  segmenter_config=dict(self.segmenter.config))
        if self._meta is not None:
            framer.keep_last_result = True  # --save-metadata only (VadGroupedFramer.keep_last_result)
        groups: List[_Group] = []
        failed = 0
        too_short = 0
        try:
            for scene in scenes:
                audio = None
                try:
                    audio = self._read_scene(scene.path)
                    result = framer.frame(audio, SAMPLE_RATE)
                except Exception as e:
                    failed += 1
                    logger.warning(f"{self.LABEL}: speech segmentation failed for scene {scene.index}: {e}")
                    # frame() did not return: its kept result is not this scene's, so none is read.
                    self._meta_capture("speech segmentation", self._capture_vad_scene, scene, audio, None, None,
                                       str(e))
                    continue
                if result.metadata.get("segmenter_error"):
                    # The segmenter caught its own failure and returned an empty result: not silence.
                    failed += 1
                    logger.warning(f"{self.LABEL}: speech segmentation failed for scene {scene.index}: "
                                   f"{result.metadata['segmenter_error']}")
                    self._meta_capture("speech segmentation", self._capture_vad_scene, scene, audio, framer, result,
                                       str(result.metadata["segmenter_error"]))
                    continue
                self._meta_capture("speech segmentation", self._capture_vad_scene, scene, audio, framer, result, None)
                clip_end = len(audio) / SAMPLE_RATE
                for frame in result.frames:
                    start, end = max(0.0, frame.start), min(clip_end, frame.end)
                    if end - start >= MIN_MODEL_AUDIO_S:
                        groups.append(_Group(scene.index, start, end))
                    elif end - start >= self.MIN_GROUP_S:
                        # The shortest audio a model is given (owner W461; modules/model_audio.py): the framer
                        # could not widen it to 0.2 s. Not sent; counted.
                        too_short += 1
        finally:
            try:
                framer.cleanup()
            except Exception as e:
                logger.debug(f"{self.LABEL}: segmenter cleanup: {e}")
            del framer
            gc.collect()
        self._note_too_short(too_short, "VAD group(s)")
        return groups, failed

    def _whole_scenes(self, scenes: List[_Scene]) -> Tuple[List[_Group], int]:
        """The speech segmenter "none" (owner W457, W458): each scene is one VAD group, from its first sample to its
        last, so it goes to the model whole. No segmenter is loaded. A scene shorter than MIN_GROUP_S (0.1 s) is not
        sent, as a shorter VAD group is not; one of 0.1-0.2 s is not sent either (the model minimum, owner W461;
        modules/model_audio.py) and is counted in a note; a scene whose audio cannot be read counts as failed."""
        import soundfile as sf

        groups: List[_Group] = []
        failed = 0
        too_short = 0
        for scene in scenes:
            try:
                info = sf.info(str(scene.path))
                length = info.frames / float(info.samplerate)
            except Exception as e:
                failed += 1
                logger.warning(f"{self.LABEL}: the audio of scene {scene.index} could not be read: {e}")
                self._meta_capture("speech segmentation", self._capture_whole_scene, scene, None, str(e))
                continue
            self._meta_capture("speech segmentation", self._capture_whole_scene, scene, info, None)
            if length >= MIN_MODEL_AUDIO_S:
                groups.append(_Group(scene.index, 0.0, length))
            elif length >= self.MIN_GROUP_S:
                too_short += 1
        self._note_too_short(too_short, "scene(s)")
        return groups, failed

    def _note_too_short(self, count: int, what: str) -> None:
        """One note per file for the pieces not sent because they are shorter than the model minimum (W461)."""
        if count:
            self.notes.append(f"{self.LABEL}: {count} {what} shorter than {MIN_MODEL_AUDIO_S:g} s were not "
                              f"transcribed (the shortest audio a model is given)")

    # -----------------------------------------------------------------------------------------------
    # 5. One CrispASR call per VAD group
    # -----------------------------------------------------------------------------------------------

    def _transcribe(self, scenes: List[_Scene], groups: List[_Group],
                    md: Dict) -> List[Tuple[_Group, List[CrispSegment]]]:
        """Each group's audio, cut from its scene's audio in memory, to CrispASR on its own."""
        engine = self._engine(md)
        scene_of = {sc.index: sc for sc in scenes}
        progress = self._progress_logger()
        results: List[Tuple[_Group, List[CrispSegment]]] = []
        failed, without_text = 0, 0
        first_reason: Optional[str] = None
        began = time.time()
        loaded_scene, audio = None, None
        for i, g in enumerate(groups):
            segments: List[CrispSegment] = []
            try:
                if loaded_scene != g.scene:
                    audio, loaded_scene = None, None
                    audio = self._read_scene(scene_of[g.scene].path)
                    loaded_scene = g.scene
                piece = audio[int(g.start * SAMPLE_RATE):int(g.end * SAMPLE_RATE)].copy()
                if len(piece) < int(self.MIN_GROUP_S * SAMPLE_RATE):
                    raise CrispASRRunError("the VAD group's audio is shorter than 0.1 s")
                segments = engine.transcribe(piece)
            except (CrispASRRunError, ValueError, OSError, RuntimeError) as e:
                failed += 1
                first_reason = first_reason or str(e)
                logger.debug(f"{self.LABEL}: VAD group {i} (scene {g.scene}, {g.start:.2f}-{g.end:.2f} s) failed: {e}")
            else:
                if not any(seg.text.strip() for seg in segments):
                    without_text += 1
            results.append((g, segments))
            progress(i + 1, len(groups))
        md["stages"].setdefault("asr", {}).update({"groups": len(groups), "without_text": without_text,
                                                   "failed": failed, "seconds": round(time.time() - began, 2)})
        if failed == len(groups):
            raise CrispASRRunError(f"the CrispASR call failed for every VAD group of this file: {first_reason}")
        if failed:
            self.degradations.append(f"{self.LABEL}: {failed} of {len(groups)} VAD group(s) could not be "
                                     f"transcribed ({first_reason})")
        if without_text:
            self.notes.append(f"{self.LABEL}: {without_text} of {len(groups)} VAD group(s) gave no text")
        return results

    def _progress_logger(self) -> Callable[[int, int], None]:
        """Console lines at every tenth of the groups: in an Ensemble pass, the log is the progress display."""
        state = {"next": 10}

        def report(done: int, total: int) -> None:
            percent = int(done * 100 / max(1, total))
            if percent >= state["next"] or done >= total:
                logger.info(f"{self.LABEL}: {done} of {total} VAD groups transcribed ({percent}%)")
                state["next"] = (percent // 10 + 1) * 10

        return report

    # -----------------------------------------------------------------------------------------------
    # 5b. The aligner: the model's text timed to the group's audio (owner W248 3, W249)
    # -----------------------------------------------------------------------------------------------

    # Texts approved by the owner as drafted (W268); design note 2026-10-28, section 9.
    ALIGNER_NOT_LOADED = ("{label}'s aligner ({model}) could not be loaded ({reason}): each VAD group is one "
                          "subtitle at the group's edges, as before 1.10.0.")
    # The same for a "group" pipeline newer than 1.10.0 (Qwen3-ASR-CrispASR, 1.10.2, owner W574), for which "as before
    # 1.10.0" would not be true.
    ALIGNER_NOT_LOADED_NEW = ("{label}'s aligner ({model}) could not be loaded ({reason}): each VAD group is one "
                              "subtitle at the group's edges.")
    GROUP_RULE_BEFORE_1100 = ("cohere-crispasr",)
    GROUPS_NOT_ALIGNED = "{label}: {n} of {m} VAD group(s) could not be aligned; they keep the VAD group's edges"
    # The same for a pipeline whose own rule uses the model's word times, with --passN-word-timestamps aligner
    # (Part B, 1.10.1; drafted under the owner's W416 approval, to be shown to him).
    ALIGNER_NOT_LOADED_OWN_TIMES = ("{label}'s aligner ({model}) could not be loaded ({reason}): the model's own "
                                    "word times are used.")
    GROUPS_NOT_ALIGNED_OWN_TIMES = ("{label}: {n} of {m} VAD group(s) could not be aligned; they keep the model's "
                                    "own word times")
    # MOSS-CrispASR's model gives segment times, not word times (1.10.1; drafted under W428 I2, to be shown to him).
    ALIGNER_NOT_LOADED_SEGMENT_TIMES = ("{label}'s aligner ({model}) could not be loaded ({reason}): the model's "
                                        "own segment times are used.")
    GROUPS_NOT_ALIGNED_SEGMENT_TIMES = ("{label}: {n} of {m} VAD group(s) could not be aligned; they keep the "
                                        "model's own segment times")

    def _aligner_texts(self) -> Tuple[str, str]:
        """The two notes for an aligner that could not be loaded and for groups it could not align, by the row's
        line rule: the VAD group's edges ("group"), the model's word times ("tokens"), its segment times
        ("segments")."""
        if self.engine.line_rule == "group":
            first = (self.ALIGNER_NOT_LOADED if self.PIPELINE_NAME in self.GROUP_RULE_BEFORE_1100
                     else self.ALIGNER_NOT_LOADED_NEW)
            return first, self.GROUPS_NOT_ALIGNED
        if self.engine.line_rule == "segments":
            return self.ALIGNER_NOT_LOADED_SEGMENT_TIMES, self.GROUPS_NOT_ALIGNED_SEGMENT_TIMES
        return self.ALIGNER_NOT_LOADED_OWN_TIMES, self.GROUPS_NOT_ALIGNED_OWN_TIMES

    def _align(self, scenes: List[_Scene], results: List[Tuple[_Group, List[CrispSegment]]],
               md: Dict) -> set:
        """Each group's text aligned to its audio, in place: an aligned group's segments become one segment whose
        tokens are the aligner's timed characters. Returns the indices (into ``results``) of the aligned groups.

        The aligner is loaded for each file (1.10.3, owner W776; once per pass until 1.10.2); if it cannot be
        loaded, no group is aligned for the pass and each file's summary says so. A group the aligner gives nothing for keeps the model's result.
        """
        if self._aligner_error is None and (self.aligner is None or not self.aligner.is_loaded):
            try:
                if self.aligner is None:
                    self.aligner = CrispAligner(self.engine.aligner, device=self.device, temp_dir=self.temp_dir,
                                                label=self.LABEL)
                self.aligner.load()
            except (CrispASRSetupError, OSError, RuntimeError) as e:
                first_line = (str(e).strip().splitlines() or [""])[0][:200]
                text = self._aligner_texts()[0]
                self._aligner_error = text.format(label=self.LABEL, model=self.engine.aligner, reason=first_line)
                logger.warning(self._aligner_error)
        if self._aligner_error is not None:
            self.notes.append(self._aligner_error)
            return set()

        scene_of = {sc.index: sc for sc in scenes}
        began = time.time()
        aligned: set = set()
        with_text = 0
        loaded_scene, audio = None, None
        for i, (g, segments) in enumerate(results):
            text = self._group_text(segments)
            if not text:
                continue
            with_text += 1
            if loaded_scene != g.scene:
                audio, loaded_scene = None, None
                audio = self._read_scene(scene_of[g.scene].path)
                loaded_scene = g.scene
            piece = audio[int(g.start * SAMPLE_RATE):int(g.end * SAMPLE_RATE)]
            units = self.aligner.align(piece, text)
            if not units:
                continue
            tokens = tuple(CrispToken(u.text, u.start, u.end, None) for u in units)
            results[i] = (g, [CrispSegment(text, 0.0, len(piece) / SAMPLE_RATE, (), tokens)])
            aligned.add(i)
        not_aligned = with_text - len(aligned)
        md["stages"]["alignment"] = {"aligner": self.engine.aligner, "groups": with_text, "aligned": len(aligned),
                                     "not_aligned": not_aligned, "seconds": round(time.time() - began, 2)}
        if not_aligned:
            text = self._aligner_texts()[1]
            self.notes.append(text.format(label=self.LABEL, n=not_aligned, m=with_text))
        return aligned

    def _group_text(self, segments: List[CrispSegment]) -> str:
        """A group's text for the aligner: the segments' texts joined; for the "segments" rule (MOSS-CrispASR)
        without the speaker labels and time marks, which are not speech (lines.segment_text)."""
        if self.engine.line_rule == "segments":
            return "".join(lines.segment_text(seg.text) for seg in segments).strip()
        return "".join(seg.text.strip() for seg in segments).strip()

    def cleanup(self):
        """The aligner, then the model and the rest (BasePipeline.cleanup)."""
        if self.aligner is not None:
            self.aligner.unload()
        super().cleanup()

    # -----------------------------------------------------------------------------------------------
    # 6-7. Subtitles per scene, stitching, post-processing
    # -----------------------------------------------------------------------------------------------

    def _build_subtitles(self, scenes: List[_Scene], results: List[Tuple[_Group, List[CrispSegment]]],
                         basename: str, md: Dict, aligned: Optional[set] = None) -> Tuple[Path, int]:
        """Each group's subtitles by the row's line rule (an aligned group: "tokens" for onsets); one SRT per scene
        in scene time; stitched."""
        import srt
        from whisperjav.modules.srt_stitching import SRTStitcher

        scene_of = {sc.index: sc for sc in scenes}
        stats = lines.LineStats()
        by_scene: Dict[int, List[lines.Subtitle]] = {}
        aligned = aligned or set()
        for i, (g, segments) in enumerate(results):
            scene = scene_of[g.scene]
            if i in aligned:
                subs = lines.build("tokens", scene.start + g.start, scene.start + g.end, segments, stats,
                                   self.cues, onsets=True)
            else:
                subs = lines.build(self.engine.line_rule, scene.start + g.start, scene.start + g.end, segments,
                                   stats, self.cues, onsets=self.engine.onsets,
                                   cut_at_pauses=self.engine.cut_at_pauses, end_at_group=self.engine.onsets)
            by_scene.setdefault(g.scene, []).extend(subs)

        scene_srts_dir = self.temp_dir / "scene_srts"
        scene_srts_dir.mkdir(parents=True, exist_ok=True)
        scene_srt_info: List[Tuple[Path, float]] = []
        total = 0
        for index in sorted(by_scene):
            subs = sorted(by_scene[index], key=lambda s: s[1])
            if not subs:
                continue
            scene = scene_of[index]
            entries = [srt.Subtitle(index=n + 1, start=timedelta(seconds=max(0.0, s - scene.start)),
                                    end=timedelta(seconds=max(0.0, e - scene.start)), content=text)
                       for n, (text, s, e) in enumerate(subs)]
            scene_srt = scene_srts_dir / f"{basename}_scene_{index:04d}.srt"
            scene_srt.write_text(srt.compose(entries), encoding="utf-8")
            scene_srt_info.append((scene_srt, scene.start))
            total += len(entries)

        md["stages"]["lines"] = {"subtitles": total, "scenes_with_lines": len(scene_srt_info),
                                 "clamped_times": stats.clamped_times,
                                 "segments_without_token_times": stats.fallback_segments,
                                 # 1.10.3 (owner W751 B1 1): sentences given the next one's start, kept as a line
                                 "joined_same_start": stats.joined_same_start}
        stitched = self.temp_dir / f"{basename}_stitched.srt"
        count = 0
        if scene_srt_info:
            count = SRTStitcher().stitch(scene_srt_info, stitched)
        else:
            stitched.write_text("", encoding="utf-8")
        return stitched, count

    def _postprocess(self, stitched: Path, count: int, basename: str = "") -> Tuple[Dict[str, Any], int]:
        """The row's post-processing, in place (whisperjav/crispasr/cleanup.py; owner W421 i1, W422): the raw copy
        first, then the stages the row names, then the artifacts file. Before 1.10.1: the three filters nonverbal,
        nonlinguistic, scene overlap (W129 6)."""
        stem = crispasr_cleanup.file_stem(basename or stitched.stem.replace("_stitched", ""), self.PIPELINE_NAME,
                                          self.pass_tag)
        raw_dir = Path(self.raw_subs_dir) if self.raw_subs_dir else self.output_dir / crispasr_cleanup.RAW_SUBS
        return self._srt_cleanup.run(stitched, raw_dir, stem, count, self._text_changes)

    def _clean_texts(self, scenes: List[_Scene], results: List[Tuple[_Group, List[CrispSegment]]],
                     md: Dict) -> None:
        """The row's text stages on each VAD group's text before the aligner (Cohere-CrispASR: ChronosJAV's text
        cleaner, as for Qwen3-ASR). A changed group keeps one segment with the cleaned text, which the aligner then
        times (or which becomes the group's one subtitle when the aligner gives nothing); a group cleaned to nothing
        has no text. Every change goes into the artifacts file."""
        if self._text_cleaner is None:
            self._text_cleaner = crispasr_cleanup.TextCleaner()
        scene_of = {sc.index: sc for sc in scenes}
        with_text = changed = chars_before = chars_after = 0
        for i, (g, segments) in enumerate(results):
            text = "".join(seg.text.strip() for seg in segments).strip()
            if not text:
                continue
            with_text += 1
            cleaned = self._text_cleaner.clean(text).strip()
            chars_before += len(text)
            chars_after += len(cleaned)
            if cleaned == text:
                continue
            changed += 1
            start = scene_of[g.scene].start
            self._text_changes.append(crispasr_cleanup.TextChange(start + g.start, start + g.end, text, cleaned))
            self._model_texts[i] = text
            results[i] = (g, [CrispSegment(cleaned, 0.0, g.end - g.start)] if cleaned else [])
        md["stages"]["text_cleaner"] = {"groups": with_text, "changed": changed,
                                        "chars_before": chars_before, "chars_after": chars_after}
        if changed:
            logger.info(f"{self.LABEL}: text cleaner changed {changed} of {with_text} VAD groups "
                        f"({chars_before} -> {chars_after} characters)")

    def _write_group_record(self, basename: str, scenes: List[_Scene],
                            results: List[Tuple[_Group, List[CrispSegment]]], aligned: Optional[set] = None) -> None:
        """With --debug: one JSON line per VAD group, with the result its subtitles were built from, in group
        time (owner O12): CrispASR's, or for an aligned group the aligner's timed characters ("aligned": true).

        In the output folder's raw_subs/, because a pass deletes its own temp folder at its end.
        """
        scene_of = {sc.index: sc for sc in scenes}
        folder = self.output_dir / "raw_subs"
        aligned = aligned or set()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            # Named after the pipeline too: both passes of an Ensemble run share the basename.
            with open(folder / f"{basename}.{self.PIPELINE_NAME}.groups.jsonl", "w", encoding="utf-8") as fh:
                for i, (g, segments) in enumerate(results):
                    scene = scene_of[g.scene]
                    extra = {"model_text": self._model_texts[i]} if i in self._model_texts else {}
                    fh.write(json.dumps({
                        "scene": g.scene, "start": round(scene.start + g.start, 3),
                        "end": round(scene.start + g.end, 3), "aligned": i in aligned, **extra,
                        "segments": [{"text": s.text, "start": s.start, "end": s.end,
                                      "words": [[w.text, w.start, w.end, w.confidence] for w in s.words],
                                      "tokens": [[t.text, t.start, t.end, t.confidence] for t in s.tokens]}
                                     for s in segments],
                    }, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.warning(f"{self.LABEL}: the per-group record could not be written ({e})")

    # -----------------------------------------------------------------------------------------------
    # --save-metadata (1.10.4; owner W833, W834; design docs/plans/design/2026-11-29-metadata-output-assessment.md)
    # -----------------------------------------------------------------------------------------------
    # Capture reads what the chain already has and never changes it; every capture runs in _meta_capture's own guard,
    # so a failure only marks the record incomplete. The record is built and written after the subtitle file, in
    # _write_metadata's own guard: nothing here reaches the subtitles, the returned record, degradations or notes.

    def _meta_capture(self, what: str, capture: Callable[..., None], *args: Any) -> None:
        """Run one capture step with --save-metadata; a failure is kept for the record and its one warning."""
        if self._meta is None:
            return
        try:
            capture(*args)
        except Exception as e:  # noqa: BLE001 - nothing of the metadata may reach the subtitles
            self._meta["problems"].append(f"{what}: {type(e).__name__}: {e}")
            logger.debug(f"{self.LABEL}: metadata capture ({what}) failed: {e}")

    def _capture_scene_detection(self, result: Any, detector: Any, wav: Path) -> None:
        """The scene detector's result (design sections 2, 9): what was configured and what ran, its reported
        parameters whole, and per scene the times as returned, the cut, the WAV and its frame count."""
        import soundfile as sf

        info = sf.info(str(wav))
        rate = int(info.samplerate)
        ran = getattr(result, "method", None)
        record: Dict[str, Any] = {
            "configured": self.scene_detector,
            "ran": ran,
            "parameters_reported": copy.deepcopy(dict(getattr(result, "parameters", None) or {})),
            "coarse_boundaries": copy.deepcopy(getattr(result, "coarse_boundaries", None)),
            "vad_segments": copy.deepcopy(getattr(result, "vad_segments", None)),
            "processing_time_s": getattr(result, "processing_time_sec", None),
            "audio_duration_s": getattr(result, "audio_duration_sec", None),
            "audio": {"file": wav.name, "sample_rate_hz": rate, "frames": int(info.frames),
                      "duration_s": info.frames / float(rate) if rate else None,
                      "extraction": "ffmpeg, the default audio stream, mono, aresample=async=1"},
            "cut": SCENE_CUT_RULES.get(str(ran), _NOT_CHECKED),
            "origin_sample_rule": "int(start_s * sample_rate_hz), the cutter's own expression",
            "scenes": [],
        }
        for i, sc in enumerate(result.scenes):
            path = Path(sc.scene_path) if sc.scene_path is not None else None
            entry: Dict[str, Any] = {"scene_id": i, "start_s": sc.start_sec, "end_s": sc.end_sec,
                                     "origin_sample": int(sc.start_sec * rate),
                                     "detection_pass": getattr(sc, "detection_pass", None),
                                     "wav": path.name if path else None}
            number = re.search(r"_scene_(\d+)\.wav$", path.name) if path else None
            if number:
                entry["wav_number"] = int(number.group(1))
            if path is not None and path.is_file():
                scene_info = sf.info(str(path))
                entry.update(wav_sample_rate_hz=int(scene_info.samplerate), wav_frames=int(scene_info.frames))
            entry["metadata"] = copy.deepcopy(dict(getattr(sc, "metadata", None) or {}))
            record["scenes"].append(entry)
        if ran == "semantic":
            # The semantic module's own record, only as this detection holds it in memory (owner W834 safeguard 2):
            # the adapter clears it at the start of each detection and reads it from the file that detection wrote.
            adapter = getattr(getattr(detector, "_detector", None), "_adapter", None)
            own = getattr(adapter, "semantic_metadata", None)
            if isinstance(own, dict):
                record["detector_record"] = copy.deepcopy(own)
        self._meta["scene_detection"] = record

    def _capture_vad_scene(self, scene: _Scene, audio: Any, framer: Any, framing: Any, error: Optional[str]) -> None:
        """One scene's speech segmentation (design sections 3, 4, 9). ``framer`` is given only when frame()
        returned, so its kept result belongs to this scene; ``framing`` is frame()'s FramingResult."""
        entry: Dict[str, Any] = {"scene_id": scene.index, "status": "failed" if error else "completed",
                                 "wav_read": scene.path.name}
        if error:
            entry["error"] = error
        if audio is not None:
            entry.update(wav_sample_rate_hz=SAMPLE_RATE, input_samples=int(len(audio)))
        seg = getattr(framer, "last_result", None) if framer is not None else None
        if seg is not None:
            segments = list(seg.segments or [])
            position = {id(s): n for n, s in enumerate(segments)}
            entry.update(backend_ran=seg.method, processing_time_s=seg.processing_time_sec,
                         audio_duration_s=seg.audio_duration_sec)
            if getattr(seg, "error", None):
                entry["segmenter_error"] = seg.error
            entry["segments"] = [{"start_sec": s.start_sec, "end_sec": s.end_sec, "start_sample": s.start_sample,
                                  "end_sample": s.end_sample, "confidence": s.confidence,
                                  "metadata": copy.deepcopy(dict(s.metadata or {}))} for s in segments]
            entry["groups"] = [[position.get(id(s)) for s in group] for group in (seg.groups or [])]
            entry["_reported"] = copy.deepcopy(dict(seg.parameters or {}))
        if framing is not None and error is None and audio is not None:
            clip_end = len(audio) / SAMPLE_RATE
            groups = list(seg.groups or []) if seg is not None else []
            sent, not_sent = [], []
            for frame in framing.frames:
                # The chain's own clamp and test (_speech_groups); a frame carries no group number, so it is matched
                # to its group by exact start and end (a widened frame matches none).
                start, end = max(0.0, frame.start), min(clip_end, frame.end)
                from_group = next((n for n, g in enumerate(groups)
                                   if g and g[0].start_sec == frame.start and g[-1].end_sec == frame.end), None)
                item = {"start_s": start, "end_s": end, "from_group": from_group,
                        "samples": [int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)]}
                (sent if end - start >= MIN_MODEL_AUDIO_S else not_sent).append(item)
            entry["vad_groups_sent"] = sent
            if not_sent:
                entry["vad_groups_not_sent"] = not_sent
            meta = framing.metadata or {}
            entry["framer"] = {k: meta.get(k) for k in ("frame_count", "total_segments", "total_groups",
                                                        "groups_skipped", "groups_widened", "groups_cut_short",
                                                        "speech_coverage_ratio")}
        self._meta["scenes"].append(entry)

    def _capture_whole_scene(self, scene: _Scene, info: Any, error: Optional[str]) -> None:
        """One scene with the speech segmenter "none": not invoked; the scene is one VAD group (_whole_scenes)."""
        entry: Dict[str, Any] = {"scene_id": scene.index, "status": "failed" if error else "not_invoked",
                                 "wav_read": scene.path.name}
        if error:
            entry["error"] = error
        else:
            rate, frames = int(info.samplerate), int(info.frames)
            length = frames / float(rate)
            entry.update(wav_sample_rate_hz=rate, input_samples=frames)
            group = {"start_s": 0.0, "end_s": length, "from_group": None, "samples": [0, frames]}
            entry["vad_groups_sent" if length >= MIN_MODEL_AUDIO_S else "vad_groups_not_sent"] = [group]
        self._meta["scenes"].append(entry)

    def _metadata_names(self, basename: str, final_srt: Path) -> Tuple[str, str, str]:
        """(the name written here, the name the record ends up with, the subtitle file it describes). In an
        Ensemble pass the worker moves <name>.<code>.whisperjav.metadata.json to <name>.<code>.pass<N>.metadata.json
        beside <name>.<code>.pass<N>.srt (pass_worker._side_file_target), with the worker's language code."""
        code = self.metadata_language_code or self.lang_code
        written = f"{basename}.{code}.whisperjav.{METADATA_SUFFIX}"
        if self.pass_tag:
            stem = f"{basename}.{code}.{self.pass_tag}"
            return written, f"{stem}.{METADATA_SUFFIX}", f"{stem}.srt"
        return written, written, final_srt.name

    def _metadata_record(self, md: Dict, final_srt: Path, srt_name: str, count: int) -> Dict[str, Any]:
        """This file's record: the existing per-file record (a deep copy; the returned one is unchanged) with the
        sections metadata_output, pass_settings, scene_detection and speech_segmentation."""
        from whisperjav.__version__ import __version__
        from whisperjav.modules import subs_sanitization_gate as gate

        record = copy.deepcopy(md)
        record["metadata_master"]["structure_version"] = METADATA_STRUCTURE_VERSION
        meta = self._meta
        unavailable = list(METADATA_UNAVAILABLE)
        scene_detection = copy.deepcopy(meta["scene_detection"])
        if scene_detection is not None and "detector_record" not in scene_detection and (
                scene_detection.get("ran") == "semantic" or scene_detection.get("configured") == "semantic"):
            unavailable.append("the semantic scene detector's own record (not tied to this detection: "
                               f"the scene detector that ran is {scene_detection.get('ran')})")

        # Pass settings (design section 9).
        pass_config, left_out = (_without_left_out(self.metadata_pass_config, "pass_config")
                                 if self.metadata_pass_config is not None else (None, []))
        if pass_config is None:
            unavailable.append("the pass's settings (not handed over by an Ensemble pass worker)")
        resolved = {
            "crispasr": copy.deepcopy(md.get("config", {}).get("crispasr")),
            "engine_row": dataclasses.asdict(self.engine),
            "scene_detector": self.scene_detector_kwargs(),
            "speech_enhancer": {"backend": self.enhancer_backend, "model": self.enhancer_model},
            "enhance_for_vad": self.enhance_for_vad,
            "word_timestamps": self.word_timestamps,
            "subs_sanitization_gate": gate.current(),
            "extraction_sample_rate_hz": getattr(self.audio_extractor, "sample_rate", None),
        }

        # Speech segmentation: the backend's reported parameters once per file, a scene's own only where they differ.
        scenes = copy.deepcopy(meta["scenes"])
        reported = next((sc["_reported"] for sc in scenes if "_reported" in sc), None)
        for sc in scenes:
            own = sc.pop("_reported", None)
            if own is not None and not _same_value(own, reported):
                sc["backend_reported"] = own
        none = self.speech_segmenter == NO_SEGMENTER
        speech = {
            "configured": self.segmenter.backend,
            "as_handed_to_factory": (None if none else {"backend": self.segmenter.backend, **copy.deepcopy(
                dict(self.segmenter.config)), "max_group_duration_s": self.segmenter.max_group_duration_s,
                "chunk_threshold_s": self.segmenter.chunk_threshold_s}),
            "min_frame_duration_s": self.MIN_GROUP_S,
            "model_minimum_s": MIN_MODEL_AUDIO_S,
            "backend_reported": reported,
            "basis": ({"note": "no speech segmenter: each scene is one VAD group, from its first sample to its last"}
                      if none else _segmenter_basis(self.segmenter.backend)),
            "times": "scene time, seconds; add the scene's start_s (scene_detection.scenes) for media-file time",
            "scenes": scenes,
        }
        if self.enhancer_backend not in ("", "none"):
            speech["enhanced_audio"] = ("the speech segmenter read the enhanced scene audio; that it keeps the "
                                        "original's time alignment is the chain's assumption, not established")

        record["metadata_output"] = {
            "whisperjav_version": __version__,
            "run_id": self.run_id,
            "pass": self.pass_tag,
            "status": "incomplete" if meta["problems"] else "complete",
            "problems": list(meta["problems"]),
            "subtitle_file": {"name": srt_name, "sha256": hashlib.sha256(final_srt.read_bytes()).hexdigest(),
                              "subtitles": count,
                              "note": ("the SRT as this pass wrote it; a later step of the run (--output-format vtt) "
                                       "can convert and remove it")},
            "units": {"seconds": "float, unrounded",
                      "samples": "integer index at the stated sample rate"},
            "converted_values": [],
            "unavailable": unavailable,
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

    def _write_metadata(self, md: Dict, final_srt: Path, basename: str, count: int) -> None:
        """--save-metadata: this file's record, as strict JSON, beside its subtitle file (owner W833 option C). Written
        to a temporary name that does not start with the media file's name, then renamed. Any failure gives one
        warning; the subtitle file, the returned record and the exit status are untouched."""
        if self._meta is None:
            return
        written, shown, srt_name = self._metadata_names(basename, final_srt)
        temporary: Optional[Path] = None
        try:
            converted: List[Dict[str, str]] = []
            record = _json_safe(self._metadata_record(md, final_srt, srt_name, count), "", converted)
            record["metadata_output"]["converted_values"] = converted
            text = json.dumps(record, ensure_ascii=False, indent=1, allow_nan=False)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            temporary = self.output_dir / f".metadata-{os.getpid()}-{time.time_ns()}.tmp"
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, self.output_dir / written)
            temporary = None
        except Exception as e:  # noqa: BLE001 - the subtitles are already written and must stay as they are
            logger.warning(METADATA_WARNING.format(filename=shown, reason=e))
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
            return
        if self._meta["problems"]:
            logger.warning(METADATA_INCOMPLETE.format(filename=shown, reason=self._meta["problems"][0]))


def _without_left_out(settings: Dict[str, Any], path: str) -> Tuple[Dict[str, Any], List[str]]:
    """A deep copy of the pass settings without the xxl_* keys and credential-named keys; the paths left out."""
    left_out: List[str] = []

    def walk(value: Any, where: str) -> Any:
        if isinstance(value, dict):
            kept = {}
            for k, v in value.items():
                key_path = f"{where}.{k}"
                if (where == path and k in _LEFT_OUT_KEYS) or _CREDENTIAL_KEY.search(str(k)):
                    left_out.append(key_path)
                    continue
                kept[k] = walk(v, key_path)
            return kept
        if isinstance(value, (list, tuple)):
            return [walk(v, f"{where}[{n}]") for n, v in enumerate(value)]
        return copy.deepcopy(value)

    return walk(settings, path), left_out


def _segmenter_basis(backend: str) -> Dict[str, str]:
    """SEGMENTER_BASIS for a backend name: the exact name, else the longest name it starts with (nemo-lite, whisper-vad-
    tiny), else "not checked" (sortformer, pyannote)."""
    if backend in SEGMENTER_BASIS:
        return dict(SEGMENTER_BASIS[backend])
    known = sorted((k for k in SEGMENTER_BASIS if backend.startswith(k + "-")), key=len, reverse=True)
    if known:
        return dict(SEGMENTER_BASIS[known[0]])
    return {"samples": _NOT_CHECKED, "seconds": _NOT_CHECKED, "confidence": _NOT_CHECKED, "coverage": _NOT_CHECKED}


def _same_value(a: Any, b: Any) -> bool:
    """Equal, with NaN equal to NaN (design section 4)."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - e.g. numpy arrays
        return False


def _json_safe(value: Any, path: str, converted: List[Dict[str, str]]) -> Any:
    """The value as JSON can hold it (design section 6 item 4, owner W834 decision 1): numpy values to Python values;
    infinity and NaN to "inf", "-inf", "nan"; any other value to str; keys to str. Every changed value, and every key
    that was not a string, is listed in ``converted`` with its path; ordinary numbers and null are unchanged."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        text = "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
        converted.append({"path": path, "from": f"float {text}", "to": text})
        return text
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            key = k if isinstance(k, str) else str(k)
            where = f"{path}.{key}" if path else key
            if not isinstance(k, str):
                converted.append({"path": where, "from": f"{type(k).__name__} key", "to": "string key"})
            out[key] = _json_safe(v, where, converted)
        return out
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, f"{path}[{n}]", converted) for n, v in enumerate(value)]
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        if isinstance(value, numpy.bool_):
            return bool(value)
        if isinstance(value, numpy.integer):
            return int(value)
        if isinstance(value, numpy.floating):
            return _json_safe(float(value), path, converted)
        if isinstance(value, numpy.ndarray):
            return _json_safe(value.tolist(), path, converted)
    converted.append({"path": path, "from": type(value).__name__, "to": "str"})
    return str(value)
