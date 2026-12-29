#!/usr/bin/env python3
"""WhisperJAV Main Entry Point - V3 Enhanced with all improvements."""

# ===========================================================================
# UTF-8 MODE — for direct execution (python -m whisperjav.main) on Chinese
# Windows. Relaunches in UTF-8 mode so open() defaults to UTF-8. See #190.
# ===========================================================================
import os as _os, sys as _sys  # noqa: E401 — early minimal imports
# v1.10.2 (1.10.1 install test, finding 4): also when started as the `whisperjav` command (Scripts\whisperjav.exe
# imports this module, so __name__ is not '__main__' there; sys.argv[0] is the command's path). Without it, the
# processes the run starts (the ensemble pass worker) wrote cp1252 to a pipe or file and logged errors on "→".
if (
    _os.name == 'nt'
    and not getattr(_sys.flags, 'utf8_mode', False)
    and (__name__ == '__main__'
         or (bool(_sys.argv) and _os.path.basename(_sys.argv[0]).lower()
             in ('whisperjav.exe', 'whisperjav', 'whisperjav-script.py')))
):
    from whisperjav.utils.console import relaunch_for_utf8
    relaunch_for_utf8('whisperjav.main')

# ===========================================================================
# OFFLINE MODE (#415) — huggingface_hub reads HF_HUB_OFFLINE when it is
# imported, so the flag must act here, before the pipeline imports below pull
# the hub library in. Raw argv scan: argparse has not run yet.
# ===========================================================================
from whisperjav.utils.offline_mode import offline_requested as _offline_requested
if _offline_requested(_sys.argv[1:]):
    from whisperjav.utils.offline_mode import enable_offline_mode
    enable_offline_mode()

# Same reason, same place: huggingface_hub reads HF_ENDPOINT when it is imported,
# so --hf-endpoint has to act before the imports below pull the hub library in.
from whisperjav.utils.offline_mode import hf_endpoint_requested as _hf_endpoint_requested
_requested_endpoint = _hf_endpoint_requested(_sys.argv[1:])
if _requested_endpoint:
    from whisperjav.utils.offline_mode import enable_hf_endpoint
    enable_hf_endpoint(_requested_endpoint)

# The removed 1.9.x "bring your own CrispASR" mode (owner W118 3; CrispASR master plan 2.5):
# --mode crispasr, --pass1/2-pipeline crispasr and the --crispasr-* flags stop the run with exit
# status 2 and a message that names what was typed and points to Ensemble Mode. A raw argv scan,
# like the two above, for two reasons: argparse no longer knows these flags and values, so its own
# error could not name them; and the run must stop before the start-up GPU check further down,
# which may ask a question first. Stops before any audio is read (light module, stdlib only).
from whisperjav.crispasr.legacy import legacy_crispasr_use as _legacy_crispasr_use
_legacy_crispasr = _legacy_crispasr_use(_sys.argv[1:])
if _legacy_crispasr:
    from whisperjav.crispasr.legacy import legacy_crispasr_message
    print(legacy_crispasr_message(_legacy_crispasr), file=_sys.stderr)
    _sys.exit(2)

# Is PyTorch there? Asked before the pipeline imports below, which load it at once: without it
# every command ended in a ModuleNotFoundError trace. An Own PyTorch install is in that state
# until the user adds their PyTorch, and is told the command (design 22.5.4). Exit status 4.
from whisperjav.utils.pytorch_probe import stop_if_pytorch_missing as _stop_if_pytorch_missing
_stop_if_pytorch_missing()

# ===========================================================================
# EARLY WARNING SUPPRESSION - Must be before any library imports
# ===========================================================================
# Suppress noisy library warnings that don't affect functionality
import os
import warnings

# TensorFlow/oneDNN warnings - suppress before TF is loaded as side effect
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

# Suppress specific Python warnings from dependencies
warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")
warnings.filterwarnings("ignore", message=".*pkg_resources.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pkg_resources")
warnings.filterwarnings("ignore", message=".*chunk_length_s.*is very experimental.*")
warnings.filterwarnings("ignore", message=".*sparse_softmax_cross_entropy.*deprecated.*")
# requests warns about urllib3/chardet versions — cosmetic, not a real problem
warnings.filterwarnings("ignore", message=r".*urllib3.*or chardet.*doesn't match a supported version")
# ===========================================================================

import argparse
import sys
from pathlib import Path
import json
import time
import tempfile
import glob
from typing import Dict, List, Any, Optional
import io
import shutil
import subprocess

# Fix stdout before any imports that might use logging
def fix_stdout():
    """Ensure stdout is available, create a wrapper if needed."""
    if sys.stdout is None or (hasattr(sys.stdout, 'closed') and sys.stdout.closed):
        sys.stdout = io.TextIOWrapper(
            io.BufferedWriter(io.FileIO(1, 'w')), 
            encoding='utf-8', 
            errors='replace',
            line_buffering=True
        )
    if sys.stderr is None or (hasattr(sys.stderr, 'closed') and sys.stderr.closed):
        sys.stderr = io.TextIOWrapper(
            io.BufferedWriter(io.FileIO(2, 'w')), 
            encoding='utf-8', 
            errors='replace',
            line_buffering=True
        )

# Fix stdout before any other imports
fix_stdout()

from whisperjav.utils.logger import setup_logger, logger, quiet_library_loggers
from whisperjav.utils.device_detector import get_best_device
from whisperjav.utils.run_outcome import (
    FAIL_ON_CHOICES,
    FileOutcome,
    classify_output,
    default_manifest_path,
    exit_status,
    failed_outcome,
    log_outcome,
    mark_translation,
    parse_fail_on,
    print_summary,
    skipped_outcome,
    write_manifest,
)
from whisperjav.modules.media_discovery import (MediaDiscovery, left_out_lines, left_out_reason, output_folder_for,
                                                same_subtitle_files)
from whisperjav.modules.audio_integrity import AudioIntegrityStop
from whisperjav.modules.qwen_errors import (
    NOT_STARTED as QWEN_NOT_STARTED,
    PREFIX as QWEN_UNUSABLE_PREFIX,
    QwenModelUnusable,
)
from whisperjav.utils.media_leftovers import (
    WHISPERJAV_WORK_DIRS,
    is_whisperjav_temp_file,
    temp_dir_conflicts,
    looks_like_whisperjav_leftover,
)
from whisperjav.utils.run_lock import WorkingFolderInUse, claim_working_folder
from whisperjav.pipelines.faster_pipeline import FasterPipeline
from whisperjav.pipelines.fast_pipeline import FastPipeline
from whisperjav.pipelines.fidelity_pipeline import FidelityPipeline
from whisperjav.pipelines.balanced_pipeline import BalancedPipeline
from whisperjav.config.legacy import resolve_legacy_pipeline, resolve_ensemble_config, apply_balanced_vad_defaults
from whisperjav.utils.model_refresh import DEFAULT_MODEL_REFRESH_AUDIO_MINUTES
from whisperjav.utils.offline_mode import is_offline, hf_endpoint
from whisperjav.modules.silero_vad_adapter import DEFAULT_VAD_VERSION, VAD_VERSIONS
from whisperjav.config.segmenter_presets import (
    BALANCED_DEFAULT_SEGMENTER,
    CRISPASR_DEFAULT_SENSITIVITY,
    DEFAULT_SCENE_DETECTOR,
    ENSEMBLE_DEFAULT_SENSITIVITY,
    ENSEMBLE_PASS_DEFAULTS,
    FIDELITY_DEFAULT_SEGMENTER,
    SEGMENTER_PARAMS as SEGMENTER_PARAM_KEYS,
    SINGLE_PASS_EXTERNAL_OK,
    effective_segmenter_for_pass,
    resolve_segmenter_sensitivity,
    segmenter_accepts,
)
# The CrispASR Ensemble passes (1.10.0): their names, model list and usage checks. Light modules.
from whisperjav.crispasr.manifest import CRISPASR_PIPELINES, model_for as crispasr_model_for
from whisperjav.crispasr.manifest import (WORD_TIMESTAMPS as CRISPASR_WORD_TIMESTAMPS,
                                          aligner_for as crispasr_aligner_for,
                                          word_timestamps_for as crispasr_word_timestamps_for)
from whisperjav.crispasr.pass_settings import (models_help as crispasr_models_help, segmenter_settings as
                                               crispasr_segmenter_settings, validate_crispasr_passes,
                                               scene_detector_for as crispasr_scene_detector_for)
from whisperjav.crispasr.moss_prompt import MossSettings, help_text as moss_params_help
from whisperjav.crispasr.errors import FAILURE_PREFIX as CRISPASR_FAILURE_PREFIX
# ChronosJAV's timing settings and the files they use: the one place (1.10.2, owner W624 C, W626). Light module.
from whisperjav.config.chronosjav_timing import (chronosjav_files, generator_for_pass as chronosjav_generator_for_pass,
                                                 pass_files as chronosjav_pass_files, single_pass_timing)
from whisperjav.__version__ import __version__, __version_display__


from whisperjav.utils.preflight_check import (
    start_of_run_check,
    ensure_chronosjav_ready,
    ensure_crispasr_ready,
    ensure_segmenter_backend_available,
    ensure_segmenter_model_available,
    ensure_speech_enhancer_available,
    run_preflight_checks,
)
from whisperjav.utils.device_detector import pass_device, resolve_run_device
from whisperjav.utils.progress_aggregator import VerbosityLevel, create_progress_handler
from whisperjav.utils.async_processor import AsyncPipelineManager, ProcessingStatus
from whisperjav.utils.parameter_tracer import create_tracer
from whisperjav.utils.progress_markers import emit_marker, transcribe_marker
from whisperjav.config.manager import ConfigManager, quick_update_ui_preference

# Translation service - direct function call instead of subprocess
from whisperjav.translate import translate_with_config, TranslationError, ConfigurationError
from whisperjav.translate.service import source_language_of_run

# SRT → VTT conversion
from whisperjav.modules.srt_postprocessing import convert_srt_to_vtt


# Language code mapping for Whisper
LANGUAGE_CODE_MAP = {
    'japanese': 'ja',
    'korean': 'ko',
    'chinese': 'zh',
    'english': 'en'
}


# Speech-enhancement backends accepted on the CLI.  Kept in step with
# SpeechEnhancerFactory._BACKEND_REGISTRY by test_cli_enhancer_choices_match_registry;
# hardcoded rather than imported so `--help` does not pay the factory import cost.
# Without `choices=`, a typo such as `zipenhance` was accepted and silently
# downgraded to no enhancement part-way through a multi-hour run (#306).
SPEECH_ENHANCER_CHOICES = ["none", "ffmpeg-dsp", "zipenhancer", "htdemucs", "mel-band-roformer", "mini-bs-roformer"]

# The effects FFmpegDSPBackend knows. Hardcoded for the same reason
# SPEECH_ENHANCER_CHOICES is: --help and argument validation must not pay the cost
# of importing the backend. tests/test_speech_enhancer_spec.py keeps this in step
# with AVAILABLE_EFFECTS in speech_enhancement/backends/ffmpeg_dsp.py.
FFMPEG_DSP_EFFECTS = ["loudnorm", "normalize", "compress", "denoise",
                      "highpass", "lowpass", "deess", "amplify"]


def _chronosjav_single_pass_timing(args) -> dict:
    """--mode qwen's five timing settings for QwenPipeline (config/chronosjav_timing.py single_pass_timing)."""
    return single_pass_timing(getattr(args, 'qwen_timestamps', 'word'), getattr(args, 'qwen_aligner', None),
                              getattr(args, 'qwen_timing_model', 'none'), getattr(args, 'qwen_timestamp_mode', None))


def _pass_qwen_params(args, n: int) -> dict:
    """Pass N's --passN-qwen-params as a dict; one that is not a JSON object counts as empty here (the run reports it
    where it reads it)."""
    try:
        qwen_params = json.loads(getattr(args, f"pass{n}_qwen_params", None) or "{}")
    except (TypeError, ValueError):
        return {}
    return qwen_params if isinstance(qwen_params, dict) else {}


def chronosjav_device(args, pass_number) -> str:
    """The device a ChronosJAV run or pass hands its CrispASR aligner and timing model (QwenPipeline's device):
    --mode qwen (pass_number None) pass_device(--device), as main sets --qwen-device; an Ensemble pass
    pass_device(--device, its own "device" / "qwen_device" value, the later key winning), as the pass worker
    (prepare_qwen_params, _build_pipeline). Used by the start check (1.10.2, owner W632 2)."""
    if pass_number is None:
        return pass_device(getattr(args, "device", None))
    own = "auto"   # the pass worker's DEFAULT_QWEN_PARAMS qwen_device
    for key, value in _pass_qwen_params(args, pass_number).items():
        if key in ("device", "qwen_device"):
            own = value
    return pass_device(getattr(args, "device", None), own)


def chronosjav_runs(args) -> list:
    """(pass number, label, ChronosFiles) for this run's ChronosJAV pipeline(s): --mode qwen (None, "ChronosJAV"), or
    each Ensemble pass with the qwen pipeline (N, "ChronosJAV (pass N)"), from the same one place the pass worker and
    QwenPipeline use (config/chronosjav_timing.py; 1.10.2, owner W624 C, W626). The dormant Cohere-in-ChronosJAV is
    left out (W626 2). A --passN-qwen-params that is not a JSON object counts as empty here; the run reports it where
    it reads it.
    """
    if not getattr(args, "ensemble", False):
        # --pipeline decoupled (also implied by --pipeline-config) runs instead of --mode's pipeline (process_files_sync),
        # so a ChronosJAV aligner named for --mode qwen is not used: nothing to download or show (review, 2026-11-13).
        if getattr(args, "mode", None) != "qwen" or getattr(args, "pipeline", None) == "decoupled":
            return []
        return [(None, "ChronosJAV", chronosjav_files(**_chronosjav_single_pass_timing(args)))]
    runs = []
    for n in (1, 2):
        if getattr(args, f"pass{n}_pipeline", None) != "qwen":
            continue
        qwen_params = _pass_qwen_params(args, n)
        if chronosjav_generator_for_pass(qwen_params) == "cohere":
            continue
        runs.append((n, f"ChronosJAV (pass {n})", chronosjav_pass_files(qwen_params)))
    return runs


def _word_timestamps_help(whose: str) -> str:
    """--passN-word-timestamps' help; text approved by the owner (W413 1), changed for MOSS's own segment times in
    1.10.1 (W426; drafted under W428 I2, to be shown to him), and for haas and qwen3-asr in 1.10.2 (W574). ``whose`` is
    "pass 1's" or "pass 2's"."""
    return (f"Where {whose} subtitle times come from, for the CrispASR pipelines. model = the ASR model's own "
            "word times (default for parakeet, reazonspeech, kotoba, whisper-turbo, whisper-large and haas; for moss its "
            "own segment times; qwen3-asr gives none, so each VAD group is one subtitle at its edges); aligner = the "
            "CrispASR aligner wav2vec2-ja (232 MB, downloaded on first use; default for cohere and qwen3-asr).")


def speech_enhancer_spec(value: str) -> str:
    """
    Accept a speech enhancer as "backend" or "backend:detail".

    The detail is the backend's own second argument: a list of effects for
    ffmpeg-dsp ("ffmpeg-dsp:loudnorm,denoise"), a model name for the others
    ("mini-bs-roformer:vocals"). Everything downstream already understood
    that form -- pass_worker._parse_speech_enhancer splits it, and
    FFmpegDSPBackend splits a comma-separated detail into effects -- but the
    #306 fix in v1.9.2 put a plain choices= list on these flags, which rejected
    every value containing a colon. The GUI builds exactly that value whenever
    FFmpeg DSP is picked for a pass, so a two-pass GUI run with FFmpeg DSP
    stopped with a usage error before reading any audio (owner, 2026-09-17).

    This keeps what #306 asked for -- an unknown name is a user error and is
    rejected at the boundary, in the same words argparse used -- and extends it
    to the detail, so a mistyped effect is caught here too rather than being
    dropped silently by the backend mid-run.

    Returns the value with surrounding whitespace removed, so downstream sees a
    clean "backend" or "backend:detail".
    """
    backend, separator, detail = value.partition(":")
    backend = backend.strip()

    if backend not in SPEECH_ENHANCER_CHOICES:
        raise argparse.ArgumentTypeError(
            "invalid choice: {!r} (choose from {})".format(
                value, ", ".join(repr(c) for c in SPEECH_ENHANCER_CHOICES)))

    if not separator:
        return backend

    detail = detail.strip()
    if backend == "none":
        raise argparse.ArgumentTypeError(
            "invalid choice: {!r} ('none' switches enhancement off and takes "
            "nothing after the colon)".format(value))
    if not detail:
        raise argparse.ArgumentTypeError(
            "invalid choice: {!r} (nothing after the colon; use {!r} on its own, "
            "or name what follows it)".format(value, backend))

    if backend == "ffmpeg-dsp":
        effects = [e.strip() for e in detail.split(",")]
        unknown = [e for e in effects if e not in FFMPEG_DSP_EFFECTS]
        if unknown:
            raise argparse.ArgumentTypeError(
                "invalid choice: {!r} (unknown ffmpeg-dsp effect{}: {}; choose from {})".format(
                    value,
                    "" if len(unknown) == 1 else "s",
                    ", ".join(repr(e) for e in unknown),
                    ", ".join(repr(e) for e in FFMPEG_DSP_EFFECTS)))
        return "{}:{}".format(backend, ",".join(effects))

    # zipenhancer / htdemucs / mel-band-roformer / mini-bs-roformer: the detail is a model name. Which
    # models exist is the backend's business and costs an import to find out, so
    # it is left to the backend, which already falls back with a warning.
    return "{}:{}".format(backend, detail)


def _stop_on_unknown_enhancer(args) -> None:
    """
    Stop the run, before any audio is read, when a speech enhancer WhisperJAV does not
    offer is named on the command line (1.10.2, owner W603, rule (i)).

    The three speech enhancer flags reject such a name while the arguments are parsed
    (speech_enhancer_spec); the pass parameters (qwen_enhancer in --passN-qwen-params,
    hf_speech_enhancer in --passN-hf-params) are passed through to the pipeline
    unchecked, so this is where they are stopped. Exit code 2, the usage-error code
    these flags already use (owner, W78 C5). Text approved, owner W603.
    """
    found = []
    for flag in ("pass1_speech_enhancer", "pass2_speech_enhancer", "qwen_enhancer"):
        found.append((getattr(args, flag, None), "--" + flag.replace("_", "-")))
    for n in (1, 2):
        for flag, key in ((f"pass{n}_qwen_params", "qwen_enhancer"),
                          (f"pass{n}_hf_params", "hf_speech_enhancer")):
            raw = getattr(args, flag, None)
            if not raw:
                continue
            try:
                params = json.loads(raw)
            except (TypeError, ValueError):
                continue  # reported, with the flag named, where the run reads it
            if isinstance(params, dict):
                found.append((params.get(key), f"{key} in --{flag.replace('_', '-')}"))
    for value, where in found:
        from whisperjav.modules.speech_enhancement.factory import unknown_backend_message
        message = unknown_backend_message(value, where)
        if message:
            print(message, file=sys.stderr)
            sys.exit(2)


def build_translation_context(args) -> str:
    """Build extra_context string for translation from CLI arguments."""
    context_parts = []

    if getattr(args, 'translate_title', None):
        context_parts.append(f"Movie title: {args.translate_title}")

    if getattr(args, 'translate_actress', None):
        context_parts.append(f"Actress: {args.translate_actress}")

    if getattr(args, 'translate_plot', None):
        context_parts.append(f"Plot: {args.translate_plot}")

    return '\n'.join(context_parts) if context_parts else None


# The start-up check of each run used to run here, when the module loaded, and asked a question
# on every run without a GPU. 1.10.0 (design 22.5, owner W234 D-A): each install is made for one
# accelerator and nothing is asked; the check runs once, in main(), after logging starts.


def safe_print(message: str):
    """Safely print a message, handling closed stdout."""
    try:
        print(message)
    except (ValueError, AttributeError, OSError):
        try:
            sys.stderr.write(message + '\n')
        except:
            pass


def print_banner():
    """Print application banner."""
    banner = f"""
╔═══════════════════════════════════════════════════╗
║{f'          WhisperJAV v{__version_display__}':<51}║
║   Japanese Adult Video Subtitle Generator         ║
║                                                   ║
║                                                   ║
╚═══════════════════════════════════════════════════╝
"""
    safe_print(banner)


def parse_arguments():
    """Parse command line arguments with all enhancements."""
    parser = argparse.ArgumentParser(
        description="WhisperJAV - Generate accurate subtitles for Japanese adult videos",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Core arguments
    parser.add_argument("input", nargs="*", help="Input media file(s), directory, or wildcard pattern.")
    # No CrispASR value: the CrispASR pipelines are Ensemble passes only (owner W118 2; the old
    # 'crispasr' value is stopped before argparse runs, at the top of this file).
    parser.add_argument("--mode", choices=["fidelity", "balanced", "fast", "faster", "transformers", "qwen"], default="balanced",
                       help="Processing mode (default: balanced)")
    parser.add_argument("--model", default=None,
                       help="Override the default Whisper model (e.g., large-v2, turbo, large). Overrides config default.")
    parser.add_argument("--language", choices=["japanese", "korean", "chinese", "english"],
                       default="japanese",
                       help="Source audio language for transcription (default: japanese)")
    parser.add_argument("--config", default=None, help="Path to a JSON configuration file")
    parser.add_argument("--subs-language", choices=["native", "direct-to-english"],
                       default="native", help="Subtitle output format: 'native' (transcribe in source language) or 'direct-to-english' (translate to English via Whisper)")

    # Ensemble mode arguments (for direct component specification)
    ensemble_group = parser.add_argument_group("Ensemble Mode Options")
    ensemble_group.add_argument("--asr", default=None,
                               help="ASR component name (e.g., faster_whisper, stable_ts, openai_whisper)")
    ensemble_group.add_argument("--vad", default=None,
                               help="VAD component name (e.g., silero, none)")
    ensemble_group.add_argument("--features", default=None,
                               help="Comma-separated feature names (e.g., auditok_scene_detection)")
    ensemble_group.add_argument("--task", choices=["transcribe", "translate"], default=None,
                               help="Task type (overrides --subs-language if provided)")
    ensemble_group.add_argument("--overrides", default=None,
                               help="JSON string of parameter overrides")

    # Two-pass ensemble mode arguments
    twopass_group = parser.add_argument_group("Two-Pass Ensemble Options")
    twopass_group.add_argument("--ensemble", action="store_true",
                               help="Enable two-pass ensemble mode")
    twopass_group.add_argument("--pass1-pipeline", default="balanced",
                               choices=["balanced", "fast", "faster", "fidelity", "transformers", "qwen", "xxl",
                                        *CRISPASR_PIPELINES],
                               # 1.10.0 (item 5, REQ5): xxl as pass 1. Text H1, approved by the owner as drafted (W275).
                               help="Pipeline for pass 1 (default: balanced). 'xxl' = BYOP XXL Faster Whisper "
                                    "(requires --xxl-exe). The GGUF pipelines ("
                                    + ", ".join(CRISPASR_PIPELINES) + ") run through CrispASR, "
                                    "installed with WhisperJAV; their model is downloaded the first time "
                                    "it is needed; Japanese only. --pass1-model picks their model. "
                                    "Experimental (early release): parakeet-crispasr and cohere-crispasr "
                                    "since 1.10.0, haas-crispasr and qwen3-asr-crispasr new in 1.10.2, the others new in 1.10.1. "
                                    "The GGUF (CrispASR) pipelines need folder names in plain Western letters (ASCII). When your user folder has Chinese, Japanese or Korean characters, WhisperJAV links or copies the model to a plain-named folder (the original stays where it is).")
    twopass_group.add_argument("--pass1-sensitivity", default=None,
                               choices=["conservative", "balanced", "aggressive"],
                               help="Sensitivity for pass 1 (default: aggressive when pass 1 is "
                                    "Qwen3-ASR, otherwise balanced)")
    twopass_group.add_argument("--pass1-overrides", default=None,
                               help="JSON string of parameter overrides for pass 1 (deprecated)")
    twopass_group.add_argument("--pass1-params", default=None,
                               help="JSON string of full parameters for pass 1 (custom mode). "
                                    + moss_params_help())
    twopass_group.add_argument("--pass1-hf-params", default=None,
                               help="JSON string of HuggingFace Transformers parameters for pass 1 (when pipeline=transformers)")
    twopass_group.add_argument("--pass1-qwen-params", default=None,
                               help="JSON string of Qwen3-ASR parameters for pass 1 (when pipeline=qwen)")
    twopass_group.add_argument("--pass1-scene-detector", default=None,
                               choices=["auditok", "silero", "semantic", "none"],
                               help="Scene detection method for pass 1 (default: semantic since v1.9.2; for "
                                    "moss-crispasr semantic with scenes of normally 90-240 s).")
    twopass_group.add_argument("--pass1-speech-segmenter", default=None,
                               help="Speech segmenter backend for pass 1 (e.g., silero, ten, nemo, whisper-vad, sortformer, pyannote, none). Default: firered-vad when pass 1 is Qwen3-ASR; for the GGUF pipelines: ten for parakeet-crispasr, reazonspeech-crispasr, haas-crispasr and qwen3-asr-crispasr, firered-vad for the others; none sends each scene to the model whole. Not accepted when --pass1-pipeline is balanced: that pass runs the built-in VAD, so use --pass1-vad-version instead.")
    twopass_group.add_argument("--pass1-vad-version", default=None,
                               choices=list(VAD_VERSIONS),
                               help="Silero VAD build for pass 1 when --pass1-pipeline is balanced "
                                    "(" + " | ".join(VAD_VERSIONS) + ", default " + DEFAULT_VAD_VERSION + "). "
                                    "Ignored by every other pipeline.")
    twopass_group.add_argument("--pass1-speech-enhancer", default=None,
                               type=speech_enhancer_spec,
                               metavar="BACKEND[:DETAIL]",
                               help="Speech enhancer for pass 1 (default: none). One of "
                                    + ", ".join(SPEECH_ENHANCER_CHOICES)
                                    + ". A detail may follow a colon: for ffmpeg-dsp a comma-separated "
                                      "list of effects (" + ", ".join(FFMPEG_DSP_EFFECTS) + "), e.g. "
                                      "ffmpeg-dsp:loudnorm,denoise; for the others a model name, e.g. "
                                      "mini-bs-roformer:vocals. An unrecognised name or effect is "
                                      "rejected here rather than silently falling back mid-run (#306).")
    # 1.10.2 (owner W596 3): on by default whenever the pass has a speech enhancer and runs a separate
    # speech segmenter; --no-pass1-enhance-for-vad turns it off (apply_enhance_for_vad_default).
    twopass_group.add_argument("--pass1-enhance-for-vad", action=argparse.BooleanOptionalAction, default=None,
                               help="Enhance for VAD only, pass 1: the cleaned-up audio is used to find the "
                                    "speech and the original audio goes to the ASR model. On by default "
                                    "since 1.10.2 whenever pass 1 has a speech enhancer and its pipeline is "
                                    "qwen, fidelity or a GGUF pipeline; --no-pass1-enhance-for-vad gives the "
                                    "cleaned-up audio to both. balanced, fast, faster and transformers keep one "
                                    "track: balanced finds the speech inside faster-whisper itself, on the "
                                    "same audio it transcribes (--pass1-enhance-for-vad is refused there), "
                                    "and the others run no separate speech segmenter.")
    # 1.10.0 (item 5): the XXL sentence is text H2, approved by the owner as drafted (W275).
    twopass_group.add_argument("--pass1-model", default=None,
                               help="Model name for pass 1 (e.g., large-v2, kotoba-whisper-v2.0). "
                                    "The CrispASR pipelines take a model short name: "
                                    + crispasr_models_help() + ". "
                                    "For xxl: the Whisper model XXL runs (default large-v2).")
    # 1.10.1 (Part B): flag and help text approved by the owner (W413 1); the default is each pipeline's own
    # (crispasr/manifest.py: word_timestamps_for; W411, W412).
    twopass_group.add_argument("--pass1-word-timestamps", default=None, choices=list(CRISPASR_WORD_TIMESTAMPS),
                               help=_word_timestamps_help("pass 1's"))
    twopass_group.add_argument("--pass1-vad-threshold", type=float, default=None,
                               help="VAD threshold for pass 1 (0.0-1.0)")
    twopass_group.add_argument("--pass1-speech-pad-ms", type=int, default=None,
                               help="Speech padding in ms for pass 1")
    twopass_group.add_argument("--pass2-pipeline", default=None,
                               choices=["balanced", "fast", "faster", "fidelity", "transformers", "qwen", "xxl",
                                        *CRISPASR_PIPELINES],
                               help="Pipeline for pass 2 (enables pass 2). 'xxl' = BYOP XXL Faster Whisper "
                                    "(requires --xxl-exe). The GGUF pipelines ("
                                    + ", ".join(CRISPASR_PIPELINES) + ") run through CrispASR, "
                                    "installed with WhisperJAV; their model is downloaded the first time "
                                    "it is needed; Japanese only. --pass2-model picks their model. "
                                    "Experimental (early release): parakeet-crispasr and cohere-crispasr "
                                    "since 1.10.0, haas-crispasr and qwen3-asr-crispasr new in 1.10.2, the others new in 1.10.1. "
                                    "The GGUF (CrispASR) pipelines need folder names in plain Western letters (ASCII). When your user folder has Chinese, Japanese or Korean characters, WhisperJAV links or copies the model to a plain-named folder (the original stays where it is).")
    twopass_group.add_argument("--pass2-sensitivity", default=None,
                               choices=["conservative", "balanced", "aggressive"],
                               help="Sensitivity for pass 2 (default: aggressive when pass 2 is "
                                    "anime-whisper, otherwise balanced)")
    twopass_group.add_argument("--pass2-overrides", default=None,
                               help="JSON string of parameter overrides for pass 2 (deprecated)")
    twopass_group.add_argument("--pass2-params", default=None,
                               help="JSON string of full parameters for pass 2 (custom mode). "
                                    + moss_params_help())
    twopass_group.add_argument("--pass2-hf-params", default=None,
                               help="JSON string of HuggingFace Transformers parameters for pass 2 (when pipeline=transformers)")
    twopass_group.add_argument("--pass2-qwen-params", default=None,
                               help="JSON string of Qwen3-ASR parameters for pass 2 (when pipeline=qwen)")
    twopass_group.add_argument("--pass2-scene-detector", default=None,
                               choices=["auditok", "silero", "semantic", "none"],
                               help="Scene detection method for pass 2 (default: semantic since v1.9.2; for "
                                    "moss-crispasr semantic with scenes of normally 90-240 s).")
    twopass_group.add_argument("--pass2-speech-segmenter", default=None,
                               help="Speech segmenter backend for pass 2 (e.g., silero, ten, nemo, whisper-vad, sortformer, pyannote, none). Default: ten when pass 2 is Qwen3-ASR or anime-whisper; for the GGUF pipelines: ten for parakeet-crispasr, reazonspeech-crispasr, haas-crispasr and qwen3-asr-crispasr, firered-vad for the others; none sends each scene to the model whole. Not accepted when --pass2-pipeline is balanced: that pass runs the built-in VAD, so use --pass2-vad-version instead.")
    twopass_group.add_argument("--pass2-vad-version", default=None,
                               choices=list(VAD_VERSIONS),
                               help="Silero VAD build for pass 2 when --pass2-pipeline is balanced "
                                    "(" + " | ".join(VAD_VERSIONS) + ", default " + DEFAULT_VAD_VERSION + "). "
                                    "Ignored by every other pipeline.")
    twopass_group.add_argument("--pass2-speech-enhancer", default=None,
                               type=speech_enhancer_spec,
                               metavar="BACKEND[:DETAIL]",
                               help="Speech enhancer for pass 2 (default: none). One of "
                                    + ", ".join(SPEECH_ENHANCER_CHOICES)
                                    + ". A detail may follow a colon: for ffmpeg-dsp a comma-separated "
                                      "list of effects (" + ", ".join(FFMPEG_DSP_EFFECTS) + "), e.g. "
                                      "ffmpeg-dsp:loudnorm,denoise; for the others a model name, e.g. "
                                      "mini-bs-roformer:vocals. An unrecognised name or effect is "
                                      "rejected here rather than silently falling back mid-run (#306).")
    # 1.10.2 (owner W596 3): on by default whenever the pass has a speech enhancer and runs a separate
    # speech segmenter; --no-pass2-enhance-for-vad turns it off (apply_enhance_for_vad_default).
    twopass_group.add_argument("--pass2-enhance-for-vad", action=argparse.BooleanOptionalAction, default=None,
                               help="Enhance for VAD only, pass 2: the cleaned-up audio is used to find the "
                                    "speech and the original audio goes to the ASR model. On by default "
                                    "since 1.10.2 whenever pass 2 has a speech enhancer and its pipeline is "
                                    "qwen, fidelity or a GGUF pipeline; --no-pass2-enhance-for-vad gives the "
                                    "cleaned-up audio to both. balanced, fast, faster and transformers keep one "
                                    "track: balanced finds the speech inside faster-whisper itself, on the "
                                    "same audio it transcribes (--pass2-enhance-for-vad is refused there), "
                                    "and the others run no separate speech segmenter.")
    # 1.10.0 (item 5): the XXL sentence is text H2, approved by the owner as drafted (W275).
    twopass_group.add_argument("--pass2-model", default=None,
                               help="Model name for pass 2 (e.g., large-v2, kotoba-whisper-v2.0). "
                                    "The CrispASR pipelines take a model short name: "
                                    + crispasr_models_help() + ". "
                                    "For xxl: the Whisper model XXL runs (default large-v2).")
    twopass_group.add_argument("--pass2-word-timestamps", default=None, choices=list(CRISPASR_WORD_TIMESTAMPS),
                               help=_word_timestamps_help("pass 2's"))
    twopass_group.add_argument("--pass2-vad-threshold", type=float, default=None,
                               help="VAD threshold for pass 2 (0.0-1.0)")
    twopass_group.add_argument("--pass2-speech-pad-ms", type=int, default=None,
                               help="Speech padding in ms for pass 2")
    twopass_group.add_argument("--merge-strategy", default="pass1_primary",
                               choices=["pass1_primary", "pass2_primary", "smart_merge", "full_merge", "pass1_overlap", "pass2_overlap", "longest"],
                               help="Merge strategy for two-pass results (default: pass1_primary)")
    # 1.10.1 (owner W493 1, W501): on by default on the command line too, as the GUI's "Finish each file" box.
    twopass_group.add_argument("--ensemble-serial", action=argparse.BooleanOptionalAction, default=True,
                               help="Finish each file (Pass 1, Pass 2, merge) before the next one starts "
                                    "(default: on). A file's subtitles are ready as soon as it is done, and a "
                                    "crash in one file does not lose the others; each pass's models are loaded "
                                    "again for every file. --no-ensemble-serial runs Pass 1 on all files, then "
                                    "Pass 2; each pass then starts once for all files.")

    # BYOP (Bring Your Own Provider) — external ASR tool integration
    byop_group = parser.add_argument_group("BYOP — Bring Your Own Provider")
    # 1.10.0 (item 5): Text H3, approved by the owner as drafted (W275).
    byop_group.add_argument("--xxl-exe", default=None,
                            help="Path to faster-whisper-xxl executable (required when --pass1-pipeline or "
                                 "--pass2-pipeline is xxl)")

    # Environment check
    parser.add_argument("--check", action="store_true", help="Run environment checks and exit")
    parser.add_argument("--check-verbose", action="store_true", help="Run verbose environment checks")
    # 1.10.0 (design 22.5.1, owner W232 1, W234 D-A): no run asks any more whether to go on
    # without a GPU, so this flag does nothing. Still accepted (hidden) so scripts, notebooks and
    # replies that name it keep working.
    parser.add_argument("--accept-cpu-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--hf-endpoint", type=str, default=None, metavar="URL",
                        help="Fetch Hugging Face models from this address instead of "
                             "huggingface.co, for machines that cannot reach it. Takes "
                             "any mirror you choose, e.g. --hf-endpoint "
                             "https://example-mirror.invalid (sets HF_ENDPOINT for this "
                             "run and its workers). Covers what goes through "
                             "huggingface_hub; Silero via torch.hub, openai-whisper "
                             "weights and the ModelScope enhancers have their own "
                             "download paths and are not affected.")
    parser.add_argument("--offline", action="store_true",
                       help="Use only the Hugging Face models already downloaded and make no "
                            "requests to huggingface.co (sets HF_HUB_OFFLINE=1 for this run and "
                            "its worker processes). A model that is not in the local cache fails "
                            "immediately instead of retrying for minutes. Does not cover Silero "
                            "via torch.hub, openai-whisper weights, ModelScope enhancers or NeMo "
                            "configs, which have their own download paths.")

    # Hardware configuration (device and compute type override)
    hardware_group = parser.add_argument_group("Hardware Configuration")
    hardware_group.add_argument("--device", type=str, default=None,
                               choices=["auto", "cuda", "cpu"],
                               help="Where this run's ASR and other models run, for every pipeline. "
                                    "auto (default) = as this install is made for: its GPU when it can be "
                                    "used, else the CPU (not accelerated); cpu = this run on the CPU (not "
                                    "accelerated); cuda = an NVIDIA GPU is required. balanced, fast and "
                                    "faster use only NVIDIA GPUs (their engine is CTranslate2). For the GGUF "
                                    "pipelines (the *-crispasr pipelines), auto asks the installed "
                                    "CrispASR build for its GPU: the NVIDIA GPU (CUDA build), the GPU through "
                                    "Vulkan on Windows (Vulkan build, experimental) or the Apple GPU (Metal) "
                                    "on an Apple silicon Mac.")
    hardware_group.add_argument("--compute-type", type=str, default=None,
                               choices=["auto", "float16", "float32", "int8", "int8_float16", "int8_float32"],
                               help="Compute type for ASR processing (default: auto). "
                                    "CTranslate2 backends (faster-whisper) use 'auto' to optimize "
                                    "based on GPU capability. PyTorch backends use float16 (GPU) or float32 (CPU).")

    # Path and logging
    path_group = parser.add_argument_group("Path and Logging Options")
    path_group.add_argument("--output-dir", default="source",
                           help='Output directory. "source" (default) saves SRT next to each input video. '
                                'Specify a path to use a fixed output directory.')
    path_group.add_argument("--output-format", choices=["srt", "vtt", "both"], default="srt",
                           help='Output subtitle format: srt (default), vtt (WebVTT), or both')
    path_group.add_argument("--temp-dir", default=None, help="Temporary directory")
    path_group.add_argument("--keep-temp", action="store_true", help="Keep temporary files")
    path_group.add_argument("--skip-existing", action="store_true",
                           help="Skip files that already have subtitle output (useful for resuming batch processing)")
    path_group.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], 
                           default="INFO", help="Logging level")
    path_group.add_argument("--log-file", help="Log file path. The file records this run's WhisperJAV lines, the "
                                               "debug lines included, and CrispASR's start-up details. Not in the "
                                               "file: the start banner, the RUN SUMMARY table (it is in "
                                               "whisperjav_run.json), the total processing time, the translation "
                                               "lines, other libraries' warnings, and the lines of the balanced "
                                               "pipeline's ASR worker. In an Ensemble run each pass writes its own "
                                               "file beside it, named after it (run.log -> run.pass1.log, "
                                               "run.pass2.log). An existing file is added to.")
    path_group.add_argument("--stats-file", help="Save processing statistics to JSON")
    path_group.add_argument("--dump-params", metavar="FILE",
                           help="Dump resolved parameters to JSON file and exit (no processing)")
    path_group.add_argument("--trace-params", metavar="FILE",
                           help="Stream parameter snapshots to JSON Lines file during execution (real-time observability)")

    # Progress control
    progress_group = parser.add_argument_group("Progress Display Options")
    progress_group.add_argument("--no-progress", action="store_true",
                               help="Disable progress bars")
    progress_group.add_argument("--verbosity",
                               choices=["quiet", "summary", "normal", "verbose"],
                               default=None,
                               help="Console output verbosity (overrides config)")
    progress_group.add_argument("--debug", action="store_true",
                               help="Enable debug logging and preserve metadata JSON files in temp directory")
    # 1.10.4 (owner W833, W834 decision 3, W837; W842, W843): independent of --debug; GGUF and ChronosJAV Ensemble
    # passes only.
    progress_group.add_argument("--save-metadata", action="store_true",
                               help="Save pipeline configuration, scene detection and speech segmentation metadata "
                                    "alongside subtitle outputs. Currently supported by GGUF and ChronosJAV Ensemble "
                                    "passes.")
    progress_group.add_argument("--crash-trace", action="store_true",
                               help="Enable crash tracing (writes to crash_traces/ for debugging ctranslate2 crashes)")

    # Transcription tuning
    tuning_group = parser.add_argument_group("Transcription Tuning")
    tuning_group.add_argument("--sensitivity",
                             choices=["conservative", "balanced", "aggressive"],
                             default="aggressive", help="Transcription sensitivity")
    tuning_group.add_argument("--scene-detection-method",
                             type=str,
                             choices=["auditok", "silero", "semantic"],
                             default=None,  # None = DEFAULT_SCENE_DETECTOR (see help)
                             metavar="METHOD",
                             help=(
                                 "Scene detection method: "
                                 "semantic (texture-based clustering, DEFAULT since v1.9.2 — "
                                 "boundaries snap onto silence and are anchored to the following "
                                 "sound onset, and short scenes are merged rather than dropped), "
                                 "auditok (energy-based, the pre-v1.9.2 default), or "
                                 "silero (VAD-based)"
                             ))
    tuning_group.add_argument("--scene-clustering-threshold",
                             type=float,
                             default=None,
                             metavar="FLOAT",
                             help=(
                                 "Semantic scene detector only: the clustering distance that "
                                 "separates one scene from the next. Lower values tend to give "
                                 "more, shorter scenes; higher values fewer, longer ones. Default "
                                 "22, the same on every sensitivity (v1.9.2). Ignored by auditok/silero."
                             ))
    tuning_group.add_argument("--vad-version",
                             type=str,
                             choices=list(VAD_VERSIONS),
                             default=None,  # None = the preset default (DEFAULT_VAD_VERSION)
                             metavar="VERSION",
                             help=(
                                 "Which Silero VAD build the balanced pipeline's built-in VAD runs: "
                                 + " | ".join(VAD_VERSIONS)
                                 + f" (default {DEFAULT_VAD_VERSION}). All three ONNX models ship "
                                 "inside WhisperJAV, so nothing is downloaded and nothing needs "
                                 "the network. Applies to --mode balanced, and to balanced "
                                 "ensemble passes via --pass1-vad-version / --pass2-vad-version; "
                                 "other modes use an external speech segmenter and ignore it."
                             ))
    tuning_group.add_argument("--speech-segmenter",
                             type=str,
                             choices=[
                                 "silero", "silero-v4.0", "silero-v3.1", "silero-v6.2",
                                 "nemo", "nemo-lite",
                                 "whisper-vad", "whisper-vad-tiny", "whisper-vad-base", "whisper-vad-medium",
                                 "ten", "whisperseg", "firered-vad",
                                 # 1.10.2 (owner W594, W596): CrispASR's diarization methods as speech finders
                                 "sortformer", "pyannote",
                                 "none"
                             ],
                             default=None,  # None = per-mode default (see help text)
                             metavar="BACKEND",
                             help=(
                                 "Speech segmentation backend, for the modes that use an EXTERNAL "
                                 "segmenter. NOT accepted with --mode balanced since v1.9.2: "
                                 "balanced runs faster-whisper's built-in VAD, and which Silero "
                                 "build it runs is chosen with --vad-version. Defaults: --mode fidelity "
                                 "and a fidelity ensemble pass use firered-vad; --ensemble "
                                 "and --mode qwen use whisperseg; --mode fast and --mode "
                                 "faster use silero-v3.1. Choices: "
                                 "firered-vad (FireRedTeam DFSMN VAD, tiny, CPU), "
                                 "whisperseg (Whisper-encoder VAD trained on JA ASMR, ONNX, "
                                 "F1=0.787 on Netflix-GT JAV), "
                                 "silero-v3.1 (recommended for non-Japanese audio), "
                                 "silero/silero-v4.0, silero-v6.2 (pip pkg, max_speech_duration_s + hysteresis), "
                                 "nemo/nemo-lite (fast frame VAD ~0.5GB), "
                                 "whisper-vad (neural VAD using Whisper small model ~500MB), "
                                 "whisper-vad-tiny/base/medium (other model sizes), "
                                 "ten (TEN Framework), "
                                 "none (disable segmentation)"
                             ))
    tuning_group.add_argument("--initial-prompt",
                             type=str, default=None,
                             help="Initial prompt text for Whisper decoder context (e.g., Japanese domain vocabulary)")
    tuning_group.add_argument("--vad-threshold",
                             type=float, default=None,
                             metavar="FLOAT",
                             help="VAD speech detection threshold (0.0-1.0, overrides sensitivity preset)")
    tuning_group.add_argument("--speech-pad-ms",
                             type=int, default=None,
                             metavar="INT",
                             help="Padding around detected speech in milliseconds (default: backend-specific)")
    tuning_group.add_argument("--max-group-duration",
                             type=float, default=None,
                             metavar="SECONDS",
                             help="Max duration (s) of a VAD segment GROUP before a new transcribe() call "
                                  "(external segmenters: silero/nemo/etc). Larger = fewer calls = faster "
                                  "(each <=30s call is one encoder pass), but longer subtitles. "
                                  "Overrides the sensitivity preset. No effect with --speech-segmenter faster-whisper.")
    tuning_group.add_argument("--chunk-threshold",
                             type=float, default=None,
                             metavar="SECONDS",
                             help="Gap (s) above which adjacent speech segments are split into separate groups "
                                  "(external segmenters). Larger = fewer groups (merges across longer silences). "
                                  "Overrides the sensitivity preset.")
    tuning_group.add_argument("--condition-on-previous-text",
                             type=str, default=None,
                             choices=["true", "false"],
                             metavar="BOOL",
                             help="Enable/disable conditioning on previous text (default: mode-dependent)")

    # Async processing
    async_group = parser.add_argument_group("Processing Options")
    async_group.add_argument("--async-processing", action="store_true",
                            help="Use async processing (better for GUIs)")
    async_group.add_argument("--max-workers", type=int, default=1,
                            help="Max concurrent workers (default: 1)")
    async_group.add_argument("--asr-telemetry", type=str, default=None,
                            metavar="PATH",
                            help="Where to write the per-scene JSONL record of decode "
                                 "behaviour (temperature/fallback, logprob, compression "
                                 "ratio) and memory use that Balanced runs keep for "
                                 "issue #394. A directory gets one file per media; a "
                                 "file path is for a single input (later inputs "
                                 "overwrite it). Default: raw_subs/<name>.asr_telemetry.jsonl "
                                 "next to the outputs (per pass inside an ensemble). "
                                 "On by default; see --no-asr-telemetry.")
    async_group.add_argument("--no-asr-telemetry", action="store_true", default=False,
                            help="Do not write the per-scene ASR telemetry file.")
    async_group.add_argument("--model-refresh-audio-minutes", type=float,
                            default=DEFAULT_MODEL_REFRESH_AUDIO_MINUTES, metavar="MINUTES",
                            help="Minutes of scene AUDIO handed to the ASR model before it is "
                                 "unloaded and reloaded as a fresh instance at the next scene "
                                 "boundary (Balanced and Fidelity). Counted per ASR model "
                                 "instance: a Balanced batch shares one instance across its files, "
                                 "while Fidelity and --async-processing load one per file, so the "
                                 "count restarts with each file there. Containment for the "
                                 "same-instance degradation reported in #394. Default: 20. Set 0 "
                                 "to never refresh (Balanced then keeps one in-process instance "
                                 "as before v1.9.2).")
    async_group.add_argument("--min-coverage", type=float, default=None,
                            metavar="RATIO",
                            help="A file whose subtitles span less than this fraction "
                                 "of the media is reported as 'suspect' (default: 0.25; "
                                 "media under 120 s is not assessed). Set 0 to disable "
                                 "the span check. Reporting only; see --fail-on for the "
                                 "exit status.")
    async_group.add_argument("--fail-on", action="append", default=None,
                            metavar="STATE",
                            help="Make the run exit non-zero when any file ends in one "
                                 "of these states: " + ", ".join(FAIL_ON_CHOICES) + ". "
                                 "Repeatable or comma-separated. By default only a "
                                 "'failed' file (an error) makes the run exit non-zero; "
                                 "'empty' and 'suspect' are reported and exit 0. With 'suspect', "
                                 "a file whose audio check finds the audio track damaged is stopped "
                                 "before transcription.")
    # 1.10.3 (owner W753 CL2, W754; default strict W756 5; name W772; help text approved W802 3).
    async_group.add_argument("--subs-sanitization-gate", choices=["strict", "relaxed"], default="strict",
                            help="How strictly the subtitle clean-up treats words that are also common "
                                 "hallucinations. strict (default): the clean-up as before. relaxed: lets more "
                                 "terms through, such as 気持ちいい and イク, that strict can remove.")

    # Subtitle signature options
    signature_group = parser.add_argument_group("Subtitle Attribution")
    signature_group.add_argument("--credit", type=str,
                                help="Producer credit text to add at beginning of subtitles")
    signature_group.add_argument("--no-signature", action="store_true",
                                help="Disable WhisperJAV technical signature at end")

    # Translation options (optional group)
    translation_group = parser.add_argument_group("Translation Options")
    translation_group.add_argument(
        "--translate",
        action="store_true",
        help="Translate subtitles after generation"
    )
    translation_group.add_argument(
        "--translate-provider",
        # 'local' (llama-cpp) was removed in v1.10.0. It is still accepted so that typing
        # it gets the owner's error text and exit 1 (parse_arguments); the metavar keeps
        # it out of --help.
        choices=["deepseek", "openrouter", "trustedrouter", "gemini", "claude", "gpt", "glm", "groq", "opencode",
                 "ollama", "local", "custom"],
        metavar="{deepseek,openrouter,trustedrouter,gemini,claude,gpt,glm,groq,opencode,ollama,custom}",
        default="deepseek",
        help="Translation AI provider (default: deepseek). Use 'ollama' for local translation with Ollama. Use 'custom' with --translate-endpoint for any OpenAI-compatible API."
    )
    translation_group.add_argument(
        "--translate-target",
        # Must stay in step with SUPPORTED_TARGETS in whisperjav/translate/providers.py,
        # which is the source of truth and is what the translation layer actually accepts.
        # french was missing here while the GUI offered it, so choosing French in the GUI
        # produced "invalid choice: 'french'" and exit 2. tests/test_translate_targets.py
        # pins the two lists together.
        choices=["english", "indonesian", "portuguese", "spanish", "chinese", "french",
                 "italian", "thai", "korean"],
        default="english",
        help="Target language for translation (default: english)"
    )
    translation_group.add_argument(
        "--translate-tone",
        choices=["standard", "contextual", "pornify"],
        default="standard",
        help="Translation style: standard, contextual (explicit only where the "
             "original is explicit), pornify (default: standard)"
    )
    translation_group.add_argument(
        "--translate-api-key",
        help="Translation API key (overrides environment variable)"
    )
    translation_group.add_argument(
        "--translate-model",
        help="Translation model override (default: the provider's own default model)"
    )
    translation_group.add_argument(
        "--translate-gpu-layers",
        type=int,
        default=-1,
        # Only the removed 'local' provider used it (v1.10.0). Still accepted, with no
        # effect, so that existing scripts that pass it do not stop; hidden from --help.
        help=argparse.SUPPRESS
    )
    translation_group.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming for cloud translation providers. Ollama always streams regardless of this flag."
    )
    translation_group.add_argument(
        "--translate-quiet",
        action="store_true",
        help="Hide translation progress messages (default: show progress)"
    )
    translation_group.add_argument(
        "--translate-title",
        help="Movie title for translation context"
    )
    translation_group.add_argument(
        "--translate-actress",
        help="Actress name for translation context"
    )
    translation_group.add_argument(
        "--translate-plot",
        help="Plot summary for translation context"
    )
    translation_group.add_argument(
        "--translate-endpoint",
        help="Custom API endpoint URL for translation (for OpenAI-compatible APIs)"
    )
    translation_group.add_argument(
        "--ollama-url",
        help="Custom Ollama server URL (default: http://localhost:11434)"
    )
    translation_group.add_argument(
        "--ollama-max-tokens", type=int, default=None,
        help="Override auto-computed max output tokens for Ollama translation (e.g., 2048, 4096)"
    )
    translation_group.add_argument(
        "--ollama-num-ctx", type=int, default=None,
        help="Override Ollama context window size (e.g., 8192, 16384). "
             "By default, WhisperJAV uses the curated value for the model. "
             "Use this when running a model with a larger/smaller context than the default."
    )
    translation_group.add_argument(
        "--yes", "-y",
        action="store_true",
        help="Auto-confirm prompts (model downloads, server starts)"
    )

    # HuggingFace Transformers mode arguments
    hf_group = parser.add_argument_group("HuggingFace Transformers Mode Options (--mode transformers)")
    hf_group.add_argument("--hf-model-id", type=str,
                         default="kotoba-tech/kotoba-whisper-bilingual-v1.0",
                         help="HuggingFace model ID (default: kotoba-tech/kotoba-whisper-bilingual-v1.0)")
    hf_group.add_argument("--hf-chunk-length", type=int, default=15,
                         help="Chunk length in seconds (default: 15)")
    hf_group.add_argument("--hf-stride", type=float, default=None,
                         help="Stride/overlap between chunks in seconds (default: chunk_length/6)")
    hf_group.add_argument("--hf-batch-size", type=int, default=16,
                         help="Batch size for parallel chunk processing (default: 16)")
    hf_group.add_argument("--hf-scene", type=str, default="none",
                         choices=["none", "auditok", "silero"],
                         help="Scene detection method (default: none)")
    hf_group.add_argument("--hf-beam-size", type=int, default=None,
                         help="Beam size for beam search (default: model's own default)")
    hf_group.add_argument("--hf-temperature", type=float, default=None,
                         help="Sampling temperature (default: model's own default)")
    hf_group.add_argument("--hf-attn", type=str, default="sdpa",
                         choices=["sdpa", "flash_attention_2", "eager"],
                         help="Attention implementation (default: sdpa)")
    hf_group.add_argument("--hf-timestamps", type=str, default="segment",
                         choices=["segment", "word"],
                         help="Timestamp granularity (default: segment)")
    hf_group.add_argument("--hf-language", type=str, default="ja",
                         help="Language code for transcription (default: ja)")
    # A hidden name for --device (design 22.3.1, owner W237 1: --device governs every pipeline).
    hf_group.add_argument("--hf-device", type=str, default=None,
                         choices=["auto", "cuda", "cpu"], help=argparse.SUPPRESS)
    hf_group.add_argument("--hf-dtype", type=str, default="auto",
                         choices=["auto", "float16", "bfloat16", "float32"],
                         help="Data type (default: auto)")

    # ── Qwen3-ASR: Model ────────────────────────────────────────────────
    qwen_model_group = parser.add_argument_group("Qwen3-ASR: Model")
    qwen_model_group.add_argument("--qwen-generator", type=str, default="qwen3",
                           choices=["qwen3", "anime-whisper"],
                           help="Text generator backend (default: qwen3). "
                                "anime-whisper uses litagin/anime-whisper for anime/VN dialogue")
    qwen_model_group.add_argument("--qwen-model-id", type=str,
                           default="Qwen/Qwen3-ASR-1.7B",
                           help="Qwen3-ASR model ID (default: Qwen/Qwen3-ASR-1.7B)")
    # A hidden name for --device (design 22.3.1, owner W237 1: --device governs every pipeline).
    qwen_model_group.add_argument("--qwen-device", type=str, default=None,
                           choices=["auto", "cuda", "cpu"], help=argparse.SUPPRESS)
    qwen_model_group.add_argument("--qwen-dtype", type=str, default="auto",
                           choices=["auto", "float16", "bfloat16", "float32"],
                           help="Data type (default: auto)")
    qwen_model_group.add_argument("--qwen-attn", type=str, default="auto",
                           choices=["auto", "sdpa", "flash_attention_2", "eager"],
                           help="Attention implementation (default: auto)")
    qwen_model_group.add_argument("--qwen-language", type=str, default="Japanese",
                           help="Language for ASR (default: Japanese). Use 'auto' for auto-detect")
    qwen_model_group.add_argument("--qwen-context", type=str, default="",
                           help="Context string for transcription accuracy (e.g., speaker names, terminology)")
    qwen_model_group.add_argument("--qwen-context-file", type=str, default=None,
                           help="Path to text file with glossary/context terms for contextual biasing")

    # ── Qwen3-ASR: Audio ─────────────────────────────────────────────────
    qwen_audio_group = parser.add_argument_group("Qwen3-ASR: Audio")
    qwen_audio_group.add_argument("--qwen-scene", type=str, default="semantic",
                           choices=["none", "auditok", "silero", "semantic"],
                           help="Scene detection method (default: semantic)")
    qwen_audio_group.add_argument("--qwen-safe-chunking", dest="qwen_safe_chunking",
                           action="store_true", default=True,
                           help="Give the scene detector --qwen-scene-min-duration and --qwen-scene-max-duration "
                                "(12 s and 48 s unless set) as its shortest and longest scene (default: enabled)")
    qwen_audio_group.add_argument("--no-qwen-safe-chunking", dest="qwen_safe_chunking",
                           action="store_false",
                           help="Disable safe chunking, allow longer scenes")
    qwen_audio_group.add_argument("--qwen-scene-min-duration", type=float, default=None,
                           help="Shortest scene in seconds; a shorter piece is joined to its neighbour, never "
                                "dropped (default: 12)")
    qwen_audio_group.add_argument("--qwen-scene-max-duration", type=float, default=None,
                           help="Maximum scene duration in seconds (default: 48)")
    qwen_audio_group.add_argument("--qwen-scene-clustering-threshold", type=float, default=None,
                           metavar="FLOAT",
                           help="Semantic scene detector only: clustering distance separating "
                                "scenes. Lower values tend to give more, shorter scenes. Default 22 "
                                "(v1.9.2: the same value every pipeline uses).")
    qwen_audio_group.add_argument("--qwen-enhancer", default="none",
                           type=speech_enhancer_spec,
                           metavar="BACKEND[:DETAIL]",
                           help="Speech enhancement backend (default: none). One of "
                                + ", ".join(SPEECH_ENHANCER_CHOICES)
                                + ". A detail may follow a colon: for ffmpeg-dsp a "
                                  "comma-separated list of effects ("
                                + ", ".join(FFMPEG_DSP_EFFECTS)
                                + "), for the others a model name. htdemucs, "
                                "mel-band-roformer and mini-bs-roformer (run by CrispASR) "
                                "isolate the voice from music and effects; "
                                "zipenhancer reduces noise; ffmpeg-dsp applies "
                                "level and filter work.")
    qwen_audio_group.add_argument("--qwen-enhancer-model", type=str, default=None,
                           help="Speech enhancer model variant (e.g., 'torch' for zipenhancer)")
    # 1.10.2 (owner W596 3): on by default whenever a speech enhancer runs; see apply_enhance_for_vad_default.
    qwen_audio_group.add_argument("--enhance-for-vad", action=argparse.BooleanOptionalAction, default=None,
                           help="Enhance for VAD only: the cleaned-up audio is used to find the speech "
                                "and the original audio goes to the ASR model. On by default since "
                                "1.10.2 whenever a speech enhancer runs in the qwen, fidelity or "
                                "decoupled pipeline or a GGUF (*-crispasr) pipeline; --no-enhance-for-vad "
                                "gives the cleaned-up audio to both. In an Ensemble run it applies to "
                                "both passes unless --passN-enhance-for-vad or --no-passN-enhance-for-vad "
                                "is given. Refused with balanced, which finds the speech inside "
                                "faster-whisper itself, on the same audio it transcribes. fast, faster "
                                "and transformers keep one track.")
    qwen_audio_group.add_argument("--qwen-segmenter", type=str, default="whisperseg",
                           choices=["none", "silero", "silero-v4.0", "silero-v3.1", "silero-v6.2",
                                    "nemo", "nemo-lite", "whisper-vad", "ten", "whisperseg",
                                    "firered-vad", "sortformer", "pyannote"],
                           help="Speech segmentation backend for VAD-based chunking: "
                                "whisperseg (default since v1.8.13, JA-ASMR ONNX), "
                                "silero-v6.2 (force-splits long chunks), "
                                "ten, silero/silero-v4.0/v3.1, "
                                "nemo/nemo-lite, whisper-vad, "
                                "firered-vad, "
                                "sortformer (CrispASR, GPU), pyannote (CrispASR, CPU, experimental), "
                                "none")
    qwen_audio_group.add_argument("--qwen-max-group-duration", type=float, default=None,
                           help="Max duration (seconds) for VAD segment grouping (default: 3.0 for Qwen3-ASR; "
                                "anime-whisper: with WhisperSeg 3.0 / 2.5 / 2.0 by sensitivity, with another "
                                "speech segmenter its own value)")
    qwen_audio_group.add_argument("--qwen-chunk-threshold", type=float, default=None,
                           help="Silence gap (seconds) above which segments are NOT grouped (default: 0.3 for Qwen3-ASR; "
                                "anime-whisper: with WhisperSeg 0.3 / 0.25 / 0.2 by sensitivity, with another "
                                "speech segmenter its own value)")
    qwen_audio_group.add_argument("--qwen-input-mode", type=str, default="assembly",
                           choices=["assembly", "context_aware", "vad_slicing"],
                           help="Audio input strategy: 'assembly' (default). "
                                "'context_aware' and 'vad_slicing' are deprecated aliases.")
    qwen_audio_group.add_argument("--qwen-framer", type=str, default="vad-grouped",
                           choices=["full-scene", "vad-grouped", "srt-source", "manual"],
                           help="Temporal framing strategy: 'vad-grouped' (default), "
                                "'full-scene', 'srt-source', 'manual'")
    qwen_audio_group.add_argument("--qwen-framer-srt-path", type=str, default=None,
                           help="SRT file path for --qwen-framer srt-source")
    qwen_audio_group.add_argument("--qwen-sensitivity", type=str, default="balanced",
                           choices=["conservative", "balanced", "aggressive"],
                           help="Sensitivity preset for Qwen segmenter config: "
                                "aggressive (keeps shorter speech and pauses, max capture), "
                                "balanced (default), "
                                "conservative (fewer false positives). With WhisperSeg, "
                                "Qwen3-ASR keeps threshold 0.25 at every sensitivity; "
                                "anime-whisper uses 0.35 / 0.30 / 0.15.")
    qwen_audio_group.add_argument("--qwen-vad-threshold", type=float, default=None,
                           help="VAD speech detection threshold (overrides sensitivity preset)")
    qwen_audio_group.add_argument("--qwen-vad-padding", type=int, default=None,
                           help="Legacy symmetric VAD padding in ms (applies to both start and end). "
                                "Prefer --qwen-vad-start-pad / --qwen-vad-end-pad.")
    qwen_audio_group.add_argument("--qwen-vad-start-pad", type=int, default=None,
                           help="VAD padding before speech onset, ms (default: 100 for Qwen3-ASR; "
                                "anime-whisper: with WhisperSeg 100 / 50 / 0 by sensitivity, with another "
                                "speech segmenter its own value)")
    qwen_audio_group.add_argument("--qwen-vad-end-pad", type=int, default=None,
                           help="VAD padding after speech offset, ms (default for Qwen3-ASR: 0 with "
                                "WhisperSeg, 100 with other segmenters; anime-whisper: with WhisperSeg "
                                "100 / 50 / 30 by sensitivity, with another speech segmenter its own value)")
    qwen_audio_group.add_argument("--qwen-max-speech-duration", type=float, default=None,
                           help="Force-split any single speech segment longer than this (seconds). "
                                "Default with the WhisperSeg, TEN and FireRedVAD segmenters: 4 for "
                                "Qwen3-ASR and anime-whisper, at every sensitivity; with other "
                                "segmenters, the segmenter's own sensitivity preset. The binding cap on subtitle "
                                "length — lower = shorter, more granular subtitles.")

    # ── Qwen3-ASR: Generation ─────────────────────────────────────────────
    qwen_gen_group = parser.add_argument_group("Qwen3-ASR: Generation")
    qwen_gen_group.add_argument("--qwen-batch-size", type=int, default=1,
                           help="Maximum inference batch size (default: 1 for accuracy)")
    qwen_gen_group.add_argument("--qwen-max-tokens", type=int, default=4096,
                           help="Maximum tokens to generate (default: 4096, supports ~10 min audio)")
    qwen_gen_group.add_argument("--qwen-repetition-penalty", type=float, default=1.1,
                           help="Repetition penalty (1.0=off, >1.0=penalize repeats; default: 1.1)")
    qwen_gen_group.add_argument("--qwen-max-tokens-per-second", type=float, default=20.0,
                           help="Dynamic token budget per audio second (0=disabled; default: 20.0)")

    # ── Qwen3-ASR: Alignment ─────────────────────────────────────────────
    qwen_align_group = parser.add_argument_group("Qwen3-ASR: Alignment")
    qwen_align_group.add_argument("--qwen-timestamps", type=str, default="word",
                           choices=["word", "none"],
                           help="Timestamp granularity of an aligner mode: 'word' (the aligner) or 'none' (no "
                                "aligner) (default: word). Not used with --qwen-timestamp-mode vad_only, the "
                                "default.")
    # Help text approved by the owner as drafted (W268); design note 2026-10-28 sections 8-9, Q10. Reworded for the
    # 1.10.1 default (owner W498 D1) and the rule that a named aligner brings the aligner mode (W501 1, 5).
    # default None = not given (config/chronosjav_timing.py); the aligner an aligner mode uses is then wav2vec2-ja.
    qwen_align_group.add_argument("--qwen-aligner", type=str,
                           default=None,
                           help="Aligner that an aligner timestamp mode uses to time the text of the ASR model: "
                                "wav2vec2-ja (used when none is named; 232 MB, run by CrispASR, downloaded on "
                                "first use), qwen3-fa-gguf (CrispASR), parakeet-ctc-ja (CrispASR; its times came "
                                "back evenly spread in WhisperJAV's tests; not recommended), or a PyTorch model "
                                "ID such as Qwen/Qwen3-ForcedAligner-0.6B. Given without --qwen-timestamp-mode, "
                                "it turns on aligner_vad_fallback (the default, vad_only, loads no aligner). The "
                                "CrispASR aligners are new in 1.10.0 and not yet measured against reference "
                                "subtitles; they run where this install's CrispASR runs, and --device cpu does "
                                "not hold them on the CPU.")
    qwen_align_group.add_argument("--qwen-assembly-cleaner", dest="qwen_assembly_cleaner",
                           action="store_true", default=True,
                           help="Enable pre-alignment text cleaning (default: enabled)")
    qwen_align_group.add_argument("--no-qwen-assembly-cleaner", dest="qwen_assembly_cleaner",
                           action="store_false",
                           help="Disable pre-alignment text cleaning")
    # 1.10.1 (owner W498 D1): vad_only is the default for Qwen3-ASR and anime-whisper (no aligner, no timing model).
    # default None = not given: vad_only, or aligner_vad_fallback with --qwen-aligner (owner W501 1;
    # config/chronosjav_timing.py, one rule with the Ensemble pass worker).
    qwen_align_group.add_argument("--qwen-timestamp-mode", type=str, default=None,
                           choices=["aligner_interpolation", "aligner_vad_fallback", "aligner_only", "vad_only"],
                           help="Timestamp resolution mode (default: vad_only — no aligner is loaded: each "
                                "subtitle takes its VAD group's edges; the timing model, if chosen, can still "
                                "move the start; with --qwen-aligner and no mode: aligner_vad_fallback). "
                                "aligner_vad_fallback: the aligner times the text; a VAD group it cannot align "
                                "keeps its VAD times.")
    # Help text approved by the owner as drafted (W268); design note 2026-10-28 sections 8-9, Q3, Q10. Since W498 D1
    # the "(default)" mark sits on none instead of whisper-small; the owner agreed the reworded texts (W501 5).
    qwen_align_group.add_argument("--qwen-timing-model", type=str, default="none",
                           choices=["whisper-small", "none"],
                           help="Whisper model that finds where speech starts and where a new sentence "
                                "starts inside each VAD group; its text is not used. It moves a subtitle's start "
                                "where the aligner gave none, and splits a VAD group at a sentence mark only "
                                "where an aligner timed that group. whisper-small (488 MB, run by CrispASR, "
                                "downloaded on first use), none (default). New in 1.10.0, not "
                                "yet measured against reference subtitles. It runs where this install's "
                                "CrispASR runs, and --device cpu does not hold it on the CPU; how long it "
                                "takes on a computer without a GPU has not been measured.")
    qwen_align_group.add_argument("--qwen-stepdown", dest="qwen_stepdown",
                           action="store_true", default=False,
                           help="Adaptive step-down: retry collapsed groups at fallback size "
                                "(default: disabled; without it a collapsed scene takes its VAD "
                                "groups' times under aligner_vad_fallback). Not used with "
                                "--qwen-timestamp-mode vad_only.")
    qwen_align_group.add_argument("--no-qwen-stepdown", dest="qwen_stepdown",
                           action="store_false",
                           help="Disable adaptive step-down")
    qwen_align_group.add_argument("--qwen-stepdown-initial-group", type=float, default=None,
                           help="Tier 1 group duration for step-down (pipeline default: 6.0)")
    qwen_align_group.add_argument("--qwen-stepdown-fallback-group", type=float, default=None,
                           help="Tier 2 fallback group duration for step-down (pipeline default: 6.0)")

    # ── Qwen3-ASR: Output ─────────────────────────────────────────────────
    qwen_output_group = parser.add_argument_group("Qwen3-ASR: Output")
    qwen_output_group.add_argument("--qwen-regroup", type=str, default="off",
                           choices=["standard", "sentence_only", "off"],
                           help="Subtitle regrouping mode: 'off' (default; frame-native: one subtitle per "
                                "frame, split only where the timing model, if chosen, finds a new sentence at a "
                                "mark in a frame the aligner timed), 'standard' (full REGROUP_JAV), "
                                "'sentence_only' (punctuation + caps only)")
    qwen_output_group.add_argument("--qwen-postprocess-preset", type=str, default="high_moan",
                           choices=["default", "high_moan", "narrative"],
                           help="Subtitle regrouping preset (default: high_moan for JAV)")
    qwen_output_group.add_argument("--qwen-japanese-postprocess", dest="qwen_japanese_postprocess",
                           action="store_true", default=False,
                           help=argparse.SUPPRESS)
    qwen_output_group.add_argument("--no-qwen-japanese-postprocess", dest="qwen_japanese_postprocess",
                           action="store_false",
                           help=argparse.SUPPRESS)
    qwen_output_group.add_argument("--qwen-drop-nonverbal-lines", dest="qwen_drop_nonverbal_lines",
                           action="store_true", default=True,
                           help="Drop lone nonverbal subtitle lines "
                                "(あ。 は。 え。 ん。 つ。 ふ。 ふっ。 切。 and, since v1.9.2, はい。 うん。) "
                                "in Phase 8 (default: enabled). Only a line that is exactly one of these "
                                "tokens is dropped. Applies to all Qwen backends (qwen3 / cohere / anime-whisper).")
    qwen_output_group.add_argument("--no-qwen-drop-nonverbal-lines", dest="qwen_drop_nonverbal_lines",
                           action="store_false",
                           help="Keep lone nonverbal subtitle lines (disable the Phase-8 filter)")
    qwen_output_group.add_argument("--qwen-leading-silence", type=int, default=None, metavar="MS",
                           help="Silence in milliseconds placed before every audio window sent to "
                                "anime-whisper (default: 200, but 0 with the Silero segmenters; 0 turns "
                                "it off). Where each window starts and ends does not change. Qwen3-ASR "
                                "does not use it.")

    # Decoupled Pipeline Options (IMPL-001 Phase 2)
    decoupled_group = parser.add_argument_group(
        "Decoupled Pipeline Options (--pipeline decoupled)",
        "Model-agnostic pipeline using the DecoupledSubtitlePipeline orchestrator. "
        "Backends are selected by name; new models are deployed by registering a "
        "TextGenerator — no pipeline code changes needed."
    )
    decoupled_group.add_argument("--pipeline", type=str, default=None,
                                 choices=["decoupled"],
                                 help="Use the generic decoupled pipeline with component selection. "
                                      "Overrides --mode when specified.")
    decoupled_group.add_argument("--pipeline-config", type=str, default=None,
                                 help="Path to a YAML pipeline config file. Provides defaults for all "
                                      "decoupled pipeline options; CLI args override YAML values. "
                                      "Implies --pipeline decoupled. "
                                      "See config/v4/ecosystems/pipelines/decoupled.yaml for format.")
    decoupled_group.add_argument("--generator", type=str, default=None,
                                 help="TextGenerator backend (default: qwen3)")
    decoupled_group.add_argument("--framer", type=str, default=None,
                                 help="TemporalFramer backend: full-scene (default), vad-grouped, srt-source, manual")
    decoupled_group.add_argument("--aligner", type=str, default=None,
                                 help="TextAligner backend: qwen3 (default), none (skip alignment)")
    decoupled_group.add_argument("--cleaner", type=str, default=None,
                                 help="TextCleaner backend: qwen3 (default), passthrough (skip cleaning)")
    decoupled_group.add_argument("--generator-config", type=str, default=None,
                                 help="JSON config for generator backend (e.g., "
                                      "'{\"model_id\": \"...\", \"batch_size\": 4}')")
    decoupled_group.add_argument("--framer-config", type=str, default=None,
                                 help="JSON config for framer backend (e.g., "
                                      "'{\"srt_path\": \"guide.srt\"}' for srt-source)")
    decoupled_group.add_argument("--cleaner-config", type=str, default=None,
                                 help="JSON config for cleaner backend")
    decoupled_group.add_argument("--aligner-config", type=str, default=None,
                                 help="JSON config for aligner backend")
    decoupled_group.add_argument("--context", type=str, default=None,
                                 help="Context string for ASR (e.g., speaker names, domain terminology). "
                                      "Used with --pipeline decoupled.")
    decoupled_group.add_argument("--context-file", type=str, default=None,
                                 help="Path to text file with glossary/context terms for contextual biasing. "
                                      "Used with --pipeline decoupled.")
    decoupled_group.add_argument("--timestamp-mode", type=str, default=None,
                                 choices=["aligner_interpolation", "aligner_vad_fallback",
                                          "aligner_only", "vad_only"],
                                 help="Timestamp resolution mode (default: aligner_interpolation)")
    decoupled_group.add_argument("--no-step-down", dest="no_step_down",
                                 action="store_true", default=False,
                                 help="Disable step-down retry on alignment collapse. "
                                      "Collapsed scenes use proportional recovery directly.")
    decoupled_group.add_argument("--step-down-attempts", type=int, default=None,
                                 help="Number of step-down retry attempts (0 = disabled, default: 1)")

    parser.add_argument("--version", action="version", version=f"WhisperJAV {__version__}")

    args = parser.parse_args()
    # v1.10.0 (owner, W42 (2)): the removed 'local' provider typed on the command line.
    if args.translate_provider == "local":
        from whisperjav.translate.providers import removed_local_provider_error
        print(removed_local_provider_error("--translate-provider"), file=sys.stderr)
        sys.exit(1)
    # 1.10.2 (owner W603): a speech enhancer WhisperJAV does not offer, inside the pass parameters.
    _stop_on_unknown_enhancer(args)
    apply_run_device(args)
    return args


def apply_run_device(args) -> None:
    """--device governs every pipeline (design 22.3.1, owner W237 1).

    --hf-device and --qwen-device are hidden names for it, so old commands keep working; when one
    of them and --device are both given and differ, --device holds and one line says so. The
    transformers and ChronosJAV settings then carry the run's device.
    """
    args.device, notes = resolve_run_device(args.device, args.hf_device, args.qwen_device)
    for note in notes:
        print(note, file=sys.stderr)
    args.hf_device = args.qwen_device = pass_device(args.device)


def add_signatures_to_srt(srt_path: str, producer_credit: str = None,
                          add_technical_sig: bool = True,
                          mode: str = "fidelity",
                          sensitivity: str = "balanced",
                          version: str = __version__):
    """Add producer credit and/or technical signature to SRT file.

    Args:
        srt_path: Path to the SRT file to modify
        producer_credit: Optional producer credit text to add at beginning
        add_technical_sig: Whether to add technical signature at end
        mode: Processing mode used (faster/fast/fidelity)
        sensitivity: Sensitivity level used
        version: WhisperJAV version
    """
    import pysrt
    
    try:
        srt_path = Path(srt_path)
        if not srt_path.exists():
            logger.warning(f"SRT file not found for signature addition: {srt_path}")
            return
            
        subs = pysrt.open(str(srt_path), encoding='utf-8')
        if not subs or len(subs) == 0:
            logger.debug(f"Empty or invalid SRT file, skipping signatures: {srt_path}")
            return
        
        # Add producer credit at beginning if provided
        if producer_credit and producer_credit.strip():
            credit_sub = pysrt.SubRipItem(
                index=0,
                start=pysrt.SubRipTime(milliseconds=0),
                end=pysrt.SubRipTime(milliseconds=100),
                text=producer_credit.strip()
            )
            
            # Reindex existing subtitles
            for sub in subs:
                sub.index += 1
            
            # Insert credit at beginning
            subs.insert(0, credit_sub)
            logger.debug(f"Added producer credit: {producer_credit}")
        
        # Add technical signature at end if enabled
        if add_technical_sig:
            last_sub = subs[-1]
            
            # Format signature text (compact format)
            sig_text = f"WhisperJAV {version} | {mode.capitalize()}/{sensitivity.capitalize()}"
            
            # Calculate timing (500ms after last subtitle ends)
            start_ms = last_sub.end.ordinal + 500
            end_ms = start_ms + 2000
            
            tech_sig = pysrt.SubRipItem(
                index=last_sub.index + 1,
                start=pysrt.SubRipTime(milliseconds=start_ms),
                end=pysrt.SubRipTime(milliseconds=end_ms),
                text=sig_text
            )
            
            subs.append(tech_sig)
            logger.debug(f"Added technical signature: {sig_text}")
        
        # Save back to file
        subs.save(str(srt_path), encoding='utf-8')
        logger.debug(f"Signatures added successfully to {srt_path}")
        
    except Exception as e:
        logger.warning(f"Could not add signatures to {srt_path}: {e}")
        # Don't fail the whole process if signatures can't be added


def _get_xxl_extra_args_from_config() -> str:
    """Read XXL extra args from persisted BYOP preferences in asr_config.json.

    The GUI saves user-supplied extra args (e.g. '--standard_asia') to
    asr_config.json under ui_preferences.byop.xxl_extra_args. This is the
    single source for extra args — there is no CLI flag for this.
    """
    try:
        from whisperjav.config.manager import ConfigManager
        mgr = ConfigManager()
        ui_prefs = mgr.get_ui_preferences()
        return ui_prefs.get('byop', {}).get('xxl_extra_args', '')
    except Exception:
        return ''


def apply_vtt_conversion(srt_path: str, output_format: str) -> Optional[str]:
    """Convert SRT to VTT if requested by --output-format, and optionally remove the SRT.

    Args:
        srt_path: Path to the SRT file.
        output_format: "srt" (no-op), "vtt" (convert and remove SRT), or "both" (convert, keep SRT).

    Returns:
        The VTT path when a conversion happened, else None. Callers that
        record the output file (the run manifest) need it, because with
        "vtt" the SRT they recorded no longer exists.
    """
    if output_format == "srt" or not srt_path:
        return None
    srt = Path(srt_path)
    if not srt.exists():
        return None
    try:
        vtt_path = convert_srt_to_vtt(srt)
        if output_format == "vtt":
            srt.unlink()
            logger.info(f"Removed SRT (--output-format vtt): {srt.name}")
        return str(vtt_path) if vtt_path else None
    except Exception as e:
        logger.warning(f"VTT conversion failed for {srt}: {e}")
        return None


def cleanup_temp_directory(temp_dir: str):
    """Clean up the temporary directory after processing."""
    temp_path = Path(temp_dir)
    
    if not temp_path.exists():
        return
    
    if temp_path.name == "whisperjav" and temp_path.parent == Path(tempfile.gettempdir()):
        logger.debug(f"Cleaning up WhisperJAV temp directory: {temp_path}")
        try:
            shutil.rmtree(temp_path, ignore_errors=True)
            logger.debug("Temp directory cleaned up successfully")
        except Exception as e:
            logger.error(f"Error removing temp directory: {e}")
    else:
        logger.debug(f"Cleaning up temp directory contents: {temp_path}")
        try:
            # WHISPERJAV_WORK_DIRS is the single list of folders WhisperJAV creates. It
            # used to be duplicated here and had drifted: resampled_scenes and crispasr_out
            # were created by the pipelines and never cleaned up.
            for subdir in WHISPERJAV_WORK_DIRS:
                subdir_path = temp_path / subdir
                if subdir_path.exists():
                    shutil.rmtree(subdir_path, ignore_errors=True)
                    logger.debug(f"Removed temp subdirectory: {subdir_path}")

            # Delete only files WhisperJAV itself wrote. This loop used to delete EVERY
            # file at this level, which is safe for the default temp folder but destroys a
            # user's media when --temp-dir points at a folder of their own -- and pointing
            # --temp-dir at a media folder is a reasonable thing to do. Leaving an
            # unrecognised file behind is litter; deleting one is data loss, so anything
            # not recognised is kept and counted.
            kept = 0
            for file in temp_path.glob("*"):
                if not file.is_file():
                    continue
                if is_whisperjav_temp_file(file):
                    file.unlink()
                    logger.debug(f"Removed temp file: {file}")
                else:
                    kept += 1
                    logger.debug(f"Left alone (not written by WhisperJAV): {file}")

            if kept:
                logger.debug(f"Left {kept} file(s) in {temp_path} that WhisperJAV did not write")
            logger.info("Temp directory contents cleaned up successfully")
        except Exception as e:
            logger.error(f"Error cleaning up temp directory: {e}")


def aggregate_subtitle_metrics(metadata_entries: List[Dict[str, Any]]) -> Dict[str, int]:
    """Aggregate subtitle/filter metrics across successful files."""
    totals = {
        "files_processed": 0,
        "raw_subtitles": 0,
        "final_subtitles": 0,
        "hallucinations_removed": 0,
        "repetitions_removed": 0,
        "logprob_filtered": 0,
        "cps_filtered": 0,
        "nonverbal_filtered": 0,
        "empty_removed": 0,
        "other_removed": 0,
        "processing_time_seconds": 0.0
    }

    for metadata in metadata_entries:
        if not metadata:
            continue

        summary = metadata.get("summary", {})
        quality_metrics = summary.get("quality_metrics", {})

        totals["files_processed"] += 1
        totals["raw_subtitles"] += int(summary.get("final_subtitles_raw", 0) or 0)
        totals["final_subtitles"] += int(summary.get("final_subtitles_refined", 0) or 0)
        totals["hallucinations_removed"] += int(quality_metrics.get("hallucinations_removed", 0) or 0)
        totals["repetitions_removed"] += int(quality_metrics.get("repetitions_removed", 0) or 0)
        totals["logprob_filtered"] += int(quality_metrics.get("logprob_filtered", 0) or 0)
        totals["cps_filtered"] += int(quality_metrics.get("cps_filtered", 0) or 0)
        totals["nonverbal_filtered"] += int(quality_metrics.get("nonverbal_filtered", 0) or 0)

        totals["processing_time_seconds"] += float(
            summary.get("total_processing_time_seconds", 0.0) or 0.0
        )

        empty_removed = int(quality_metrics.get("empty_removed", 0) or 0)
        totals["empty_removed"] += empty_removed

        other_removed = empty_removed - (
            int(quality_metrics.get("hallucinations_removed", 0) or 0)
            + int(quality_metrics.get("repetitions_removed", 0) or 0)
        )
        if other_removed < 0:
            other_removed = 0
        totals["other_removed"] += other_removed

    return totals


def print_subtitle_metrics(totals: Dict[str, int]):
    """Pretty-print aggregated subtitle/filter metrics."""
    if not totals or totals.get("files_processed", 0) == 0:
        return

    print("\nSubtitle Filter Totals")
    print("-" * 50)
    print(f"Files with metrics : {totals['files_processed']}")
    print(f"Raw subtitles     : {totals['raw_subtitles']}")
    print(f"Final subtitles   : {totals['final_subtitles']}")
    print("Filter removals:")
    print(f"  Logprob threshold : {totals['logprob_filtered']}")
    print(f"  Non-verbal filter : {totals['nonverbal_filtered']}")
    print(f"  CPS limiter       : {totals['cps_filtered']}")
    print(f"  Hallucination cut : {totals['hallucinations_removed']}")
    print(f"  Repetition cull   : {totals['repetitions_removed']}")
    print(f"  Other removals    : {totals['other_removed']}")
    discrepancy = (totals['raw_subtitles'] - totals['final_subtitles']) - (
        totals['logprob_filtered'] + totals['nonverbal_filtered'] + totals['cps_filtered'] +
        totals['hallucinations_removed'] + totals['repetitions_removed'] + totals['other_removed']
    )
    if discrepancy:
        print(f"  Untracked delta    : {discrepancy}")


def process_files_sync(media_files: List[Dict], args: argparse.Namespace, resolved_config: Dict,
                       outcomes: Optional[List[FileOutcome]] = None) -> List[FileOutcome]:
    """Process files synchronously with enhanced progress reporting.

    ``outcomes`` is the run's shared list, owned by main(): appending to it as
    each file finishes means an interrupted run still has a record of the
    files that completed.
    """
    if outcomes is None:
        outcomes = []

    # Import unified progress components at function start
    from whisperjav.utils.unified_progress import UnifiedProgressManager, VerbosityLevel as UnifiedVerbosityLevel
    from whisperjav.utils.progress_adapter import ProgressDisplayAdapter
    
    # Determine verbosity level from args or config
    verbosity_mapping = {
        'quiet': UnifiedVerbosityLevel.QUIET,
        'summary': UnifiedVerbosityLevel.STANDARD,  # Map summary to standard
        'standard': UnifiedVerbosityLevel.STANDARD,
        'normal': UnifiedVerbosityLevel.STANDARD,   # Map normal to standard
        'detailed': UnifiedVerbosityLevel.DETAILED,
        'verbose': UnifiedVerbosityLevel.DEBUG,     # Map verbose to debug
        'debug': UnifiedVerbosityLevel.DEBUG
    }
    
    if args.verbosity:
        verbosity = verbosity_mapping.get(args.verbosity, UnifiedVerbosityLevel.STANDARD)
    else:
        # Get from config manager
        config_manager = ConfigManager(args.config)
        ui_prefs = config_manager.get_ui_preferences()
        verbosity_str = ui_prefs.get('console_verbosity', 'summary')
        verbosity = verbosity_mapping.get(verbosity_str, UnifiedVerbosityLevel.STANDARD)
    
    # Create parameter tracer for real-time observability (if requested)
    tracer = create_tracer(args.trace_params)
    if args.trace_params:
        # Emit initial configuration snapshot
        tracer.emit_config(
            mode=args.mode,
            sensitivity=args.sensitivity,
            resolved_config=resolved_config,
            cli_args={
                "model": args.model,
                "language": getattr(args, 'language', 'japanese'),
                "subs_language": args.subs_language,
                "ensemble": getattr(args, 'ensemble', False),
                "scene_detection_method": getattr(args, 'scene_detection_method', None),
            }
        )
        logger.info(f"Parameter tracing enabled: {args.trace_params}")

    # Initialize unified progress system for better UX and reduced spam
    if args.no_progress:
        from whisperjav.utils.progress_adapter import DummyProgressAdapter
        progress = DummyProgressAdapter()
    else:
        # Create unified manager and adapter
        unified_manager = UnifiedProgressManager(verbosity=verbosity)
        unified_manager.total_files = len(media_files)  # Store for reference
        progress = ProgressDisplayAdapter(unified_manager, len(media_files))
    
    # Detect "source" sentinel: save SRT next to each input video
    output_to_source = args.output_dir.lower().strip() == "source"

    pipeline_args = {
        "output_dir": str(Path(media_files[0]['path']).parent) if output_to_source else args.output_dir,
        "temp_dir": args.temp_dir,
        "keep_temp_files": args.keep_temp,
        "save_metadata_json": getattr(args, 'debug', False),  # --debug enables metadata JSON preservation
        "subs_language": args.subs_language,
        "resolved_config": resolved_config,
        "progress_display": progress,
        "parameter_tracer": tracer,
    }

    # Select pipeline
    # --pipeline takes priority over --mode when specified
    if getattr(args, 'pipeline', None) == "decoupled":
        # Decoupled pipeline — model-agnostic, component-driven (IMPL-001 Phase 2)
        from whisperjav.pipelines.decoupled_pipeline import (
            DecoupledPipeline,
            load_pipeline_config,
        )
        initial_output_dir = str(Path(media_files[0]['path']).parent) if output_to_source else args.output_dir

        # 1. Load YAML base config (if --pipeline-config supplied)
        _pipeline_kwargs: Dict[str, Any] = {}
        if getattr(args, 'pipeline_config', None):
            try:
                _pipeline_kwargs = load_pipeline_config(args.pipeline_config)
            except (FileNotFoundError, ValueError) as e:
                logger.error("Failed to load --pipeline-config: %s", e)
                sys.exit(1)

        # 2. Overlay explicit CLI args (non-None = explicitly set by user)
        _CLI_TO_KWARG = {
            "generator": "generator_backend",
            "framer": "framer_backend",
            "cleaner": "cleaner_backend",
            "aligner": "aligner_backend",
            "timestamp_mode": "timestamp_mode",
            "context": "context",
            "context_file": "context_file",
        }
        for _cli_name, _kwarg_name in _CLI_TO_KWARG.items():
            _val = getattr(args, _cli_name, None)
            if _val is not None:
                _pipeline_kwargs[_kwarg_name] = _val

        # Parse and overlay component JSON configs
        for _cfg_name in ("generator_config", "framer_config", "cleaner_config", "aligner_config"):
            _raw = getattr(args, _cfg_name, None)
            if _raw:
                try:
                    _pipeline_kwargs[_cfg_name] = json.loads(_raw)
                except json.JSONDecodeError as e:
                    logger.error("Invalid JSON in --%s: %s", _cfg_name.replace("_", "-"), e)
                    sys.exit(1)

        # Bridge existing CLI args (only if not already set by YAML or explicit CLI args)
        _language_map = {
            "japanese": "Japanese", "korean": "Korean",
            "chinese": "Chinese", "english": "English",
        }
        _pipeline_kwargs.setdefault(
            "language",
            _language_map.get(getattr(args, 'language', 'japanese'), 'Japanese'),
        )
        _pipeline_kwargs.setdefault("subs_language", args.subs_language)
        if getattr(args, 'scene_detection_method', None):
            _pipeline_kwargs.setdefault("scene_detector", args.scene_detection_method)
        if getattr(args, 'scene_clustering_threshold', None) is not None:
            _pipeline_kwargs.setdefault("scene_clustering_threshold", args.scene_clustering_threshold)
        if getattr(args, 'speech_segmenter', None):
            _pipeline_kwargs.setdefault("speech_segmenter", args.speech_segmenter)

        # Step-down CLI args: --no-step-down overrides --step-down-attempts
        _no_sd = getattr(args, 'no_step_down', False)
        _sd_attempts = getattr(args, 'step_down_attempts', None)
        if _no_sd or _sd_attempts == 0:
            _pipeline_kwargs["stepdown_enabled"] = False
        elif _sd_attempts is not None and _sd_attempts > 0:
            _pipeline_kwargs["stepdown_enabled"] = True

        # Dual-track enhancement. Not given (None): the pipeline's own default, on when its speech enhancer is set
        # (1.10.2, owner W596 3); --enhance-for-vad / --no-enhance-for-vad: as given, unless the YAML names it.
        if getattr(args, 'enhance_for_vad', None) is not None:
            _pipeline_kwargs.setdefault("enhance_for_vad", bool(args.enhance_for_vad))

        # 3. Construct pipeline — DecoupledPipeline defaults fill anything not specified
        pipeline = DecoupledPipeline(
            output_dir=initial_output_dir,
            temp_dir=args.temp_dir,
            keep_temp_files=args.keep_temp,
            save_metadata_json=getattr(args, 'debug', False),
            progress_display=progress,
            **_pipeline_kwargs,
        )
        effective_mode = "decoupled"
    elif args.mode == "faster":
        pipeline = FasterPipeline(**pipeline_args)
        effective_mode = args.mode
    elif args.mode == "fast":
        pipeline = FastPipeline(**pipeline_args)
        effective_mode = args.mode
    elif args.mode == "balanced":
        pipeline = BalancedPipeline(**pipeline_args)
        # #394 per-scene telemetry: on by default, path resolved by the
        # pipeline (raw_subs next to the outputs) unless --asr-telemetry says
        # otherwise. The async path carries the same two values in
        # resolved_config; see BalancedPipeline.__init__.
        pipeline.asr_telemetry_path = getattr(args, 'asr_telemetry', None)
        pipeline.asr_telemetry_enabled = not getattr(args, 'no_asr_telemetry', False)
        # v1.9.2 (CFF1): recogniser refresh budget (minutes of scene audio).
        pipeline.model_refresh_audio_minutes = getattr(args, 'model_refresh_audio_minutes', DEFAULT_MODEL_REFRESH_AUDIO_MINUTES)
        effective_mode = args.mode
    elif args.mode == "transformers":
        # HuggingFace Transformers pipeline with dedicated --hf-* arguments
        from whisperjav.pipelines.transformers_pipeline import TransformersPipeline
        initial_output_dir = str(Path(media_files[0]['path']).parent) if output_to_source else args.output_dir
        pipeline = TransformersPipeline(
            output_dir=initial_output_dir,
            temp_dir=args.temp_dir,
            keep_temp_files=args.keep_temp,
            save_metadata_json=getattr(args, 'debug', False),  # --debug enables metadata JSON preservation
            progress_display=progress,
            hf_model_id=getattr(args, 'hf_model_id', 'kotoba-tech/kotoba-whisper-bilingual-v1.0'),
            hf_chunk_length=getattr(args, 'hf_chunk_length', 15),
            hf_stride=getattr(args, 'hf_stride', None),
            hf_batch_size=getattr(args, 'hf_batch_size', 16),
            hf_scene=getattr(args, 'hf_scene', 'none'),
            hf_beam_size=getattr(args, 'hf_beam_size', None),
            hf_temperature=getattr(args, 'hf_temperature', None),
            hf_attn=getattr(args, 'hf_attn', 'sdpa'),
            hf_timestamps=getattr(args, 'hf_timestamps', 'segment'),
            hf_language=getattr(args, 'hf_language', 'ja'),
            hf_task='translate' if args.subs_language == 'direct-to-english' else 'transcribe',
            hf_device=getattr(args, 'hf_device', 'auto'),
            hf_dtype=getattr(args, 'hf_dtype', 'auto'),
            subs_language=args.subs_language,
        )
        effective_mode = args.mode
    elif args.mode == "qwen":
        # Dedicated Qwen3-ASR pipeline (ADR-004)
        from whisperjav.pipelines.qwen_pipeline import QwenPipeline
        from whisperjav.ensemble.pass_worker import resolve_qwen_sensitivity, SEGMENTER_PARAMS
        from whisperjav.config.chronosjav_vad import anime_whisper_group_defaults
        initial_output_dir = str(Path(media_files[0]['path']).parent) if output_to_source else args.output_dir
        # Resolve sensitivity preset into segmenter_config
        _qwen_sensitivity = getattr(args, 'qwen_sensitivity', 'balanced')
        _qwen_segmenter = getattr(args, 'qwen_segmenter', 'whisperseg')
        # anime-whisper: v1.8.13 default flipped TEN -> WhisperSeg (must
        # override BEFORE sensitivity resolution). Only fires when user did
        # not explicitly pass --qwen-segmenter.
        _gen_backend_early = getattr(args, 'qwen_generator', 'qwen3')
        if _gen_backend_early == "anime-whisper":
            if not any(a.startswith('--qwen-segmenter') for a in sys.argv):
                _qwen_segmenter = "whisperseg"
        _user_vad_overrides = {}
        _vad_thr = getattr(args, 'qwen_vad_threshold', None)
        if _vad_thr is not None:
            _user_vad_overrides["threshold"] = _vad_thr
            # 1.10.2 (owner W602 4): Sortformer and pyannote take no threshold.
            from whisperjav.config.segmenter_presets import vad_threshold_unused_line
            _unused = vad_threshold_unused_line(_qwen_segmenter, "--qwen-vad-threshold")
            if _unused:
                logger.warning(_unused)
        # --qwen-max-speech-duration: explicit CLI cap on single-segment length.
        # A SEGMENTER_PARAM, so it routes via segmenter_config to BOTH the Phase-4
        # segmenter and the vad-grouped framer (the binding VAD for anime). Wins
        # over the preset/table below.
        _max_speech = getattr(args, 'qwen_max_speech_duration', None)
        if _max_speech is not None:
            _user_vad_overrides["max_speech_duration_s"] = float(_max_speech)
        # v1.9.0 anime/qwen3 VAD defaults — fill in when the user gave no CLI value.
        #   anime-whisper -> per-sensitivity table (config/anime_whisper_vad.py):
        #                    threshold, neg_threshold, min_silence_duration_ms,
        #                    max_speech_duration_s where the table pins them.
        #                    Single-source lift via apply_anime_segmenter_defaults
        #                    (2026-07-30 fix — per-key copies here dropped
        #                    neg_threshold as dead config). qwen3 -> flat
        #                    threshold 0.25. Cohere excluded. Explicit CLI flags
        #                    always win (setdefault).
        # v1.9.0 fix (code-review): these are WhisperSeg-scale values — inject
        # them ONLY when the segmenter actually is whisperseg. Injecting the
        # flat 0.25 (or the anime table) as a user-override on TEN/Silero/
        # FireRedVAD rode above THEIR per-sensitivity YAML presets in
        # resolve_qwen_sensitivity, silently replacing e.g. TEN's tuned
        # 0.42/0.32/0.22 gradient and making the sensitivity selector inert.
        # One decision for every entry point (config/chronosjav_vad.py): anime
        # table / Qwen3-ASR values (threshold 0.25, longest segment 4.0 s since
        # v1.9.4), WhisperSeg only; for TEN and FireRedVAD the longest segment
        # 4.0 s only (owner, 2026-10-08). User values kept.
        from whisperjav.config.chronosjav_vad import apply_chronosjav_segmenter_defaults
        apply_chronosjav_segmenter_defaults(
            _user_vad_overrides, _gen_backend_early, _qwen_segmenter, _qwen_sensitivity)
        # v1.9.0: VAD padding routed to pipeline scalars (segmenter_start/end_pad_ms)
        # below, NOT into segmenter_config — the pipeline injects start/end pad at
        # clobber time, so a speech_pad_ms in segmenter_config would be overwritten.
        _resolved_segmenter_config = resolve_qwen_sensitivity(
            _qwen_segmenter, _qwen_sensitivity, _user_vad_overrides or None
        )
        _qwen_enhancer_backend, _, _qwen_enhancer_detail = (
            getattr(args, 'qwen_enhancer', 'none') or 'none').partition(":")

        # Build Qwen kwargs — pipeline owns defaults for group duration
        # and step-down params; CLI only forwards explicit user overrides.
        qwen_kwargs = {
            "output_dir": initial_output_dir,
            "temp_dir": args.temp_dir,
            "keep_temp_files": args.keep_temp,
            "save_metadata_json": getattr(args, 'debug', False),
            "progress_display": progress,
            "subs_language": args.subs_language,
            # Context-Aware Chunking
            "qwen_input_mode": getattr(args, 'qwen_input_mode', 'assembly'),
            "qwen_safe_chunking": getattr(args, 'qwen_safe_chunking', True),
            # Scene detection
            "scene_detector": getattr(args, 'qwen_scene', 'none'),
            # Speech enhancement. --qwen-enhancer accepts "backend" or
            # "backend:detail"; the factory only knows plain backend names, so
            # the detail is separated here and becomes the model, exactly as
            # pass_worker._parse_speech_enhancer does for a two-pass run.
            "speech_enhancer": _qwen_enhancer_backend,
            "speech_enhancer_model": _qwen_enhancer_detail or getattr(args, 'qwen_enhancer_model', None),
            "enhance_for_vad": getattr(args, 'enhance_for_vad', False),
            # Speech segmentation / VAD
            "speech_segmenter": _qwen_segmenter,
            "segmenter_config": _resolved_segmenter_config or None,
            # Adaptive Step-Down
            "stepdown_enabled": getattr(args, 'qwen_stepdown', False),
            # v1.9.0: Phase-8 nonverbal single-token line filter (default on)
            "drop_nonverbal_lines": getattr(args, 'qwen_drop_nonverbal_lines', True),
            # v1.9.4: anime-whisper lead-in silence; None keeps the pipeline default (200 ms, 0 with Silero)
            **({"anime_leading_silence_ms": args.qwen_leading_silence}
               if getattr(args, 'qwen_leading_silence', None) is not None else {}),
            # Generator backend selection (v1.8.6+)
            "generator_backend": getattr(args, 'qwen_generator', 'qwen3'),
            # Qwen ASR
            "model_id": getattr(args, 'qwen_model_id', 'Qwen/Qwen3-ASR-1.7B'),
            "device": getattr(args, 'qwen_device', 'auto'),
            "dtype": getattr(args, 'qwen_dtype', 'auto'),
            "batch_size": getattr(args, 'qwen_batch_size', 1),
            "max_new_tokens": getattr(args, 'qwen_max_tokens', 4096),
            "language": (lambda _l: None if _l in (None, "auto", "") else _l)(getattr(args, 'qwen_language', 'Japanese')),
            # timestamps, aligner_id, aligner_backend, timing_model, timestamp_mode: from the one place
            # (config/chronosjav_timing.py single_pass_timing; 1.10.1 default vad_only and no aligner, owner W498
            # D1; --qwen-aligner without --qwen-timestamp-mode brings aligner_vad_fallback, W501 1). The start-of-run
            # check downloads the files they use (1.10.2, owner W624 C).
            **_chronosjav_single_pass_timing(args),
            "context": getattr(args, 'qwen_context', ''),
            "context_file": getattr(args, 'qwen_context_file', None),
            "attn_implementation": getattr(args, 'qwen_attn', 'auto'),
            # Japanese post-processing
            "japanese_postprocess": getattr(args, 'qwen_japanese_postprocess', False),
            "postprocess_preset": getattr(args, 'qwen_postprocess_preset', 'high_moan'),
            # Subtitle regrouping (O1)
            "regroup_mode": getattr(args, 'qwen_regroup', 'standard'),
            # Temporal framing for assembly mode (GAP-5)
            "qwen_framer": getattr(args, 'qwen_framer', 'vad-grouped'),
            "framer_srt_path": getattr(args, 'qwen_framer_srt_path', None),
            # Assembly text cleaner
            "assembly_cleaner": getattr(args, 'qwen_assembly_cleaner', True),
            # Generation safety controls
            "repetition_penalty": getattr(args, 'qwen_repetition_penalty', 1.1),
            "max_tokens_per_audio_second": getattr(args, 'qwen_max_tokens_per_second', 20.0),
        }
        # Pipeline-owned defaults: only forward when user explicitly sets a value
        _scene_min = getattr(args, 'qwen_scene_min_duration', None)
        if _scene_min is not None:
            qwen_kwargs["scene_min_duration"] = _scene_min
        _scene_max = getattr(args, 'qwen_scene_max_duration', None)
        if _scene_max is not None:
            qwen_kwargs["scene_max_duration"] = _scene_max
        _scene_thr = getattr(args, 'qwen_scene_clustering_threshold', None)
        if _scene_thr is not None:
            qwen_kwargs["scene_clustering_threshold"] = _scene_thr
        _max_grp = getattr(args, 'qwen_max_group_duration', None)
        if _max_grp is not None:
            qwen_kwargs["segmenter_max_group_duration"] = _max_grp
        _chunk_thr = getattr(args, 'qwen_chunk_threshold', None)
        if _chunk_thr is not None:
            qwen_kwargs["segmenter_chunk_threshold"] = _chunk_thr
        # v1.9.0: asymmetric VAD padding (pipeline owns default 100/200). Legacy
        # --qwen-vad-padding maps symmetrically; explicit start/end win per-side.
        _vad_pad_legacy = getattr(args, 'qwen_vad_padding', None)
        if _vad_pad_legacy is not None:
            qwen_kwargs["segmenter_start_pad_ms"] = max(0, int(_vad_pad_legacy))
            qwen_kwargs["segmenter_end_pad_ms"] = max(0, int(_vad_pad_legacy))
        _vad_start_pad = getattr(args, 'qwen_vad_start_pad', None)
        if _vad_start_pad is not None:
            qwen_kwargs["segmenter_start_pad_ms"] = max(0, int(_vad_start_pad))
        _vad_end_pad = getattr(args, 'qwen_vad_end_pad', None)
        if _vad_end_pad is not None:
            qwen_kwargs["segmenter_end_pad_ms"] = max(0, int(_vad_end_pad))
        _sd_init = getattr(args, 'qwen_stepdown_initial_group', None)
        if _sd_init is not None:
            qwen_kwargs["stepdown_initial_group"] = _sd_init
        _sd_fb = getattr(args, 'qwen_stepdown_fallback_group', None)
        if _sd_fb is not None:
            qwen_kwargs["stepdown_fallback_group"] = _sd_fb
        # When anime-whisper generator is selected, override ASR model defaults
        # unless the user explicitly set them via CLI flags
        _gen_backend = qwen_kwargs.get("generator_backend", "qwen3")
        if _gen_backend == "anime-whisper":
            # The gap, longest group and pads: with WhisperSeg the per-sensitivity anime-whisper table (v1.9.0, owner
            # table), with any other segmenter that segmenter's own preset (1.10.3, owner W753 CL3; before it the
            # WhisperSeg table applied whatever the segmenter). Balanced is the fallback for unknown sensitivity.
            _aw_vad = anime_whisper_group_defaults(_qwen_segmenter, _qwen_sensitivity)
            if not any(a.startswith('--qwen-model-id') for a in sys.argv):
                qwen_kwargs["model_id"] = "litagin/anime-whisper"
            # The timestamp mode and timing model follow the same defaults as Qwen3-ASR (since 1.10.1
            # vad_only and none, owner W498 D1; in 1.10.0 the aligner and timing model, W254 Q6).
            if not any(a.startswith('--qwen-assembly-cleaner') for a in sys.argv):
                qwen_kwargs["assembly_cleaner"] = False
            if "chunk_threshold_s" in _aw_vad and not any(a.startswith('--qwen-chunk-threshold') for a in sys.argv):
                qwen_kwargs["segmenter_chunk_threshold"] = _aw_vad["chunk_threshold_s"]
            if "max_group_duration_s" in _aw_vad and not any(
                    a.startswith('--qwen-max-group-duration') for a in sys.argv):
                qwen_kwargs["segmenter_max_group_duration"] = _aw_vad["max_group_duration_s"]
            # Per-sensitivity padding. The explicit pad flags (applied above) win;
            # --qwen-vad-padding sets both sides symmetrically, so it gates both.
            if "start_pad_ms" in _aw_vad and not any(
                    a.startswith(('--qwen-vad-start-pad', '--qwen-vad-padding')) for a in sys.argv):
                qwen_kwargs["segmenter_start_pad_ms"] = int(_aw_vad["start_pad_ms"])
            if "end_pad_ms" in _aw_vad and not any(
                    a.startswith(('--qwen-vad-end-pad', '--qwen-vad-padding')) for a in sys.argv):
                qwen_kwargs["segmenter_end_pad_ms"] = int(_aw_vad["end_pad_ms"])
        else:
            # Qwen3-ASR + WhisperSeg: end pad 0 ms at every sensitivity (owner, 2026-10-09);
            # config/chronosjav_vad.py. The explicit pad flags (applied above) win; read from
            # args, not sys.argv, so an abbreviated flag (--qwen-vad-end 50) also counts.
            from whisperjav.config.chronosjav_vad import chronosjav_end_pad_default
            _end_pad_default = chronosjav_end_pad_default(_gen_backend, _qwen_segmenter)
            if (_end_pad_default is not None and _vad_end_pad is None and _vad_pad_legacy is None):
                qwen_kwargs["segmenter_end_pad_ms"] = _end_pad_default

        pipeline = QwenPipeline(**qwen_kwargs)
        effective_mode = args.mode
    else:  # fidelity
        pipeline = FidelityPipeline(
            **pipeline_args,
            # Fidelity reads this from its kwargs (see FidelityPipeline.__init__).
            # Without it, --mode fidelity --enhance-for-vad was accepted and did
            # nothing: the split only ever happened through --ensemble or the GUI.
            enhance_for_vad=getattr(args, 'enhance_for_vad', False),
        )
        # v1.9.2 (CFF1): recogniser refresh budget (minutes of scene audio).
        pipeline.model_refresh_audio_minutes = getattr(args, 'model_refresh_audio_minutes', DEFAULT_MODEL_REFRESH_AUDIO_MINUTES)
        effective_mode = args.mode
    
    all_stats, failed_files = [], []

    # Calculate expected output lang_code for skip-existing check
    if args.subs_language == 'direct-to-english':
        output_lang_code = 'en'
    else:
        output_lang_code = LANGUAGE_CODE_MAP.get(getattr(args, 'language', 'japanese'), 'ja')

    skipped_count = 0

    try:
        for i, media_info in enumerate(media_files, 1):
            file_path_str = media_info.get('path', 'Unknown File')
            file_name = Path(file_path_str).name
            media_basename = media_info.get('basename', Path(file_path_str).stem)

            # The file's output folder: beside it ("source"), or the chosen folder with the input's subfolders kept
            # (1.10.3, owner W750 B8, W756 3; modules/media_discovery.py output_folder_for).
            per_file_dir = output_folder_for(media_info, args.output_dir)

            # Check if output already exists (--skip-existing)
            if getattr(args, 'skip_existing', False):
                expected_dir = per_file_dir
                expected_srt = expected_dir / f"{media_basename}.{output_lang_code}.whisperjav.srt"
                expected_vtt = expected_dir / f"{media_basename}.{output_lang_code}.whisperjav.vtt"
                if expected_srt.exists() or expected_vtt.exists():
                    logger.info(f"Skipping (output exists): {file_name}")
                    skipped_count += 1
                    all_stats.append({"file": file_path_str, "status": "skipped", "reason": "output_exists"})
                    outcomes.append(skipped_outcome(file_path_str))
                    continue

            # Per-file output directory ("source" mode, or a subfolder kept under the chosen folder)
            if output_to_source or per_file_dir != Path(args.output_dir):
                pipeline.output_dir = per_file_dir
                per_file_dir.mkdir(parents=True, exist_ok=True)
            elif Path(getattr(pipeline, "output_dir", per_file_dir)) != per_file_dir:
                pipeline.output_dir = per_file_dir   # back to the chosen folder after a file of a subfolder

            progress.set_current_file(file_path_str, i)
            # GUI per-file progress marker (parsed by webview_gui/api.py)
            emit_marker(transcribe_marker(file_name, i, len(media_files)))

            outcome = None  # the outcome recorded for this file, if any
            try:
                metadata = pipeline.process(media_info)
                all_stats.append({"file": file_path_str, "status": "success", "metadata": metadata})
                
                subtitle_count = metadata.get("summary", {}).get("final_subtitles_refined", 0)
                output_path = metadata.get("output_files", {}).get("final_srt", "")

                # The per-file verdict (done / empty / suspect), in the shared
                # vocabulary. The exit status is decided once, in main().
                # Cross-cutting rule of the agreed error-handling table
                # (owner, 2026-09-17): anything that quietly fell short is
                # named in the RUN SUMMARY, not left in a log line. Today that
                # is scenes a chosen clean-up could not clean. It travels
                # through the same degraded/suspect channel a failed pass 2
                # already uses, and it is read from the metadata the pipeline
                # returned so that every path reads it the same way.
                _shortfalls = list(metadata.get("summary", {}).get("degradations") or [])

                outcome = classify_output(
                    file_path_str,
                    output_path or None,
                    media_info.get('duration'),
                    degraded=bool(_shortfalls),
                    degraded_reason="; ".join(_shortfalls),
                    min_coverage=args.min_coverage,
                    # Corroboration is only meaningful with a genuine external
                    # segmenter; pipelines that do not report it leave it at 0.
                    speech_positive_empty_streak=metadata.get("summary", {}).get(
                        "speech_positive_empty_streak", 0
                    ),
                    processing_time_s=metadata.get("summary", {}).get(
                        "total_processing_time_seconds"
                    ),
                )
                # Routine notes (1.10.2, #501: ChronosJAV's aligner events), as in Ensemble runs; no state change.
                outcome.notes = list(metadata.get("summary", {}).get("notes") or [])
                outcomes.append(outcome)
                log_outcome(outcome)
                
                # Add signatures to the generated subtitle file
                if output_path and Path(output_path).exists():
                    add_signatures_to_srt(
                        srt_path=output_path,
                        producer_credit=args.credit if hasattr(args, 'credit') else None,
                        add_technical_sig=not args.no_signature if hasattr(args, 'no_signature') else True,
                        mode=effective_mode,
                        sensitivity=args.sensitivity,
                        version=__version__
                    )

                # Translation step (if requested)
                if args.translate and not output_path:
                    mark_translation(outcome, "skipped", error="no subtitle output to translate")
                if args.translate and output_path:
                    try:
                        logger.info("Starting translation...")

                        # Call translation service directly (no subprocess)
                        translated_path = translate_with_config(
                            input_path=output_path,
                            provider=args.translate_provider,
                            target_lang=args.translate_target,
                            tone=args.translate_tone,
                            api_key=getattr(args, 'translate_api_key', None),
                            model=getattr(args, 'translate_model', None),
                            source_lang=source_language_of_run(args.language, args.subs_language),
                            stream=getattr(args, 'stream', False),
                            debug=getattr(args, 'debug', False),
                            extra_context=build_translation_context(args),
                            endpoint=getattr(args, 'translate_endpoint', None),
                            ollama_url=getattr(args, 'ollama_url', None),
                            auto_confirm=getattr(args, 'yes', False),
                            ollama_max_tokens=getattr(args, 'ollama_max_tokens', None),
                            ollama_num_ctx=getattr(args, 'ollama_num_ctx', None),
                        )

                        if translated_path:
                            metadata.setdefault("output_files", {})["translated_srt"] = str(translated_path)
                            logger.info(f"Translation complete: {translated_path.name}")
                            mark_translation(outcome, "done", translated_output=str(translated_path))
                        else:
                            logger.error("Translation failed: no output generated")
                            mark_translation(outcome, "failed", error="no output generated")

                    except ConfigurationError as e:
                        logger.error(f"Translation configuration error: {e}")
                        mark_translation(outcome, "failed", error=f"configuration error: {e}")
                        # Don't re-raise - continue with next file
                    except TranslationError as e:
                        logger.error(f"Translation failed: {e}")
                        mark_translation(outcome, "failed", error=str(e))
                        # Don't re-raise - continue with next file
                    except FileNotFoundError as e:
                        logger.error(f"Translation failed: {e}")
                        mark_translation(outcome, "failed", error=str(e))
                        # Don't re-raise - continue with next file
                    except Exception as e:
                        logger.error(f"Translation failed: {e}")
                        mark_translation(outcome, "failed", error=str(e))
                        # Don't re-raise - continue with next file

                # VTT conversion (if requested via --output-format)
                output_format = getattr(args, 'output_format', 'srt')
                if output_format != 'srt':
                    _vtt = apply_vtt_conversion(output_path, output_format)
                    if _vtt and output_format == 'vtt':
                        outcome.output = _vtt  # the SRT the manifest named is gone
                    # Also convert translated SRT if present
                    translated_srt = metadata.get("output_files", {}).get("translated_srt", "")
                    if translated_srt:
                        _tvtt = apply_vtt_conversion(translated_srt, output_format)
                        if _tvtt and output_format == 'vtt':
                            outcome.translated_output = _tvtt

                progress.show_file_complete(file_name, subtitle_count, output_path)
                
                progress.update_overall(1)
                
            except Exception as e:
                progress.show_message(f"Failed: {file_name} - {str(e)}", "error", 3.0)
                # A stop asked for by --fail-on suspect (damaged audio) is not a crash: no traceback. Nor is a
                # Qwen3-ASR model that cannot give real text (R-QFT; owner W491 2).
                logger.error(f"Failed to process {file_path_str}: {e}",
                             exc_info=not isinstance(e, (AudioIntegrityStop, QwenModelUnusable)))
                failed_files.append(file_path_str)
                all_stats.append({"file": file_path_str, "status": "failed", "error": str(e)})
                # One outcome per file: if this file was already classified
                # (the error came from a later step), replace, do not append.
                if outcome is not None and outcomes and outcomes[-1] is outcome:
                    outcomes[-1] = failed_outcome(file_path_str, str(e), output=outcome.output)
                else:
                    outcomes.append(failed_outcome(file_path_str, str(e)))
                progress.update_overall(1)
                if isinstance(e, QwenModelUnusable):
                    # The model cannot give real text for any file (R-QFT; owner W491 2): the run stops here.
                    for rest in media_files[i:]:
                        outcomes.append(skipped_outcome(rest.get('path', 'Unknown File'), QWEN_NOT_STARTED))
                    break

    finally:
        # Ensure pipeline cleanup is called even if an exception occurs
        # This releases GPU memory and prevents VRAM leaks
        if pipeline is not None:
            try:
                pipeline.cleanup()
            except Exception as cleanup_error:
                logger.error(f"Error during pipeline cleanup: {cleanup_error}")

        # NOTE: safe_cleanup_immortal_asr() is intentionally NOT called here.
        # The ctranslate2 C++ destructor crashes with 0xC0000409 (STATUS_STACK_BUFFER_OVERRUN)
        # even during "controlled" cleanup — this is a native Windows structured exception
        # that Python's try/except CANNOT catch. If the crash occurs here, os._exit(0) in
        # main() never executes, and the user sees exit code 3221226505.
        #
        # The correct fix: skip ALL destructor-triggering cleanup. The nuclear exit
        # (os._exit(0)) in main() terminates the process cleanly, and the OS kernel
        # reclaims all GPU memory. No resource leak, no crash.
        # See: https://github.com/meizhong986/WhisperJAV/issues/125

        progress.close()
    
    successful_metadata = [
        entry.get("metadata")
        for entry in all_stats
        if entry.get("status") == "success" and isinstance(entry.get("metadata"), dict)
    ]
    subtitle_totals = aggregate_subtitle_metrics(successful_metadata)

    # Timing and filter metrics. The per-file state table and the exit status
    # are printed once, for every execution path, by _finish_run() in main().
    if subtitle_totals.get("processing_time_seconds"):
        total_time = subtitle_totals["processing_time_seconds"]
        print(f"\nProcessing time (s): {total_time:.2f}")
        if subtitle_totals.get("files_processed"):
            avg_time = total_time / subtitle_totals["files_processed"]
            print(f"Average per file (s): {avg_time:.2f}")

    print_subtitle_metrics(subtitle_totals)
    
    if args.stats_file:
        with open(args.stats_file, 'w', encoding='utf-8') as f:
            json.dump(all_stats, f, indent=2, ensure_ascii=False)
        print(f"\nStatistics saved to: {args.stats_file}")

    # Close parameter tracer (flushes remaining data)
    tracer.close()

    if not args.keep_temp:
        cleanup_temp_directory(args.temp_dir)

    # One outcome per input file, in the shared vocabulary. main() maps the
    # set of outcomes to the exit status; nothing here may decide it.
    return outcomes


# How long to wait, after a task's future has resolved, for its completion
# callback to record the final status on the task object. Module-level so a
# test can shorten it.
_ASYNC_STATUS_SETTLE_S = 5.0


def process_files_async(media_files: List[Dict], args: argparse.Namespace, resolved_config: Dict,
                        outcomes: Optional[List[FileOutcome]] = None) -> List[FileOutcome]:
    """Process files asynchronously using the new async processor.

    ``outcomes`` is the run's shared list, owned by main(); see process_files_sync.
    """
    if outcomes is None:
        outcomes = []

    # Determine verbosity
    if args.verbosity:
        verbosity = VerbosityLevel(args.verbosity)
    else:
        config_manager = ConfigManager(args.config)
        ui_prefs = config_manager.get_ui_preferences()
        verbosity = VerbosityLevel(ui_prefs.get('console_verbosity', 'summary'))
    
    # Map language name to Whisper language code
    language_code = LANGUAGE_CODE_MAP.get(args.language, 'ja')

    # Detect "source" sentinel for async mode
    output_to_source = args.output_dir.lower().strip() == "source"

    # Update resolved config with runtime options
    resolved_config['output_dir'] = str(Path(media_files[0]['path']).parent) if output_to_source else args.output_dir
    # Each file's outputs go beside that file ("source"), or into the chosen folder with the input's subfolders kept
    # (1.10.3, owner W750 B8, W756 3). The async processor builds one pipeline per task and honours a per-file
    # 'output_dir'; without this every file in the batch landed beside the first one.
    for _m in media_files:
        _m['output_dir'] = str(output_folder_for(_m, args.output_dir))
    resolved_config['temp_dir'] = args.temp_dir
    resolved_config['keep_temp_files'] = args.keep_temp
    resolved_config['subs_language'] = args.subs_language
    resolved_config['language'] = language_code  # Whisper language code

    # #394 per-scene telemetry (read by BalancedPipeline.__init__)
    resolved_config['asr_telemetry'] = getattr(args, 'asr_telemetry', None)
    resolved_config['asr_telemetry_enabled'] = not getattr(args, 'no_asr_telemetry', False)
    # v1.9.2 (CFF1): the async path builds one pipeline per file from resolved_config.
    resolved_config['model_refresh_audio_minutes'] = getattr(args, 'model_refresh_audio_minutes', DEFAULT_MODEL_REFRESH_AUDIO_MINUTES)

    # Create async manager
    # Each file sends two file_start messages with the same file_number, so mark each number once.
    _marked_files = set()

    def progress_callback(message: Dict):
        """Handle progress messages."""
        msg_type = message.get('type')
        if msg_type == 'file_start':
            file_number = message.get('file_number', 1)
            if file_number not in _marked_files:
                _marked_files.add(file_number)
                # GUI per-file progress marker (parsed by webview_gui/api.py)
                emit_marker(transcribe_marker(Path(message['filename']).name, file_number,
                                              message.get('total_files', len(files_to_process))))
            print(f"\nProcessing: {message['filename']}")
        elif msg_type == 'task_complete':
            if message['success']:
                print(f"✓ Completed: {message['task_id']}")
            else:
                print(f"✗ Failed: {message['task_id']} - {message.get('error', 'Unknown error')}")
    
    manager = AsyncPipelineManager(
        ui_update_callback=progress_callback,
        verbosity=verbosity
    )

    # Calculate expected output lang_code for skip-existing check
    if args.subs_language == 'direct-to-english':
        output_lang_code = 'en'
    else:
        output_lang_code = language_code

    # Filter out files with existing outputs if --skip-existing is set
    skipped_files = []
    files_to_process = media_files
    if getattr(args, 'skip_existing', False):
        files_to_process = []
        for media_info in media_files:
            file_path_str = media_info.get('path', 'Unknown File')
            media_basename = media_info.get('basename', Path(file_path_str).stem)
            expected_dir = output_folder_for(media_info, args.output_dir)
            expected_srt = expected_dir / f"{media_basename}.{output_lang_code}.whisperjav.srt"
            expected_vtt = expected_dir / f"{media_basename}.{output_lang_code}.whisperjav.vtt"
            if expected_srt.exists() or expected_vtt.exists():
                logger.info(f"Skipping (output exists): {Path(file_path_str).name}")
                skipped_files.append(file_path_str)
            else:
                files_to_process.append(media_info)

        if skipped_files:
            print(f"\nSkipping {len(skipped_files)} files with existing outputs")

    outcomes.extend(skipped_outcome(p) for p in skipped_files)

    try:
        # Process files
        print(f"\nProcessing {len(files_to_process)} files asynchronously...")
        task_ids = manager.process_files(files_to_process, args.mode, resolved_config)

        # process_files() submits with wait=False and returns at once. Until
        # v1.9.2 nothing here waited, so the summary described tasks that had
        # not run and shutdown() then cancelled them ("Task cancelled before
        # processing started"). Wait for each task, then for its completion
        # callback: Future.result() can return a moment before the done
        # callback has recorded the final status on the task object.
        tasks = []
        for task_id in task_ids:
            try:
                manager.processor.wait_for_task(task_id)
            except Exception as wait_error:  # noqa: BLE001 - the task's own error is recorded on it
                logger.debug("Waiting for task %s raised %s", task_id, wait_error)
            task = manager.processor.get_task_status(task_id)
            _terminal = (ProcessingStatus.COMPLETED, ProcessingStatus.FAILED,
                         ProcessingStatus.CANCELLED)
            _deadline = time.time() + _ASYNC_STATUS_SETTLE_S
            while (task is not None and task.status not in _terminal
                   and time.time() < _deadline):
                time.sleep(0.05)
                task = manager.processor.get_task_status(task_id)
            # The Future is authoritative. If the mirrored status never settled
            # but the work is done, read the result from the Future rather than
            # call a finished file failed on a timing accident.
            _future = getattr(task, 'future', None) if task is not None else None
            if task is not None and task.status not in _terminal and _future is not None and _future.done():
                try:
                    task.result = _future.result()
                    task.status = ProcessingStatus.COMPLETED
                except InterruptedError:
                    task.status = ProcessingStatus.CANCELLED
                except Exception as task_error:  # noqa: BLE001 - recorded on the task
                    task.status = ProcessingStatus.FAILED
                    task.error = task_error
            if task:
                tasks.append(task)
        
        # One outcome per task, in the shared vocabulary, measured before the
        # signature cue is appended (as the sync path does). The state table
        # and the exit status are produced once, for every path, by _finish_run().
        _outcome_by_task: Dict[str, FileOutcome] = {}
        for task in tasks:
            _path = task.media_info.get('path', 'Unknown File')
            if task.status == ProcessingStatus.COMPLETED and isinstance(task.result, dict):
                _summary = task.result.get("summary", {})
                _shortfalls = list(_summary.get("degradations") or [])
                outcome = classify_output(
                    _path,
                    task.result.get("output_files", {}).get("final_srt") or None,
                    task.media_info.get('duration'),
                    min_coverage=args.min_coverage,
                    speech_positive_empty_streak=_summary.get("speech_positive_empty_streak", 0),
                    # Same rule as the other paths: a shortfall is named in the
                    # run summary rather than left in the log.
                    degraded=bool(_shortfalls),
                    degraded_reason="; ".join(_shortfalls),
                    processing_time_s=_summary.get("total_processing_time_seconds"),
                )
                # Routine notes (1.10.2, #501), as on the other paths; no state change.
                outcome.notes = list(_summary.get("notes") or [])
            elif task.status == ProcessingStatus.CANCELLED:
                outcome = failed_outcome(_path, "cancelled")
            else:
                outcome = failed_outcome(
                    _path,
                    str(task.error) if task.error
                    else f"task ended in state '{task.status.value}' with no result",
                )
            outcomes.append(outcome)
            _outcome_by_task[task.task_id] = outcome
            log_outcome(outcome)

        # Add signatures to successfully processed files
        for task in tasks:
            if task.status == ProcessingStatus.COMPLETED and hasattr(task, 'result'):
                # Try to get the output path from the task result
                if isinstance(task.result, dict):
                    output_path = task.result.get("output_files", {}).get("final_srt", "")
                    if args.translate and not (output_path and Path(output_path).exists()):
                        _oc = _outcome_by_task.get(task.task_id)
                        if _oc is not None:
                            mark_translation(_oc, "skipped", error="no subtitle output to translate")
                    if output_path and Path(output_path).exists():
                        add_signatures_to_srt(
                            srt_path=output_path,
                            producer_credit=args.credit if hasattr(args, 'credit') else None,
                            add_technical_sig=not args.no_signature if hasattr(args, 'no_signature') else True,
                            mode=args.mode,
                            sensitivity=args.sensitivity,
                            version=__version__
                        )

                        # Translation step (if requested)
                        if args.translate and output_path:
                            try:
                                logger.info("Starting translation...")

                                # Call translation service directly (no subprocess)
                                translated_path = translate_with_config(
                                    input_path=output_path,
                                    provider=args.translate_provider,
                                    target_lang=args.translate_target,
                                    tone=args.translate_tone,
                                    api_key=getattr(args, 'translate_api_key', None),
                                    model=getattr(args, 'translate_model', None),
                                    source_lang=source_language_of_run(args.language, args.subs_language),
                                    stream=getattr(args, 'stream', False),
                                    debug=getattr(args, 'debug', False),
                                    extra_context=build_translation_context(args),
                                    endpoint=getattr(args, 'translate_endpoint', None)
                                )

                                _oc = _outcome_by_task.get(task.task_id)
                                if translated_path:
                                    task.result.setdefault("output_files", {})["translated_srt"] = str(translated_path)
                                    logger.info(f"Translation complete: {translated_path.name}")
                                    if _oc is not None:
                                        mark_translation(_oc, "done", translated_output=str(translated_path))
                                else:
                                    logger.error("Translation failed: no output generated")
                                    if _oc is not None:
                                        mark_translation(_oc, "failed", error="no output generated")

                            except ConfigurationError as e:
                                logger.error(f"Translation configuration error: {e}")
                                _oc = _outcome_by_task.get(task.task_id)
                                if _oc is not None:
                                    mark_translation(_oc, "failed", error=f"configuration error: {e}")
                                # Don't re-raise - continue with next file
                            except TranslationError as e:
                                logger.error(f"Translation failed: {e}")
                                _oc = _outcome_by_task.get(task.task_id)
                                if _oc is not None:
                                    mark_translation(_oc, "failed", error=str(e))
                                # Don't re-raise - continue with next file
                            except FileNotFoundError as e:
                                logger.error(f"Translation failed: {e}")
                                _oc = _outcome_by_task.get(task.task_id)
                                if _oc is not None:
                                    mark_translation(_oc, "failed", error=str(e))
                                # Don't re-raise - continue with next file
                            except Exception as e:
                                logger.error(f"Translation failed: {e}")
                                _oc = _outcome_by_task.get(task.task_id)
                                if _oc is not None:
                                    mark_translation(_oc, "failed", error=str(e))
                                # Don't re-raise - continue with next file

                        # VTT conversion (if requested via --output-format)
                        output_format = getattr(args, 'output_format', 'srt')
                        if output_format != 'srt':
                            _vtt = apply_vtt_conversion(output_path, output_format)
                            _oc = _outcome_by_task.get(task.task_id)
                            if _vtt and output_format == 'vtt' and _oc is not None:
                                _oc.output = _vtt
                            translated_srt = task.result.get("output_files", {}).get("translated_srt", "")
                            if translated_srt:
                                _tvtt = apply_vtt_conversion(translated_srt, output_format)
                                if _tvtt and output_format == 'vtt' and _oc is not None:
                                    _oc.translated_output = _tvtt

        subtitle_totals = aggregate_subtitle_metrics([
            t.result for t in tasks
            if t.status == ProcessingStatus.COMPLETED and isinstance(t.result, dict)
        ])
        print_subtitle_metrics(subtitle_totals)
        
        # Save stats if requested
        if args.stats_file:
            stats = []
            for task in tasks:
                stats.append({
                    'file': task.media_info['path'],
                    'status': task.status.value,
                    'duration': task.end_time - task.start_time if task.end_time else None,
                    'error': str(task.error) if task.error else None
                })
            
            with open(args.stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
            print(f"\nStatistics saved to: {args.stats_file}")
    
    finally:
        manager.shutdown()

        if not args.keep_temp:
            cleanup_temp_directory(args.temp_dir)

    return outcomes


# --save-metadata (1.10.4; owner W833, W834 decision 3): the line when no pass of the run can write metadata.
SAVE_METADATA_UNSUPPORTED = ("--save-metadata is not supported by any pipeline in this run. Transcription will "
                             "continue normally.")


def metadata_run_id(started_at) -> str:
    """The run's identifier for --save-metadata: its start time to the microsecond and the process id (design section
    8). The same in every metadata file of the run and in whisperjav_run.json."""
    return f"{started_at:%Y%m%dT%H%M%S.%f}-{os.getpid()}"


def save_metadata_supported(args: argparse.Namespace) -> bool:
    """Whether a pass of this run can write metadata: an Ensemble pass on a GGUF pipeline or on ChronosJAV (pipeline
    qwen, which runs Qwen3-ASR and anime-whisper; 1.10.4, owner W842 INPUT1: Ensemble passes only, not --mode qwen)."""
    return bool(getattr(args, 'ensemble', False)) and any(
        getattr(args, name, None) in CRISPASR_PIPELINES or getattr(args, name, None) == "qwen"
        for name in ('pass1_pipeline', 'pass2_pipeline'))


def _finish_run(outcomes: List[FileOutcome], args: argparse.Namespace,
                media_files: List[Dict], started_at, note: str = "",
                force_status: Optional[int] = None) -> int:
    """The one place that turns per-file outcomes into the exit status.

    Prints the state table, writes the manifest next to the outputs, and
    returns the exit status. Every execution path (sync, async, ensemble) ends
    here, including an interrupted or crashed run (``note`` says so and
    ``force_status`` carries the non-zero status such a run must return);
    argument validation is the only thing that exits before this.
    """
    fail_on = parse_fail_on(getattr(args, 'fail_on', None))
    status = exit_status(outcomes, fail_on)
    if force_status is not None:
        status = max(status, force_status)
    # Reporting must never change the verdict: a problem printing the table or
    # writing the manifest is logged, and the status computed above stands.
    try:
        manifest_path = write_manifest(
            outcomes,
            # From the raw inputs, not the discovered media: the GUI derives
            # the same path from the same values (see default_manifest_path).
            default_manifest_path(args.output_dir, [str(p) for p in (getattr(args, 'input', None) or [])]),
            mode="ensemble" if getattr(args, 'ensemble', False) else args.mode,
            fail_on=fail_on,
            status=status,
            started_at=started_at,
            version=__version__,
            note=note,
            # --save-metadata only: the run's identifier and the metadata files' name rule (design section 8).
            metadata_output=({"run_id": metadata_run_id(started_at), "save_metadata": True,
                              "file_name": "<name>.<language>.pass<N>.metadata.json, beside each GGUF or "
                                           "ChronosJAV Ensemble pass's subtitle file"}
                             if getattr(args, 'save_metadata', False) and started_at is not None else None),
        )
        print_summary(outcomes, fail_on, status, manifest_path, note)
    except Exception as report_error:  # noqa: BLE001
        logger.warning("Could not print the run summary: %s", report_error)
    if status and not note:
        logger.error(
            "Run exits with status 1: at least one file is in a failing state "
            "(%s). See the RUN SUMMARY above.", ", ".join(sorted({"failed"} | set(fail_on)))
        )
    return status


def apply_ensemble_pass_defaults(args) -> None:
    """
    Fill in the Ensemble defaults the user did not set (owner, 2026-10-12, v1.9.5):
    pass 1 Qwen3-ASR runs FireRedVAD at aggressive, pass 2 anime-whisper runs TEN VAD
    at aggressive, pass 2 Qwen3-ASR TEN VAD at balanced since 1.10.1 (owner W509)
    (ENSEMBLE_PASS_DEFAULTS). Only for a pass that IS that pipeline,
    and only for what the command line left out; no pipeline default changes. A
    Parakeet-CrispASR pass runs at aggressive, a Cohere-CrispASR pass at balanced
    (CRISPASR_DEFAULT_SENSITIVITY, owner W344). Every other pass keeps sensitivity
    balanced, as before. Runs before anything reads the pass settings, so
    --dump-params shows what the run uses.
    """
    for n in ("1", "2"):
        defaults = {}
        if getattr(args, f"pass{n}_pipeline", None) in CRISPASR_DEFAULT_SENSITIVITY:
            defaults = {"sensitivity": CRISPASR_DEFAULT_SENSITIVITY[getattr(args, f"pass{n}_pipeline")]}
        if getattr(args, f"pass{n}_pipeline", None) == "qwen":
            qwen_params = {}
            raw = getattr(args, f"pass{n}_qwen_params", None)
            if raw:
                try:
                    qwen_params = json.loads(raw)
                except ValueError:
                    pass  # a malformed value is reported where the pass is built
            if not isinstance(qwen_params, dict):
                qwen_params = {}
            # Both key forms, as the pass worker takes them (pass_worker.py: qwen_generator_backend); with only
            # one read, {"qwen_generator_backend": "cohere"} got Qwen3-ASR's defaults (W509 item 7 review).
            generator = qwen_params.get("generator_backend", qwen_params.get("qwen_generator_backend", "qwen3"))
            defaults = dict(ENSEMBLE_PASS_DEFAULTS.get((n, generator), {}))
            # A segmenter named inside the JSON (qwen_segmenter) is the user's
            # choice too; filling --passN-speech-segmenter would override it
            # (pass_worker applies speech_segmenter after the JSON values).
            if "qwen_segmenter" in qwen_params:
                defaults.pop("speech_segmenter", None)
        if getattr(args, f"pass{n}_sensitivity", None) is None:
            setattr(args, f"pass{n}_sensitivity",
                    defaults.get("sensitivity", ENSEMBLE_DEFAULT_SENSITIVITY))
        if getattr(args, f"pass{n}_speech_segmenter", None) is None and "speech_segmenter" in defaults:
            setattr(args, f"pass{n}_speech_segmenter", defaults["speech_segmenter"])


# The pipelines that run a separate speech segmenter on the cleaned-up audio while the original goes to the ASR
# model (enhance for VAD only): fidelity_pipeline.py, qwen_pipeline.py, crispasr_pipeline.py (every GGUF pipeline).
# The decoupled pipeline too, which resolves its own default (its speech enhancer comes from its YAML file).
ENHANCE_FOR_VAD_PIPELINES = frozenset({"fidelity", "qwen", *CRISPASR_PIPELINES})


def _runs_speech_enhancer(spec) -> bool:
    """True when a --passN-speech-enhancer / --qwen-enhancer value names a real speech enhancer (not none)."""
    return str(spec or "none").split(":", 1)[0].strip().lower() not in ("", "none")


def apply_enhance_for_vad_default(args) -> None:
    """Owner W596 3 (1.10.2): "enhance for VAD only" is the default for every speech enhancer.

    The three flags are tri-state (None = not given). Run after validate_balanced_vad_options, which refuses an
    explicit --enhance-for-vad / --passN-enhance-for-vad on balanced and must see only what the user typed.
    Ensemble: each pass takes its own flag, else the global --enhance-for-vad, else on when the pass runs a speech
    enhancer and its pipeline has a separate speech segmenter (ENHANCE_FOR_VAD_PIPELINES); the global flag is then
    folded in (False), so the "pass OR global" reads below give the pass's value. A single run: --mode qwen with a
    speech enhancer, on; the decoupled pipeline keeps None (its own default, decoupled_pipeline.py); every other
    single run has no speech enhancer flag, so off. Silent: a default never warns.
    """
    if getattr(args, "ensemble", False):
        global_efv = getattr(args, "enhance_for_vad", None)
        for n in ("1", "2"):
            value = getattr(args, f"pass{n}_enhance_for_vad", None)
            if value is None:
                value = global_efv
            if value is None:
                value = (getattr(args, f"pass{n}_pipeline", None) in ENHANCE_FOR_VAD_PIPELINES
                         and _runs_speech_enhancer(getattr(args, f"pass{n}_speech_enhancer", None)))
            setattr(args, f"pass{n}_enhance_for_vad", bool(value))
        args.enhance_for_vad = False
        return
    for n in ("1", "2"):
        if getattr(args, f"pass{n}_enhance_for_vad", None) is None:
            setattr(args, f"pass{n}_enhance_for_vad", False)
    if getattr(args, "enhance_for_vad", None) is not None:
        args.enhance_for_vad = bool(args.enhance_for_vad)
        return
    if getattr(args, "pipeline", None) is not None or getattr(args, "pipeline_config", None):
        return   # decoupled: its pipeline decides (None = on when its speech enhancer is set)
    args.enhance_for_vad = (getattr(args, "mode", None) == "qwen"
                            and _runs_speech_enhancer(getattr(args, "qwen_enhancer", None)))


# 1.10.3 (owner W750 A3; wording W764 2, texts sheet item 1): Kotoba-Whisper bilingual gives the English of Direct to
# English without times (kotoba-tech/kotoba-whisper#5; #515: a two-hour film came back as one untimed chunk).
KOTOBA_BILINGUAL = "kotoba-whisper-bilingual"
TRANSFORMERS_DEFAULT_MODEL = "kotoba-tech/kotoba-whisper-bilingual-v1.0"   # --hf-model-id, and the pass worker's
KOTOBA_DIRECT_TO_ENGLISH_TEXT = (
    "Direct to English does not work with Kotoba-Whisper bilingual: it gives the English text without times, so the "
    "subtitles would be unusable. Make Japanese subtitles instead (subtitle language: Japanese), then translate them "
    "with AI translation.")


def transformers_models(args) -> list:
    """The Hugging Face model of each transformers run or pass: --mode transformers (--hf-model-id), or each Ensemble
    pass with the transformers pipeline (--passN-model, else --passN-hf-params' model_id, else the pass worker's
    default; ensemble/pass_worker.py prepare_transformers_params and the "model" override)."""
    if not getattr(args, "ensemble", False):
        if getattr(args, "mode", None) == "transformers" and getattr(args, "pipeline", None) is None:
            return [getattr(args, "hf_model_id", None) or TRANSFORMERS_DEFAULT_MODEL]
        return []
    models = []
    for n in (1, 2):
        if getattr(args, f"pass{n}_pipeline", None) != "transformers":
            continue
        try:
            hf_params = json.loads(getattr(args, f"pass{n}_hf_params", None) or "{}")
        except (TypeError, ValueError):
            hf_params = {}
        own = hf_params.get("model_id") if isinstance(hf_params, dict) else None
        models.append(getattr(args, f"pass{n}_model", None) or own or TRANSFORMERS_DEFAULT_MODEL)
    return models


def validate_direct_to_english_models(args) -> None:
    """Kotoba-Whisper bilingual with Direct to English stops before any audio is read (1.10.3, owner W750 A3).
    Raises ValueError; main() turns it into exit status 2 (the GUI then says "The run did not start")."""
    if getattr(args, "subs_language", None) != "direct-to-english":
        return
    if any(KOTOBA_BILINGUAL in str(model).lower() for model in transformers_models(args)):
        raise ValueError(KOTOBA_DIRECT_TO_ENGLISH_TEXT)


def validate_balanced_vad_options(args) -> None:
    """
    Enforce requirements S2/S9: the balanced pipeline offers no external speech segmenter.

    Balanced runs faster-whisper's built-in VAD, and v1.9.2 replaces the segmenter
    choice with --vad-version (which Silero build that internal VAD runs). Passing an
    external segmenter for a balanced pass is now a usage error rather than a silently
    different pipeline: a script that asks for whisperseg on balanced must be told, not
    quietly given something else.

    Raises ValueError; main() turns it into exit status 2 before any transcription.
    """
    is_ensemble = bool(getattr(args, 'ensemble', False))
    mode = getattr(args, 'mode', None)

    # --pipeline decoupled overrides --mode, which still reads "balanced" from
    # its default, so a decoupled run must not be caught by these two.
    is_balanced_run = (not is_ensemble and mode == "balanced"
                       and getattr(args, 'pipeline', None) is None)

    if is_balanced_run and getattr(args, 'speech_segmenter', None):
        raise ValueError(
            "--speech-segmenter is not available with --mode balanced (v1.9.2). "
            "Balanced uses faster-whisper's built-in VAD; choose which Silero build "
            "it runs with --vad-version {" + ",".join(VAD_VERSIONS) + "}."
        )

    # Owner, 2026-09-17: "balanced shall not have the VAD only enhancement."
    # It was accepted and ignored here, which is the silent difference the rest
    # of these rules exist to stop.
    if is_balanced_run and getattr(args, 'enhance_for_vad', False):
        raise ValueError(
            "--enhance-for-vad is not available with --mode balanced (v1.9.3). "
            "Balanced finds the speech inside faster-whisper itself, on the same "
            "audio it transcribes, so the clean-up cannot be applied to one and "
            "not the other. Use --mode fidelity or --mode qwen for that, or drop "
            "the flag."
        )

    for n in ("1", "2"):
        pipeline = getattr(args, f"pass{n}_pipeline", None)
        segmenter = getattr(args, f"pass{n}_speech_segmenter", None)
        if pipeline == "balanced" and segmenter:
            raise ValueError(
                f"--pass{n}-speech-segmenter is not available when --pass{n}-pipeline is "
                f"balanced (v1.9.2). That pass uses faster-whisper's built-in VAD; choose "
                f"which Silero build it runs with --pass{n}-vad-version "
                "{" + ",".join(VAD_VERSIONS) + "}."
            )
        # Owner, 2026-09-17: "balanced shall not have the VAD only enhancement."
        # Balanced detects speech inside faster-whisper's own transcribe() call,
        # on the very audio it recognises, so there is no second track to hand the
        # cleaned-up audio to. Accepting the flag and quietly enhancing both --
        # which is what happened up to v1.9.2 -- is the silent-difference the
        # balanced rules above exist to stop.
        # The pass configuration below is built as "this pass's flag OR the
        # global --enhance-for-vad", so the refusal has to read the same
        # combination. Reading only the pass flag let the global form set
        # enhance_for_vad on a balanced pass -- the exact thing refused here.
        _pass_efv = getattr(args, f"pass{n}_enhance_for_vad", False)
        # Only an ensemble run folds the global flag into a pass, and
        # --pass1-pipeline defaults to balanced, so reading it unconditionally
        # would refuse --mode fidelity --enhance-for-vad and every other
        # single-pipeline run that legitimately uses it.
        _global_efv = is_ensemble and getattr(args, "enhance_for_vad", False)
        if pipeline == "balanced" and (_pass_efv or _global_efv):
            _flag = f"--pass{n}-enhance-for-vad" if _pass_efv else "--enhance-for-vad"
            raise ValueError(
                f"{_flag} is not available when --pass{n}-pipeline "
                f"is balanced (v1.9.3). Balanced finds the speech inside "
                f"faster-whisper itself, on the same audio it transcribes, so the "
                f"clean-up cannot be applied to one and not the other. Use "
                f"--pass{n}-pipeline fidelity or qwen for that, or drop "
                f"{_flag}: the clean-up still runs, it is simply not split.")

        # The mirror of the rule below: a version for a pass that does not run the
        # built-in VAD is not a silent no-op either. Same flag family, same answer.
        if getattr(args, f"pass{n}_vad_version", None) and pipeline not in (None, "balanced"):
            raise ValueError(
                f"--pass{n}-vad-version selects the build of the BUILT-IN VAD, which only "
                f"the balanced pipeline uses; --pass{n}-pipeline is {pipeline}, which runs "
                f"an external speech segmenter (see --pass{n}-speech-segmenter)."
            )

    # These two settings belong to an external speech segmenter: they decide how its
    # detected speech is grouped. Balanced has no external speech segmenter any more, so
    # they are rejected here rather than accepted and ignored. Owner, 2026-09-09 (O2):
    # "omitted means omitted" -- a script that still passes them must be told, not
    # quietly given a run where they did nothing.
    if not is_ensemble and mode == "balanced":
        for _flag, _attr in (("--max-group-duration", "max_group_duration"),
                             ("--chunk-threshold", "chunk_threshold")):
            if getattr(args, _attr, None) is not None:
                raise ValueError(
                    f"{_flag} is not available with --mode balanced (v1.9.2). It groups "
                    "an external speech segmenter's output, and balanced has no external "
                    "speech segmenter -- it uses the internal FW Silero VAD "
                    "(see --vad-version)."
                )

    if getattr(args, 'vad_version', None) is not None:
        if is_ensemble:
            raise ValueError(
                "--vad-version applies to a single-pass run. For --ensemble use "
                "--pass1-vad-version / --pass2-vad-version on the balanced passes."
            )
        if mode != "balanced":
            raise ValueError(
                f"--vad-version selects the build of the BUILT-IN VAD, which only "
                f"--mode balanced uses; --mode {mode} runs an external speech segmenter "
                "(see --speech-segmenter)."
            )


def main():
    """Enhanced main entry point with all V3 improvements."""
    # Installed copies keep FFmpeg in <install>\Library\bin, on PATH only in an activated environment; the GUI adds
    # it at start-up, the CLI did not ("FFmpeg not found", #436). Windows only; no-op when already present.
    from whisperjav.utils.conda_path import ensure_conda_dirs_on_path
    ensure_conda_dirs_on_path()

    # Apply HuggingFace Hub network resilience patch (#204)
    from whisperjav.utils.model_loader import patch_hf_hub_downloads
    patch_hf_hub_downloads()

    args = parse_arguments()

    # A mistyped --fail-on or --min-coverage must fail now, not after hours
    # of transcription. Exit 2 is argparse's own usage-error status.
    try:
        parse_fail_on(getattr(args, 'fail_on', None))
        _mc = getattr(args, 'min_coverage', None)
        if _mc is not None and not (0.0 <= _mc <= 1.0):
            raise ValueError(f"--min-coverage: expected a fraction between 0 and 1, got {_mc}")
        _mr = getattr(args, 'model_refresh_audio_minutes', None)
        if _mr is not None and _mr < 0:
            raise ValueError(f"--model-refresh-audio-minutes: expected 0 (never) or a positive number of minutes, got {_mr}")
        # v1.9.5: Ensemble defaults for the passes the user left unset.
        apply_ensemble_pass_defaults(args)
        # S2/S9: balanced has no external segmenter any more (v1.9.2).
        validate_balanced_vad_options(args)
        # 1.10.0: a CrispASR pass needs a model it knows, Japanese audio and a speech
        # segmenter (CrispASR master plan 2.4; owner Q14, Q19).
        validate_crispasr_passes(args)
        # 1.10.3 (owner W750 A3): Kotoba-Whisper bilingual with Direct to English stops here.
        validate_direct_to_english_models(args)
        # 1.10.2 (owner W596 3): enhance for VAD only, the default for every speech enhancer.
        apply_enhance_for_vad_default(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    # --fail-on suspect also stops a file whose audio track is damaged before
    # transcription (owner, 2026-10-05: one switch for "suspect"). Damaged audio
    # is known before the work starts, so the failure is declared then. The
    # setting reaches every run path through the environment, the ensemble's
    # worker processes included (they inherit it at start).
    if "suspect" in parse_fail_on(getattr(args, 'fail_on', None)):
        from whisperjav.modules.audio_integrity import STOP_ENV
        os.environ[STOP_ENV] = "1"

    # 1.10.3 (owner W753 CL2, W754): the subtitle sanitization gate reaches every run path, the Ensemble's pass processes
    # included, through the environment, as above. Set always, so a value left in the shell cannot change a run.
    from whisperjav.modules.subs_sanitization_gate import ENV as SUBS_SANITIZATION_GATE_ENV
    os.environ[SUBS_SANITIZATION_GATE_ENV] = getattr(args, 'subs_sanitization_gate', None) or "strict"

    # Run environment checks if requested
    if args.check or args.check_verbose:
        run_preflight_checks(verbose=args.check_verbose)
        sys.exit(0)

    # Setup logging
    global logger
    log_level = "DEBUG" if args.debug else args.log_level
    logger = setup_logger("whisperjav", log_level, args.log_file)
    quiet_library_loggers(debug=log_level == "DEBUG")   # libraries' INFO lines only with --debug (owner W509)

    # The start of each run, by the install record (design 22.5, owner W234 D-A): silent, a notice
    # of where each part runs, or the one stop (an NVIDIA install whose GPU cannot be used now,
    # exit status 3). Nothing is asked. After the logger, so its lines reach --log-file.
    # --dump-params never transcribes.
    if not args.dump_params:
        start_of_run_check(device=args.device)

    if args.debug:
        logger.info("=" * 70)
        logger.info("DEBUG MODE ENABLED - Comprehensive diagnostic logging active")
        logger.info("=" * 70)

    # Enable crash tracing if requested
    if args.crash_trace:
        from whisperjav.utils.crash_tracer import get_tracer
        tracer = get_tracer()
        tracer.enable()
        logger.info("=" * 70)
        logger.info("CRASH TRACING ENABLED - Writing to crash_traces/")
        logger.info("=" * 70)

    print_banner()

    # --pipeline-config implies --pipeline decoupled
    if getattr(args, 'pipeline_config', None) and getattr(args, 'pipeline', None) is None:
        args.pipeline = "decoupled"

    # Validate --pipeline decoupled combinations
    if getattr(args, 'pipeline', None) == "decoupled":
        if getattr(args, 'ensemble', False):
            logger.error("--pipeline decoupled cannot be combined with --ensemble. "
                         "Use --pipeline decoupled for single-pass decoupled processing.")
            sys.exit(1)
        if getattr(args, 'async_processing', False):
            logger.error("--pipeline decoupled does not support --async-processing yet. "
                         "Use synchronous mode (the default).")
            sys.exit(1)

    # 1.10.2 (known fault K1 of 1.10.1): the async route runs only the balanced, fast, faster and fidelity pipelines.
    # transformers and qwen have no legacy config for it (resolved_config is None) and it would hand them to the
    # fidelity pipeline, so the run stopped with an error. The GUI never sends the flag for these modes.
    if (getattr(args, 'async_processing', False) and args.mode in ("transformers", "qwen")
            and getattr(args, 'pipeline', None) != "decoupled" and not getattr(args, 'ensemble', False)):
        logger.error(f"--async-processing works only with --mode balanced, fast, faster or fidelity. "
                     f"Leave it out for --mode {args.mode}.")
        sys.exit(1)

    # Skip input validation if --dump-params is used (diagnostic mode)
    if not args.input and not args.dump_params:
        logger.error("No input files specified. Use -h for help.")
        sys.exit(1)
    
    # Configuration management
    config_path = Path(args.config) if args.config else None
    
    # Update UI preferences if verbosity override provided
    if args.verbosity:
        quick_update_ui_preference('console_verbosity', args.verbosity, config_path)
    
    # V3.0 Configuration resolution (Component-based)
    # Use --task if provided, otherwise determine from subs-language
    if hasattr(args, 'task') and args.task:
        task = args.task
        logger.debug(f"Task set from --task argument: '{task}'")
    else:
        task = 'translate' if args.subs_language == 'direct-to-english' else 'transcribe'
        logger.debug(f"Task derived from --subs-language='{args.subs_language}' -> task='{task}'")

    # Log task determination for debugging translation issues
    if is_offline():
        logger.info("Offline mode: using downloaded Hugging Face models only; no requests to "
                    "huggingface.co (HF_HUB_OFFLINE=1). A model that was never downloaded will fail at once.")
    elif getattr(args, 'offline', False):
        logger.warning("--offline was parsed but offline mode is not active in this process; "
                       "the flag must appear on the command line as --offline.")
    logger.info(f"ASR task: {task}" + (" (translating to English)" if task == 'translate' else " (transcribing in source language)"))
    if task == 'translate':
        logger.info("Translation mode: Output subtitles will be in English")

    # Explicit warning if direct-to-english was requested but task is not translate
    if args.subs_language == 'direct-to-english' and task != 'translate':
        logger.warning(f"WARNING: --subs-language=direct-to-english was set but task='{task}' (expected 'translate'). "
                      "This may indicate a configuration issue.")

    # Map language name to Whisper language code
    language_code = LANGUAGE_CODE_MAP.get(args.language, 'ja')
    logger.info(f"Transcription language: {args.language} ({language_code})")

    try:
        # Check if two-pass ensemble mode
        if args.ensemble:
            logger.info("Two-pass ensemble mode enabled")

            # BYOP XXL validation: --xxl-exe is required when either pass is xxl
            # (1.10.0, item 5: xxl as pass 1 too). Text E1, approved by the owner as drafted (W275).
            xxl_passes = [n for n in ("1", "2") if getattr(args, f"pass{n}_pipeline", None) == 'xxl']
            if xxl_passes:
                xxl_exe = getattr(args, 'xxl_exe', None)
                if not xxl_exe:
                    logger.error(
                        "--xxl-exe is required when --pass%s-pipeline is xxl. "
                        "Provide the path to your faster-whisper-xxl executable.", xxl_passes[0]
                    )
                    sys.exit(1)
                xxl_path = Path(xxl_exe)
                if not xxl_path.is_file():
                    logger.error(
                        "--xxl-exe path does not exist or is not a file: %s", xxl_exe
                    )
                    sys.exit(1)
                logger.info("BYOP XXL: exe=%s", xxl_exe)

            # Config will be handled by EnsembleOrchestrator
            resolved_config = None  # Not used in ensemble mode
        # Check if component-based ensemble mode (--asr provided)
        elif args.asr:
            # Ensemble mode: use ensemble resolver
            logger.info(f"Ensemble mode: ASR={args.asr}, VAD={args.vad or 'none'}")

            # Parse features
            features = []
            if args.features:
                features = [f.strip() for f in args.features.split(',') if f.strip()]

            # Parse overrides
            overrides = None
            if args.overrides:
                import json
                try:
                    overrides = json.loads(args.overrides)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --overrides: {e}")
                    sys.exit(1)

            # Resolve using ensemble resolver (returns legacy-compatible structure)
            resolved_config = resolve_ensemble_config(
                asr=args.asr,
                vad=args.vad or 'none',
                task=task,
                features=features,
                overrides=overrides,
                device=args.device,
                compute_type=args.compute_type,
            )

        elif getattr(args, 'pipeline', None) == "decoupled":
            # Decoupled pipeline: uses dedicated component args, not legacy config
            resolved_config = None
            logger.debug("Decoupled pipeline mode: skipping legacy config resolution (uses --generator/--framer/--aligner/--cleaner args)")

        elif args.mode == "transformers":
            # Transformers mode: uses dedicated --hf-* arguments, not legacy config
            # No config resolution needed - pipeline receives args directly
            resolved_config = None
            logger.debug("Transformers mode: skipping legacy config resolution (uses --hf-* args)")

        elif args.mode == "qwen":
            # Qwen mode: uses dedicated --qwen-* arguments, not legacy config
            # No config resolution needed - pipeline receives args directly
            resolved_config = None
            logger.debug("Qwen mode: skipping legacy config resolution (uses --qwen-* args)")

        else:
            # Legacy mode: use pipeline resolver.
            #
            # v1.9.2: the scene detector is resolved BEFORE the config, because the
            # resolved parameter NAMES depend on which backend will run (semantic reads
            # min_duration / max_duration; auditok and silero read the _s spellings).
            # `--scene-detection-method` keeps default=None so an explicit choice stays
            # distinguishable from the default, which the clustering-threshold warning
            # below relies on.
            _scene_method = getattr(args, 'scene_detection_method', None) or DEFAULT_SCENE_DETECTOR
            resolved_config = resolve_legacy_pipeline(
                pipeline_name=args.mode,
                sensitivity=args.sensitivity,
                task=task,
                device=args.device,
                compute_type=args.compute_type,
                scene_method=_scene_method,
            )
            if not getattr(args, 'scene_detection_method', None):
                logger.debug(
                    "No --scene-detection-method passed; --mode %s uses %s",
                    args.mode, _scene_method,
                )

        # Record the effective method in the resolved config so the pipelines pick it up
        # via features["scene_detection"]["method"] (#269) — the factory would otherwise
        # fall back to auditok. Only for pipelines that actually detect scenes: `faster`
        # declares no scene feature and must not gain one.
        _effective_scene_method = (
            getattr(args, 'scene_detection_method', None) or DEFAULT_SCENE_DETECTOR
        )
        if resolved_config and resolved_config.get("features", {}).get("scene_detection") is not None:
            if getattr(args, 'scene_detection_method', None):
                logger.info(f"Using scene detection method: {args.scene_detection_method}")
            resolved_config["features"]["scene_detection"]["method"] = _effective_scene_method

        # v1.9.2 (CFF2): semantic clustering threshold. Reaches every legacy
        # pipeline through features["scene_detection"] -> SceneDetectorFactory
        # kwargs; the auditok/silero backends accept and ignore the key.
        _cluster_thr = getattr(args, 'scene_clustering_threshold', None)
        if _cluster_thr is not None and resolved_config and "features" in resolved_config:
            scene_cfg = resolved_config["features"].get("scene_detection")
            if scene_cfg is None:
                scene_cfg = {}
                resolved_config["features"]["scene_detection"] = scene_cfg
            scene_cfg["clustering_threshold"] = float(_cluster_thr)
            _effective_method = scene_cfg.get("method") or "auditok"
            if _effective_method != "semantic":
                logger.warning(
                    "--scene-clustering-threshold only affects the semantic scene "
                    "detector; the effective method here is '%s'. Add "
                    "--scene-detection-method semantic.", _effective_method,
                )
            else:
                logger.info(f"Semantic scene clustering threshold: {_cluster_thr}")

    except Exception as e:
        logger.error(f"Failed to resolve configuration: {e}")
        sys.exit(1)

    if args.ensemble:
        logger.debug(f"Resolved configuration for ensemble mode, task='{task}'")
    else:
        logger.debug(f"Resolved configuration for pipeline='{args.mode}', sensitivity='{args.sensitivity}', task='{task}'")
    
    # Apply model override if specified via CLI (not for ensemble mode)
    if args.model and resolved_config is not None:
        logger.info(f"Overriding model with CLI argument: {args.model}")
        # Determine device and compute_type for model override
        # Priority: CLI args > the device the resolver chose for this mode > auto-detection. 1.10.2 (still-open
        # item 7): the resolver's device applies its CTranslate2 rule for balanced, fast and faster ("cuda" only
        # when CTranslate2 itself sees a CUDA device, resolver_v3.py); PyTorch's device alone sent a run with
        # --model to "cuda" on a PyTorch whose GPU CTranslate2 cannot use (Own PyTorch, ROCm).
        if args.device and args.device != "auto":
            override_device = args.device
        else:
            override_device = (resolved_config.get("model") or {}).get("device") or get_best_device()
        override_compute_type = args.compute_type if args.compute_type and args.compute_type != "auto" else "auto"
        # Create a model configuration for the CLI-specified model
        override_model_config = {
            "provider": "openai_whisper",  # Default provider
            "model_name": args.model,
            "device": override_device,
            "compute_type": override_compute_type,
            "supported_tasks": ["transcribe", "translate"]
        }
        resolved_config["model"] = override_model_config
        logger.debug(f"Model override applied: {args.model} (device={override_device}, compute_type={override_compute_type})")

    # Apply language override to decoder params (not for ensemble mode)
    if resolved_config is not None and "params" in resolved_config and "decoder" in resolved_config["params"]:
        resolved_config["params"]["decoder"]["language"] = language_code
        logger.debug(f"Language override applied to decoder params: {language_code}")

    # Apply --speech-segmenter (explicit override, or v1.8.13 default).
    #
    # v1.8.13 ships a SCOPED default flip. Whisperseg becomes the default only on
    # paths that correctly route segmenter grouping params (chunk_threshold_s,
    # max_group_duration_s, etc.) to non-Silero backends. Simple --mode balanced
    # and --mode fidelity go through FasterWhisperProASR / WhisperProASR whose
    # CONSTRUCTOR FIREWALL strips those params for non-Silero backends, causing
    # whisperseg to fall back to its 29s default max_group_duration_s and trigger
    # a Whisper repetition pathology on JAV moaning content (catastrophic empty
    # output — see F4/F6 acceptance tests). Fix is tracked for v1.9.0 (split
    # SileroVADOptions, introduce SegmenterGroupingOptions, eliminate firewall).
    # Until then, simple modes default to silero-v3.1 (the v1.8.12 default,
    # known-good baseline). Users who want whisperseg in v1.8.13 use --ensemble.
    def _path_safe_for_whisperseg_default(_args):
        """Paths with explicit segmenter-param routing for non-Silero backends."""
        if getattr(_args, 'ensemble', False):
            return True  # pass_worker.py:1404-1418 routes correctly
        if getattr(_args, 'pipeline', None) == 'decoupled':
            return True  # DecoupledPipeline kwargs path
        if getattr(_args, 'mode', None) == 'qwen':
            return True  # QwenPipeline explicit forwarding (v1.8.12 fix)
        return False

    speech_segmenter = getattr(args, 'speech_segmenter', None)
    if speech_segmenter is None and resolved_config is not None:
        if getattr(args, 'mode', None) == "balanced":
            # Balanced defaults to faster-whisper's built-in VAD (v1.9.0 throughput
            # retune: one transcribe(vad_filter=True) call per scene). A v1.9.2
            # development build defaulted to FireRedVAD; the owner reversed that
            # (2026-09-05, N3). An explicit --speech-segmenter picks a WhisperJAV
            # segmenter; firered-vad and ten then honour --sensitivity here.
            speech_segmenter = BALANCED_DEFAULT_SEGMENTER
            logger.debug("No --speech-segmenter passed; --mode balanced uses %s (built-in VAD)", speech_segmenter)
        elif getattr(args, 'mode', None) == "fidelity":
            # Owner, 2026-09-12: Fidelity's default speech segmenter is FireRedVAD.
            # It survives the routing guard below via SINGLE_PASS_EXTERNAL_OK, and
            # its per-sensitivity YAML preset is resolved further down, so the
            # grouping params reach the segmenter. Same default as an --ensemble
            # fidelity pass and as the GUI Ensemble tab.
            speech_segmenter = FIDELITY_DEFAULT_SEGMENTER
            logger.debug(
                "No --speech-segmenter passed; --mode fidelity uses %s",
                speech_segmenter,
            )
        elif _path_safe_for_whisperseg_default(args):
            speech_segmenter = "whisperseg"
            logger.debug("No --speech-segmenter passed; using v1.8.13 default: whisperseg")
        else:
            speech_segmenter = "silero-v3.1"
            logger.debug(
                "No --speech-segmenter passed; --mode %s uses silero-v3.1 "
                "(v1.8.12 default — non-Silero routing for simple modes is a v1.9.0 fix). "
                "Use --ensemble to enable whisperseg.",
                getattr(args, 'mode', None)
            )

    # v1.9.2: 'faster-whisper' (the recognizer's built-in VAD) is no longer a
    # --speech-segmenter choice. It reaches this variable only as the balanced
    # default set just above, so the v1.9.0 "wrong mode" downgrade that used to sit
    # here can no longer fire and was removed rather than left as dead code.

    # Guard: explicit non-Silero choice on a path with the routing bug -> downgrade with warning.
    #
    # v1.9.2 removed the firered-vad / ten exemption that used to sit here. It only
    # ever applied to `--mode balanced`, and balanced no longer accepts
    # --speech-segmenter at all (validate_balanced_vad_options rejects it at parse
    # time), so the exemption became unreachable. Fidelity and the other single-pass
    # modes keep the downgrade unchanged.
    if speech_segmenter is not None and resolved_config is not None:
        if (not _path_safe_for_whisperseg_default(args)
                and speech_segmenter != "none"
                and speech_segmenter != "faster-whisper"
                and speech_segmenter not in SINGLE_PASS_EXTERNAL_OK.get(
                    getattr(args, 'mode', None), frozenset())
                and not speech_segmenter.startswith("silero")):
            # Wording approved by the owner, 2026-10-06 (WP-004 follow-up).
            logger.warning(
                "Speech segmenter '%s' is not available on single-pass --mode %s; "
                "using silero-v3.1 instead. On --mode fidelity use firered-vad (the "
                "default), ten, whisperseg, whisper-vad or a Silero build; every "
                "segmenter works with --ensemble.",
                speech_segmenter, getattr(args, 'mode', None)
            )
            speech_segmenter = "silero-v3.1"

    if speech_segmenter is not None and resolved_config is not None:
        if "params" not in resolved_config:
            resolved_config["params"] = {}
        if "speech_segmenter" not in resolved_config["params"]:
            resolved_config["params"]["speech_segmenter"] = {}
        resolved_config["params"]["speech_segmenter"]["backend"] = speech_segmenter
        if speech_segmenter == "faster-whisper":
            # Balanced has no speech segmenter to announce (owner S2/S9). Saying
            # "Speech segmenter set to: faster-whisper" contradicts what the user was
            # just told. The one line naming the VAD and its threshold is printed below.
            logger.debug("Speech detection: Internal FW Silero VAD")
        else:
            logger.info(f"Speech segmenter set to: {speech_segmenter}")
        # Note: Speech Segmenter factory handles "none" backend internally

        # v1.9.2: resolve the backend's per-sensitivity YAML preset on the
        # single-pass path too (the ensemble path always did, via
        # pass_worker._apply_gui_overrides). Silero backends keep their Pydantic
        # VAD component; native/none have nothing to resolve. Runs BEFORE the
        # Test-D grouping overlay and the explicit CLI overrides, which win.
        if (speech_segmenter not in ("none", "faster-whisper")
                and not speech_segmenter.startswith("silero")):
            _preset = resolve_segmenter_sensitivity(
                speech_segmenter, getattr(args, 'sensitivity', 'balanced')
            )
            for _k, _v in _preset.items():
                resolved_config["params"]["speech_segmenter"].setdefault(_k, _v)
            logger.debug(
                "Speech segmenter '%s': %d sensitivity-preset params resolved (%s)",
                speech_segmenter, len(_preset), getattr(args, 'sensitivity', 'balanced'),
            )

        # v1.9.0: apply the SHARED balanced VAD defaults — native faster_whisper_vad
        # preset (scale-correct for faster-whisper's bundled Silero), or the Test-D
        # fine-grained grouping for an external segmenter on balanced. Shared with
        # the ensemble path (pass_worker._apply_gui_overrides) so the two cannot
        # drift. Explicit CLI overrides below (--vad-threshold / --speech-pad-ms /
        # --max-group-duration / --chunk-threshold) run after and win.
        apply_balanced_vad_defaults(
            resolved_config,
            sensitivity=getattr(args, 'sensitivity', 'balanced'),
            is_balanced=(getattr(args, 'mode', None) == "balanced"),
        )

    # Apply CLI quality knobs (--initial-prompt, --vad-threshold, --condition-on-previous-text)
    if resolved_config is not None:
        if "params" not in resolved_config:
            resolved_config["params"] = {}

        initial_prompt = getattr(args, 'initial_prompt', None)
        if initial_prompt is not None:
            if "provider" not in resolved_config["params"]:
                resolved_config["params"]["provider"] = {}
            resolved_config["params"]["provider"]["initial_prompt"] = initial_prompt
            logger.info(f"Initial prompt set via CLI: {initial_prompt[:50]}{'...' if len(initial_prompt) > 50 else ''}")

        # v1.9.2 (S6-S8): which Silero build the built-in VAD runs. The
        # faster_whisper_vad preset already carries a version (default 3.1) via
        # apply_balanced_vad_defaults above; an explicit --vad-version wins.
        # FasterWhisperProASR reads params["vad"]["version"] and installs the adapter.
        vad_version = getattr(args, 'vad_version', None)
        if vad_version is not None:
            resolved_config["params"].setdefault("vad", {})["version"] = vad_version
            logger.debug("VAD version set via CLI: Silero v%s", vad_version)

        vad_threshold = getattr(args, 'vad_threshold', None)
        if vad_threshold is not None:
            if not 0.0 <= vad_threshold <= 1.0:
                logger.warning(f"--vad-threshold {vad_threshold} outside [0.0, 1.0] range, clamping")
                vad_threshold = max(0.0, min(1.0, vad_threshold))
            # Route to vad params (where ASR modules read threshold)
            if "vad" not in resolved_config["params"]:
                resolved_config["params"]["vad"] = {}
            resolved_config["params"]["vad"]["threshold"] = vad_threshold
            # Also route to speech_segmenter config (merged in ASR init)
            if "speech_segmenter" not in resolved_config["params"]:
                resolved_config["params"]["speech_segmenter"] = {}
            resolved_config["params"]["speech_segmenter"]["threshold"] = vad_threshold
            # 1.10.2 (owner W602 4): Sortformer and pyannote take no threshold.
            from whisperjav.config.segmenter_presets import vad_threshold_unused_line
            _unused = vad_threshold_unused_line(
                resolved_config["params"]["speech_segmenter"].get("backend"), "--vad-threshold")
            if _unused:
                logger.warning(_unused)
            else:
                logger.info(f"VAD threshold set via CLI: {vad_threshold}")

        speech_pad_ms = getattr(args, 'speech_pad_ms', None)
        if speech_pad_ms is not None:
            speech_pad_ms = max(0, speech_pad_ms)
            if "vad" not in resolved_config["params"]:
                resolved_config["params"]["vad"] = {}
            resolved_config["params"]["vad"]["speech_pad_ms"] = speech_pad_ms
            if "speech_segmenter" not in resolved_config["params"]:
                resolved_config["params"]["speech_segmenter"] = {}
            resolved_config["params"]["speech_segmenter"]["speech_pad_ms"] = speech_pad_ms
            # Not every segmenter has a speech_pad_ms. The factory drops the ones that
            # do not at DEBUG level, so confirming it unconditionally told the user a
            # setting had been applied when it had not. Live since 2026-09-12, when
            # fidelity's default became firered-vad, which pads with start_pad_ms /
            # end_pad_ms instead.
            _seg_backend = (resolved_config["params"].get("speech_segmenter") or {}).get("backend")
            if segmenter_accepts(_seg_backend, "speech_pad_ms"):
                logger.info(f"Speech pad set via CLI: {speech_pad_ms}ms")
            else:
                logger.warning(
                    "--speech-pad-ms %dms is ignored: the '%s' speech segmenter has no "
                    "speech-pad setting. It pads the start and end of each segment "
                    "separately, and this run keeps the values --sensitivity chose.",
                    speech_pad_ms, _seg_backend,
                )

        # Group-sizing knobs for external segmenters (silero/nemo/etc). These
        # control the encoder-pass count: each <=30s GROUP is one transcribe()
        # call. Routed into both params["vad"] and speech_segmenter config so the
        # segmenter's _group_segments() picks them up via merged_segmenter_config.
        max_group_duration = getattr(args, 'max_group_duration', None)
        if max_group_duration is not None:
            max_group_duration = max(1.0, float(max_group_duration))
            if "vad" not in resolved_config["params"]:
                resolved_config["params"]["vad"] = {}
            resolved_config["params"]["vad"]["max_group_duration_s"] = max_group_duration
            if "speech_segmenter" not in resolved_config["params"]:
                resolved_config["params"]["speech_segmenter"] = {}
            resolved_config["params"]["speech_segmenter"]["max_group_duration_s"] = max_group_duration
            logger.info(f"Max group duration set via CLI: {max_group_duration}s")

        chunk_threshold = getattr(args, 'chunk_threshold', None)
        if chunk_threshold is not None:
            chunk_threshold = max(0.0, float(chunk_threshold))
            if "vad" not in resolved_config["params"]:
                resolved_config["params"]["vad"] = {}
            resolved_config["params"]["vad"]["chunk_threshold_s"] = chunk_threshold
            if "speech_segmenter" not in resolved_config["params"]:
                resolved_config["params"]["speech_segmenter"] = {}
            resolved_config["params"]["speech_segmenter"]["chunk_threshold_s"] = chunk_threshold
            logger.info(f"Chunk threshold set via CLI: {chunk_threshold}s")

        condition_on_prev = getattr(args, 'condition_on_previous_text', None)
        if condition_on_prev is not None:
            condition_bool = condition_on_prev.lower() == "true"
            if "decoder" not in resolved_config["params"]:
                resolved_config["params"]["decoder"] = {}
            resolved_config["params"]["decoder"]["condition_on_previous_text"] = condition_bool
            logger.info(f"Condition on previous text set via CLI: {condition_bool}")

        # C11 (owner): ONE INFO line naming the VAD that will run, printed once per run.
        # Here rather than in the recognizer because the recognizer is rebuilt on every
        # model refresh (a fresh worker process every 20 min of scene audio by default),
        # which would repeat the line ~6 times on a feature-length film. The recognizer
        # logs what it actually loaded at DEBUG, and WARNS if that is not this version.
        # Last, so it reports the values after every override above.
        if (resolved_config["params"].get("speech_segmenter") or {}).get("backend") == "faster-whisper":
            _v = resolved_config["params"].get("vad") or {}
            _thr = _v.get("threshold")
            logger.info(
                "VAD: Silero v%s, threshold %s",
                _v.get("version", DEFAULT_VAD_VERSION),
                f"{_thr:.2f}" if isinstance(_thr, (int, float)) else "default",
            )

    # Handle --dump-params: dump resolved config to JSON and exit
    if args.dump_params:
        import json
        import copy

        # v1.8.13 (#312): Mirror the WhisperProASR firewall
        # (whisper_pro_asr.py:71-77) in the dump output. The legacy resolver
        # always emits silero VAD presets because LEGACY_PIPELINES hardcodes
        # vad="silero". At runtime, those silero params get cleared by the
        # firewall when a non-silero segmenter is selected — so the dump
        # was historically misleading (showed silero values for ten/whisperseg/
        # silero-v6.2 backends). Apply the same firewall here so users see
        # the runtime-effective config.
        dump_resolved = copy.deepcopy(resolved_config) if resolved_config else None
        if dump_resolved is not None and isinstance(dump_resolved, dict):
            params = dump_resolved.get("params") or {}
            ss = params.get("speech_segmenter") or {}
            backend = ss.get("backend") or "silero-v3.1"  # firewall default
            # faster-whisper native VAD keeps its vad_params (they ARE its
            # VadOptions); only the external non-silero segmenters get cleared.
            if backend and not backend.startswith("silero") and backend != "faster-whisper":
                cleared_vad = params.pop("vad", None)
                params["_dump_note"] = (
                    f"Resolver-produced silero vad_params cleared for non-silero "
                    f"backend '{backend}' to mirror the runtime firewall "
                    f"(whisper_pro_asr.py). Actual runtime VAD settings come from "
                    f"the {backend} YAML preset at sensitivity='{args.sensitivity}'."
                )
                if cleared_vad:
                    params["_dump_cleared_vad"] = cleared_vad
                dump_resolved["params"] = params

        dump_data = {
            "mode": args.mode,
            "pipeline": getattr(args, 'pipeline', None),
            "sensitivity": args.sensitivity,
            "subs_language": args.subs_language,
            "language_code": language_code,
            "resolved_config": dump_resolved,
            "offline_mode": is_offline(),
            "hf_endpoint": hf_endpoint(),
            # True only if HF_ENDPOINT was set BEFORE huggingface_hub was imported,
            # which is the only way it takes effect.
            "hub_constant_endpoint": (
                getattr(sys.modules["huggingface_hub"].constants, "ENDPOINT", "")
                if "huggingface_hub" in sys.modules else ""
            ),
            # True only if HF_HUB_OFFLINE was set BEFORE huggingface_hub was imported
            "hub_constant_offline": bool(
                "huggingface_hub" in sys.modules
                and getattr(sys.modules["huggingface_hub"].constants, "HF_HUB_OFFLINE", False)
            ),
            "cli_args": {
                "offline": bool(getattr(args, "offline", False)),
                "model": args.model,
                "ensemble": args.ensemble,
                "asr": getattr(args, 'asr', None),
                "vad": getattr(args, 'vad', None),
                "speech_segmenter": getattr(args, 'speech_segmenter', None),
                "scene_clustering_threshold": getattr(args, 'scene_clustering_threshold', None),
                "qwen_scene_clustering_threshold": getattr(args, 'qwen_scene_clustering_threshold', None),
                "model_refresh_audio_minutes": getattr(args, 'model_refresh_audio_minutes', None),
                "transformers_two_pass": getattr(args, 'transformers_two_pass', False),
            }
        }
        # 1.10.2 (owner W626 1): --mode qwen's timing as the pipeline will run it (the timestamp mode, the aligner
        # backend and aligner, the timing model), from the one place; these files are downloaded at the start check.
        for _n, _label, _files in chronosjav_runs(args):
            if _n is None:
                dump_data["chronosjav_effective"] = _files.as_dict()
        # Add decoupled pipeline component info when applicable
        if getattr(args, 'pipeline', None) == "decoupled":
            dump_data["decoupled_components"] = {
                "pipeline_config": getattr(args, 'pipeline_config', None),
                "generator": getattr(args, 'generator', None),
                "framer": getattr(args, 'framer', None),
                "cleaner": getattr(args, 'cleaner', None),
                "aligner": getattr(args, 'aligner', None),
                "timestamp_mode": getattr(args, 'timestamp_mode', None),
                "context": getattr(args, 'context', None),
                "context_file": getattr(args, 'context_file', None),
            }
        # v1.8.14 (#312): Add ensemble pass1/pass2 component info when --ensemble.
        # Without this, dump_params produced near-empty output in ensemble mode
        # (resolved_config is set to None at line 1717 because EnsembleOrchestrator
        # owns config resolution). The legacy resolver path doesn't run, so the
        # v1.8.13 #312 fix above (firewall mirroring) had nothing to populate.
        # Mirror the pass1_config / pass2_config dicts built below at lines
        # ~2116-2157 so users see exactly what each pass will receive.
        if args.ensemble:
            ensemble_dump = {
                "merge_strategy": args.merge_strategy,
                "ensemble_serial": getattr(args, 'ensemble_serial', True),
                "pass1": {
                    "pipeline": args.pass1_pipeline,
                    "sensitivity": args.pass1_sensitivity,
                    "scene_detector": args.pass1_scene_detector,
                    "speech_segmenter": args.pass1_speech_segmenter,
                    "vad_version": getattr(args, 'pass1_vad_version', None),
                    "speech_enhancer": args.pass1_speech_enhancer,
                    "enhance_for_vad": (
                        getattr(args, 'pass1_enhance_for_vad', False)
                        or getattr(args, 'enhance_for_vad', False)
                    ),
                    "model": args.pass1_model,
                    "word_timestamps": getattr(args, 'pass1_word_timestamps', None),
                    "vad_threshold": args.pass1_vad_threshold,
                    "speech_pad_ms": args.pass1_speech_pad_ms,
                    "params_provided": bool(
                        getattr(args, 'pass1_params', None)
                        or getattr(args, 'pass1_overrides', None)
                    ),
                    "hf_params_provided": bool(getattr(args, 'pass1_hf_params', None)),
                    "qwen_params_provided": bool(getattr(args, 'pass1_qwen_params', None)),
                    "language": language_code,
                    "device": args.device,
                    "compute_type": args.compute_type,
                    "xxl_exe": getattr(args, 'xxl_exe', None),
                },
                "pass2": None,
            }
            if getattr(args, 'pass2_pipeline', None):
                ensemble_dump["pass2"] = {
                    "pipeline": args.pass2_pipeline,
                    "sensitivity": args.pass2_sensitivity,
                    "scene_detector": args.pass2_scene_detector,
                    "speech_segmenter": args.pass2_speech_segmenter,
                    "vad_version": getattr(args, 'pass2_vad_version', None),
                    "speech_enhancer": args.pass2_speech_enhancer,
                    "enhance_for_vad": (
                        getattr(args, 'pass2_enhance_for_vad', False)
                        or getattr(args, 'enhance_for_vad', False)
                    ),
                    "model": args.pass2_model,
                    "word_timestamps": getattr(args, 'pass2_word_timestamps', None),
                    "vad_threshold": args.pass2_vad_threshold,
                    "speech_pad_ms": args.pass2_speech_pad_ms,
                    "params_provided": bool(
                        getattr(args, 'pass2_params', None)
                        or getattr(args, 'pass2_overrides', None)
                    ),
                    "hf_params_provided": bool(getattr(args, 'pass2_hf_params', None)),
                    "qwen_params_provided": bool(getattr(args, 'pass2_qwen_params', None)),
                    "language": language_code,
                    "device": args.device,
                    "compute_type": args.compute_type,
                    "xxl_exe": getattr(args, 'xxl_exe', None),
                }
            # Apply the same conditional_sensitivity_cap that runs at runtime
            # so the dump shows what pass 2 will ACTUALLY use, not what was
            # requested. Single source of truth: whisperjav/ensemble/safety_caps.py
            try:
                from whisperjav.ensemble.safety_caps import apply_ensemble_safety_caps
                # Build minimal config dicts for the cap function
                p1_for_cap = dict(ensemble_dump["pass1"])
                p2_for_cap = dict(ensemble_dump["pass2"]) if ensemble_dump["pass2"] else None
                p1_capped, p2_capped = apply_ensemble_safety_caps(
                    p1_for_cap, p2_for_cap, logger=logger
                )
                # Surface any cap-driven sensitivity change in the dump
                if (p2_capped and ensemble_dump["pass2"]
                        and p2_capped.get("sensitivity") != ensemble_dump["pass2"].get("sensitivity")):
                    ensemble_dump["_safety_cap_applied"] = {
                        "pass2_sensitivity_requested": ensemble_dump["pass2"]["sensitivity"],
                        "pass2_sensitivity_effective": p2_capped["sensitivity"],
                        "rule": "conditional_sensitivity_cap",
                    }
                    ensemble_dump["pass2"]["sensitivity"] = p2_capped["sensitivity"]
            except Exception as cap_err:
                # Don't let cap surfacing fail the dump; record the error
                ensemble_dump["_safety_cap_error"] = str(cap_err)
            # A CrispASR pass resolves its values in the pass worker and the pipeline (model, speech
            # segmenter settings as the fidelity or the qwen pipeline resolves them, W199 DIR1, W202);
            # show what the run will use beside the values as typed, which keep their usual keys.
            # The device is decided in the pass (it needs the GPU): --device is shown as given.
            for _key in ("pass1", "pass2"):
                _p = ensemble_dump.get(_key)
                if not _p or _p.get("pipeline") not in CRISPASR_PIPELINES:
                    continue
                try:
                    _model = crispasr_model_for(_p["pipeline"], _p.get("model")).name
                except ValueError as _refused:
                    _model = f"(refused: {_refused})"
                _segmenter = effective_segmenter_for_pass(_p["pipeline"], _p.get("speech_segmenter"))
                _sensitivity = _p.get("sensitivity") or CRISPASR_DEFAULT_SENSITIVITY[_p["pipeline"]]
                # The pass's Customize values (--passN-params), as the pipeline applies them on top (1.10.1).
                try:
                    _pass_params = json.loads(getattr(args, f"{_key}_params", None) or "{}")
                except ValueError:
                    _pass_params = {}
                if not isinstance(_pass_params, dict):
                    _pass_params = {}
                _seg_settings = crispasr_segmenter_settings(
                    _p["pipeline"], _segmenter, _sensitivity, vad_threshold=_p.get("vad_threshold"),
                    speech_pad_ms=_p.get("speech_pad_ms")).as_dict()
                _seg_settings.update({k: v for k, v in _pass_params.items() if k in SEGMENTER_PARAM_KEYS})
                _p["crispasr_effective"] = {
                    "model": _model,
                    "speech_segmenter": _segmenter,
                    "sensitivity": _sensitivity,
                    # --passN-vad-threshold and --passN-speech-pad-ms are used (W208); the Customize Segmenter
                    # values from --passN-params on top.
                    "speech_segmenter_settings": _seg_settings,
                    "device": _p.get("device"),
                    # design 22.9.1 (T17): the scene detector and speech enhancer the pass runs with.
                    "scene_detector": _p.get("scene_detector") or crispasr_scene_detector_for(_p["pipeline"]),
                    "speech_enhancer": _p.get("speech_enhancer") or "none",
                    "enhance_for_vad": bool(_p.get("enhance_for_vad")),
                    # 1.10.1 (Part B; W411-W414): where the pass's subtitle times come from.
                    "word_timestamps": crispasr_word_timestamps_for(_p["pipeline"], _p.get("word_timestamps")),
                    "not_used": ["hf_params", "qwen_params", "compute_type"],
                }
                if _p["pipeline"] == "moss-crispasr":
                    # 1.10.1 (W428 I1 4): MOSS's settings and the instruction it is given (crispasr/moss_prompt.py),
                    # from --passN-params (checked before the dump by validate_crispasr_passes).
                    _moss = MossSettings.from_params(_pass_params)
                    _p["crispasr_effective"]["moss_settings"] = {**_moss.as_dict(), "instruction": _moss.prompt()}
                if _p["crispasr_effective"]["scene_detector"] == "rscn":
                    # R-SCN (owner W448-W452): the settings in force, the pipeline's preset with the rscn_ keys of
                    # --passN-params (checked before the dump by validate_crispasr_passes).
                    from whisperjav.modules.scene_detection_backends.rscn.settings import RSCNSettings
                    _p["crispasr_effective"]["rscn_settings"] = RSCNSettings.for_pipeline(
                        _p["pipeline"], _pass_params).as_dict()
            # 1.10.2 (owner W626 1): what a ChronosJAV pass's timing uses -- the timestamp mode, the aligner backend
            # and aligner, the timing model -- from the one place the pass worker and QwenPipeline use; these files
            # are downloaded at the start-of-run check. Not for the dormant Cohere-in-ChronosJAV (W626 2).
            for _n, _label, _files in chronosjav_runs(args):
                ensemble_dump[f"pass{_n}"]["chronosjav_effective"] = _files.as_dict()
            dump_data["ensemble_config"] = ensemble_dump
        try:
            with open(args.dump_params, 'w', encoding='utf-8') as f:
                json.dump(dump_data, f, indent=2, ensure_ascii=False, default=str)
            print(f"Parameters dumped to: {args.dump_params}")
            sys.exit(0)
        except Exception as e:
            logger.error(f"Failed to dump parameters: {e}")
            sys.exit(1)

    # Start-up check: a speech segmenter whose model is downloaded on first use is
    # fetched HERE, before any audio is read (owner, 2026-09-12). Reaching the
    # pipeline without it is not a graceful failure -- fidelity catches a segmenter
    # error per scene and carries on, so the user gets an empty subtitle file from a
    # run that exits 0. Everything above this point either exits (--check,
    # --dump-params) or does no work, so nothing is wasted when this stops the run.
    if args.ensemble:
        for _n in (1, 2):
            _pipe = getattr(args, f"pass{_n}_pipeline", None)
            if not _pipe:
                continue  # pass 2 is optional
            _seg = effective_segmenter_for_pass(
                _pipe, getattr(args, f"pass{_n}_speech_segmenter", None)
            )
            # The package first, then the model it downloads: a missing package
            # is a different problem with a different answer, and saying
            # "the model could not be fetched" for it would send the user the
            # wrong way (owner, 2026-09-17).
            ensure_segmenter_backend_available(_seg)
            ensure_segmenter_model_available(_seg)
            # 1.10.2 (owner W602 4): Sortformer and pyannote take no threshold; one line per pass that gives one.
            if getattr(args, f"pass{_n}_vad_threshold", None) is not None:
                from whisperjav.config.segmenter_presets import vad_threshold_unused_line
                _unused = vad_threshold_unused_line(_seg, f"--pass{_n}-vad-threshold")
                if _unused:
                    logger.warning("Pass %s: %s", _n, _unused)
        # CrispASR passes (route B design 4.2): CrispASR, the device and the models are made ready
        # here, models downloaded if missing, before any audio is read and before either pass starts. A
        # missing package, a processor without AVX2, --device cuda without an NVIDIA GPU, a missing file
        # under --offline or a failed download then costs nothing; checked only inside the pass, a
        # two-pass run would first run the other pass in full, for nothing.
        _crispasr_passes = [
            (_n, getattr(args, f"pass{_n}_pipeline"), getattr(args, f"pass{_n}_model", None))
            for _n in (1, 2)
            if getattr(args, f"pass{_n}_pipeline", None) in CRISPASR_PIPELINES
        ]
        # The aligner too (1.10.2, owner W622 item 5, W624 B): every pass that runs it -- one that asks for it
        # (--passN-word-timestamps aligner) and one whose pipeline runs it by default (Cohere-CrispASR,
        # Qwen3-ASR-CrispASR) -- has it downloaded here, so a failed download stops the run before any audio is read,
        # instead of the pass going on without it after its first file's ASR.
        _crispasr_aligners = {}
        for _n, _pipe, _model in _crispasr_passes:
            _aligner = crispasr_aligner_for(_pipe, getattr(args, f"pass{_n}_word_timestamps", None))
            if _aligner:
                _crispasr_aligners[_n] = _aligner
        if _crispasr_passes:
            ensure_crispasr_ready(_crispasr_passes, device=args.device, temp_dir=args.temp_dir,
                                  aligners=_crispasr_aligners)
    elif resolved_config:
        _seg_cfg = resolved_config.get("params", {}).get("speech_segmenter") or {}
        ensure_segmenter_backend_available(_seg_cfg.get("backend"))
        ensure_segmenter_model_available(
            _seg_cfg.get("backend"), model_dir=_seg_cfg.get("model_dir")
        )

    # Same rule for an audio clean-up that must not fail quietly (htdemucs). It is
    # checked here, before any audio is read, for the same reason: reaching the
    # pipeline without it would mean subtitles made from the untouched audio the
    # user asked to have cleaned up, from a run that exits 0.
    if args.ensemble:
        for _n in (1, 2):
            # Every pass, the GGUF (CrispASR) passes included: they run the pass's speech enhancer since
            # 1.10.0 (crispasr_pipeline.py _enhance). Before 1.10.2 they were skipped here, from the time they
            # ran none (owner W596 7).
            ensure_speech_enhancer_available(
                getattr(args, f"pass{_n}_speech_enhancer", None))
    else:
        ensure_speech_enhancer_available(getattr(args, "qwen_enhancer", None))
        if getattr(args, "mode", None) == "qwen":
            ensure_segmenter_backend_available(getattr(args, "qwen_segmenter", None))
            # 1.10.2: a model downloaded on first use (FireRedVAD; CrispASR's sortformer, pyannote) is fetched here.
            ensure_segmenter_model_available(getattr(args, "qwen_segmenter", None))

    # ChronosJAV's aligner and timing model (1.10.2, owner W624 C, W626): --mode qwen and every ChronosJAV Ensemble
    # pass have the files they use downloaded here, before any audio is read, so a failed download stops the run
    # instead of the pass going on without them after its first file's ASR. Which files: the one place the pass worker
    # and QwenPipeline use (config/chronosjav_timing.py). The dormant Cohere-in-ChronosJAV is not covered (W626 2).
    # Since W632 2 it first runs the checks the CrispASR aligner's and timing model's loads run, with each pass's device.
    _chronos = [(_n, label, files) for _n, label, files in chronosjav_runs(args) if files.uses_files]
    ensure_chronosjav_ready([(label, files) for _n, label, files in _chronos],
                            devices={label: chronosjav_device(args, _n) for _n, label, _f in _chronos})

    # Setup temp directory
    if args.temp_dir:
        temp_path = Path(args.temp_dir)
    else:
        temp_path = Path(tempfile.gettempdir()) / "whisperjav"
    temp_path.mkdir(parents=True, exist_ok=True)
    args.temp_dir = str(temp_path)
    logger.debug(f"Using temporary directory: {args.temp_dir}")

    # One run per working folder (1.10.2, owner W647 2). Two runs in one working folder delete and overwrite
    # each other's scene files, pass results and unfinished subtitles (utils/run_lock.py), so a run that finds
    # the folder held by another run stops here, before it extracts audio or writes any of those files. The
    # claim lasts as long as this process and is given up by the operating system when it ends, however it ends.
    try:
        claim_working_folder(args.temp_dir)
    except WorkingFolderInUse as _in_use:
        logger.error(str(_in_use))
        sys.exit(1)

    # Discover media files
    discovery = MediaDiscovery()
    media_files = discovery.discover(args.input)
    
    if not media_files:
        logger.error(f"No valid media files found in the specified paths: {', '.join(args.input)}")
        sys.exit(1)
    
    # Refuse a working folder that overlaps the user's videos or their output folder.
    # The working folder is emptied when a run ends, so sharing it puts their files in the
    # path of that cleanup. Checked here, after discovery, because only now do we know the
    # folders the media actually came from -- naming a FILE still reveals its folder.
    _temp_problems = temp_dir_conflicts(
        args.temp_dir,
        media_paths=[f['path'] for f in media_files],
        output_dir=args.output_dir,
    )
    if _temp_problems:
        logger.error("WhisperJAV has not started, because the working folder is not safe to use.")
        for _problem in _temp_problems:
            logger.error(f"  {_problem}")
        logger.error("Pick a different working folder with --temp-dir, or leave it out "
                     "and WhisperJAV will use your system's temporary folder.")
        sys.exit(1)

    # Two inputs that would write their subtitle file into the same folder under the same name (1.10.3, owner W808
    # D2, W810, W811): the first is kept, the others are left out, named here and in the run summary ("skipped").
    media_files, _left_out = same_subtitle_files(media_files, args.output_dir)
    if _left_out:
        for _line in left_out_lines(_left_out):
            logger.warning(_line)
    # The files this run takes up, for the interrupted-run line (main: "after N of M file(s)").
    _files_to_run = list(media_files)

    logger.info(f"Found {len(media_files)} "
                f"file{'' if len(media_files) == 1 else 's'} to process:")
    leftover_paths = []
    source_folders = set()
    for f in media_files:
        p = Path(f['path'])
        source_folders.add(p.parent)
        if looks_like_whisperjav_leftover(p):
            leftover_paths.append(p)
            logger.info(f"  - {f['path']}    [probably left over from an earlier run]")
        else:
            logger.info(f"  - {f['path']}")

    # One summary line after the listing. The recursion clause is only printed when a
    # folder was actually walked. Discovery expands each argument with glob(recursive=True)
    # and then walks any result that is a directory (media_discovery.py), so this is true
    # both for a folder given directly AND for a pattern the shell left unexpanded that
    # matched one -- checking only `is_dir()` on the raw argument would have missed the
    # second case and gone quiet about a search that did happen.
    def _walked_a_folder(argument: str) -> bool:
        try:
            if Path(argument).is_dir():
                return True
            return any(Path(hit).is_dir() for hit in glob.glob(argument, recursive=True))
        except (OSError, ValueError):
            return False

    gave_a_folder = any(_walked_a_folder(a) for a in args.input)
    _n_files = len(media_files)
    _n_folders = len(source_folders)
    summary = (f"From {_n_folders} folder{'' if _n_folders == 1 else 's'}")
    if gave_a_folder:
        summary += " (sub-folders were searched too)"
    logger.info(summary + ".")
    if leftover_paths:
        _n = len(leftover_paths)
        logger.info(
            f"{_n} of {'them' if _n > 1 else 'these'} look{'' if _n > 1 else 's'} like "
            f"{'files' if _n > 1 else 'a file'} WhisperJAV left behind on an earlier run. "
            f"{'They' if _n > 1 else 'It'} will still be processed. If you did not mean to "
            f"include {'them' if _n > 1 else 'it'}, take {'them' if _n > 1 else 'it'} out "
            f"of the folder and run again.")

    import datetime as _dt
    _run_started_at = _dt.datetime.now()
    if getattr(args, 'save_metadata', False) and not save_metadata_supported(args):
        logger.warning(SAVE_METADATA_UNSUPPORTED)
    # The run's outcomes, one per file, shared by every execution path so an
    # interrupted run still reports the files that finished. The files left out at intake are in it from the start
    # (1.10.3, owner W811 Q2, Q5: state "skipped", which never fails a run).
    outcomes: List[FileOutcome] = [skipped_outcome(str(_info['path']), left_out_reason(_earlier))
                                   for _info, _earlier in _left_out]

    # Create parameter tracer for ensemble mode (must be created before try block)
    tracer = create_tracer(args.trace_params) if args.ensemble else None
    if tracer and args.trace_params:
        logger.info(f"Parameter tracing enabled: {args.trace_params}")

    try:
        # Check if two-pass ensemble mode
        if args.ensemble:
            # Use EnsembleOrchestrator for two-pass processing
            from whisperjav.ensemble.orchestrator import EnsembleOrchestrator
            import json

            # Parse pass 1 full params (custom mode) or overrides (deprecated)
            pass1_params = None
            if args.pass1_params:
                try:
                    pass1_params = json.loads(args.pass1_params)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass1-params: {e}")
                    sys.exit(1)
            elif args.pass1_overrides:
                # Deprecated: use overrides
                try:
                    pass1_params = json.loads(args.pass1_overrides)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass1-overrides: {e}")
                    sys.exit(1)

            # Parse pass 2 full params or overrides
            pass2_params = None
            if args.pass2_params:
                try:
                    pass2_params = json.loads(args.pass2_params)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass2-params: {e}")
                    sys.exit(1)
            elif args.pass2_overrides:
                try:
                    pass2_params = json.loads(args.pass2_overrides)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass2-overrides: {e}")
                    sys.exit(1)

            # Parse HuggingFace Transformers params (for pipeline=transformers)
            pass1_hf_params = None
            if args.pass1_hf_params:
                try:
                    pass1_hf_params = json.loads(args.pass1_hf_params)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass1-hf-params: {e}")
                    sys.exit(1)

            pass2_hf_params = None
            if args.pass2_hf_params:
                try:
                    pass2_hf_params = json.loads(args.pass2_hf_params)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass2-hf-params: {e}")
                    sys.exit(1)

            # Parse Qwen3-ASR params (for pipeline=qwen)
            pass1_qwen_params = None
            if getattr(args, 'pass1_qwen_params', None):
                try:
                    pass1_qwen_params = json.loads(args.pass1_qwen_params)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass1-qwen-params: {e}")
                    sys.exit(1)

            pass2_qwen_params = None
            if getattr(args, 'pass2_qwen_params', None):
                try:
                    pass2_qwen_params = json.loads(args.pass2_qwen_params)
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON in --pass2-qwen-params: {e}")
                    sys.exit(1)

            # Build pass configurations
            # Full Configuration Snapshot approach:
            # - If params provided: use as full config (customized)
            # - If not: backend resolves from pipeline+sensitivity
            # - For transformers: use hf_params if provided
            pass1_config = {
                'pipeline': args.pass1_pipeline,
                'sensitivity': args.pass1_sensitivity,
                'scene_detector': args.pass1_scene_detector,
                'speech_segmenter': args.pass1_speech_segmenter,
                'vad_version': getattr(args, 'pass1_vad_version', None),
                'speech_enhancer': args.pass1_speech_enhancer,
                'enhance_for_vad': getattr(args, 'pass1_enhance_for_vad', False) or getattr(args, 'enhance_for_vad', False),
                'model': args.pass1_model,
                'word_timestamps': getattr(args, 'pass1_word_timestamps', None),  # CrispASR pipelines only
                'vad_threshold': args.pass1_vad_threshold,
                'speech_pad_ms': args.pass1_speech_pad_ms,
                'params': pass1_params,  # None = use defaults, object = custom
                'hf_params': pass1_hf_params,  # For transformers pipeline
                'qwen_params': pass1_qwen_params,  # For qwen pipeline
                'language': language_code,  # Source language code (e.g., 'en', 'ja')
                'device': args.device,  # Hardware override (None = auto-detect)
                'compute_type': args.compute_type,  # Compute type override (None = auto)
                # #394 per-scene telemetry, applied by the pass worker to
                # pipelines that record it (Balanced).
                'asr_telemetry': getattr(args, 'asr_telemetry', None),
                'asr_telemetry_enabled': not getattr(args, 'no_asr_telemetry', False),
                # BYOP XXL fields (only used when pipeline='xxl'; xxl as pass 1 since
                # 1.10.0, item 5) -- as pass 2's below.
                'xxl_exe': getattr(args, 'xxl_exe', None),
                'xxl_args': _get_xxl_extra_args_from_config(),
            }

            pass2_config = None
            if args.pass2_pipeline:
                pass2_config = {
                    'pipeline': args.pass2_pipeline,
                    'sensitivity': args.pass2_sensitivity,
                    'scene_detector': args.pass2_scene_detector,
                    'speech_segmenter': args.pass2_speech_segmenter,
                    'vad_version': getattr(args, 'pass2_vad_version', None),
                    'speech_enhancer': args.pass2_speech_enhancer,
                    'enhance_for_vad': getattr(args, 'pass2_enhance_for_vad', False) or getattr(args, 'enhance_for_vad', False),
                    'model': args.pass2_model,
                    'word_timestamps': getattr(args, 'pass2_word_timestamps', None),  # CrispASR pipelines only
                    'vad_threshold': args.pass2_vad_threshold,
                    'speech_pad_ms': args.pass2_speech_pad_ms,
                    'params': pass2_params,
                    'hf_params': pass2_hf_params,  # For transformers pipeline
                    'qwen_params': pass2_qwen_params,  # For qwen pipeline
                    'language': language_code,  # Source language code (e.g., 'en', 'ja')
                    'device': args.device,  # Hardware override (None = auto-detect)
                    'compute_type': args.compute_type,  # Compute type override (None = auto)
                    'asr_telemetry': getattr(args, 'asr_telemetry', None),
                    'asr_telemetry_enabled': not getattr(args, 'no_asr_telemetry', False),
                    # BYOP XXL fields (only used when pipeline='xxl')
                    # xxl_exe from CLI flag; extra args from persisted BYOP
                    # preferences in asr_config.json (set via GUI extra args field)
                    'xxl_exe': getattr(args, 'xxl_exe', None),
                    'xxl_args': _get_xxl_extra_args_from_config(),
                }

            # Apply ensemble safety caps for known-unstable combinations.
            # Pattern: conditional_sensitivity_cap. When a known-unstable
            # (pass1, pass2, sensitivity) tuple is detected, auto-downgrade
            # pass 2 sensitivity to a stable preset.
            # Currently caps: fidelity + balanced + aggressive -> balanced sensitivity
            # (avoids intermittent catastrophic truncation in pass 2).
            # Single source of truth + rationale: whisperjav/ensemble/safety_caps.py
            # Investigation: docs/plans/V1814_T142_NONDETERMINISM_INVESTIGATION.md §15
            from whisperjav.ensemble.safety_caps import apply_ensemble_safety_caps
            pass1_config, pass2_config = apply_ensemble_safety_caps(
                pass1_config, pass2_config, logger=logger
            )

            # --skip-existing (#328): filter out files whose merged output
            # already exists. Mirrors the sync/async single-pass behavior;
            # ensemble's final artifact is <basename>.<lang>.merged.whisperjav.srt.
            _all_media_files = media_files
            if getattr(args, 'skip_existing', False):
                _out_lang = 'en' if args.subs_language == 'direct-to-english' else language_code
                _remaining = []
                for media_info in media_files:
                    _src = Path(media_info.get('path', ''))
                    _base = media_info.get('basename', _src.stem)
                    _dir = output_folder_for(media_info, args.output_dir)   # 1.10.3: subfolders kept
                    if (_dir / f"{_base}.{_out_lang}.merged.whisperjav.srt").exists():
                        logger.info(f"Skipping (merged output exists): {_src.name}")
                        outcomes.append(skipped_outcome(str(_src), "merged output already exists"))
                    else:
                        _remaining.append(media_info)
                _n_skipped = len(media_files) - len(_remaining)
                if _n_skipped:
                    print(f"\nSkipping {_n_skipped} file(s) with existing merged outputs (--skip-existing)")
                media_files = _remaining
                if not media_files:
                    print("All files already have merged outputs - nothing to do.")
                    sys.exit(_finish_run(outcomes, args, _all_media_files, _run_started_at))

            # Create orchestrator
            # "source" sentinel is passed through — orchestrator resolves per-file
            ensemble_output_dir = args.output_dir
            orchestrator = EnsembleOrchestrator(
                output_dir=ensemble_output_dir,
                temp_dir=args.temp_dir,
                keep_temp_files=args.keep_temp,
                save_metadata_json=getattr(args, 'debug', False),  # --debug enables metadata JSON preservation
                subs_language=args.subs_language,
                parameter_tracer=tracer,
                log_level=log_level,
                log_file=args.log_file,   # each pass writes its own file beside it (owner W509, way B)
                serial_file_processing=getattr(args, 'ensemble_serial', True),
                # v1.9.2 (CFF1): rides worker_kwargs into every pass pipeline's
                # constructor; Balanced/Fidelity honour it, the others ignore it.
                model_refresh_audio_minutes=getattr(args, 'model_refresh_audio_minutes', DEFAULT_MODEL_REFRESH_AUDIO_MINUTES),
                # --save-metadata (1.10.4, owner W833): to the GGUF passes with the run's identifier; without it the
                # orchestrator's settings are as before.
                **({'save_metadata': True, 'metadata_run_id': metadata_run_id(_run_started_at)}
                   if getattr(args, 'save_metadata', False) else {}),
            )

            # Process all files with batch processing for optimal VRAM usage
            # This loads each model only once for all files instead of per-file
            results = orchestrator.process_batch(
                media_files=media_files,
                pass1_config=pass1_config,
                pass2_config=pass2_config,
                merge_strategy=args.merge_strategy
            )

            # One outcome per result, in the shared vocabulary. A failed
            # pass is "failed"; pass 2 failing with pass 1 kept is "suspect";
            # a completed merge is classified by its output like any other file.
            failed_files = []
            degraded_files = []
            successful_count = 0
            total_processing_time = 0.0
            _duration_by_path = {
                str(m.get('path')): m.get('duration') for m in media_files
            }
            # Keyed by input path, not basename: two inputs in different
            # folders may share a name, and the manifest must not mix them up.
            _outcome_by_input: Dict[str, FileOutcome] = {}

            for result in results:
                basename = result.get('input', {}).get('basename', 'unknown')
                in_path = result.get('input', {}).get('file') or basename
                status = result.get('status', 'unknown')
                _summary = result.get('summary', {}) or {}
                _elapsed = _summary.get('total_processing_time_seconds')
                if status == 'skipped':
                    # Not started: an earlier file's pass 1 stopped because its ASR model cannot be used (owner W501, W505 1).
                    outcome = skipped_outcome(in_path, str(result.get('error') or QWEN_NOT_STARTED))
                    outcomes.append(outcome)
                    _outcome_by_input[str(in_path)] = outcome
                    log_outcome(outcome)
                    continue
                if result.get('error') or status == 'failed':
                    failed_files.append(basename)
                    _why = result.get('error')
                    # A file stopped for damaged audio (--fail-on suspect), or one whose
                    # CrispASR program or files failed (CrispASR master plan 2.6), names
                    # that reason, not the generic text. Other pass-1 errors are full
                    # tracebacks and stay out of the summary row.
                    _p1_error = str((result.get('pass1') or {}).get('error') or '')
                    if not _why and (_p1_error.startswith("stopped before transcription")
                                     or _p1_error.startswith(CRISPASR_FAILURE_PREFIX)):
                        _why = _p1_error
                    # What the pass that did not finish left behind (owner W462, W463 C1), in the file's line.
                    if result.get('kept_work'):
                        _why = "; ".join([str(_why or 'ensemble pass failed')] + list(result['kept_work']))
                    outcome = failed_outcome(
                        in_path, str(_why or 'ensemble pass failed'),
                        processing_time_s=_elapsed,
                    )
                else:
                    if status == 'degraded':
                        degraded_files.append(basename)
                    else:
                        successful_count += 1
                    total_processing_time += _elapsed or 0.0
                    # Everything the user should be told about this file, in one
                    # place: a pass 2 that failed, and anything that quietly
                    # fell short inside a pass that did run. The second kind is
                    # carried back from the worker processes by the orchestrator
                    # (agreed error-handling table, 2026-09-17).
                    _reasons = []
                    if status == 'degraded':
                        _p2_error = str((result.get('pass2') or {}).get('error') or '')
                        if (_p2_error.startswith(CRISPASR_FAILURE_PREFIX)
                                or _p2_error.startswith(QWEN_UNUSABLE_PREFIX)):
                            _reasons.append(f"pass 2 failed ({_p2_error}); output is pass 1 alone")
                        else:
                            _reasons.append("pass 2 failed; output is pass 1 alone")
                        # What pass 2 left behind (owner W462, W463 C1): its last save-point and its working files.
                        _reasons.extend(result.get('kept_work') or [])
                    _reasons.extend(_summary.get('degradations') or [])

                    outcome = classify_output(
                        in_path,
                        _summary.get('final_output') or None,
                        _duration_by_path.get(str(in_path)),
                        min_coverage=args.min_coverage,
                        # The pass worker does not carry the per-scene
                        # speech-positive streak back through the orchestrator,
                        # so ensemble runs have no corroboration signal yet.
                        speech_positive_empty_streak=0,
                        degraded=bool(_reasons),
                        degraded_reason="; ".join(_reasons),
                        processing_time_s=_elapsed,
                    )
                    if status == 'degraded' and args.translate:
                        # Fallback output is deliberately not translated (below).
                        mark_translation(outcome, "skipped",
                                         error="pass-1 fallback output is not translated")
                # Routine notes from the passes (owner Q21, CrispASR master plan 2.6): printed
                # under the file's row in the run summary and kept in the manifest. They are
                # attached after the verdict and never feed it, so they change no state and no
                # exit status. A shortfall that should make the file suspect is a degradation.
                outcome.notes = list(_summary.get('notes') or [])
                outcomes.append(outcome)
                _outcome_by_input[str(in_path)] = outcome
                log_outcome(outcome)

            if total_processing_time > 0:
                print(f"\nTotal processing time: {total_processing_time:.2f}s")
                completed_total = successful_count + len(degraded_files)
                if completed_total > 0:
                    print(f"Average per file: {total_processing_time / completed_total:.2f}s")

            # ============================================================
            # TRANSLATION: Translate only fully successful ensemble outputs.
            # Degraded files (pass 2 failed, fell back to pass 1) are NOT
            # translated — the user configured two-pass for a reason and
            # translating inferior fallback output wastes time and API cost.
            # ============================================================
            if args.translate and successful_count > 0:
                print("\n" + "="*50)
                print("STARTING TRANSLATION")
                print("="*50)

                translation_success = 0
                translation_failed = 0
                translation_skipped = 0
                extra_context = build_translation_context(args)

                for result in results:
                    status = result.get('status', 'unknown')
                    if result.get('error') or status in ('failed', 'degraded'):
                        continue  # Skip failed and degraded (fallback) files

                    basename = result.get('input', {}).get('basename', 'unknown')
                    _oc = _outcome_by_input.get(str(result.get('input', {}).get('file') or basename))

                    output_path = result.get('summary', {}).get('final_output')
                    if not output_path:
                        if _oc is not None:
                            mark_translation(_oc, "skipped", error="no subtitle output to translate")
                        continue

                    # Pre-validate SRT has enough content for translation
                    try:
                        srt_text = Path(output_path).read_text(encoding="utf-8", errors="replace").strip()
                        # Count subtitle blocks (separated by blank lines, must contain ' --> ')
                        srt_blocks = [b for b in srt_text.split("\n\n") if " --> " in b]
                        if len(srt_blocks) < 2:
                            logger.warning(
                                f"Skipping translation for {basename}: "
                                f"only {len(srt_blocks)} subtitle(s) found (minimum: 2)"
                            )
                            print(f"  Skipping {basename}: too few subtitles ({len(srt_blocks)})")
                            translation_skipped += 1
                            if _oc is not None:
                                mark_translation(_oc, "skipped",
                                                 error=f"too few subtitles ({len(srt_blocks)})")
                            continue
                    except OSError as e:
                        logger.warning(f"Skipping translation for {basename}: cannot read SRT: {e}")
                        translation_failed += 1
                        if _oc is not None:
                            mark_translation(_oc, "failed", error=f"cannot read SRT: {e}")
                        continue

                    try:
                        logger.info(f"Translating: {basename}")
                        print(f"Translating: {basename}")

                        translated_path = translate_with_config(
                            input_path=output_path,
                            provider=args.translate_provider,
                            target_lang=args.translate_target,
                            tone=args.translate_tone,
                            api_key=getattr(args, 'translate_api_key', None),
                            model=getattr(args, 'translate_model', None),
                            source_lang=source_language_of_run(args.language, args.subs_language),
                            stream=getattr(args, 'stream', False),
                            debug=getattr(args, 'debug', False),
                            extra_context=extra_context,
                            endpoint=getattr(args, 'translate_endpoint', None)
                        )

                        if translated_path:
                            logger.info(f"Translation saved: {translated_path}")
                            print(f"  -> {translated_path}")
                            result.setdefault('summary', {})['translated_output'] = str(translated_path)
                            translation_success += 1
                            if _oc is not None:
                                mark_translation(_oc, "done", translated_output=str(translated_path))
                        else:
                            logger.warning(f"Translation returned no output for {basename}")
                            translation_failed += 1
                            if _oc is not None:
                                mark_translation(_oc, "failed", error="no output generated")

                    except (TranslationError, ConfigurationError) as e:
                        logger.error(f"Translation failed for {basename}: {e}")
                        translation_failed += 1
                        if _oc is not None:
                            mark_translation(_oc, "failed", error=str(e))
                    except Exception as e:
                        logger.error(f"Unexpected translation error for {basename}: {e}")
                        translation_failed += 1
                        if _oc is not None:
                            mark_translation(_oc, "failed", error=str(e))

                # Print translation summary
                print("\n" + "-"*50)
                print("TRANSLATION SUMMARY")
                print("-"*50)
                print(f"Translated: {translation_success}")
                print(f"Skipped (too few subtitles): {translation_skipped}")
                print(f"Failed: {translation_failed}")
                print("="*50)

                # Unload Ollama model from VRAM after all files are translated
                if args.translate_provider == 'ollama':
                    try:
                        from whisperjav.translate.ollama_manager import OllamaManager
                        _mgr = OllamaManager()
                        _model = args.translate_model or 'gemma3:12b'
                        if _mgr.unload_model(_model):
                            print(f"[OLLAMA] Model {_model} unloaded from VRAM")
                    except Exception:
                        pass  # Best-effort — don't fail the run

            # ============================================================
            # VTT CONVERSION: Convert SRT outputs if requested
            # ============================================================
            output_format = getattr(args, 'output_format', 'srt')
            files_with_output = successful_count + len(degraded_files)
            if output_format != 'srt' and files_with_output > 0:
                for result in results:
                    if result.get('error') or result.get('status') == 'failed':
                        continue
                    _oc = _outcome_by_input.get(str(result.get('input', {}).get('file')
                                                    or result.get('input', {}).get('basename')))
                    srt_path = result.get('summary', {}).get('final_output')
                    if srt_path:
                        _vtt = apply_vtt_conversion(srt_path, output_format)
                        if _vtt and output_format == 'vtt' and _oc is not None:
                            _oc.output = _vtt
                    # Also convert translated SRT if present
                    translated_srt = result.get('summary', {}).get('translated_output', '')
                    if translated_srt:
                        _tvtt = apply_vtt_conversion(translated_srt, output_format)
                        if _tvtt and output_format == 'vtt' and _oc is not None:
                            _oc.translated_output = _tvtt

            # Close parameter tracer for ensemble mode
            if tracer:
                tracer.close()

            # The exit status is decided below by _finish_run(), from the same
            # per-file outcomes every other path produces. This branch used to
            # decide it here on its own, and its success path fell through to
            # a variable the other branches bound -- the v1.9.2 pre-release bug
            # where every successful ensemble run exited 1.
            media_files = _all_media_files

        # Choose sync or async processing for normal mode
        elif args.async_processing:
            process_files_async(media_files, args, resolved_config, outcomes)
        else:
            process_files_sync(media_files, args, resolved_config, outcomes)

        # =============================================================================
        # NUCLEAR EXIT FOR CTRANSLATE2 MODES
        # =============================================================================
        # ctranslate2 (used by faster-whisper) has a known bug where its C++ destructor
        # crashes with 0xC0000409 (STATUS_STACK_BUFFER_OVERRUN) during Python shutdown
        # on Windows. This is an upstream issue with no official fix.
        #
        # Solution: Use os._exit(0) to skip Python's shutdown sequence entirely.
        # The OS kernel reclaims all memory when the process dies.
        #
        # This only affects modes that use ctranslate2: balanced, fast, faster
        # Ensemble mode already handles this via pass_worker.py's nuclear exit.
        #
        # References:
        # - https://github.com/SYSTRAN/faster-whisper/issues/1293
        # - https://github.com/SYSTRAN/faster-whisper/issues/71
        # - https://github.com/OpenNMT/CTranslate2/issues/1782
        # =============================================================================
        # One place decides the exit status, for every execution path. The
        # status must survive the nuclear exit below, which until v1.9.2 was
        # hardcoded to 0.
        _exit_status = _finish_run(outcomes, args, media_files, _run_started_at)

        ctranslate2_modes = {'balanced', 'fast', 'faster'}
        if args.mode in ctranslate2_modes and not args.ensemble:
            logger.debug(f"Using nuclear exit for {args.mode} mode (ctranslate2 crash prevention)")
            import os as _os
            # os._exit skips interpreter shutdown, so nothing flushes stdio for
            # us. The RUN SUMMARY is the last thing printed; a GUI reading a
            # pipe must not lose it.
            for _stream in (sys.stdout, sys.stderr):
                try:
                    _stream.flush()
                except Exception:  # noqa: BLE001
                    pass
            _os._exit(_exit_status)

        if _exit_status:
            sys.exit(_exit_status)

    except KeyboardInterrupt:
        logger.warning("\nProcessing interrupted by user")
        if not args.keep_temp:
            logger.debug("Cleaning up temporary files...")
            cleanup_temp_directory(args.temp_dir)
        _ran, _to_run = _interrupted_counts(outcomes, _files_to_run)
        sys.exit(_finish_interrupted_run(
            outcomes, args, media_files, _run_started_at,
            f"Interrupted by user after {_ran} of {_to_run} file(s); "
            "the table covers the files that finished."))
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)
        if not args.keep_temp:
            logger.debug("Cleaning up temporary files...")
            cleanup_temp_directory(args.temp_dir)
        _ran, _to_run = _interrupted_counts(outcomes, _files_to_run)
        sys.exit(_finish_interrupted_run(
            outcomes, args, media_files, _run_started_at,
            f"Run stopped by an unexpected error after {_ran} of "
            f"{_to_run} file(s): {e}"))


# The run-summary reasons of files that never started because of a check before the run (1.10.3, D2): left out at
# intake (media_discovery.left_out_reason), or skipped by --skip-existing (skipped_outcome's reasons in this file).
_SKIP_EXISTING_REASONS = ("output already exists", "merged output already exists")


def _skipped_before_start(outcome: FileOutcome) -> bool:
    return outcome.state == "skipped" and (outcome.detail in _SKIP_EXISTING_REASONS
                                           or outcome.detail.startswith("left out: "))


def _interrupted_counts(outcomes: List[FileOutcome], files_to_run: List[Dict]) -> tuple:
    """N and M of the interrupted-run line "after N of M file(s)" (1.10.3, D2): N, the files with a row that started;
    M, the files this run took up after the intake check, less those --skip-existing skipped. Before, both counted
    the rows of files that never started."""
    skipped_existing = sum(1 for o in outcomes if o.state == "skipped" and o.detail in _SKIP_EXISTING_REASONS)
    ran = sum(1 for o in outcomes if not _skipped_before_start(o))
    return ran, max(len(files_to_run) - skipped_existing, 0)


def _finish_interrupted_run(outcomes, args, media_files, started_at, note: str) -> int:
    """Report what finished before an interrupt or crash. Always returns 1;
    never raises, because this runs inside an exception handler."""
    try:
        return _finish_run(outcomes, args, media_files, started_at, note=note, force_status=1)
    except Exception as finish_error:  # noqa: BLE001
        logger.debug("Could not write the run summary: %s", finish_error)
        return 1


if __name__ == "__main__":
    main()