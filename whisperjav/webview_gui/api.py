"""
WhisperJAV PyWebView API - Phase 2

Backend API for WhisperJAV web GUI.
Maintains thin wrapper pattern - delegates to CLI subprocess.
Completely decoupled from UI - can be tested standalone.
"""

import json
import collections
import os
import re
import sys
import time
import queue
import threading
import subprocess
import webbrowser
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import webview
from webview import FileDialog

from whisperjav.utils.process_manager import (
    terminate_process_tree,
    PSUTIL_AVAILABLE,
)
from whisperjav.config.qwen3_whisperseg_vad import QWEN3_WHISPERSEG_DEFAULTS
from whisperjav.utils.progress_markers import GUI_MARKERS_ENV, parse_progress_marker, parse_transcribe_marker


# Determine REPO_ROOT for module resolution
# Same pattern as Tkinter GUI
REPO_ROOT = Path(__file__).resolve().parents[2]


def _get_documents_dir() -> Path:
    """
    Simple, platform-neutral Documents resolution.

    - Windows: %USERPROFILE%/Documents (via Path.home()/"Documents")
    - macOS/Linux: ~/Documents
    Fallback: user's home if Documents doesn't exist.
    """
    home = Path.home()
    docs = home / "Documents"
    return docs if docs.exists() else home


def _compute_default_output_dir() -> Path:
    """
    Compute default output per simple conventions:
    - Windows/macOS/Linux: Documents/WhisperJAV/output if Documents exists
    - Fallback: ~/WhisperJAV/output

    Always ensures the directory exists.
    """
    base = _get_documents_dir()
    if base.name.lower() != "documents" or not base.exists():
        base = Path.home()
    p = base / "WhisperJAV" / "output"
    p.mkdir(parents=True, exist_ok=True)
    return p


DEFAULT_OUTPUT = _compute_default_output_dir()


# Exit statuses of a run that did not start, so nothing was processed (design 22.5.4, 22.9.2):
# 2 an argument error, 3 this install's NVIDIA GPU cannot be used (the GUI offers "Run on the
# CPU this time"), 4 PyTorch missing.
EXIT_NVIDIA_UNUSABLE = 3
RUN_DID_NOT_START_STATUSES = (2, 3, 4)


GUI_LOG_NAME = "whisperjav_run.log"
_GUI_PASS_LOG = re.compile(r"^whisperjav_run\.pass\d+\.log$")


def gui_log_file(output_dir: Any, inputs: List[Any]) -> Optional[Path]:
    """The log file of a GUI run (owner W511 2, W512 c): raw_subs\\whisperjav_run.log beside the run manifest
    (whisperjav_run.json, placed by the CLI's own rule, default_manifest_path); an Ensemble pass writes
    whisperjav_run.pass<N>.log beside it. None when the manifest has no place (no inputs)."""
    from whisperjav.utils.run_outcome import default_manifest_path
    manifest = default_manifest_path(str(output_dir), [str(p) for p in inputs or []])
    if manifest is None:
        return None
    return manifest.parent / "raw_subs" / GUI_LOG_NAME


def srt_files_in(folder: Any) -> List[str]:
    """List the `.srt` files directly inside a folder.

    Args:
        folder: The folder to look in.

    Returns:
        The full paths, sorted. Subfolders are not searched.
    """
    return sorted(str(f) for f in Path(folder).glob("*.srt"))


def describe_dropped_paths(paths: List[str]) -> List[Dict[str, Any]]:
    """Tell the folders of a drop from its files, for `FileListManager.addDroppedFiles`.

    The page only sees names, and a folder name can hold a dot (`SONE-853.1080p`).
    A folder also lists its `.srt` files, which the AI SRT Translate tab adds.
    A file says whether it is media, using the list the Add File(s) dialog offers.

    Args:
        paths: The full paths that were dropped.

    Returns:
        One dict per path with `path` and `is_dir`. A folder also has `srt_files`, and a file has `is_media`.
    """
    from whisperjav.modules.media_discovery import SUPPORTED_EXTENSIONS

    entries = []
    for path in paths:
        if os.path.isdir(path):
            entries.append({"path": path, "is_dir": True, "srt_files": srt_files_in(path)})
        else:
            is_media = Path(path).suffix.lower() in SUPPORTED_EXTENSIONS
            entries.append({"path": path, "is_dir": False, "is_media": is_media})
    return entries


def _clear_gui_logs(path: Path) -> None:
    """Each GUI run replaces the last run's log files (W512 c): only the GUI's own names are removed."""
    folder = path.parent
    try:
        olds = [path] + [p for p in folder.iterdir() if _GUI_PASS_LOG.match(p.name)] if folder.is_dir() else []
    except OSError:
        olds = []
    for old in olds:
        try:
            old.unlink()
        except FileNotFoundError:
            pass
        except OSError:   # e.g. still open by a run of another GUI window: the new run adds to it
            pass


def _with_device_cpu(args: List[str]) -> List[str]:
    """The same command with --device cpu (and no other --device): every part on the CPU."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "--device":
            skip = True
            continue
        if a.startswith("--device="):
            continue
        out.append(a)
    return out + ["--device", "cpu"]


# 1.10.3 (owner W751 B1 5): an API key is shown masked wherever a command is printed in the GUI console (and returned
# to the page), so a console pasted into an issue holds no key (#304). The process still gets the real key.
KEY_FLAGS = ("--translate-api-key", "--api-key")
MASKED_KEY = "********"


def display_command(program: str, args: List[str]) -> str:
    """The command as the GUI console shows it: arguments with a space quoted, the value of a key flag masked."""
    def quote_arg(a: str) -> str:
        return f'"{a}"' if (" " in a or "\t" in a) else a

    shown, mask_next = [], False
    for a in args:
        if mask_next:
            shown.append(MASKED_KEY)
            mask_next = False
            continue
        flag, eq, _value = a.partition("=")
        if eq and flag in KEY_FLAGS:
            shown.append(f"{flag}={MASKED_KEY}")
            continue
        mask_next = a in KEY_FLAGS
        shown.append(a)
    return program + " " + " ".join(quote_arg(a) for a in shown)


# 1.10.3 (owner W749 4; texts sheet item 9, W769): the console's Copy button copies the console's text with every API
# key in it shown as MASKED_KEY, so a console pasted into an issue holds no key (#304). Three kinds are masked: the
# value after a key flag (a line a program printed itself, not through display_command), the keys typed into the
# GUI's key boxes (passed by the page), and strings in the form of the providers' keys.
_KEY_FLAG_VALUE = re.compile(r"(--(?:translate-)?api-key)(=|\s+)(\"[^\"]*\"|'[^']*'|\S+)")
_KEY_SHAPES = re.compile(r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_\-]{16,}|gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_\-]{30,})")


def mask_keys(text: str, known_keys=()) -> str:
    """``text`` with every API key in it replaced by MASKED_KEY."""
    text = _KEY_FLAG_VALUE.sub(lambda m: m.group(1) + m.group(2) + MASKED_KEY, text or "")
    # Longest first, so a key that contains another is masked whole. Short values are not keys.
    for key in sorted({k.strip() for k in known_keys or () if k and len(k.strip()) >= 8}, key=len, reverse=True):
        text = text.replace(key, MASKED_KEY)
    return _KEY_SHAPES.sub(MASKED_KEY, text)


# The pass pipelines (GUI values) that keep one track: balanced finds the speech inside faster-whisper on the audio it
# transcribes (the flag is refused there), the others run no separate speech segmenter.
ONE_TRACK_PIPELINES = frozenset({"balanced", "transformers", "xxl", "fast", "faster"})


def _enhance_for_vad_args(n, pass_config) -> List[str]:
    """The "For VAD only" tick box of the pass's Speech Enhancer menu as a flag (1.10.2, owner W596 3: ticked by
    default). Sent for a pass with a speech enhancer whose pipeline has a separate speech segmenter: ticked
    --passN-enhance-for-vad, unticked --no-passN-enhance-for-vad. Nothing for the one-track pipelines. The caller
    has checked that the pass has a speech enhancer."""
    if pass_config.get('pipeline') in ONE_TRACK_PIPELINES:
        return []
    on = pass_config.get('enhanceForVad', True)
    return [f"--pass{n}-enhance-for-vad" if on else f"--no-pass{n}-enhance-for-vad"]


def _one_start_at_a_time(lock_name: str, busy: Dict[str, Any]):
    """One start call at a time (1.10.2, owner W647 1).

    pywebview runs every call from the page on its own thread, and a start method records its process only
    when subprocess.Popen returns. Popen can take many seconds (about 20 s on the owner's PC on 2026-11-14),
    and a second start call arriving in that time passed the "already running" check and launched one more
    complete run of the same files. With this, a start call that arrives while
    another is still launching answers ``busy`` and launches nothing. The same answer is given once the
    window is closing (_end_runs_on_close). The wrapper names its one parameter, so pywebview shows the page
    the same call as before.
    """
    def decorate(method):
        def start(self, options):
            lock = getattr(self, lock_name)
            if not lock.acquire(blocking=False):
                return dict(busy)
            try:
                if self._closing:
                    return dict(busy)
                return method(self, options)
            finally:
                lock.release()
        start.__name__ = method.__name__
        start.__qualname__ = method.__qualname__
        start.__doc__ = method.__doc__
        return start
    return decorate


_RUN_START_BUSY = {"success": False, "message": "Process already running"}
_TRANSLATION_START_BUSY = {"success": False, "error": "Translation already in progress"}


class WhisperJAVAPI:
    """
    API class exposed to JavaScript via PyWebView.

    All public methods are callable from JavaScript via:
        pywebview.api.method_name(args)

    Implements the same subprocess pattern as Tkinter GUI,
    with improved queue-based log streaming.
    """

    def __init__(self):
        """Initialize API state."""
        # Process state
        self.process: Optional[subprocess.Popen] = None
        self.status = "idle"  # idle, running, completed, cancelled, error
        self.exit_code: Optional[int] = None
        self._reset_transcribe_progress_state()

        # Log streaming
        self.log_queue: queue.Queue = queue.Queue()
        self._stream_thread: Optional[threading.Thread] = None

        # Default output directory (ensure it exists and is normalized)
        self.default_output = str(_compute_default_output_dir())

        # Output file tracking - computed when process starts, returned on completion
        self._expected_output_files: List[str] = []

        # Run-outcome contract (v1.9.2): the CLI writes whisperjav_run.json
        # next to the outputs with one state per file. The GUI reads it when
        # the process exits and reports the same words; it never re-derives
        # the exit status.
        self._run_options: Dict[str, Any] = {}
        self._process_started_at: float = 0.0
        self._run_summary: Optional[Dict[str, Any]] = None
        # The last run started (which start method, with which options), for "Run on the CPU
        # this time" (design 22.9.2, D-G).
        self._last_start: Optional[Tuple[str, Dict[str, Any]]] = None

        # One start call at a time, and none once the window is closing (1.10.2, owner W647 1 and 3).
        self._start_lock = threading.Lock()
        self._translate_start_lock = threading.Lock()
        self._closing = False

    def console_text_for_copy(self, text: str, known_keys: Optional[List[str]] = None) -> Dict[str, Any]:
        """The console's text as the Copy button puts it on the clipboard: API keys masked (1.10.3, W749 4)."""
        try:
            return {"success": True, "text": mask_keys(text or "", known_keys or [])}
        except Exception as e:  # noqa: BLE001 - the page then copies nothing
            return {"success": False, "error": str(e)}

    def _end_runs_on_close(self, wait_s: float = 30.0) -> List[int]:
        """End every run this window started; called when the window has closed (1.10.2, owner W647 3).

        Before this, closing the window left the run and its workers running, with the models in memory and
        on the GPU, and the terminal the GUI was started from stayed open. A start call that is still
        launching its process is waited for (up to ``wait_s`` seconds), so that its run is ended too. Not
        callable from the page (the name starts with an underscore). Returns the process ids it ended.
        """
        self._closing = True
        for lock in (self._start_lock, self._translate_start_lock):
            if lock.acquire(timeout=wait_s):
                lock.release()
        ended = []
        for proc in (self.process, getattr(self, "_translate_process", None)):
            if proc is None or proc.poll() is not None:
                continue
            try:
                if PSUTIL_AVAILABLE:
                    terminate_process_tree(proc.pid, timeout=5.0, include_parent=True)
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                ended.append(proc.pid)
            except Exception as e:  # the window is gone; nothing to show it in
                print(f"Could not end process {proc.pid}: {e}")
        return ended

    def _output_dir(self, options: Dict[str, Any]) -> Any:
        """
        The output folder to pass on as --output-dir.

        #454: a blank value (an empty folder saved by Remember settings) counts as
        not given. Passed on as --output-dir "", it resolved against this
        process's working folder, site-packages, and the subtitles landed there.
        """
        value = options.get('output_dir')
        if value is None or not str(value).strip():
            return self.default_output
        return value

    def _with_log_file(self, args: List[str], options: Dict[str, Any]) -> List[str]:
        """The run's command with --log-file raw_subs\\whisperjav_run.log beside the run manifest (owner W511 2,
        W512 c), the last run's log files removed first. Not for --check, nor when the command names its own
        --log-file. Never raises: a run starts without a log file rather than not at all."""
        if "--check" in args or any(a == "--log-file" or a.startswith("--log-file=") for a in args):
            return args
        try:
            path = gui_log_file(self._output_dir(options), options.get("inputs") or [])
            if path is None:
                return args
            _clear_gui_logs(path)
        except Exception:  # noqa: BLE001 - a log file must never stop a run from starting
            return args
        return args + ["--log-file", str(path)]

    # ========================================================================
    # Process Management
    # ========================================================================

    def build_args(self, options: Dict[str, Any]) -> List[str]:
        """
        Build CLI arguments from options dictionary.

        Args:
            options: Dictionary of options from JavaScript:
                - inputs: List[str] - Input files/folders
                - mode: str - Processing mode (fidelity/fast/faster)
                - sensitivity: str - Sensitivity level (conservative/balanced/aggressive)
                - language: str - Output language (japanese/english-direct)
                - output_dir: str - Output directory path
                - temp_dir: str - Temporary directory path (optional)
                - keep_temp: bool - Keep temporary files
                - debug: bool - Enable debug logging
                - adaptive_classification: bool - Adaptive classification (WIP)
                - adaptive_audio_enhancement: bool - Adaptive audio enhancements (WIP)
                - smart_postprocessing: bool - Smart postprocessing (WIP)
                - async_processing: bool - Enable async processing
                - speech_segmenter: str - Speech segmentation backend (silero-v3.1, nemo, ten, none, or empty for default)
                - model_override: str - Model override (large-v3/large-v2/turbo)
                - credit: str - Opening credit text

        Returns:
            List of CLI arguments

        Raises:
            ValueError: If inputs are empty or invalid options
        """
        args = []

        # Check for special check_only mode
        if options.get('check_only', False):
            args += ["--check", "--check-verbose"]
            return args

        # Inputs (required)
        inputs = options.get('inputs', [])
        if not inputs:
            raise ValueError("Please add at least one file or folder.")
        args.extend(inputs)

        # Core options
        mode = options.get('mode', 'fidelity')
        args += ["--mode", mode]

        # Handle Transformers mode separately (uses --hf-* arguments)
        if mode == 'transformers':
            return self._build_transformers_args(args, options)

        # Source audio language (for transcription)
        source_language = options.get('source_language', 'japanese')
        args += ["--language", source_language]

        # Subtitle output format (native or direct-to-english)
        subs_language = options.get('subs_language', 'native')
        args += ["--subs-language", subs_language]

        sensitivity = options.get('sensitivity', 'balanced')
        args += ["--sensitivity", sensitivity]

        # Scene detection method (optional)
        scene_method = options.get('scene_detection_method', '').strip()
        if scene_method:
            args += ["--scene-detection-method", scene_method]

        output_dir = self._output_dir(options)
        args += ["--output-dir", output_dir]

        # Optional paths
        temp_dir = options.get('temp_dir', '').strip()
        if temp_dir:
            args += ["--temp-dir", temp_dir]

        if options.get('keep_temp', False):
            args += ["--keep-temp"]

        if options.get('skip_existing', False):
            args += ["--skip-existing"]

        # Run-outcome contract: same words and same rule as the CLI's --fail-on.
        _fail_on = [s for s in ("empty", "suspect") if options.get(f"fail_on_{s}", False)]
        if _fail_on:
            args += ["--fail-on", ",".join(_fail_on)]
        # 1.10.3 (owner W753 CL2, W754): the subtitle sanitization gate (Advanced Options); strict, the default, adds nothing.
        if options.get("subs_sanitization_gate") == "relaxed":
            args += ["--subs-sanitization-gate", "relaxed"]

        # Per-scene ASR telemetry is on by default; the checkbox only opts out.
        if options.get('asr_telemetry', True) is False:
            args += ["--no-asr-telemetry"]

        # #415: downloaded Hugging Face models only (HF_HUB_OFFLINE=1 in the child and its workers).
        if options.get('offline_mode', False):
            args += ["--offline"]

        # v1.9.2 (CFF1): recogniser refresh budget in minutes of scene audio (0 = never).
        _mr = options.get('model_refresh_audio_minutes')
        if _mr not in (None, ''):
            args += ["--model-refresh-audio-minutes", str(_mr)]

        # Debug logging
        if options.get('debug', False):
            args += ["--debug"]

        # Output format (srt/vtt/both)
        output_format = options.get('output_format', 'srt')
        if output_format and output_format != 'srt':
            args += ["--output-format", output_format]

        # Advanced options (WIP features)
        if options.get('adaptive_classification', False):
            args += ["--adaptive-classification"]
        if options.get('adaptive_audio_enhancement', False):
            args += ["--adaptive-audio-enhancement"]
        if options.get('smart_postprocessing', False):
            args += ["--smart-postprocessing"]

        # Async processing
        if options.get('async_processing', False):
            args += ["--async-processing"]

        # Speech segmenter selection.
        # v1.9.2 (S2/S9): the balanced pipeline has no external speech segmenter --
        # it runs faster-whisper's built-in VAD, and main.py rejects
        # --speech-segmenter with --mode balanced. The Transcription tab never sends
        # one (S9.2: it uses the defaults), so this only guards a caller that does.
        speech_segmenter = options.get('speech_segmenter', '').strip()
        if speech_segmenter and options.get('mode') == 'balanced':
            print(f"[api] Ignoring speech_segmenter={speech_segmenter!r}: the balanced "
                  f"pipeline uses the built-in VAD (v1.9.2). Use vad_version instead.")
            speech_segmenter = ''
        if speech_segmenter:
            args += ["--speech-segmenter", speech_segmenter]

        # No --vad-version is emitted here on purpose: S9.2 says the Transcription tab
        # "shall just use the default", and it has no VAD control. The version is chosen
        # per pass in the Ensemble tab (_build_twopass_args).

        # Model override
        model_override = options.get('model_override', '').strip()
        if model_override:
            args += ["--model", model_override]

        # Opening credit
        credit = options.get('credit', '').strip()
        if credit:
            args += ["--credit", credit]

        return args

    def _build_transformers_args(self, args: List[str], options: Dict[str, Any]) -> List[str]:
        """
        Build CLI arguments for Transformers mode.

        Transformers mode uses dedicated --hf-* arguments and does not use
        sensitivity presets (those are for legacy pipelines only).

        Minimal Args by Default:
        - If hf_customized=False: Only pass essential args (language, device)
          and let the model use its tuned internal defaults.
        - If hf_customized=True: Pass all HF parameters explicitly.
        """
        # Source/subtitle language
        source_language = options.get('source_language', 'japanese')
        args += ["--language", source_language]

        subs_language = options.get('subs_language', 'native')
        args += ["--subs-language", subs_language]

        # Output directory
        output_dir = self._output_dir(options)
        args += ["--output-dir", output_dir]

        # --device governs every pipeline (design 22.3.1, owner W237 1); auto is the default,
        # so only another choice is passed.
        hf_device = options.get('hf_device', 'auto')
        if hf_device and hf_device != 'auto':
            args += ["--device", str(hf_device)]

        # Check if user explicitly customized parameters
        is_customized = options.get('hf_customized', False)

        # GUI default model - matches the label "transformers (HF kotoba-bilingual 6GB VRAM)"
        # This must be passed even in minimal mode to ensure the correct model is used
        GUI_DEFAULT_MODEL = "kotoba-tech/kotoba-whisper-bilingual-v1.0"

        if is_customized:
            # Full params mode: pass all HF parameters explicitly
            hf_optional_params = {
                'hf_model_id': '--hf-model-id',
                'hf_chunk_length': '--hf-chunk-length',
                'hf_stride': '--hf-stride',
                'hf_batch_size': '--hf-batch-size',
                'hf_scene': '--hf-scene',
                'hf_beam_size': '--hf-beam-size',
                'hf_temperature': '--hf-temperature',
                'hf_attn': '--hf-attn',
                'hf_timestamps': '--hf-timestamps',
                'hf_language': '--hf-language',
                'hf_dtype': '--hf-dtype',
            }

            for key, cli_arg in hf_optional_params.items():
                value = options.get(key)
                if value is not None:
                    args += [cli_arg, str(value)]
        else:
            # Minimal args mode - but ALWAYS pass model_id to ensure GUI's default is used
            # Without this, CLI default (kotoba-v2.2) would be used instead of GUI default (bilingual)
            args += ["--hf-model-id", GUI_DEFAULT_MODEL]

        # Common arguments
        temp_dir = options.get('temp_dir', '').strip()
        if temp_dir:
            args += ["--temp-dir", temp_dir]

        if options.get('keep_temp', False):
            args += ["--keep-temp"]

        if options.get('skip_existing', False):
            args += ["--skip-existing"]

        # Run-outcome contract: same words and same rule as the CLI's --fail-on.
        _fail_on = [s for s in ("empty", "suspect") if options.get(f"fail_on_{s}", False)]
        if _fail_on:
            args += ["--fail-on", ",".join(_fail_on)]
        # 1.10.3 (owner W753 CL2, W754): the subtitle sanitization gate (Advanced Options); strict, the default, adds nothing.
        if options.get("subs_sanitization_gate") == "relaxed":
            args += ["--subs-sanitization-gate", "relaxed"]

        # Per-scene ASR telemetry is on by default; the checkbox only opts out.
        if options.get('asr_telemetry', True) is False:
            args += ["--no-asr-telemetry"]

        # #415: downloaded Hugging Face models only (HF_HUB_OFFLINE=1 in the child and its workers).
        if options.get('offline_mode', False):
            args += ["--offline"]

        if options.get('debug', False):
            args += ["--debug"]

        # Output format (srt/vtt/both)
        output_format = options.get('output_format', 'srt')
        if output_format and output_format != 'srt':
            args += ["--output-format", output_format]

        return args

    def _compute_expected_outputs(self, options: Dict[str, Any], is_ensemble: bool = False) -> List[str]:
        """
        Compute expected output SRT file paths based on mode and inputs.

        This is used to track what files will be created, allowing
        post-completion operations (like translation) to find the outputs.

        Args:
            options: Options dict from start_process or start_ensemble_twopass
            is_ensemble: True if this is ensemble mode (uses different filename pattern)

        Returns:
            List of expected output SRT file paths
        """
        inputs = options.get('inputs', [])
        output_dir = self._output_dir(options)
        source_language = options.get('source_language', 'japanese')

        # Also check 'mode' key for backward compatibility with start_process
        mode = options.get('mode', '')
        use_ensemble_naming = is_ensemble or mode == 'ensemble'

        # Map source language to ISO 639-1 code for filename
        lang_codes = {
            'japanese': 'ja',
            'english': 'en',
            'chinese': 'zh',
            'korean': 'ko',
        }
        lang_code = lang_codes.get(source_language, 'ja')

        # Detect "source" sentinel: output next to each input video
        output_to_source = isinstance(output_dir, str) and output_dir.lower().strip() == "source"

        expected_files = []
        for input_path in inputs:
            # Get base name without extension
            input_name = Path(input_path).stem

            # Determine output filename based on mode
            # Ensemble mode: {basename}.{lang}.merged.whisperjav.srt
            # Other modes: {basename}.srt (standard naming)
            if use_ensemble_naming:
                output_name = f"{input_name}.{lang_code}.merged.whisperjav.srt"
            else:
                output_name = f"{input_name}.srt"

            if output_to_source:
                file_output_path = Path(input_path).parent / output_name
            else:
                file_output_path = Path(output_dir) / output_name
            expected_files.append(str(file_output_path))

        return expected_files

    def rerun_on_cpu(self) -> Dict[str, Any]:
        """ "Run on the CPU this time" (design 22.9.2, D-G): the last run again, with --device cpu,
        after it stopped because this install's NVIDIA GPU cannot be used (exit status 3)."""
        if not self._last_start:
            return {"success": False, "message": "There is no run to start again."}
        method, options = self._last_start
        return getattr(self, method)({**options, "run_on_cpu": True})

    @_one_start_at_a_time("_start_lock", _RUN_START_BUSY)
    def start_process(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """
        Start WhisperJAV subprocess with given options.

        Args:
            options: Dictionary of options (see build_args for format)

        Returns:
            dict: Response with success status and message
                {
                    "success": bool,
                    "message": str,
                    "command": str (optional, for debugging)
                }
        """
        # Check if already running
        if self.process is not None:
            return {
                "success": False,
                "message": "Process already running"
            }

        try:
            # Build arguments
            self._run_options = dict(options)
            args = self.build_args(options)
            if options.get('run_on_cpu'):  # "Run on the CPU this time" (design 22.9.2, D-G)
                args = _with_device_cpu(args)
            args = self._with_log_file(args, options)   # owner W511 2: the GUI run's log file
            self._last_start = ("start_process", dict(options))

            # Compute expected output files for post-completion use (e.g., translation)
            self._expected_output_files = self._compute_expected_outputs(options)

            # Construct command
            cmd = [sys.executable, "-X", "utf8", "-m", "whisperjav.main", *args]

            # Force UTF-8 stdio in the child so logging can print ✓ and JP chars
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env[GUI_MARKERS_ENV] = "1"  # the CLI prints progress markers only for GUI runs
            env["PYTHONIOENCODING"] = "utf-8:replace"

            # Log command for debugging
            cmd_display = display_command("whisperjav.main", args)   # an API key shown masked (1.10.3)
            self.log_queue.put(f"\n> {cmd_display}\n")

            # Start subprocess
            self.process = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            # Update status
            self.status = "running"
            self.exit_code = None
            self._process_started_at = time.time()
            self._run_summary = None
            self._reset_transcribe_progress_state()

            # Start log streaming thread
            self._stream_thread = threading.Thread(
                target=self._stream_output,
                daemon=True
            )
            self._stream_thread.start()

            return {
                "success": True,
                "message": "Process started successfully",
                "command": cmd_display
            }

        except ValueError as e:
            # Invalid options
            return {
                "success": False,
                "message": str(e)
            }
        except Exception as e:
            # Unexpected error
            self.status = "error"
            return {
                "success": False,
                "message": f"Failed to start process: {e}"
            }

    def cancel_process(self) -> Dict[str, Any]:
        """
        Cancel the running subprocess and all its children.

        Uses psutil to terminate the entire process tree, ensuring
        GPU workers spawned by the orchestrator are also killed.

        Returns:
            dict: Response with success status
        """
        if self.process is None:
            return {
                "success": False,
                "message": "No process running"
            }

        try:
            self.status = "cancelled"
            pid = self.process.pid

            if PSUTIL_AVAILABLE:
                # Use psutil to kill entire process tree
                result = terminate_process_tree(pid, timeout=5.0, include_parent=True)

                if result["errors"]:
                    for error in result["errors"]:
                        self.log_queue.put(f"[WARNING] {error}\n")

                terminated_count = len(result["terminated"]) + len(result["killed"])
                self.log_queue.put(
                    f"\n[CANCELLED] Terminated {terminated_count} process(es).\n"
                )

                if not result["success"]:
                    # Clean up process reference even on partial failure
                    self.process = None
                    return {
                        "success": False,
                        "message": f"Some processes may not have been terminated: {result['errors']}"
                    }
            else:
                # Fallback: basic termination (original behavior)
                self.log_queue.put(
                    "\n[WARNING] psutil not available - child processes may not be terminated.\n"
                )
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
                self.log_queue.put("[CANCELLED] Process terminated by user.\n")

            # Clean up process reference
            self.process = None

            return {
                "success": True,
                "message": "Process cancelled"
            }
        except Exception as e:
            # Ensure process reference is cleared on error
            self.process = None
            return {
                "success": False,
                "message": f"Failed to cancel process: {e}"
            }

    def _reset_transcribe_progress_state(self):
        """Clear the per-file transcription progress fields parsed from stdout markers."""
        self._transcribe_current_file = None
        self._transcribe_files_current = 0
        self._transcribe_files_total = 0
        self._transcribe_pass_number = None
        self._transcribe_pass_total = None
        self._transcribe_scene_progress = None

    def get_process_status(self) -> Dict[str, Any]:
        """
        Get current process status.

        Returns:
            dict: Process status information
                {
                    "status": str,  # idle, running, completed, cancelled, error
                    "exit_code": int or None,
                    "has_logs": bool,
                    "output_files": List[str] or None  # Only when completed
                }
        """
        # Check if process has exited
        if self.process is not None and self.process.poll() is not None:
            self.exit_code = self.process.returncode
            self.process = None
            self._run_summary = self._read_run_summary()

            if self.status == "cancelled":
                pass  # Keep cancelled status
            elif self.exit_code == 0:
                self.status = "completed"
                self.log_queue.put(f"\n{self._finish_line()}\n")
            else:
                self.status = "error"
                self.log_queue.put(f"\n{self._finish_line()}\n")

        result = {
            "status": self.status,
            "exit_code": self.exit_code,
            "has_logs": not self.log_queue.empty(),
            "run_summary": self._run_summary if self.status in ("completed", "error") else None,
            "current_file": self._transcribe_current_file,
            "files_current": self._transcribe_files_current,
            "files_total": self._transcribe_files_total,
            "pass_number": self._transcribe_pass_number,
            "pass_total": self._transcribe_pass_total,
            # None until the first scene percent arrives, so the GUI keeps its moving bar.
            "progress": self._transcribe_scene_progress,
        }
        # A run that ended without a run summary: the reason it printed, for the dialog (22.9.2).
        if self.status == "error" and self._run_summary is None:
            result["reason"] = self._stop_reason()
            # The run refused to start because another run uses its working folder (1.10.2, owner W648 2):
            # the page shows "The run did not start" with this text instead of "ended without a run summary".
            from whisperjav.utils.run_lock import gui_refusal_text
            in_use = gui_refusal_text(getattr(self, "_output_tail", []))
            if in_use:
                result["working_folder_in_use"] = in_use

        # Include output files when completed (for post-processing like translation)
        if self.status == "completed" and self._expected_output_files:
            result["output_files"] = self._expected_output_files

        return result

    # ------------------------------------------------------------------
    # Run-outcome contract: read what the CLI decided, say it in its words
    # ------------------------------------------------------------------

    def _read_run_summary(self) -> Optional[Dict[str, Any]]:
        """Read the manifest the CLI wrote for the run that just exited.

        The manifest path is derived exactly as the CLI derives it, from the
        same output directory and inputs. A manifest older than this process is
        a previous run's and is ignored, so a crash before the CLI's finisher
        never shows stale states. Never raises.
        """
        try:
            import datetime as _dt

            from whisperjav.utils.run_outcome import STATES, default_manifest_path

            opts = self._run_options or {}
            # The same call, on the same raw inputs and output_dir the CLI was
            # given, as the CLI itself makes in _finish_run().
            inputs = [str(p) for p in (opts.get("inputs") or [])]
            output_dir = opts.get("output_dir") or self.default_output
            path = default_manifest_path(str(output_dir), inputs)
            if path is None or not path.exists():
                return None
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            # This run's manifest, not a previous run's: the CLI stamps its own
            # start time, on the same clock as ours, after this process began.
            started = data.get("started_at")
            if started:
                if _dt.datetime.fromisoformat(started).timestamp() < self._process_started_at:
                    return None
            elif path.stat().st_mtime < self._process_started_at:
                return None
            counts = {s: int((data.get("counts") or {}).get(s, 0)) for s in STATES}
            files = [
                {
                    "name": Path(f.get("path", "")).name,
                    "state": f.get("state"),
                    "detail": f.get("detail", ""),
                    "output": f.get("output"),
                    "translated_output": f.get("translated_output"),
                }
                for f in (data.get("files") or [])
            ]
            return {
                "manifest_path": str(path),
                "exit_status": data.get("exit_status"),
                "fails_on": data.get("fails_on") or ["failed"],
                "note": data.get("note"),
                "counts": counts,
                "tally": " · ".join(f"{s} {counts[s]}" for s in STATES),
                "files": files,
            }
        except Exception:  # noqa: BLE001 - reporting must not break the GUI
            return None

    def _finish_line(self) -> str:
        """The console line that ends a run: what happened, in the CLI's words.

        "Finished" states the one thing the GUI knows for certain, that the
        process ended; the exit status is the CLI's decision, repeated rather
        than re-derived. The per-file counts are in the RUN SUMMARY the CLI
        printed just above, so this line does not repeat them (owner W509 item
        2, W512 d: the end lines once); the status bar still shows them.
        """
        s = self._run_summary
        code = self.exit_code
        if s is None:
            if code == 0:
                return f"[FINISHED] exit status {code} (no run summary was written)"
            if code in RUN_DID_NOT_START_STATUSES:
                return f"[DID NOT START] exit status {code}"
            return f"[ENDED WITHOUT RUN SUMMARY] exit status {code}"
        if s.get("note"):
            return f"[STOPPED] {s['note']} (exit status {code})"
        if code == 0:
            return f"[FINISHED] exit status {code}"
        return (f"[FINISHED WITH FAILURES] exit status {code}; "
                f"a run fails on: {', '.join(s.get('fails_on') or ['failed'])}")

    def _stream_output(self):
        """
        Background thread to read subprocess output and queue it.

        This runs in a separate thread to avoid blocking the main thread.
        """
        self._output_tail = collections.deque(maxlen=80)
        try:
            if self.process and self.process.stdout:
                for line in self.process.stdout:
                    # Overall-progress markers drive the bar and are kept out of the log.
                    pct = parse_progress_marker(line)
                    if pct is not None:
                        self._transcribe_scene_progress = pct
                        continue
                    self.log_queue.put(line)
                    self._output_tail.append(line)
                    parsed = parse_transcribe_marker(line)
                    if parsed:
                        self._transcribe_current_file = parsed["name"]
                        self._transcribe_files_current = parsed["current"]
                        self._transcribe_files_total = parsed["total"]
                        self._transcribe_pass_number = parsed["pass_number"]
                        self._transcribe_pass_total = parsed["pass_total"]
        except Exception as e:
            self.log_queue.put(f"\n[ERROR] Log streaming error: {e}\n")
        finally:
            # Process has finished
            if self.process:
                self.process.wait()

    def _stop_reason(self) -> str:
        """What a run that ended without a run summary printed last: the text of its last box
        (the start-up stop, T41), the text between its last two rules of '=' (PyTorch missing,
        T42), or its last lines. For the GUI's dialog (design 22.9.2)."""
        lines = [l.rstrip("\n") for l in getattr(self, "_output_tail", [])]
        tops = [i for i, l in enumerate(lines) if "╔" in l]
        if tops:
            box = []
            for l in lines[tops[-1] + 1:]:
                if "╚" in l:
                    break
                box.append(l.replace("║", " ").strip())
            return " ".join(" ".join(box).split())
        rules = [i for i, l in enumerate(lines) if l.strip() and set(l.strip()) == {"="} and len(l.strip()) >= 40]
        if len(rules) >= 2:
            return " ".join(l.strip() for l in lines[rules[-2] + 1:rules[-1]] if l.strip())
        return " ".join(l.strip() for l in lines[-5:] if l.strip())

    def get_logs(self) -> List[str]:
        """
        Fetch new log lines from the queue.

        JavaScript should poll this method periodically (e.g., every 100ms)
        to retrieve new log messages.

        Returns:
            List of log lines (may be empty if no new logs)
        """
        logs = []
        while not self.log_queue.empty():
            try:
                logs.append(self.log_queue.get_nowait())
            except queue.Empty:
                break
        return logs

    # ========================================================================
    # File Dialogs
    # ========================================================================

    def select_files(self) -> Dict[str, Any]:
        """
        Open native file dialog to select multiple video files.

        Returns:
            dict: Response with selected file paths
                {
                    "success": bool,
                    "paths": List[str] or None,
                    "message": str (if error)
                }
        """
        windows = webview.windows
        if not windows:
            return {
                "success": False,
                "message": "No active window"
            }

        window = windows[0]

        # File filters must be a list/tuple of filter strings. A single string will be
        # iterated character-by-character by pywebview and cause parse errors (e.g., 'M').
        # Use semicolon-separated patterns without spaces for compatibility.
        # The same list a run takes (1.10.3, owner W750 A7; modules/media_discovery.py SUPPORTED_EXTENSIONS).
        from whisperjav.modules.media_discovery import media_file_filter
        file_types = [
            media_file_filter(),
            'All Files (*.*)'
        ]

        result = window.create_file_dialog(
            FileDialog.OPEN,
            allow_multiple=True,
            file_types=file_types
        )

        if result and len(result) > 0:
            return {
                "success": True,
                "paths": result
            }
        else:
            return {
                "success": False,
                "message": "No files selected"
            }

    def select_folder(self) -> Dict[str, Any]:
        """
        Open native folder dialog to select a folder.

        Returns:
            dict: Response with selected folder path
                {
                    "success": bool,
                    "path": str or None,
                    "message": str (if error)
                }
        """
        windows = webview.windows
        if not windows:
            return {
                "success": False,
                "message": "No active window"
            }

        window = windows[0]

        result = window.create_file_dialog(
            FileDialog.FOLDER
        )

        if result and len(result) > 0:
            return {
                "success": True,
                "path": result[0]
            }
        else:
            return {
                "success": False,
                "message": "No folder selected"
            }

    def select_output_directory(self) -> Dict[str, Any]:
        """
        Open native folder dialog to select output directory.

        Returns:
            dict: Response with selected directory path
                {
                    "success": bool,
                    "path": str or None,
                    "message": str (if error)
                }
        """
        return self.select_folder()

    # ── BYOP (Bring Your Own Provider) ──────────────────────────

    def select_xxl_exe(self) -> Dict[str, Any]:
        """Open file dialog to select Faster Whisper XXL executable."""
        windows = webview.windows
        if not windows:
            return {"success": False, "message": "No active window"}

        window = windows[0]
        file_types = [
            'Executable Files (*.exe)',
            'All Files (*.*)'
        ]

        result = window.create_file_dialog(
            FileDialog.OPEN,
            allow_multiple=False,
            file_types=file_types
        )

        if result and len(result) > 0:
            return {"success": True, "path": result[0]}
        return {"success": False, "message": "No file selected"}

    def get_byop_preferences(self) -> Dict[str, Any]:
        """Return persisted BYOP preferences from asr_config.json."""
        try:
            from whisperjav.config.manager import ConfigManager
            mgr = ConfigManager()
            prefs = mgr.get_ui_preferences()
            return prefs.get('byop', {})
        except Exception:
            return {}

    def save_byop_preferences(self, prefs: Dict[str, Any]) -> Dict[str, Any]:
        """Persist BYOP preferences (xxl_exe_path, xxl_extra_args) to asr_config.json."""
        try:
            from whisperjav.config.manager import ConfigManager
            mgr = ConfigManager()
            ui_prefs = mgr.get_ui_preferences()
            byop = ui_prefs.get('byop', {})
            byop.update(prefs)
            ui_prefs['byop'] = byop
            mgr.update_ui_preferences(ui_prefs)
            mgr.save_config()
            return {"success": True}
        except Exception as e:
            return {"success": False, "message": str(e)}

    def open_output_folder(self, path: str) -> Dict[str, Any]:
        """
        Open output folder in file explorer.

        Args:
            path: Directory path to open

        Returns:
            dict: Response with success status
        """
        try:
            folder = Path(path)
            folder.mkdir(parents=True, exist_ok=True)

            if sys.platform.startswith("win"):
                os.startfile(str(folder))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(folder)])
            else:
                subprocess.run(["xdg-open", str(folder)])

            return {
                "success": True,
                "message": "Folder opened"
            }
        except Exception as e:
            return {
                "success": False,
                "message": f"Cannot open folder: {e}"
            }

    # ========================================================================
    # Configuration & Defaults
    # ========================================================================

    def get_default_output_dir(self) -> str:
        """
        Get the default output directory path.

        Returns:
            Default output directory path
        """
        # Recompute to honor any environment changes during runtime
        self.default_output = str(_compute_default_output_dir())
        return self.default_output

    def get_version(self) -> Dict[str, Any]:
        """
        Get WhisperJAV version information.

        Returns:
            dict: Version information
                {
                    "success": bool,
                    "version": str,  # Display version (e.g., "1.7.4")
                    "version_info": dict  # Full version metadata
                }
        """
        try:
            from whisperjav.__version__ import (
                __version__,
                __version_display__,
                __version_info__,
            )
            return {
                "success": True,
                "version": __version_display__,
                "version_pep440": __version__,
                "version_info": __version_info__,
            }
        except ImportError:
            # Fallback if version module not found
            return {
                "success": False,
                "version": "unknown",
                "message": "Could not load version information"
            }

    # ========================================================================
    # Component Introspection (v3.0 - Dynamic GUI support)
    # ========================================================================

    def get_available_components(self) -> Dict[str, Any]:
        """
        Get all available components for dynamic GUI population.

        Returns:
            dict with 'asr', 'vad', 'features' lists
        """
        try:
            from whisperjav.config.components import get_all_components
            return {
                "success": True,
                "components": get_all_components()
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_component_schema(self, component_type: str, name: str) -> Dict[str, Any]:
        """
        Get parameter schema for a specific component.

        Args:
            component_type: 'asr', 'vad', or 'features'
            name: Component name

        Returns:
            dict with parameter schema
        """
        try:
            from whisperjav.config.components import get_component
            component = get_component(component_type, name)
            return {
                "success": True,
                "schema": component.get_schema(),
                "metadata": component.to_dict()
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_legacy_pipelines(self) -> Dict[str, Any]:
        """
        Get available legacy pipeline names and info.

        Returns:
            dict with pipeline information
        """
        try:
            from whisperjav.config.legacy import LEGACY_PIPELINES, list_legacy_pipelines
            return {
                "success": True,
                "pipelines": list_legacy_pipelines(),
                "info": LEGACY_PIPELINES
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_component_defaults(self, component_type: str, name: str) -> Dict[str, Any]:
        """
        Get default parameter values for a component.

        Args:
            component_type: 'asr', 'vad', or 'features'
            name: Component name

        Returns:
            dict with default parameter values
        """
        try:
            from whisperjav.config.components import get_component
            component = get_component(component_type, name)

            # Get defaults from the balanced preset or Options defaults
            if hasattr(component, 'presets') and 'balanced' in component.presets:
                defaults = component.presets['balanced'].model_dump()
            else:
                # Fall back to Options class defaults
                defaults = component.Options().model_dump()

            return {
                "success": True,
                "defaults": defaults
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_speech_segmenter_backends(self) -> Dict[str, Any]:
        """
        Get available speech segmenter backends with availability status.

        Returns:
            dict with backends list, each containing:
                - name: backend identifier
                - display_name: human-readable name
                - available: boolean
                - install_hint: installation instructions if not available
        """
        try:
            from whisperjav.modules.speech_segmentation import SpeechSegmenterFactory
            backends = SpeechSegmenterFactory.get_available_backends()
            return {
                "success": True,
                "backends": backends
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_speech_enhancer_backends(self) -> Dict[str, Any]:
        """
        Get available speech enhancer backends with availability status.

        Returns:
            dict with backends list, each containing:
                - name: backend identifier
                - display_name: human-readable name
                - available: boolean
                - install_hint: installation instructions if not available
        """
        try:
            from whisperjav.modules.speech_enhancement import SpeechEnhancerFactory
            backends = SpeechEnhancerFactory.get_available_backends()
            return {
                "success": True,
                "backends": backends
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    # ========================================================================
    # Schema Endpoints for Customize Modal (Phase 1 - GUI Enhancement)
    # ========================================================================

    def _load_tool_yaml(self, filename: str) -> Dict[str, Any]:
        """Load a tool YAML config file from v4/ecosystems/tools directory."""
        import yaml

        tools_dir = Path(__file__).parent.parent / "config" / "v4" / "ecosystems" / "tools"
        yaml_path = tools_dir / filename

        if not yaml_path.exists():
            return {}

        try:
            with open(yaml_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception:
            return {}

    # Widget hints for faster-whisper's built-in VAD. The DEFAULTS are not here --
    # they come from the FasterWhisperVAD preset for the pass's sensitivity, so this
    # table and the runtime cannot drift.
    _NATIVE_VAD_GUI = {
        "threshold": {
            "widget": "slider", "min": 0.05, "max": 0.95, "step": 0.05,
            "data_type": "float", "label": "Speech Threshold", "group": "detection",
            "description": "Probability above which a 32 ms window counts as speech. "
                           "Lower catches quieter, breathier speech and more noise.",
        },
        "min_speech_duration_ms": {
            "widget": "spinner", "min": 0, "max": 5000, "step": 10,
            "data_type": "int", "label": "Min Speech (ms)", "group": "detection",
            "description": "Speech shorter than this is discarded.",
        },
        "min_silence_duration_ms": {
            "widget": "spinner", "min": 0, "max": 5000, "step": 50,
            "data_type": "int", "label": "Min Silence (ms)", "group": "detection",
            "description": "Silence shorter than this does not split a speech chunk.",
        },
        "max_speech_duration_s": {
            "widget": "slider", "min": 1.0, "max": 60.0, "step": 1.0,
            "data_type": "float", "label": "Max Speech (s)", "group": "grouping",
            "description": "A speech chunk longer than this is split. A subtitle-length "
                           "knob: it does not change how fast the ASR model runs.",
        },
        "speech_pad_ms": {
            "widget": "spinner", "min": 0, "max": 2000, "step": 50,
            "data_type": "int", "label": "Speech Padding (ms)", "group": "grouping",
            "description": "Padding kept on each side of a detected speech chunk.",
        },
    }

    def _native_vad_schema(self, backend: str) -> Dict[str, Any]:
        """Parameter schema for faster-whisper's built-in VAD (v1.9.2)."""
        try:
            from whisperjav.config.components.vad.faster_whisper_vad import FasterWhisperVAD
            from whisperjav.modules.silero_vad_adapter import (
                DEFAULT_VAD_VERSION, VAD_VERSION_LABELS,
            )
        except Exception as e:  # pragma: no cover - defensive
            return {"success": False, "error": f"Could not load native VAD schema: {e}"}

        presets = {
            name: {k: v for k, v in FasterWhisperVAD.get_preset(name).model_dump().items()
                   if k != "version" and v is not None}
            for name in ("conservative", "balanced", "aggressive")
        }
        defaults = presets["balanced"]
        parameters = self._convert_gui_hints_to_schema(self._NATIVE_VAD_GUI, defaults)
        version_list = ", ".join(VAD_VERSION_LABELS)
        return {
            "success": True,
            "backend": backend,
            "display_name": "Internal FW Silero VAD",
            "description": (
                "Faster-Whisper finds the speech itself, in one pass over each scene. "
                "The Balanced pipeline uses this and nothing else since v1.9.2."
            ),
            "info_message": (
                f"Pick the version in this pass's row above ({version_list}). "
                f"The default is {DEFAULT_VAD_VERSION}. The settings below apply to "
                "whichever version you pick."
            ),
            "parameters": parameters,
            "defaults": defaults,
            "presets": presets,
            "groups": self._extract_groups(self._NATIVE_VAD_GUI),
        }

    def _convert_gui_hints_to_schema(self, gui_hints: Dict, spec: Dict) -> Dict[str, Any]:
        """Convert YAML gui hints to frontend schema format."""
        schema = {}

        for param_name, hints in gui_hints.items():
            # Get default value from spec
            default = spec.get(param_name)

            schema[param_name] = {
                "type": hints.get("widget", "text"),
                "label": hints.get("label", param_name.replace("_", " ").title()),
                "description": hints.get("description", ""),
                "group": hints.get("group", "general"),
                "default": default,
            }

            # Determine original data type — declared in YAML (primary) or inferred (fallback)
            declared_type = hints.get("data_type")
            if declared_type:
                schema[param_name]["original_type"] = declared_type
            elif default is not None:
                # Fallback: infer from Python default (bool MUST come before int)
                if isinstance(default, bool):
                    schema[param_name]["original_type"] = "bool"
                elif isinstance(default, int):
                    schema[param_name]["original_type"] = "int"
                elif isinstance(default, float):
                    schema[param_name]["original_type"] = "float"

            # Add widget-specific properties
            if hints.get("widget") == "slider":
                schema[param_name].update({
                    "min": hints.get("min", 0),
                    "max": hints.get("max", 1),
                    "step": hints.get("step", 0.1),
                })
            elif hints.get("widget") == "dropdown":
                schema[param_name]["options"] = hints.get("options", [])
            elif hints.get("widget") in ("spinner", "number"):
                schema[param_name].update({
                    "min": hints.get("min", 0),
                    "max": hints.get("max", 100),
                    "step": hints.get("step", 1),
                })

        return schema

    def _extract_groups(self, gui_hints: Dict) -> Dict[str, List[str]]:
        """Extract parameter groups from gui hints."""
        groups = {}
        for param_name, hints in gui_hints.items():
            group = hints.get("group", "general")
            if group not in groups:
                groups[group] = []
            groups[group].append(param_name)
        return groups

    def get_segmenter_schema(self, backend: str) -> Dict[str, Any]:
        """
        Get parameter schema for a speech segmenter backend.

        Args:
            backend: Segmenter name (silero, ten, whisper-vad, etc.)

        Returns:
            Schema dict with parameters, defaults, and presets
        """
        yaml_files = {
            "silero": "silero-speech-segmentation.yaml",
            "silero-v3.1": "silero-speech-segmentation.yaml",
            "silero-v4.0": "silero-speech-segmentation.yaml",
            "ten": "ten-speech-segmentation.yaml",
            "whisper-vad": "whisper-vad-speech-segmentation.yaml",
            "whisper-vad-tiny": "whisper-vad-speech-segmentation.yaml",
            "whisper-vad-base": "whisper-vad-speech-segmentation.yaml",
            "whisper-vad-small": "whisper-vad-speech-segmentation.yaml",
            "whisper-vad-medium": "whisper-vad-speech-segmentation.yaml",
            "nemo": "nemo-speech-segmentation.yaml",
            "nemo-lite": "nemo-speech-segmentation.yaml",
            "silero-v6.2": "silero-v6-speech-segmentation.yaml",
            "whisperseg": "whisperseg-speech-segmentation.yaml",
            "firered-vad": "firered-vad-speech-segmentation.yaml",  # v1.9.0; installed by default since v1.9.2
            # 1.10.2 (owner W594, W596): CrispASR's diarization methods
            "sortformer": "sortformer-speech-segmentation.yaml",
            "pyannote": "pyannote-speech-segmentation.yaml",
        }

        # v1.9.2: "faster-whisper" is not an external segmenter and has no tool YAML
        # -- it is the recognizer's OWN VAD, and its parameters are faster-whisper
        # VadOptions. The balanced pipeline uses nothing else since v1.9.2, so this
        # branch is what the Customize > Segmenter tab shows for every balanced pass.
        # Built from the FasterWhisperVAD Pydantic component, the single source of
        # truth for those values; before this the tab returned "Unknown segmenter
        # backend: faster-whisper".
        if backend == "faster-whisper":
            return self._native_vad_schema(backend)

        # Handle "none" backend
        if backend == "none":
            return {
                "success": True,
                "backend": "none",
                "display_name": "None (Skip Speech Segmentation)",
                "description": "Process entire scene without speech segmentation",
                "parameters": {},
                "defaults": {},
                "info_message": "Audio will be processed without VAD segmentation. "
                               "This may result in less accurate timing but faster processing.",
            }

        yaml_file = yaml_files.get(backend)
        if not yaml_file:
            return {
                "success": False,
                "error": f"Unknown segmenter backend: {backend}"
            }

        try:
            config = self._load_tool_yaml(yaml_file)
            if not config:
                return {
                    "success": False,
                    "error": f"Could not load config for {backend}"
                }

            return {
                "success": True,
                "backend": backend,
                "display_name": config.get("metadata", {}).get("displayName", backend),
                "description": config.get("metadata", {}).get("description", ""),
                "parameters": self._convert_gui_hints_to_schema(
                    config.get("gui", {}),
                    config.get("spec", {})
                ),
                "defaults": config.get("spec", {}),
                "presets": config.get("presets", {}),
                "groups": self._extract_groups(config.get("gui", {})),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_enhancer_schema(self, backend: str) -> Dict[str, Any]:
        """
        Get parameter schema for a speech enhancer backend.

        Args:
            backend: Enhancer name (ffmpeg-dsp, zipenhancer, htdemucs, mel-band-roformer, mini-bs-roformer)

        Returns:
            Schema dict with parameters and options
        """
        # FFmpeg DSP has hardcoded schema (effects are not in YAML)
        if backend == "ffmpeg-dsp":
            return {
                "success": True,
                "backend": "ffmpeg-dsp",
                "display_name": "FFmpeg DSP (Audio Filters)",
                "description": "Traditional audio processing filters for noise reduction and normalization",
                "parameters": {
                    "effects": {
                        "type": "checkbox_list",
                        "label": "Audio Effects",
                        "description": "Select effects to apply (order matters)",
                        "options": [
                            {"value": "loudnorm", "label": "Loudness Normalize",
                             "description": "EBU R128 normalization (-16 LUFS)"},
                            {"value": "normalize", "label": "Dynamic Normalize",
                             "description": "Normalize audio dynamics"},
                            {"value": "compress", "label": "Compress",
                             "description": "Dynamic range compression"},
                            {"value": "denoise", "label": "Denoise",
                             "description": "FFT-based noise reduction"},
                            {"value": "highpass", "label": "High-pass (80Hz)",
                             "description": "Remove low frequency rumble"},
                            {"value": "lowpass", "label": "Low-pass (8kHz)",
                             "description": "Remove high frequency hiss"},
                            {"value": "deess", "label": "De-ess",
                             "description": "Reduce sibilants",
                             "warning": "Not recommended for Japanese - removes し/す/せ sounds"},
                            {"value": "amplify", "label": "Amplify (+3dB)",
                             "description": "Volume boost"},
                        ],
                        "default": ["loudnorm"],
                    }
                },
                "defaults": {"effects": ["loudnorm"]},
            }

        # ZipEnhancer schema
        if backend == "zipenhancer":
            return {
                "success": True,
                "backend": "zipenhancer",
                "display_name": "ZipEnhancer",
                "description": "Lightweight SOTA speech enhancement (16kHz)",
                "parameters": {
                    "model": {
                        "type": "dropdown",
                        "label": "Backend",
                        "description": "Inference backend",
                        "options": [
                            {"value": "torch", "label": "PyTorch (GPU)"},
                        ],
                        "default": "torch",
                    },
                    "device": {
                        "type": "dropdown",
                        "label": "Device",
                        "options": [
                            {"value": "auto", "label": "Auto (the GPU when one can be used, else the CPU)"},
                            {"value": "cuda", "label": "NVIDIA GPU (CUDA)"},
                            {"value": "cpu", "label": "CPU (not accelerated)"},
                        ],
                        "default": "auto",
                    },
                },
                "defaults": {"model": "torch", "device": "auto"},
            }

        # 1.10.2 (owner W602 5): the speech enhancers without settings show their name, their menu description and
        # one line, instead of "Failed to load enhancer schema" (htdemucs had the same fault before).
        no_settings = {
            "mel-band-roformer": ("Mel-Band-RoFormer",
                                  "Isolates the voice from music and effects; run by CrispASR. Its 457 MB model is "
                                  "downloaded from Hugging Face the first time. Fast on an NVIDIA GPU, very slow on "
                                  "the CPU. If it cannot run, the run stops and says so."),
            "mini-bs-roformer": ("Mini-BS-RoFormer",
                                 "Isolates the voice from music and effects; run by CrispASR. Its 92 MB model is "
                                 "downloaded from Hugging Face the first time. If it cannot run, the run stops and "
                                 "says so."),
            "htdemucs": ("htdemucs (Demucs v4)",
                         "Isolates the voice from music and effects. Installed with WhisperJAV; its 84 MB model is "
                         "fetched once on first use, from Meta's site rather than Hugging Face. If it cannot run, the "
                         "run stops and says so."),
        }
        if backend in no_settings:
            display_name, description = no_settings[backend]
            return {
                "success": True,
                "backend": backend,
                "display_name": display_name,
                "description": description,
                "parameters": {},
                "defaults": {},
                "info_message": "This speech enhancer has no settings.",
            }

        # None (passthrough)
        if backend == "none":
            return {
                "success": True,
                "backend": "none",
                "display_name": "None (Skip Enhancement)",
                "description": "No audio enhancement applied",
                "parameters": {},
                "defaults": {},
                "info_message": "Audio will be processed without denoising or enhancement. "
                               "This is fastest but may produce lower quality on noisy audio.",
            }

        return {
            "success": False,
            "error": f"Unknown enhancer backend: {backend}"
        }

    def get_scene_detector_schema(self, backend: str, pipeline: str = None) -> Dict[str, Any]:
        """
        Get parameter schema for a scene detector backend.

        Args:
            backend: Detector name (auditok, silero, semantic, none, rscn)
            pipeline: The pass's pipeline; rscn shows that pipeline's preset (1.10.1). Ignored by the others.

        Returns:
            Schema dict with parameters
        """
        if backend == "rscn":
            return self._rscn_scene_schema(pipeline)

        if backend == "none":
            return {
                "success": True,
                "backend": "none",
                "display_name": "None (Skip Scene Detection)",
                "description": "Process entire audio as single scene",
                "parameters": {},
                "defaults": {},
                "info_message": "The entire audio file will be processed as a single scene. "
                               "This may cause issues with long files (>30 minutes).",
            }

        # Dynamic lookup via naming convention: {backend}-scene-detection.yaml
        yaml_file = f"{backend}-scene-detection.yaml"

        try:
            config = self._load_tool_yaml(yaml_file)
            if not config:
                return {
                    "success": False,
                    "error": f"Could not load config for {backend}"
                }

            return {
                "success": True,
                "backend": backend,
                "display_name": config.get("metadata", {}).get("displayName", backend),
                "description": config.get("metadata", {}).get("description", ""),
                "parameters": self._convert_gui_hints_to_schema(
                    config.get("gui", {}),
                    config.get("spec", {})
                ),
                "defaults": config.get("spec", {}),
                "presets": config.get("presets", {}),
                "groups": self._extract_groups(config.get("gui", {})),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    # R-SCN (owner W448-W455; docs/plans/design/2026-11-02-rscn-design.md section 15): the Customize Scene tab of a
    # pass whose scene detector is rscn. The CONTROLS (widget, label, description, group) come from
    # rscn-scene-detection.yaml like the other detectors'; the DEFAULTS come from the detector's own settings
    # (rscn/settings.py, the pipeline's preset), never from the YAML, so the tab and the run cannot drift. Each control
    # is one Customize value rscn_<setting>, sent in --passN-params; a setting without a control stays reachable from
    # the command line. Light: no model, no CrispASR.
    RSCN_YAML = "rscn-scene-detection.yaml"

    def _rscn_gui_hints(self) -> Dict[str, Any]:
        return dict((self._load_tool_yaml(self.RSCN_YAML) or {}).get("gui") or {})

    @staticmethod
    def _rscn_defaults(pipeline: Optional[str], hints: Dict[str, Any]) -> Dict[str, Any]:
        """The value of each control for the pipeline's preset, keyed rscn_<setting>."""
        from whisperjav.modules.scene_detection_backends.rscn.settings import PREFIX, RSCNSettings
        values = RSCNSettings.for_pipeline(pipeline).as_dict()
        return {key: values[key[len(PREFIX):]] for key in hints
                if str(key).startswith(PREFIX) and key[len(PREFIX):] in values}

    def _rscn_scene_schema(self, pipeline: Optional[str] = None) -> Dict[str, Any]:
        try:
            config = self._load_tool_yaml(self.RSCN_YAML)
            hints = config.get("gui") or {}
            if not hints:
                return {"success": False, "error": f"Could not load config for rscn ({self.RSCN_YAML})"}
            defaults = self._rscn_defaults(pipeline, hints)
            return {
                "success": True,
                "backend": "rscn",
                "display_name": config.get("metadata", {}).get("displayName", "rscn"),
                "description": config.get("metadata", {}).get("description", ""),
                "parameters": self._convert_gui_hints_to_schema(hints, defaults),
                "defaults": defaults,
                "presets": {},
                "groups": self._extract_groups(hints),
            }
        except Exception as e:  # noqa: BLE001 -- the tab says what failed
            return {"success": False, "error": str(e)}

    def get_available_backends(self) -> Dict[str, Any]:
        """
        Get all available backends with availability status.

        Returns:
            Dict with segmenters, enhancers, and scene_detectors lists
        """
        try:
            from whisperjav.modules.speech_segmentation import SpeechSegmenterFactory
            from whisperjav.modules.speech_enhancement import SpeechEnhancerFactory
            from whisperjav.modules.scene_detection_backends import SceneDetectorFactory

            return {
                "success": True,
                "segmenters": SpeechSegmenterFactory.get_available_backends(),
                "enhancers": SpeechEnhancerFactory.get_available_backends(),
                "scene_detectors": SceneDetectorFactory.get_available_backends(),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def validate_ensemble_config(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate ensemble configuration before processing.

        Args:
            options: Ensemble configuration options

        Returns:
            dict with validation result and any errors
        """
        errors = []
        warnings = []

        try:
            from whisperjav.config.components import get_component, get_all_components

            # Check required fields
            if not options.get('inputs'):
                errors.append({
                    "field": "inputs",
                    "message": "At least one input file is required"
                })

            # Validate ASR selection
            asr_name = options.get('asr', '')
            if not asr_name:
                errors.append({
                    "field": "asr",
                    "message": "Please select an ASR engine"
                })
            else:
                try:
                    get_component('asr', asr_name)
                except Exception:
                    errors.append({
                        "field": "asr",
                        "message": f"Unknown ASR component: {asr_name}"
                    })

            # Validate VAD selection (can be 'none')
            vad_name = options.get('vad', 'none')
            if vad_name and vad_name != 'none':
                try:
                    get_component('vad', vad_name)
                except Exception:
                    errors.append({
                        "field": "vad",
                        "message": f"Unknown VAD component: {vad_name}"
                    })

            # Validate features
            features = options.get('features', [])
            for feature_name in features:
                try:
                    get_component('features', feature_name)
                except Exception:
                    errors.append({
                        "field": f"features.{feature_name}",
                        "message": f"Unknown feature: {feature_name}"
                    })

            # Validate overrides against component schemas
            overrides = options.get('overrides', {})
            for key, value in overrides.items():
                # Parse key like "asr.beam_size" or "vad.threshold"
                parts = key.split('.', 1)
                if len(parts) != 2:
                    errors.append({
                        "field": f"overrides.{key}",
                        "message": f"Invalid override key format: {key}"
                    })
                    continue

                comp_type, param_name = parts

                # Map component type
                if comp_type == 'asr':
                    comp_name = asr_name
                elif comp_type == 'vad':
                    comp_name = vad_name
                elif comp_type == 'features':
                    # For features, extract feature name from param
                    # e.g., "features.scene_detection.max_duration_s"
                    feature_parts = param_name.split('.', 1)
                    if len(feature_parts) == 2:
                        comp_name = feature_parts[0]
                        param_name = feature_parts[1]
                        comp_type = 'features'
                    else:
                        continue
                else:
                    continue

                # Validate parameter value against schema
                if comp_name and comp_name != 'none':
                    try:
                        component = get_component(comp_type, comp_name)
                        schema = component.get_schema()

                        # Find parameter in schema
                        param_schema = None
                        for p in schema:
                            if p['name'] == param_name:
                                param_schema = p
                                break

                        if param_schema and 'constraints' in param_schema:
                            constraints = param_schema['constraints']
                            if 'ge' in constraints and value < constraints['ge']:
                                errors.append({
                                    "field": f"overrides.{key}",
                                    "message": f"Value {value} is below minimum {constraints['ge']}"
                                })
                            if 'le' in constraints and value > constraints['le']:
                                errors.append({
                                    "field": f"overrides.{key}",
                                    "message": f"Value {value} exceeds maximum {constraints['le']}"
                                })
                    except Exception:
                        pass  # Skip validation if component not found

            if errors:
                return {
                    "valid": False,
                    "errors": errors,
                    "warnings": warnings
                }

            return {
                "valid": True,
                "errors": [],
                "warnings": warnings
            }

        except Exception as e:
            return {
                "valid": False,
                "errors": [{"field": "general", "message": str(e)}],
                "warnings": []
            }

    @_one_start_at_a_time("_start_lock", _RUN_START_BUSY)
    def start_ensemble_process(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """
        Start WhisperJAV subprocess with ensemble configuration.

        Args:
            options: Ensemble configuration options:
                - inputs: List[str] - Input files/folders
                - asr: str - ASR component name
                - vad: str - VAD component name (or 'none')
                - features: List[str] - Feature names
                - overrides: Dict[str, Any] - Parameter overrides
                - output_dir: str - Output directory
                - task: str - Task type (transcribe/translate)
                - language: str - Source language
                - temp_dir: str - Temp directory (optional)
                - keep_temp: bool - Keep temp files
                - verbosity: str - Verbosity level

        Returns:
            dict: Response with success status and message
        """
        # Check if already running
        if self.process is not None:
            return {
                "success": False,
                "message": "Process already running"
            }

        # Validate configuration first
        validation = self.validate_ensemble_config(options)
        if not validation.get('valid', False):
            error_msgs = [e['message'] for e in validation.get('errors', [])]
            return {
                "success": False,
                "message": "Invalid configuration: " + "; ".join(error_msgs)
            }

        try:
            # Build ensemble-specific arguments
            self._run_options = dict(options)
            args = self._build_ensemble_args(options)
            if options.get('run_on_cpu'):  # "Run on the CPU this time" (design 22.9.2, D-G)
                args = _with_device_cpu(args)
            args = self._with_log_file(args, options)   # owner W511 2: the GUI run's log file
            self._last_start = ("start_ensemble_process", dict(options))

            # Construct command
            cmd = [sys.executable, "-X", "utf8", "-m", "whisperjav.main", *args]

            # Force UTF-8 stdio
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env[GUI_MARKERS_ENV] = "1"  # the CLI prints progress markers only for GUI runs
            env["PYTHONIOENCODING"] = "utf-8:replace"

            # Log command
            cmd_display = display_command("whisperjav.main", args)   # an API key shown masked (1.10.3)
            self.log_queue.put(f"\n> {cmd_display}\n")

            # Start subprocess
            self.process = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            # Update status
            self.status = "running"
            self.exit_code = None
            self._process_started_at = time.time()
            self._run_summary = None
            self._reset_transcribe_progress_state()

            # Start log streaming thread
            self._stream_thread = threading.Thread(
                target=self._stream_output,
                daemon=True
            )
            self._stream_thread.start()

            return {
                "success": True,
                "message": "Ensemble process started successfully",
                "command": cmd_display
            }

        except ValueError as e:
            return {
                "success": False,
                "message": str(e)
            }
        except Exception as e:
            self.status = "error"
            return {
                "success": False,
                "message": f"Failed to start ensemble process: {e}"
            }

    def _build_ensemble_args(self, options: Dict[str, Any]) -> List[str]:
        """
        Build CLI arguments for ensemble processing.

        Args:
            options: Ensemble configuration options

        Returns:
            List of CLI arguments
        """
        args = []

        # Inputs (required)
        inputs = options.get('inputs', [])
        if not inputs:
            raise ValueError("Please add at least one file or folder.")
        args.extend(inputs)

        # Ensemble mode uses direct component specification
        # Use --asr, --vad flags instead of --mode
        asr = options.get('asr', 'faster_whisper')
        args += ["--asr", asr]

        vad = options.get('vad', 'none')
        args += ["--vad", vad]

        # Features
        features = options.get('features', [])
        if features:
            args += ["--features", ",".join(features)]

        # Language settings
        language = options.get('language', 'ja')
        args += ["--language", language]

        task = options.get('task', 'transcribe')
        args += ["--task", task]

        # Output directory
        output_dir = self._output_dir(options)
        args += ["--output-dir", output_dir]

        # Parameter overrides - pass as JSON
        overrides = options.get('overrides', {})
        if overrides:
            import json
            args += ["--overrides", json.dumps(overrides)]

        # Optional paths
        temp_dir = options.get('temp_dir', '').strip()
        if temp_dir:
            args += ["--temp-dir", temp_dir]

        if options.get('keep_temp', False):
            args += ["--keep-temp"]

        if options.get('skip_existing', False):
            args += ["--skip-existing"]

        # Run-outcome contract: same words and same rule as the CLI's --fail-on.
        _fail_on = [s for s in ("empty", "suspect") if options.get(f"fail_on_{s}", False)]
        if _fail_on:
            args += ["--fail-on", ",".join(_fail_on)]
        # 1.10.3 (owner W753 CL2, W754): the subtitle sanitization gate (Advanced Options); strict, the default, adds nothing.
        if options.get("subs_sanitization_gate") == "relaxed":
            args += ["--subs-sanitization-gate", "relaxed"]

        # Per-scene ASR telemetry is on by default; the checkbox only opts out.
        if options.get('asr_telemetry', True) is False:
            args += ["--no-asr-telemetry"]

        # #415: downloaded Hugging Face models only (HF_HUB_OFFLINE=1 in the child and its workers).
        if options.get('offline_mode', False):
            args += ["--offline"]

        # v1.9.2 (CFF1): recogniser refresh budget in minutes of scene audio (0 = never).
        _mr = options.get('model_refresh_audio_minutes')
        if _mr not in (None, ''):
            args += ["--model-refresh-audio-minutes", str(_mr)]

        # Verbosity
        verbosity = options.get('verbosity', 'summary')
        if verbosity:
            args += ["--verbosity", verbosity]

        return args

    # ========================================================================
    # Transformers Pipeline Methods
    # ========================================================================

    def _load_hf_models_registry(self) -> Dict[str, Any]:
        """
        Load HuggingFace models registry from YAML config.

        Returns:
            Dict with 'models' list and 'default_model' string.
            Falls back to hardcoded defaults if file not found or invalid.
        """
        import yaml

        # Default fallback if registry loading fails
        # NOTE: Default model must match GUI label "transformers (HF kotoba-bilingual 6GB VRAM)"
        fallback = {
            "default_model": "kotoba-tech/kotoba-whisper-bilingual-v1.0",
            "models": [
                {"id": "kotoba-tech/kotoba-whisper-bilingual-v1.0", "label": "Kotoba Bilingual v1.0 (Recommended)", "category": "kotoba"},
                {"id": "kotoba-tech/kotoba-whisper-v2.2", "label": "Kotoba v2.2 (Japanese only)", "category": "kotoba"},
                {"id": "kotoba-tech/kotoba-whisper-v2.0", "label": "Kotoba v2.0", "category": "kotoba"},
                {"id": "openai/whisper-large-v3-turbo", "label": "Whisper Large v3 Turbo", "category": "openai"},
            ]
        }

        # Locate registry file relative to this module
        registry_path = (
            Path(__file__).parent.parent /
            "config" / "v4" / "ecosystems" / "transformers" / "hf_models_registry.yaml"
        )

        if not registry_path.exists():
            # Try alternate path (if running from different location)
            alt_path = REPO_ROOT / "whisperjav" / "config" / "v4" / "ecosystems" / "transformers" / "hf_models_registry.yaml"
            if alt_path.exists():
                registry_path = alt_path
            else:
                return fallback

        try:
            with open(registry_path, "r", encoding="utf-8") as f:
                registry = yaml.safe_load(f)

            if not registry or "models" not in registry:
                return fallback

            return {
                "default_model": registry.get("default_model", fallback["default_model"]),
                "models": registry.get("models", fallback["models"])
            }

        except Exception:
            # YAML parse error or other issue - fall back silently
            return fallback

    def get_transformers_schema(self) -> Dict[str, Any]:
        """
        Get parameter schema for Transformers pipeline customize modal.

        Returns the schema used by the frontend to generate the customize
        modal UI for Transformers/HuggingFace pipeline parameters.

        Model options are loaded from the v4 config registry at:
        whisperjav/config/v4/ecosystems/transformers/hf_models_registry.yaml
        """
        # Load models from v4 config registry
        registry = self._load_hf_models_registry()

        # Convert registry format to dropdown options format
        # Registry: {"id": "...", "label": "..."} -> Options: {"value": "...", "label": "..."}
        model_options = [
            {"value": m["id"], "label": m["label"]}
            for m in registry["models"]
        ]
        default_model = registry["default_model"]

        return {
            "success": True,
            "schema": {
                "model": {
                    "model_id": {
                        "type": "dropdown",
                        "label": "Model",
                        "options": model_options,
                        "default": default_model
                    },
                    "device": {
                        "type": "dropdown",
                        "label": "Device",
                        "options": [
                            {"value": "auto", "label": "Auto (the GPU when one can be used, else the CPU)"},
                            {"value": "cuda", "label": "NVIDIA GPU (CUDA)"},
                            {"value": "cpu", "label": "CPU (not accelerated)"},
                        ],
                        "default": "auto"
                    },
                    "dtype": {
                        "type": "dropdown",
                        "label": "Data Type",
                        "options": [
                            {"value": "auto", "label": "Auto"},
                            {"value": "float16", "label": "Float16 (faster)"},
                            {"value": "bfloat16", "label": "BFloat16"},
                            {"value": "float32", "label": "Float32 (slower)"},
                        ],
                        "default": "auto"
                    },
                },
                "chunking": {
                    "chunk_length_s": {
                        "type": "slider",
                        "label": "Chunk Length (s)",
                        "min": 5,
                        "max": 30,
                        "step": 1,
                        "default": 15
                    },
                    "stride_length_s": {
                        "type": "slider",
                        "label": "Stride Length (s)",
                        "min": 0,
                        "max": 10,
                        "step": 0.5,
                        "default": 0  # 0 means auto-calculate as chunk/6
                    },
                    "batch_size": {
                        "type": "slider",
                        "label": "Batch Size",
                        "min": 1,
                        "max": 32,
                        "step": 1,
                        "default": 16
                    },
                },
                "quality": {
                    "beam_size": {
                        "type": "slider",
                        "label": "Beam Size",
                        "min": 1,
                        "max": 10,
                        "step": 1,
                        "default": 5
                    },
                    "temperature": {
                        "type": "slider",
                        "label": "Temperature",
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.1,
                        "default": 0.0
                    },
                    "attn_implementation": {
                        "type": "dropdown",
                        "label": "Attention",
                        "options": [
                            {"value": "sdpa", "label": "SDPA (fastest)"},
                            {"value": "flash_attention_2", "label": "Flash Attention 2"},
                            {"value": "eager", "label": "Eager (slowest)"},
                        ],
                        "default": "sdpa"
                    },
                    "timestamps": {
                        "type": "dropdown",
                        "label": "Timestamps",
                        "options": [
                            {"value": "segment", "label": "Segment-level"},
                            {"value": "word", "label": "Word-level"},
                        ],
                        "default": "segment"
                    },
                },
                "scene": {
                    "scene": {
                        "type": "dropdown",
                        "label": "Scene Detection",
                        "options": [
                            {"value": "none", "label": "None (process whole file)"},
                            {"value": "auditok", "label": "Auditok (energy-based)"},
                            {"value": "silero", "label": "Silero (neural VAD)"},
                        ],
                        "default": "none"
                    },
                },
            }
        }

    # Segmenters whose backend does not enforce a longest-segment cap (Silero
    # v3.1/v4.0 ignore max_speech_duration_s, config/components/vad/silero.py),
    # and the dialog levers only WhisperSeg has.
    _NO_MAX_SPEECH_SEGMENTERS = ("silero", "silero-v3.1", "silero-v4.0", "none")
    _WHISPERSEG_ONLY_LEVERS = ("vad_decoder", "vad_grow_floor", "vad_gap_merge_ms")

    def get_qwen_schema(self, sensitivity: str = "balanced",
                        generator_backend: str = "qwen3",
                        segmenter: str = "whisperseg") -> Dict[str, Any]:
        """
        Get parameter schema for the Qwen / ChronosJAV customize modal.

        v1.9.4: the dialog shows what the pass will run, for its model,
        sensitivity AND speech segmenter, because Apply sends every shown value
        back as the user's choice; a wrong default would silently change the run.
        - Segmenter values (VAD Threshold, Max Speech Duration, and for
          WhisperSeg the Decoder / Grow Floor / Gap Cut) are resolved through
          config/chronosjav_vad.py, the same decision main.py and the ensemble
          worker make: ChronosJAV values for WhisperSeg, otherwise that
          segmenter's own sensitivity preset (e.g. TEN on the default pass 2),
          except the longest segment of TEN and FireRedVAD (4 s, 2026-10-08).
        - Controls a segmenter does not have are left out of the schema, so they
          are neither shown nor sent: the three WhisperSeg-only levers for other
          segmenters; Max Speech Duration for Silero v3.1/v4.0 and None; the VAD
          Threshold for None.
        - anime-whisper's pipeline values (Frame Gap, Max Group, Start/End Pad)
          come from its per-sensitivity table with WhisperSeg and from the
          segmenter's own preset otherwise (1.10.3), as in a run; its Silence Before
          Each Window is 0 with Silero (2026-10-09). Qwen3-ASR with WhisperSeg
          shows End Pad 0 (2026-10-09).
        Balanced is the fallback for an unknown sensitivity.
        """
        result = self._get_qwen_schema_base()
        if not result.get("success"):
            return result
        audio = result["schema"]["audio"]
        if generator_backend == "anime-whisper":
            from whisperjav.config.anime_whisper_vad import anime_leading_silence_default
            from whisperjav.config.chronosjav_vad import anime_whisper_group_defaults
            # v1.9.4 (owner, 2026-10-06): the lead-in silence and its off switch (0);
            # 0 by default with Silero (owner, 2026-10-09), as a run uses it.
            result["schema"]["generation"]["leading_silence_ms"] = {
                "type": "slider",
                "label": "Silence Before Each Window (ms)",
                "description": "Silence placed before every audio window sent to anime-whisper. It helped "
                               "the first words of a line come out right. Where each window starts and ends does not change. "
                               "0 turns it off.",
                "min": 0, "max": 500, "step": 50,
                "default": anime_leading_silence_default(segmenter),
            }
            # As a run takes them (1.10.3, owner W753 CL3): the anime-whisper table with WhisperSeg, otherwise the
            # segmenter's own preset (config/chronosjav_vad.py anime_whisper_group_defaults).
            aw = anime_whisper_group_defaults(segmenter, sensitivity)
            if "chunk_threshold_s" in aw:
                audio["chunk_threshold_ms"]["default"] = int(round(aw["chunk_threshold_s"] * 1000))
            if "max_group_duration_s" in aw:
                audio["max_group_duration"]["default"] = aw["max_group_duration_s"]
            if "start_pad_ms" in aw:
                audio["vad_start_pad"]["default"] = int(aw["start_pad_ms"])
            if "end_pad_ms" in aw:
                audio["vad_end_pad"]["default"] = int(aw["end_pad_ms"])
            # 1.10.2 (guide point d): anime-whisper always runs its own text cleaner (qwen_pipeline.py: the cleaner
            # follows the model; the Qwen3 cleaner is off), so the menu showed "Passthrough (no cleaning)" wrongly and
            # its choice had no effect. One entry, named for what runs; the value sent stays "passthrough" (unchanged).
            result["schema"]["alignment"]["assembly_cleaner"] = {
                "type": "dropdown",
                "label": "Text Cleaner",
                "description": "anime-whisper always uses its own text cleaner",
                "options": [{"value": "passthrough", "label": "anime-whisper's own text cleaner"}],
                "default": "passthrough",
            }

        # Qwen3-ASR + WhisperSeg: end pad 0 ms (owner, 2026-10-09), as a run uses it.
        from whisperjav.config.chronosjav_vad import chronosjav_end_pad_default
        _end_pad_default = chronosjav_end_pad_default(generator_backend, segmenter)
        if _end_pad_default is not None:
            audio["vad_end_pad"]["default"] = _end_pad_default

        segmenter = (segmenter or "whisperseg").strip().lower()
        if segmenter == "none":
            for key in ("vad_threshold", "max_speech_duration") + self._WHISPERSEG_ONLY_LEVERS:
                audio.pop(key, None)
            return result

        # 1.10.2 (owner W602 4): Sortformer and pyannote take no VAD threshold (CrispASR uses its own, 0.5), so the
        # control is not offered for them.
        from whisperjav.config.segmenter_presets import NO_THRESHOLD_SEGMENTERS
        if segmenter in NO_THRESHOLD_SEGMENTERS:
            audio.pop("vad_threshold", None)

        from whisperjav.config.chronosjav_vad import resolve_chronosjav_segmenter_config
        cfg = resolve_chronosjav_segmenter_config(generator_backend, segmenter, sensitivity)
        if cfg.get("threshold") is not None and "vad_threshold" in audio:
            audio["vad_threshold"]["default"] = float(cfg["threshold"])
        if segmenter == "whisperseg":
            if cfg.get("segmentation_decoder"):
                audio["vad_decoder"]["default"] = cfg["segmentation_decoder"]
            if cfg.get("grow_floor") is not None:
                audio["vad_grow_floor"]["default"] = float(cfg["grow_floor"])
            if cfg.get("gap_merge_ms") is not None:
                audio["vad_gap_merge_ms"]["default"] = int(cfg["gap_merge_ms"])
        else:
            for key in self._WHISPERSEG_ONLY_LEVERS:
                audio.pop(key, None)
        max_speech = cfg.get("max_speech_duration_s")
        if segmenter in self._NO_MAX_SPEECH_SEGMENTERS or max_speech is None:
            audio.pop("max_speech_duration", None)
        else:
            audio["max_speech_duration"]["default"] = float(max_speech)
        return result

    # The pass's aligner choices: the CrispASR aligners from the manifest (so the GUI and the run cannot
    # drift), then the PyTorch Qwen3-ForcedAligner. Each option names its backend; the Alignment tab
    # lists the options of the chosen backend. Labels and descriptions
    # approved by the owner as drafted (W268); design note 2026-10-28 sections 8-9, Q3, Q10.
    QWEN3_PYTORCH_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
    ALIGNER_NOT_MEASURED = "new in 1.10.0; not yet measured against reference subtitles"
    # The default aligner with the timing model was measured in tuning (owner W301).
    TIMING_MODEL_NEW = "new in 1.10.0"

    def _aligner_and_timing_schema(self) -> Dict[str, Any]:
        """The aligner backend, aligner model and timing model dropdowns of the Alignment tab."""
        from whisperjav.crispasr import install, manifest

        crisp_options = []
        for name, model in manifest.ALIGNER_MODELS.items():
            label = f"{name} — {model.label}, {install.mb(model.size)}"
            if name == manifest.DEFAULT_ALIGNER:
                label += " (recommended)"
            if name == "parakeet-ctc-ja":
                label += " — its times came back evenly spread in WhisperJAV's tests; not recommended"
            crisp_options.append({"value": name, "label": label, "backend": "crispasr"})
        timing = manifest.timing_model_for(None)
        return {
            "aligner_backend": {
                "type": "dropdown",
                "label": "Aligner Backend",
                "description": ("Times each character of the text the ASR model wrote. CrispASR aligners are "
                                f"{self.ALIGNER_NOT_MEASURED}; they run where this install's CrispASR runs."),
                "options": [
                    {"value": "crispasr", "label": "CrispASR (GGUF, recommended)"},
                    {"value": "qwen3", "label": "Qwen3 ForcedAligner (PyTorch)"},
                    {"value": "none", "label": "None (no aligner)"},
                ],
                "default": "crispasr",
            },
            "aligner_id": {
                "type": "dropdown",
                "label": "Aligner Model",
                "options": crisp_options + [
                    {"value": self.QWEN3_PYTORCH_ALIGNER, "label": "Qwen3-ForcedAligner-0.6B (PyTorch)",
                     "backend": "qwen3"},
                ],
                "default": manifest.DEFAULT_ALIGNER,
            },
            "timing_model": {
                "type": "dropdown",
                "label": "Timing Model (Whisper)",
                # 1.10.1 (owner W498 D1, W501 5): off by default; it splits only where an aligner timed the group.
                "description": ("Finds where speech starts and where a new sentence starts inside each VAD group; "
                                "its text is not used. Where no aligner gave a time, it moves the subtitle's start "
                                "to where speech starts; only where an aligner timed the group can two sentences "
                                "become two subtitles. "
                                f"{timing.label}, {install.mb(timing.size)}, downloaded on first use; "
                                f"{self.TIMING_MODEL_NEW}."),
                "options": [
                    {"value": timing.name, "label": timing.label},
                    {"value": "none", "label": "None (no timing model)"},
                ],
                "default": "none",   # 1.10.1: off by default (owner W498 D1)
            },
        }

    def _get_qwen_schema_base(self) -> Dict[str, Any]:
        """
        Build the static Qwen customize-modal schema (backend-agnostic).

        Organized into 5 pipeline-stage sections: model, audio, generation,
        alignment, output. Anime-whisper per-sensitivity overrides are applied
        by the public get_qwen_schema() wrapper.
        """
        # The decoder a WhisperSeg run uses when nothing sets one (hysteresis),
        # read from the segmenter factory so the dialog and the run cannot drift.
        # Only anime-whisper aggressive pins "offline"; get_qwen_schema() applies
        # that row. Before v1.9.4 this default was "offline" for every model and
        # sensitivity, so Apply in Customize silently switched Qwen3-ASR and
        # anime-whisper conservative/balanced from hysteresis to offline.
        from whisperjav.modules.speech_segmentation.factory import _PARAM_SCHEMAS
        whisperseg_decoder = _PARAM_SCHEMAS["whisperseg"]["segmentation_decoder"][1]
        return {
            "success": True,
            "schema": {
                # ── Tab 1: Model ──────────────────────────────────────
                "model": {
                    "model_id": {
                        "type": "dropdown",
                        "label": "ASR Model",
                        "options": [
                            {"value": "Qwen/Qwen3-ASR-1.7B", "label": "Qwen3-ASR-1.7B (8GB VRAM)"},
                            {"value": "Qwen/Qwen3-ASR-0.6B", "label": "Qwen3-ASR-0.6B (4GB VRAM)"},
                            # v1.9.0 (R6.4): galgame/anime SFT of the 1.7B base.
                            {"value": "jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame",
                             "label": "JA Anime-Galgame 1.7B (jaykwok finetune, 8GB VRAM)"},
                            # v1.9.0 (R6.1): proper-noun/kanji-focused JA finetune.
                            {"value": "neosophie/Qwen3-ASR-1.7B-JA",
                             "label": "JA-tuned 1.7B (neosophie finetune, 8GB VRAM)"},
                        ],
                        "default": "Qwen/Qwen3-ASR-1.7B",
                        "description": "1.7B is more accurate, 0.6B is faster and uses less VRAM. "
                                       "The JA finetunes are 1.7B-class (8GB): Anime-Galgame is "
                                       "dialogue-tuned; neosophie targets proper nouns.",
                    },
                    "language": {
                        "type": "dropdown",
                        "label": "Language",
                        "options": [
                            {"value": "Japanese", "label": "Japanese"},
                            {"value": "English", "label": "English"},
                            {"value": "Chinese", "label": "Chinese"},
                            {"value": "null", "label": "Auto-detect"},
                        ],
                        "default": "Japanese",
                        "description": "Force language or auto-detect",
                    },
                    "context": {
                        "type": "textarea",
                        "label": "Context Hints",
                        "description": "Actress names, terminology, studio name. Improves accuracy.",
                        "default": "",
                        "placeholder": "actress names, terminology...",
                    },
                    # Hardware (collapsed in frontend via <details>)
                    "device": {
                        "type": "dropdown",
                        "label": "Device",
                        "group": "hardware",
                        "options": [
                            {"value": "auto", "label": "Auto (the GPU when one can be used, else the CPU)"},
                            {"value": "cuda", "label": "NVIDIA GPU (CUDA)"},
                            {"value": "cpu", "label": "CPU (not accelerated)"},
                        ],
                        "default": "auto",
                    },
                    "dtype": {
                        "type": "dropdown",
                        "label": "Data Type",
                        "group": "hardware",
                        "options": [
                            {"value": "auto", "label": "Auto"},
                            {"value": "float16", "label": "Float16 (faster)"},
                            {"value": "bfloat16", "label": "BFloat16"},
                            {"value": "float32", "label": "Float32 (slower)"},
                        ],
                        "default": "auto",
                    },
                    "attn_implementation": {
                        "type": "dropdown",
                        "label": "Attention",
                        "group": "hardware",
                        "options": [
                            {"value": "auto", "label": "Auto"},
                            {"value": "sdpa", "label": "SDPA (fastest)"},
                            {"value": "flash_attention_2", "label": "Flash Attention 2"},
                            {"value": "eager", "label": "Eager (slowest)"},
                        ],
                        "default": "auto",
                    },
                },
                # ── Tab 2: Audio ──────────────────────────────────────
                "audio": {
                    "framer": {
                        "type": "dropdown",
                        "label": "Temporal Framing",
                        "description": "How audio is split into frames for text generation",
                        "options": [
                            {"value": "vad-grouped", "label": "VAD Grouped (default)"},
                            {"value": "full-scene", "label": "Full Scene"},
                            {"value": "srt-source", "label": "SRT Source"},
                        ],
                        "default": "vad-grouped",
                    },
                    "safe_chunking": {
                        "type": "checkbox",
                        "label": "Safe Chunking",
                        "description": "Gives the scene detector Min Duration and Max Duration (12 s and 48 s by default) as the shortest and longest scene. Off: the scene detector's own lengths.",
                        "default": True,
                    },
                    "scene_min_duration": {
                        "type": "slider",
                        "label": "Min Duration",
                        "description": "Shortest scene: a shorter piece is joined to its neighbour (default: 12 s)",
                        "group": "scene_bounds",
                        "min": 5, "max": 60, "step": 1,
                        "default": 12,
                    },
                    "scene_max_duration": {
                        "type": "slider",
                        "label": "Max Duration",
                        "description": "Maximum scene length (default: 48s)",
                        "group": "scene_bounds",
                        # Step 1 so the slider holds 48 s; with step 5 Apply sent 50 s (G1, owner W491).
                        "min": 20, "max": 300, "step": 1,
                        "default": 48,
                    },
                    "scene_clustering_threshold": {
                        "type": "slider",
                        "label": "Scene Change Threshold",
                        "description": "Semantic detector only: clustering distance that separates scenes. Lower values tend to give more, shorter scenes (default: 22, the same value every pipeline uses)",
                        "group": "scene_bounds",
                        "min": 5, "max": 30, "step": 1,
                        "default": 22,
                    },
                    "chunk_threshold_ms": {
                        "type": "slider",
                        "label": "Frame Gap Threshold (ms)",
                        "description": "Max silence gap (ms) between two segments that can still be grouped together. Gaps larger than this start a new group. JAV default: 300ms.",
                        "min": 100, "max": 2000, "step": 50,
                        "default": 300,
                    },
                    "max_group_duration": {
                        "type": "slider",
                        "label": "Max Group Duration (s)",
                        "description": "Maximum duration (seconds) for a grouped VAD segment sent to ASR. JAV default: 3.0s.",
                        "min": 1.0, "max": 14.0, "step": 0.5,
                        "default": 3.0,
                    },
                    "vad_threshold": {
                        "type": "slider",
                        "label": "VAD Threshold",
                        "description": "Speech detection probability threshold. Overrides sensitivity preset. Lower = more sensitive. JAV default: 0.25.",
                        "group": "vad_settings",
                        # Step 0.01 so the slider holds every segmenter's preset (0.12, 0.18, 0.22, 0.32 ...);
                        # with step 0.05 Apply sent the nearest step instead (G1, owner W491).
                        "min": 0.05, "max": 0.80, "step": 0.01,
                        "default": 0.25,
                    },
                    "vad_start_pad": {
                        "type": "slider",
                        "label": "VAD Start Pad (ms)",
                        "description": "Padding added before each speech segment (ms). JAV default: 100ms.",
                        "group": "vad_settings",
                        "min": 0, "max": 600, "step": 50,
                        "default": 100,
                    },
                    "vad_end_pad": {
                        "type": "slider",
                        "label": "VAD End Pad (ms)",
                        "description": "Padding added after each speech segment (ms). The default depends on the model, the sensitivity and the speech segmenter.",
                        "group": "vad_settings",
                        # Step 10 so the slider holds anime-whisper's 30 ms; with step 50 Apply sent 50 ms (G1, W491).
                        "min": 0, "max": 800, "step": 10,
                        "default": 100,
                    },
                    "vad_decoder": {
                        "type": "dropdown",
                        "label": "VAD Decoder",
                        "description": "How speech probabilities become segments. Offline (two-level): seeds at VAD Threshold, edges grow to the Grow Floor, dialogs cut at pauses >= Gap Cut. Hysteresis: vendor streaming state machine (ChickenRice lineage).",
                        "group": "vad_settings",
                        "options": [
                            {"value": "offline", "label": "Offline two-level"},
                            {"value": "hysteresis", "label": "Hysteresis (ChickenRice)"},
                        ],
                        "default": whisperseg_decoder,
                    },
                    "vad_grow_floor": {
                        "type": "slider",
                        "label": "VAD Grow Floor",
                        "description": "Offline decoder: segment edges extend while probability stays above this floor. The capture-vs-cut dial: lower keeps more quiet/whispered speech and cuts fewer pauses; higher trims tails and cuts more pauses.",
                        "group": "vad_settings",
                        "min": 0.01, "max": 0.30, "step": 0.01,
                        "default": 0.05,
                    },
                    "vad_gap_merge_ms": {
                        "type": "slider",
                        "label": "VAD Gap Cut (ms)",
                        "description": "Offline decoder: pauses at least this long (below the Grow Floor) split dialogs into separate segments; shorter pauses are absorbed.",
                        "group": "vad_settings",
                        "min": 100, "max": 1000, "step": 50,
                        "default": 350,
                    },
                    "max_speech_duration": {
                        "type": "slider",
                        "label": "Max Speech Duration (s)",
                        "description": "Single-segment ceiling. Segments longer than this are split at the quietest point (offline decoder) or per the force-split mode (hysteresis).",
                        "group": "vad_settings",
                        "min": 2.0, "max": 10.0, "step": 0.5,
                        # Qwen3-ASR default (single source); anime-whisper rows
                        # override it from config/anime_whisper_vad.py.
                        "default": QWEN3_WHISPERSEG_DEFAULTS["max_speech_duration_s"],
                    },
                },
                # ── Tab 3: Generation ─────────────────────────────────
                "generation": {
                    "batch_size": {
                        "type": "slider",
                        "label": "Batch Size",
                        "description": "1 recommended for accuracy, higher for speed",
                        "min": 1, "max": 8, "step": 1,
                        "default": 1,
                    },
                    "max_new_tokens": {
                        "type": "slider",
                        "label": "Max New Tokens",
                        "description": "Maximum tokens per segment (4096 covers ~5-10 min audio)",
                        "min": 1024, "max": 8192, "step": 512,
                        "default": 4096,
                    },
                    # Safety (collapsed in frontend via <details>)
                    "repetition_penalty": {
                        "type": "slider",
                        "label": "Repetition Penalty",
                        "description": "Penalizes repeated tokens (1.0=off, >1.0=penalize)",
                        "group": "safety",
                        "min": 0.8, "max": 2.0, "step": 0.05,
                        "default": 1.1,
                    },
                    "max_tokens_per_audio_second": {
                        "type": "slider",
                        "label": "Token Budget",
                        "description": "Max tokens per audio second. Prevents runaway generation.",
                        "group": "safety",
                        "min": 5.0, "max": 40.0, "step": 1.0,
                        "default": 20.0,
                    },
                },
                # ── Tab 4: Alignment ──────────────────────────────────
                # 1.10.0 (item 12): the CrispASR aligner and the timing model are the default
                # (design note 2026-10-28 sections 7-8). Labels and descriptions
                # approved by the owner as drafted (W268) (section 9, Q3, Q10).
                "alignment": {
                    **self._aligner_and_timing_schema(),
                    "assembly_cleaner": {
                        "type": "dropdown",
                        "label": "Text Cleaner",
                        "description": "Pre-alignment text cleaning removes ASR artifacts",
                        "options": [
                            {"value": "qwen3", "label": "Qwen3 AssemblyTextCleaner"},
                            {"value": "passthrough", "label": "Passthrough (no cleaning)"},
                        ],
                        "default": "qwen3",
                    },
                    "timestamp_mode": {
                        "type": "dropdown",
                        "label": "Timestamp Mode",
                        "description": "How subtitle timestamps are resolved (VAD frames or the aligner)",
                        "options": [
                            {"value": "aligner_vad_fallback", "label": "Aligner + VAD Fallback"},
                            {"value": "aligner_interpolation", "label": "Aligner + Interpolation"},
                            {"value": "aligner_only", "label": "Aligner Only (no recovery on collapse)"},
                            {"value": "vad_only", "label": "VAD Only (no aligner loaded)"},
                        ],
                        "default": "vad_only",   # 1.10.1 (owner W498 D1); 1.10.0: aligner_vad_fallback
                    },
                    "stepdown": {
                        "type": "checkbox",
                        "label": "Adaptive Step-Down",
                        # Description approved by the owner as drafted (W268) (W266 1; the old one said
                        # "tighter framing", but the retry uses the Tier 2 duration, 6 s by default).
                        "description": ("Retry a collapsed scene with VAD groups up to the Tier 2 duration. Off by "
                                        "default: a collapsed scene then takes its VAD groups' times"),
                        "default": False,
                    },
                    "stepdown_initial_group": {
                        "type": "slider",
                        "label": "Tier 1 Duration (s)",
                        "description": "Initial group duration for step-down",
                        "min": 4.0, "max": 30.0, "step": 1.0,
                        "default": 6.0,
                    },
                    "stepdown_fallback_group": {
                        "type": "slider",
                        "label": "Tier 2 Duration (s)",
                        "description": "Tight fallback group duration",
                        "min": 4.0, "max": 15.0, "step": 1.0,
                        "default": 6.0,
                    },
                },
                # ── Tab 5: Output ─────────────────────────────────────
                "output": {
                    "regroup_mode": {
                        "type": "dropdown",
                        "label": "Subtitle Regrouping",
                        "description": "Controls post-alignment subtitle line splitting and merging",
                        "options": [
                            {"value": "standard", "label": "Standard (merge + split by gaps)"},
                            {"value": "sentence_only", "label": "Sentence Only (no gap heuristics)"},
                            {"value": "off", "label": "Off (raw word-level output)"},
                        ],
                        "default": "standard",
                    },
                    "postprocess_preset": {
                        "type": "dropdown",
                        "label": "Post-processing Preset",
                        "description": "Regrouping preset for subtitle line breaks and timing",
                        "options": [
                            {"value": "high_moan", "label": "High Moan (JAV optimized)"},
                            {"value": "default", "label": "Default (general)"},
                            {"value": "narrative", "label": "Narrative (story focus)"},
                        ],
                        "default": "high_moan",
                    },
                },
            }
        }

    def get_cohere_schema(self) -> Dict[str, Any]:
        """
        Get the focused parameter schema for Cohere-Transcribe customize modal.

        v1.8.14 status: defined but not yet wired up to the GUI; the GUI
        currently routes Cohere through openQwenCustomize() with cohere
        defaults overrides for diff-scope reasons (D-NEW2 — parallel-flag
        pattern in v1.8.14, full ChronosJAV refactor in v1.9.0).

        v1.9.0 will introduce a dedicated openCohereCustomize() handler that
        renders the focused fields below instead of the full Qwen-shaped
        schema. The fields here intentionally omit Qwen-specific knobs that
        the cohere generator silently ignores (batch_size, repetition_penalty,
        max_tokens_per_audio_second, attn_implementation) so users see only
        the controls that actually affect Cohere transcription.

        Schema fields per v1.8.14 plan §4.6:
          - model_id: gated official Cohere repo (single option in v1.8.14)
          - max_new_tokens: D2 default 512
          - dtype: auto/float16/bfloat16/float32
          - language: defaults to ja
          - punctuation: bool, default True
          - aligner: D7 — qwen3 default with 'none' as VAD-only fallback;
                     selecting 'none' must trigger the customize-handler
                     triple-flip (timestamp_mode→vad_only, stepdown→False)
        """
        return {
            "success": True,
            "schema": {
                "model": {
                    "model_id": {
                        "type": "dropdown",
                        "label": "ASR Model",
                        "options": [
                            {
                                "value": "CohereLabs/cohere-transcribe-03-2026",
                                "label": "Cohere-Transcribe-03-2026 (gated, ~4-8GB VRAM, preview)",
                            },
                        ],
                        "default": "CohereLabs/cohere-transcribe-03-2026",
                        "description": "Gated HF repo — requires HF_TOKEN (see FAQ).",
                    },
                    "language": {
                        "type": "dropdown",
                        "label": "Language",
                        "options": [
                            {"value": "ja", "label": "Japanese"},
                            {"value": "en", "label": "English"},
                            {"value": "zh", "label": "Chinese"},
                        ],
                        "default": "ja",
                        "description": "Cohere supports 14 languages; default JA for WhisperJAV.",
                    },
                    "punctuation": {
                        "type": "checkbox",
                        "label": "Punctuation",
                        "default": True,
                        "description": "Request punctuated output from the processor.",
                    },
                    "device": {
                        "type": "dropdown",
                        "label": "Device",
                        "group": "hardware",
                        "options": [
                            {"value": "auto", "label": "Auto (the GPU when one can be used, else the CPU)"},
                            {"value": "cuda", "label": "NVIDIA GPU (CUDA)"},
                            {"value": "cpu", "label": "CPU (not accelerated)"},
                        ],
                        "default": "auto",
                    },
                    "dtype": {
                        "type": "dropdown",
                        "label": "Data Type",
                        "group": "hardware",
                        "options": [
                            {"value": "auto", "label": "Auto"},
                            {"value": "float16", "label": "Float16 (faster)"},
                            {"value": "bfloat16", "label": "BFloat16"},
                            {"value": "float32", "label": "Float32 (slower)"},
                        ],
                        "default": "auto",
                    },
                },
                "generation": {
                    "max_new_tokens": {
                        "type": "slider",
                        "label": "Max New Tokens",
                        "description": "Maximum tokens generated per scene. 512 is a safe ceiling for JAV monologues (Cohere has no Whisper-style 448 cap).",
                        "min": 128,
                        "max": 1024,
                        "step": 64,
                        "default": 512,
                    },
                },
                # Cohere has no native word-level timestamps (HF discussion #19); the aligner
                # produces them downstream, as for every ChronosJAV model (1.10.0). Selecting
                # 'none' falls back to VAD-derived timing and flips timestamp_mode and stepdown
                # together (handled at pack time).
                "alignment": self._aligner_and_timing_schema(),
            },
            "metadata": {
                "preview": True,
                "v1_8_14_status": "API defined; GUI routes via openQwenCustomize for v1.8.14 (D-NEW2)",
                "triple_flip_note": "When aligner_backend='none', api.py params packer must also stamp timestamp_mode='vad_only' and stepdown=False to keep the orchestrator consistent (plan §4.6).",
            },
        }

    # ========================================================================
    # Two-Pass Ensemble Methods
    # ========================================================================

    def get_pipeline_defaults(self, pipeline: str, sensitivity: str, segmenter: str = None,
                              scene_detector: str = None) -> Dict[str, Any]:
        """
        Get resolved parameters for a pipeline+sensitivity combination.

        Args:
            pipeline: Pipeline name ('balanced', 'fast', 'faster', 'fidelity', 'transformers')
            sensitivity: Sensitivity level ('conservative', 'balanced', 'aggressive')
            segmenter: Speech segmenter the pass will use (drives the balanced VAD overlay)
            scene_detector: Scene backend the pass will use ('semantic', 'auditok',
                'silero', 'none'). v1.9.2: decides which scene parameter NAMES the panel
                shows, because the backends read different ones. Empty/None = the shared
                DEFAULT_SCENE_DETECTOR, the same default the CLI and the pass worker use.

        Returns:
            dict with resolved parameters that can be customized
        """
        # Handle Transformers separately (doesn't use legacy config resolution)
        # NOTE: Default model must match GUI label "transformers (HF kotoba-bilingual 6GB VRAM)"
        if pipeline == 'transformers':
            return {
                "success": True,
                "pipeline": "transformers",
                "sensitivity": None,  # Sensitivity not applicable for Transformers
                "is_transformers": True,
                "params": {
                    "model_id": "kotoba-tech/kotoba-whisper-bilingual-v1.0",
                    "chunk_length_s": 15,
                    "stride_length_s": None,
                    "batch_size": 8,
                    "scene": "none",
                    "beam_size": 5,
                    "temperature": 0.0,
                    "attn_implementation": "sdpa",
                    "timestamps": "segment",
                    "language": "ja",
                    "device": "auto",
                    "dtype": "auto",
                },
                "model": "kotoba-tech/kotoba-whisper-bilingual-v1.0",
            }

        try:
            from whisperjav.config.legacy import resolve_legacy_pipeline

            # v1.9.2: resolve with the scene backend the pass will actually use, so the
            # panel shows that backend's own parameter names and values (semantic reads
            # min_duration / max_duration; auditok and silero read the _s spellings).
            # Same default as main.py and pass_worker, from the one shared constant.
            from whisperjav.config.segmenter_presets import DEFAULT_SCENE_DETECTOR
            effective_scene_method = (scene_detector or '').strip() or DEFAULT_SCENE_DETECTOR

            config = resolve_legacy_pipeline(
                pipeline_name=pipeline,
                sensitivity=sensitivity,
                task='transcribe',
                scene_method=effective_scene_method,
            )

            # v1.9.0: reflect the runtime balanced VAD defaults in the Customize
            # panel — native faster_whisper_vad preset (e.g. threshold 0.40), or the
            # Test-D fine-grained grouping for an external segmenter on balanced —
            # instead of the raw silero preset. Uses
            # the SAME shared helper main.py / pass_worker apply at run time, so the
            # panel shows what will actually run.
            if segmenter:
                from whisperjav.config.legacy import apply_balanced_vad_defaults
                from whisperjav.config.segmenter_presets import resolve_segmenter_sensitivity
                ss = config.setdefault('params', {}).setdefault('speech_segmenter', {})
                ss['backend'] = segmenter
                # v1.9.2: same order as main.py — YAML sensitivity preset for a
                # non-silero external backend, then the balanced overlay.
                if segmenter not in ('none', 'faster-whisper') and not segmenter.startswith('silero'):
                    for _k, _v in resolve_segmenter_sensitivity(segmenter, sensitivity).items():
                        ss.setdefault(_k, _v)
                apply_balanced_vad_defaults(
                    config,
                    sensitivity=sensitivity,
                    is_balanced=(pipeline == 'balanced'),
                )
                # Mirror the ASR constructor firewall (faster_whisper_pro_asr.py):
                # for a non-silero external backend the resolver's silero VAD
                # values are discarded at run time, so show what actually runs —
                # the segmenter's own effective parameters.
                if segmenter not in ('none', 'faster-whisper') and not segmenter.startswith('silero'):
                    config['params']['vad'] = {k: v for k, v in ss.items() if k != 'backend'}

            # The scene method that will actually run. Before v1.9.2 this was hardcoded
            # to 'auditok' beside an empty `if ... : pass`, so the panel reported auditok
            # whatever the pass was configured to use.
            scene_cfg = (config.get('features') or {}).get('scene_detection') or {}
            scene_detection_method = scene_cfg.get('method') or effective_scene_method

            # Return the params section for customization (standard pipelines)
            return {
                "success": True,
                "pipeline": pipeline,
                "sensitivity": sensitivity,
                "params": {
                    "decoder": config['params']['decoder'],
                    "provider": config['params']['provider'],
                    "vad": config['params']['vad']
                },
                "model": config['model'],
                "scene_detection_method": scene_detection_method,
                # v1.9.2: the RESOLVED scene parameters, so the Customize panel seeds the
                # Scene tab with what will actually run. Without this the tab fell back to
                # the tool YAML's defaults, and saving a customised pass wrote those back
                # over the pipeline's own values (Balanced resolves 28 s / 240 s and
                # Fidelity a 240 s ceiling, while the semantic YAML declares 20 / 420).
                "scene_params": {k: v for k, v in scene_cfg.items() if k != 'method'}
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def get_crispasr_customize_defaults(self, pipeline: str, sensitivity: str, segmenter: str = None,
                                        scene_detector: str = None) -> Dict[str, Any]:
        """The values a CrispASR pass runs with, for its Customize window (design 22.9.1; owner W214 2,
        W232 8): the Segmenter tab as segmenter_settings() resolves them, the Scene tab as the pipeline
        sets its scene detector (semantic, auditok and silero with the pipeline's minimum, 12 s, MOSS-CrispASR 90 s,
        W482, W813 Q4; the pipeline's longest scene, 48 s, MOSS-CrispASR 240 s; rscn the values of its
        preset for the tab's controls, 1.10.1, owner W455), and for MOSS-CrispASR its MOSS tab (1.10.1, W428 I1 4:
        crispasr/moss_prompt.py; "model": schema and values; None for the other pipelines).
        Light: no PyTorch, no CrispASR."""
        try:
            from whisperjav.crispasr import moss_prompt
            from whisperjav.crispasr.pass_settings import (scene_detector_for, scene_max_s_for, scene_min_s_for,
                                                           segmenter_settings)
            settings = segmenter_settings(pipeline, (segmenter or None), sensitivity or None)
            seg = dict(settings.config)
            if settings.max_group_duration_s is not None:
                seg["max_group_duration_s"] = settings.max_group_duration_s
            if settings.chunk_threshold_s is not None:
                seg["chunk_threshold_s"] = settings.chunk_threshold_s
            method = (scene_detector or scene_detector_for(pipeline)).strip().lower()
            longest = scene_max_s_for(pipeline)
            scene: Dict[str, Any] = {}
            if method == "semantic":
                scene = {"min_duration": scene_min_s_for(pipeline), "max_duration": longest}
            elif method in ("auditok", "silero"):
                # The detector's own values with the pass's longest scene, as the pipeline builds it, not the
                # YAML spec's: Apply without a change must not change the run (review P7 finding 14).
                import dataclasses
                from whisperjav.modules.scene_detection_backends.auditok_backend import AuditokSceneDetector
                from whisperjav.modules.scene_detection_backends.silero_backend import SileroSceneDetector
                build = (SileroSceneDetector._build_silero_config if method == "silero"
                         else AuditokSceneDetector._build_config_from_kwargs)
                shortest = scene_min_s_for(pipeline)   # 1.10.3 (W813 Q4): joined, not dropped, so given to all
                for key, value in dataclasses.asdict(build({"max_duration": longest,
                                                            "min_duration": shortest})).items():
                    scene[key] = value
                    if not key.endswith("_s"):
                        scene[key + "_s"] = value  # the spelling the Scene tab's controls use
            elif method == "rscn":
                # R-SCN (owner W448-W455): the pipeline's preset, one rscn_<setting> value per control of the Scene tab
                # (rscn-scene-detection.yaml); Apply without a change sends the preset back, so the run does not change.
                scene = self._rscn_defaults(pipeline, self._rscn_gui_hints())
            model = None
            if pipeline == "moss-crispasr":
                model = {"title": "MOSS", "schema": moss_prompt.GUI_SCHEMA,
                         "defaults": dict(moss_prompt.DEFAULTS)}
            return {"success": True, "segmenter_backend": settings.backend, "segmenter": seg,
                    "scene_detection_method": method, "scene": scene, "model": model}
        except Exception as e:  # noqa: BLE001 -- the window says what failed
            return {"success": False, "error": str(e)}

    def get_merge_strategies(self) -> Dict[str, Any]:
        """
        Get available merge strategies for two-pass ensemble.

        Returns:
            dict with list of merge strategies and descriptions
        """
        try:
            from whisperjav.ensemble.merge import get_available_strategies
            return {
                "success": True,
                "strategies": get_available_strategies()
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    @_one_start_at_a_time("_start_lock", _RUN_START_BUSY)
    def start_ensemble_twopass(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Start two-pass ensemble processing.

        Args:
            config: Two-pass ensemble configuration:
                - inputs: List[str] - Input files/folders
                - pass1: dict - Pass 1 configuration
                    - pipeline: str - Pipeline name
                    - sensitivity: str - Sensitivity level
                    - overrides: dict - Parameter overrides
                - pass2: dict - Pass 2 configuration (optional)
                    - enabled: bool - Whether to run pass 2
                    - pipeline: str - Pipeline name
                    - sensitivity: str - Sensitivity level
                    - overrides: dict - Parameter overrides
                - merge_strategy: str - Merge strategy name
                - output_dir: str - Output directory
                - subs_language: str - Subtitle language mode
                - keep_temp: bool - Keep temp files
                - verbosity: str - Verbosity level

        Returns:
            dict: Response with success status and message
        """
        # Check if already running
        if self.process is not None:
            return {
                "success": False,
                "message": "Process already running"
            }

        try:
            # Build CLI arguments for two-pass ensemble
            self._run_options = dict(config)
            args = self._build_twopass_args(config)
            if config.get('run_on_cpu'):  # "Run on the CPU this time" (design 22.9.2, D-G)
                args = _with_device_cpu(args)
            args = self._with_log_file(args, config)   # owner W511 2: the GUI run's log file
            self._last_start = ("start_ensemble_twopass", dict(config))

            # Compute expected output files for post-completion use (e.g., translation)
            self._expected_output_files = self._compute_expected_outputs(config, is_ensemble=True)

            # Construct command
            cmd = [sys.executable, "-X", "utf8", "-m", "whisperjav.main", *args]

            # Force UTF-8 stdio
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env[GUI_MARKERS_ENV] = "1"  # the CLI prints progress markers only for GUI runs
            env["PYTHONIOENCODING"] = "utf-8:replace"

            # Log command
            cmd_display = display_command("whisperjav.main", args)   # an API key shown masked (1.10.3)
            self.log_queue.put(f"\n> {cmd_display}\n")

            # Start subprocess
            self.process = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )

            # Update status
            self.status = "running"
            self.exit_code = None
            self._process_started_at = time.time()
            self._run_summary = None
            self._reset_transcribe_progress_state()

            # Start log streaming thread
            self._stream_thread = threading.Thread(
                target=self._stream_output,
                daemon=True
            )
            self._stream_thread.start()

            return {
                "success": True,
                "message": "Two-pass ensemble started successfully",
                "command": cmd_display
            }

        except ValueError as e:
            return {
                "success": False,
                "message": str(e)
            }
        except Exception as e:
            self.status = "error"
            return {
                "success": False,
                "message": f"Failed to start two-pass ensemble: {e}"
            }

    # The CrispASR status panel under a pass row (owner W133 2; route B design 12, T16).
    CRISPASR_MODEL_DOWNLOADED = "Model: {label} — downloaded"
    CRISPASR_MODEL_MISSING = "Model: {label} — not downloaded yet ({size}); downloaded when the run starts"
    # T16 (design 22.10), from the accelerator table (design 22.6.8; W241 Q1).
    from whisperjav.installer.core import accelerators as _ACC
    CRISPASR_RUNS_ON = _ACC.GUI_CRISPASR_RUNS_ON
    CRISPASR_RUNS_ON_CPU = _ACC.GUI_CRISPASR_RUNS_ON_CPU
    del _ACC
    CRISPASR_CANNOT_RUN = "CrispASR cannot run here: {reason}"
    # Asked in a child process: the device check loads PyTorch, which the GUI process never loads.
    _CRISPASR_RUNTIME_PROBE = (
        "import json\n"
        "from whisperjav.crispasr import install\n"
        "try:\n"
        "    c = install.runtime_status(None)\n"
        "    out = {'device': c.device, 'reason': c.reason}\n"
        "except install.CrispASRSetupError as e:\n"
        "    out = {'problem': str(e)}\n"
        "print('RESULT=' + json.dumps(out))\n"
    )

    def _crispasr_runtime(self) -> Dict[str, Any]:
        """Where CrispASR would run with --device auto, or why it cannot run; asked once per GUI session."""
        cached = getattr(self, "_crispasr_runtime_cache", None)
        if cached is not None:
            return cached
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        done = subprocess.run([sys.executable, "-c", self._CRISPASR_RUNTIME_PROBE], capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=180,
                              creationflags=creationflags)
        line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT=")), None)
        if line is None:
            raise RuntimeError((done.stderr or "no answer").strip().splitlines()[-1])
        self._crispasr_runtime_cache = json.loads(line[len("RESULT="):])
        return self._crispasr_runtime_cache

    def get_crispasr_status(self, pipeline: str, model: Optional[str] = None,
                            word_timestamps: Optional[str] = None) -> Dict[str, Any]:
        """The lines of the CrispASR status panel for a pass: the model, downloaded or not, the aligner when the
        pass uses it, and where CrispASR runs, or why it cannot run here. ``word_timestamps`` is the pass's
        Timing tab choice ("model", "aligner"; None or "" = the pipeline's default). Reads files only; never
        downloads."""
        try:
            from whisperjav.crispasr import install, manifest

            m = manifest.model_for(pipeline, model or None)
            if install.model_status(m).downloaded:
                lines = [self.CRISPASR_MODEL_DOWNLOADED.format(label=m.label)]
            else:
                lines = [self.CRISPASR_MODEL_MISSING.format(label=m.label, size=install.mb(m.size))]
            # Cohere-CrispASR aligns its text with the default aligner (item 12; W248 3, Q7;
            # manifest.ALIGNED_PIPELINES), and the pass's Timing tab can switch it on or off for any CrispASR
            # pipeline (manifest.word_timestamps_for; W413 2).
            if manifest.word_timestamps_for(pipeline, word_timestamps or None) == "aligner":
                lines.append(self._crispasr_part_line(
                    install, self.CRISPASR_PART_ALIGNER, manifest.aligner_model_for(None)))
            return self._with_crispasr_runtime(lines)
        except Exception as e:  # noqa: BLE001 -- a status panel must not break the GUI
            return {"success": False, "error": str(e)}

    # The same panel under a ChronosJAV pass (item 12): its aligner and timing model run in CrispASR.
    # Texts approved by the owner as drafted (W268); design note 2026-10-28 section 9.
    CRISPASR_CHRONOSJAV_HEADING = "Aligner and timing model:"
    CRISPASR_PART_ALIGNER = "Aligner"
    CRISPASR_PART_TIMING = "Timing model"
    CRISPASR_PART_DOWNLOADED = "{part}: {label} — downloaded"
    CRISPASR_PART_MISSING = "{part}: {label} — not downloaded yet ({size}); downloaded the first time it is used"

    @classmethod
    def _crispasr_part_line(cls, install, part: str, model) -> str:
        if install.model_status(model).downloaded:
            return cls.CRISPASR_PART_DOWNLOADED.format(part=part, label=model.label)
        return cls.CRISPASR_PART_MISSING.format(part=part, label=model.label, size=install.mb(model.size))

    def _with_crispasr_runtime(self, lines: List[str]) -> Dict[str, Any]:
        """The panel's lines plus where CrispASR runs, or why it cannot run here."""
        runtime = self._crispasr_runtime()
        if runtime.get("problem"):
            lines.append(self.CRISPASR_CANNOT_RUN.format(reason=runtime["problem"]))
            return {"success": True, "lines": lines, "can_run": False}
        device = runtime.get("device")
        lines.append(self.CRISPASR_RUNS_ON.get(device)
                     or self.CRISPASR_RUNS_ON_CPU.format(reason=runtime.get("reason")))
        return {"success": True, "lines": lines, "can_run": True}

    def get_chronosjav_crispasr_status(self, aligner_backend: Optional[str] = None, aligner: Optional[str] = None,
                                       timing_model: Optional[str] = None,
                                       timestamp_mode: Optional[str] = None) -> Dict[str, Any]:
        """The CrispASR status panel of a ChronosJAV pass: its CrispASR aligner and timing model, downloaded
        or not, and where CrispASR runs. No lines when the pass uses neither (another aligner or none, and no
        timing model). Reads files only; never downloads.

        Which files: the one place the run uses (config/chronosjav_timing.py pass_files, as main's start check and
        the pass worker; 1.10.2, owner W632 4), given the pass's values as the run's --passN-qwen-params would carry
        them. Before, the panel kept its own copy of the rule (no backend counted as crispasr; no mode as vad_only)."""
        try:
            from whisperjav.config.chronosjav_timing import pass_files
            from whisperjav.crispasr import install, manifest

            named = {key: value for key, value in (("aligner_backend", aligner_backend), ("aligner_id", aligner),
                                                   ("timing_model", timing_model),
                                                   ("timestamp_mode", timestamp_mode))
                     if value not in (None, "")}
            files = pass_files(named)
            lines = []
            if files.aligner and files.aligner_backend == "crispasr":
                name = files.aligner if files.aligner in manifest.ALIGNER_MODELS else None
                lines.append(self._crispasr_part_line(install, self.CRISPASR_PART_ALIGNER,
                                                      manifest.aligner_model_for(name)))
            if files.timing_model:
                lines.append(self._crispasr_part_line(install, self.CRISPASR_PART_TIMING,
                                                      manifest.timing_model_for(files.timing_model)))
            if not lines:
                return {"success": True, "lines": [], "can_run": True}
            return self._with_crispasr_runtime([self.CRISPASR_CHRONOSJAV_HEADING] + lines)
        except Exception as e:  # noqa: BLE001 -- a status panel must not break the GUI
            return {"success": False, "error": str(e)}

    @staticmethod
    def _crispasr_pass_args(n: int, pass_config: Dict[str, Any]) -> List[str]:
        """The pass settings of a CrispASR pass: sensitivity, speech segmenter, model, and since design
        22.9.1 (owner W212 D3, W214 2, W232 8) the scene detector, the speech enhancer, Enhance for VAD
        only and the Customize values (Segmenter, Enhancer and Scene tabs).

        A value left out is not sent: main.py and the pass worker then use the pipeline's own
        default (balanced; its default speech segmenter; its default model; semantic scenes; no
        enhancer). The speech segmenter "none" is sent (owner W457, W458): each scene goes to the model
        whole. The scene detector "none" is sent: one scene per file.
        """
        import json
        args: List[str] = []
        sensitivity = pass_config.get('sensitivity')
        if sensitivity:
            args += [f"--pass{n}-sensitivity", sensitivity]
        segmenter = pass_config.get('speechSegmenter')
        if segmenter:
            args += [f"--pass{n}-speech-segmenter", segmenter]
        model = pass_config.get('model')
        if model:
            args += [f"--pass{n}-model", model]
        scene = pass_config.get('sceneDetector')
        if scene:
            args += [f"--pass{n}-scene-detector", scene]
        enhancer = pass_config.get('speechEnhancer')
        if enhancer and enhancer != 'none':
            if enhancer == 'ffmpeg-dsp':
                effects = pass_config.get('dspEffects', ['loudnorm']) or ['loudnorm']
                enhancer = f"ffmpeg-dsp:{','.join(effects)}"
            args += [f"--pass{n}-speech-enhancer", enhancer]
            args += _enhance_for_vad_args(n, pass_config)
        if pass_config.get('customized') and pass_config.get('params'):
            args += [f"--pass{n}-params", json.dumps(pass_config['params'])]
        # The Customize Timing tab (1.10.1; owner W413 2): sent only when it differs from the pipeline's default.
        word_timestamps = pass_config.get('wordTimestamps')
        if word_timestamps in ('model', 'aligner'):
            args += [f"--pass{n}-word-timestamps", word_timestamps]
        return args

    def _build_twopass_args(self, config: Dict[str, Any]) -> List[str]:
        """
        Build CLI arguments for two-pass ensemble processing.

        Supports Full Configuration Snapshot approach:
        - If pass is customized: send full params as JSON
        - If not customized: send pipeline+sensitivity for backend resolution

        Transformers Pass Handling:
        - isTransformers=True: Skip sensitivity, pass HF params if customized
        - isTransformers=False: Standard legacy handling with sensitivity

        Qwen Pass Handling:
        - isQwen=True: Skip sensitivity, pass Qwen params if customized
        - isQwen=False: Standard legacy handling with sensitivity

        Note: All pipelines use generic --passN-* args (e.g., --pass1-model, --pass1-scene-detector).
        For Qwen pipelines, pass_worker.py translates these to qwen_* parameters.

        Args:
            config: Two-pass ensemble configuration

        Returns:
            List of CLI arguments
        """
        import json
        args = []

        # Inputs (required)
        inputs = config.get('inputs', [])
        if not inputs:
            raise ValueError("Please add at least one file or folder.")
        args.extend(inputs)

        # Enable ensemble mode
        args.append("--ensemble")

        # "Finish each file": each file is finished before the next starts. On by default in the GUI and on the
        # command line (owner W493 1, W501), so an unticked box sends the off switch.
        args.append("--ensemble-serial" if config.get('serial_mode', True) else "--no-ensemble-serial")

        # Pass 1 configuration
        pass1 = config.get('pass1', {})
        p1_pipeline = pass1.get('pipeline', 'balanced')
        # ChronosJAV variants (anime-whisper, cohere) all route through the
        # qwen outer-shell pipeline; the specific generator backend is
        # selected via --pass1-qwen-params generator_backend below.
        if p1_pipeline in ('anime-whisper', 'cohere'):
            p1_pipeline = 'qwen'
        args += ["--pass1-pipeline", p1_pipeline]

        # The CrispASR pipelines (1.10.0, Ensemble passes only, owner W118): model, speech segmenter,
        # sensitivity, scene detector, speech enhancer, Enhance for VAD only and the Customize values
        # (design 22.9.1), all sent by _crispasr_pass_args; the source language like every pass's.
        from whisperjav.crispasr.manifest import CRISPASR_PIPELINES

        crispasr_p1 = p1_pipeline in CRISPASR_PIPELINES
        # BYOP XXL as pass 1 (1.10.0, item 5): the exe path and the model the user chose
        # (#449); the extra args come from the persisted BYOP preferences, as for pass 2.
        xxl_p1 = bool(pass1.get('isXxl')) or p1_pipeline == 'xxl'
        if xxl_p1:
            if pass1.get('xxlExe'):
                args += ["--xxl-exe", pass1['xxlExe']]
            if pass1.get('model'):
                args += ["--pass1-model", pass1['model']]
        elif crispasr_p1:
            args += self._crispasr_pass_args(1, pass1)
        elif pass1.get('isTransformers'):
            # Transformers pass: no sensitivity, handle HF params
            if pass1.get('customized') and pass1.get('params'):
                args += ["--pass1-hf-params", json.dumps(pass1['params'])]
            # else: minimal args - backend uses model defaults
        elif pass1.get('isQwen'):
            # Qwen pass: sensitivity resolves segmenter config via YAML presets
            if pass1.get('sensitivity'):
                args += ["--pass1-sensitivity", pass1['sensitivity']]
            # Always inject framer from state (even when not customized)
            qwen1_params = dict(pass1.get('params') or {}) if pass1.get('customized') else {}
            # v1.9.0: GUI stores Frame Gap in ms (chunk_threshold_ms); the CLI/pipeline
            # contract is seconds (chunk_threshold). Convert at pack time.
            if 'chunk_threshold_ms' in qwen1_params:
                qwen1_params['chunk_threshold'] = float(qwen1_params.pop('chunk_threshold_ms')) / 1000.0
            if pass1.get('framer'):
                qwen1_params['framer'] = pass1['framer']
            if pass1.get('isAnimeWhisper'):
                # anime-whisper takes the same timing defaults as Qwen3-ASR: since 1.10.1 VAD Only and no
                # timing model (owner W498 D1; in 1.10.0 the aligner and timing model, design note 2026-10-28
                # section 7). Its step-down rule of before 1.10.0 is gone.
                qwen1_params['generator_backend'] = 'anime-whisper'
                qwen1_params.setdefault('assembly_cleaner', 'passthrough')
            elif pass1.get('isCohere'):
                qwen1_params['generator_backend'] = 'cohere'
                qwen1_params.setdefault('timestamp_mode', 'aligner_vad_fallback')  # D7
                qwen1_params.setdefault('assembly_cleaner', 'passthrough')         # D3
            # Triple-flip enforcement (plan §4.6), for every ChronosJAV model since 1.10.0:
            # when the user disables the aligner via Customize Parameters →
            # aligner_backend='none', three downstream fields must flip together to keep
            # the orchestrator consistent: timestamp_mode → vad_only, stepdown → False, and
            # the aligner choice stays 'none'. We enforce here at pack time so a
            # manually-edited preset cannot leave the trio in conflict.
            if qwen1_params.get('aligner_backend') == 'none':
                qwen1_params['timestamp_mode'] = 'vad_only'
                qwen1_params['stepdown'] = False
            if qwen1_params:
                args += ["--pass1-qwen-params", json.dumps(qwen1_params)]
        else:
            # Legacy pass: use sensitivity
            args += ["--pass1-sensitivity", pass1.get('sensitivity', 'balanced')]
            if pass1.get('customized') and pass1.get('params'):
                args += ["--pass1-params", json.dumps(pass1['params'])]

        # Pass 1: Scene/Segmenter/Enhancer/Model — a CrispASR pass and an XXL pass (an
        # external tool) sent their own above.
        if not (crispasr_p1 or xxl_p1):
            # Pass 1: Scene Detector
            # Note: All pipelines use --pass1-scene-detector. For Qwen, pass_worker.py
            # translates this to qwen_scene parameter.
            scene1 = pass1.get('sceneDetector')
            if scene1 and scene1 != 'none':
                args += ["--pass1-scene-detector", scene1]

            # Pass 1: Speech Segmenter
            # - Transformers: Skip (uses HF internal chunking)
            # - Qwen/Legacy: Use --pass1-speech-segmenter (pass_worker.py translates to qwen_segmenter for Qwen)
            segmenter1 = pass1.get('speechSegmenter')
            if pass1.get('isTransformers'):
                # Transformers: Skip segmenter entirely (HF internal chunking)
                pass
            else:
                # Both Qwen and Legacy use --pass1-speech-segmenter
                # For Qwen: pass_worker.py translates to qwen_segmenter (post-ASR VAD filter)
                # For Legacy: used as pre-ASR speech segmentation
                #
                # v1.9.2 (S2/S9): a BALANCED pass has no external segmenter -- it runs
                # faster-whisper's built-in VAD, and main.py rejects
                # --pass1-speech-segmenter for it. What the user picks in that row is
                # the Silero VERSION, sent as --pass1-vad-version instead.
                if pass1.get('pipeline') == 'balanced':
                    version1 = str(pass1.get('vadVersion') or '').strip()
                    if version1:
                        args += ["--pass1-vad-version", version1]
                elif segmenter1:  # Pass any value including "none" to disable
                    args += ["--pass1-speech-segmenter", segmenter1]

            # Pass 1: Speech Enhancer
            # Note: All pipelines use --pass1-speech-enhancer. For Qwen, pass_worker.py
            # translates this to qwen_enhancer parameter.
            enhancer1 = pass1.get('speechEnhancer')
            if enhancer1 and enhancer1 != 'none':
                # Handle FFmpeg DSP with selected effects
                if enhancer1 == 'ffmpeg-dsp':
                    dsp_effects = pass1.get('dspEffects', ['loudnorm'])
                    effects_str = ','.join(dsp_effects) if dsp_effects else 'loudnorm'
                    args += ["--pass1-speech-enhancer", f"ffmpeg-dsp:{effects_str}"]
                else:
                    args += ["--pass1-speech-enhancer", enhancer1]

            # Pass 1: Enhance-for-VAD (dual-track: enhanced audio for VAD, original for ASR)
            # What each pipeline does with it, checked 2026-09-17:
            #   qwen (and the decoupled pipeline behind it) -- dual-track as described.
            #   fidelity -- dual-track since v1.9.3: the enhanced scenes go to the
            #     external segmenter, the originals (resampled) to the recogniser.
            #   balanced -- the flag is read and ACKNOWLEDGED IN THE LOG, but the
            #     enhanced audio goes to both. Its speech detection is inside
            #     faster-whisper's own transcribe(vad_filter=True) call, on the same
            #     buffer it recognises, so there is no second track to feed without
            #     changing what the balanced pipeline is. Owner's to decide.
            #   fast, faster, transformers -- never read: silently ignored,
            #     which the owner accepted on 2026-09-17; documented in --help.
            #   parakeet-crispasr, cohere-crispasr -- dual-track since design 22.9.1 (sent by
            #     _crispasr_pass_args).
            if enhancer1 and enhancer1 not in ('none', ''):
                args += _enhance_for_vad_args(1, pass1)

            # Pass 1: Model
            # Note: All pipelines use --pass1-model. For Qwen, pass_worker.py
            # translates this to qwen_model_id parameter.
            model1 = pass1.get('model')
            if model1:
                args += ["--pass1-model", model1]

        # Pass 2 configuration
        pass2 = config.get('pass2', {})
        if pass2.get('enabled', False):
            p2_pipeline = pass2.get('pipeline', 'qwen')
            # ChronosJAV variants route through the qwen outer-shell pipeline
            # (mirror of the pass-1 rewrite above).
            if p2_pipeline in ('anime-whisper', 'cohere'):
                p2_pipeline = 'qwen'
            args += ["--pass2-pipeline", p2_pipeline]

            # BYOP XXL: external tool — needs the exe path and the model.
            # Extra args are read from persisted BYOP preferences in asr_config.json
            # (set via the GUI extra args text field), not passed as a CLI flag.
            if pass2.get('isXxl') or p2_pipeline == 'xxl':
                xxl_exe = pass2.get('xxlExe', '')
                # Both passes XXL (owner W271 3): one program, sent once.
                if xxl_exe and "--xxl-exe" not in args:
                    args += ["--xxl-exe", xxl_exe]
                # The model chosen in the Model column reaches XXL (#449; before 1.10.0
                # none was sent and XXL ran large-v3).
                if pass2.get('model'):
                    args += ["--pass2-model", pass2['model']]
                # Skip all other pipeline-specific args — XXL handles everything internally
            elif p2_pipeline in CRISPASR_PIPELINES:
                # As pass 1.
                args += self._crispasr_pass_args(2, pass2)
            elif pass2.get('isTransformers'):
                # Transformers pass: no sensitivity, handle HF params
                if pass2.get('customized') and pass2.get('params'):
                    args += ["--pass2-hf-params", json.dumps(pass2['params'])]
                # else: minimal args - backend uses model defaults
            elif pass2.get('isQwen'):
                # Qwen pass: sensitivity resolves segmenter config via YAML presets
                if pass2.get('sensitivity'):
                    args += ["--pass2-sensitivity", pass2['sensitivity']]
                # Always inject framer from state (even when not customized)
                qwen2_params = dict(pass2.get('params') or {}) if pass2.get('customized') else {}
                # v1.9.0: GUI stores Frame Gap in ms; convert to seconds at pack time.
                if 'chunk_threshold_ms' in qwen2_params:
                    qwen2_params['chunk_threshold'] = float(qwen2_params.pop('chunk_threshold_ms')) / 1000.0
                if pass2.get('framer'):
                    qwen2_params['framer'] = pass2['framer']
                if pass2.get('isAnimeWhisper'):
                    qwen2_params['generator_backend'] = 'anime-whisper'
                    qwen2_params.setdefault('assembly_cleaner', 'passthrough')
                elif pass2.get('isCohere'):
                    qwen2_params['generator_backend'] = 'cohere'
                    qwen2_params.setdefault('timestamp_mode', 'aligner_vad_fallback')  # D7
                    qwen2_params.setdefault('assembly_cleaner', 'passthrough')         # D3
                # Triple-flip enforcement (mirror of pass 1), for every ChronosJAV model.
                if qwen2_params.get('aligner_backend') == 'none':
                    qwen2_params['timestamp_mode'] = 'vad_only'
                    qwen2_params['stepdown'] = False
                if qwen2_params:
                    args += ["--pass2-qwen-params", json.dumps(qwen2_params)]
            else:
                # Legacy pass: use sensitivity
                args += ["--pass2-sensitivity", pass2.get('sensitivity', 'balanced')]
                if pass2.get('customized') and pass2.get('params'):
                    args += ["--pass2-params", json.dumps(pass2['params'])]

            # Pass 2: Scene/Segmenter/Enhancer/Model — skip for BYOP XXL (an external
            # tool) and for a CrispASR pass (which sent its own above)
            if not (pass2.get('isXxl') or p2_pipeline == 'xxl'
                    or p2_pipeline in CRISPASR_PIPELINES):
                # Pass 2: Scene Detector
                # Note: All pipelines use --pass2-scene-detector. For Qwen, pass_worker.py
                # translates this to qwen_scene parameter.
                scene2 = pass2.get('sceneDetector')
                if scene2 and scene2 != 'none':
                    args += ["--pass2-scene-detector", scene2]

                # Pass 2: Speech Segmenter
                # - Transformers: Skip (uses HF internal chunking)
                # - Qwen/Legacy: Use --pass2-speech-segmenter (pass_worker.py translates to qwen_segmenter for Qwen)
                segmenter2 = pass2.get('speechSegmenter')
                if pass2.get('isTransformers'):
                    # Transformers: Skip segmenter entirely (HF internal chunking)
                    pass
                else:
                    # Both Qwen and Legacy use --pass2-speech-segmenter
                    # For Qwen: pass_worker.py translates to qwen_segmenter (post-ASR VAD filter)
                    # For Legacy: used as pre-ASR speech segmentation
                    #
                    # v1.9.2 (S2/S9): a BALANCED pass has no external segmenter -- it runs
                    # faster-whisper's built-in VAD, and main.py rejects
                    # --pass2-speech-segmenter for it. What the user picks in that row is
                    # the Silero VERSION, sent as --pass2-vad-version instead.
                    if pass2.get('pipeline') == 'balanced':
                        version2 = str(pass2.get('vadVersion') or '').strip()
                        if version2:
                            args += ["--pass2-vad-version", version2]
                    elif segmenter2:  # Pass any value including "none" to disable
                        args += ["--pass2-speech-segmenter", segmenter2]

                # Pass 2: Speech Enhancer
                # Note: All pipelines use --pass2-speech-enhancer. For Qwen, pass_worker.py
                # translates this to qwen_enhancer parameter.
                enhancer2 = pass2.get('speechEnhancer')
                if enhancer2 and enhancer2 != 'none':
                    # Handle FFmpeg DSP with selected effects
                    if enhancer2 == 'ffmpeg-dsp':
                        dsp_effects = pass2.get('dspEffects', ['loudnorm'])
                        effects_str = ','.join(dsp_effects) if dsp_effects else 'loudnorm'
                        args += ["--pass2-speech-enhancer", f"ffmpeg-dsp:{effects_str}"]
                    else:
                        args += ["--pass2-speech-enhancer", enhancer2]

                # Pass 2: Enhance-for-VAD (dual-track: enhanced audio for VAD, original for ASR)
                # The program refuses this flag on a balanced pass (v1.9.3), so a
                # stale value from another pipeline must not be sent: the run would
                # stop with a usage error the user could not act on.
                if enhancer2 and enhancer2 not in ('none', ''):
                    args += _enhance_for_vad_args(2, pass2)

                # Pass 2: Model
                # Note: All pipelines use --pass2-model. For Qwen, pass_worker.py
                # translates this to qwen_model_id parameter.
                model2 = pass2.get('model')
                if model2:
                    args += ["--pass2-model", model2]

        # Merge strategy (default: pass1_primary - Pass 1 as base, fill gaps from Pass 2)
        merge_strategy = config.get('merge_strategy', 'pass1_primary')
        args += ["--merge-strategy", merge_strategy]

        # Output directory
        output_dir = self._output_dir(config)
        args += ["--output-dir", output_dir]

        # Subtitle language mode
        subs_language = config.get('subs_language', 'native')
        args += ["--subs-language", subs_language]

        # Source language
        # Note: All pipelines use --language. For Qwen, pass_worker.py translates
        # this to qwen_language via pass_config['language'].
        source_language = config.get('source_language', 'japanese')
        args += ["--language", source_language]

        # Optional paths
        temp_dir = config.get('temp_dir', '').strip()
        if temp_dir:
            args += ["--temp-dir", temp_dir]

        if config.get('keep_temp', False):
            args += ["--keep-temp"]

        if config.get('skip_existing', False):
            args += ["--skip-existing"]

        # Run-outcome contract: same words and same rule as the CLI's --fail-on.
        _fail_on = [s for s in ("empty", "suspect") if config.get(f"fail_on_{s}", False)]
        if _fail_on:
            args += ["--fail-on", ",".join(_fail_on)]
        # 1.10.3 (owner W753 CL2, W754): the subtitle sanitization gate (Advanced Options); strict, the default, adds nothing.
        if config.get("subs_sanitization_gate") == "relaxed":
            args += ["--subs-sanitization-gate", "relaxed"]

        # Per-scene ASR telemetry is on by default; the checkbox only opts out.
        if config.get('asr_telemetry', True) is False:
            args += ["--no-asr-telemetry"]

        # #415: downloaded Hugging Face models only (HF_HUB_OFFLINE=1 in the child and its workers).
        if config.get('offline_mode', False):
            args += ["--offline"]

        # v1.9.2 (CFF1): recogniser refresh budget in minutes of scene audio (0 = never).
        _mr = config.get('model_refresh_audio_minutes')
        if _mr not in (None, ''):
            args += ["--model-refresh-audio-minutes", str(_mr)]

        # Debug logging
        if config.get('debug', False):
            args += ["--debug"]

        # --save-metadata (1.10.4, owner W842 INPUT2, W843 D6): the Advanced Options checkbox "Save metadata", sent
        # with Ensemble tab runs only (a Transcription Mode run does not read it).
        if config.get('save_metadata', False):
            args += ["--save-metadata"]

        # Output format (srt/vtt/both)
        output_format = config.get('output_format', 'srt')
        if output_format and output_format != 'srt':
            args += ["--output-format", output_format]

        # Translation options (single CLI command approach)
        if config.get('translate', False):
            args += ["--translate"]

            if config.get('translate_provider'):
                args += ["--translate-provider", config['translate_provider']]

            if config.get('translate_target'):
                args += ["--translate-target", config['translate_target']]

            if config.get('translate_tone'):
                args += ["--translate-tone", config['translate_tone']]

            if config.get('translate_model'):
                args += ["--translate-model", config['translate_model']]

            if config.get('translate_api_key'):
                args += ["--translate-api-key", config['translate_api_key']]

            if config.get('translate_title'):
                args += ["--translate-title", config['translate_title']]

            if config.get('translate_actress'):
                args += ["--translate-actress", config['translate_actress']]

            if config.get('translate_plot'):
                args += ["--translate-plot", config['translate_plot']]

            if config.get('translate_endpoint'):
                args += ["--translate-endpoint", config['translate_endpoint']]

            # Streaming — default True: prevents read timeout on slow MPS/CPU inference.
            # Non-streaming blocks the HTTP connection until the last token arrives; on
            # slow local backends this exceeds the timeout every batch. Streaming delivers
            # tokens incrementally so no read timeout can fire. See issue #196.
            if config.get('translate_stream', True):
                args += ["--stream"]

        return args

    # ========================================================================
    # Test Methods (Phase 1 - Keep for backward compatibility)
    # ========================================================================

    def hello_world(self) -> Dict[str, Any]:
        """
        Test method to verify Python <-> JavaScript bridge.

        Returns:
            dict: Response with success status and message
        """
        return {
            "success": True,
            "message": "Hello from Python! PyWebView bridge is working.",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "api_version": "Phase 2 - Backend Refactor"
        }

    # ========================================================================
    # Update Checker API
    # ========================================================================

    def check_for_updates(self, force: bool = False) -> Dict[str, Any]:
        """
        Check if a newer version of WhisperJAV is available.

        Checks both stable releases and development (latest commit) updates.

        Args:
            force: If True, bypass cache and check immediately

        Returns:
            dict: Update check result with:
                - success: bool
                - current_version: str
                - current_commit: str or None (short SHA)
                - installation_type: "release" or "dev"

                Stable track:
                - update_available: bool
                - latest_version: str (if available)
                - notification_level: str (critical/major/minor/patch/none)
                - release_url: str (if update available)
                - release_notes: str (if update available)

                Development track:
                - dev_update_available: bool
                - dev_commits_ahead: int
                - dev_recent_commits: list of {sha, message, author, date}

                - error: str (if check failed)
        """
        try:
            from whisperjav.version_checker import (
                check_for_updates,
                get_update_notification_level,
            )

            result = check_for_updates(force=force, include_dev=True)

            response = {
                "success": True,
                # Current installation info
                "current_version": result.current_version,
                "current_commit": result.current_commit,
                "installation_type": result.installation_type,
                # Stable release track
                "update_available": result.update_available,
                "latest_version": result.latest_version,
                "from_cache": result.from_cache,
                # Development track
                "dev_update_available": result.dev_update_available,
            }

            if result.error:
                response["error"] = result.error

            # Stable release info
            if result.version_info:
                response["notification_level"] = get_update_notification_level(result)
                response["release_url"] = result.version_info.release_url
                response["release_notes"] = result.version_info.release_notes[:500]  # Truncate
                response["is_prerelease"] = result.version_info.is_prerelease

            # Development track info
            if result.dev_info:
                response["dev_commits_ahead"] = result.dev_info.commits_ahead
                response["dev_base_tag"] = result.dev_info.base_tag
                response["dev_recent_commits"] = [
                    {
                        "sha": c.short_sha,
                        "message": c.message,
                        "author": c.author,
                        "date": c.date,
                        "url": c.url
                    }
                    for c in result.dev_info.recent_commits[:5]
                ]
                if result.dev_info.latest_commit:
                    response["dev_latest_commit"] = {
                        "sha": result.dev_info.latest_commit.short_sha,
                        "message": result.dev_info.latest_commit.message,
                        "author": result.dev_info.latest_commit.author,
                        "date": result.dev_info.latest_commit.date,
                        "url": result.dev_info.latest_commit.url
                    }

            return response

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "update_available": False,
                "dev_update_available": False,
                "current_version": "unknown"
            }

    def dismiss_update_notification(self, version: str) -> Dict[str, Any]:
        """
        Record that the user dismissed the update notification for a version.

        Args:
            version: The version that was dismissed

        Returns:
            dict: Success status
        """
        try:
            import json
            from datetime import datetime
            from pathlib import Path

            # Store dismissal in cache directory
            cache_dir = Path(os.environ.get('LOCALAPPDATA', Path.home())) / '.whisperjav_cache'
            cache_dir.mkdir(parents=True, exist_ok=True)
            dismissal_file = cache_dir / 'update_dismissed.json'

            data = {
                "version": version,
                "dismissed_at": datetime.now().isoformat()
            }

            with open(dismissal_file, 'w', encoding='utf-8') as f:
                json.dump(data, f)

            return {"success": True}

        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_dismissed_update(self) -> Dict[str, Any]:
        """
        Get the last dismissed update version and timestamp.

        Returns:
            dict: Dismissed version info or None
        """
        try:
            import json
            from pathlib import Path

            cache_dir = Path(os.environ.get('LOCALAPPDATA', Path.home())) / '.whisperjav_cache'
            dismissal_file = cache_dir / 'update_dismissed.json'

            if dismissal_file.exists():
                with open(dismissal_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return {"success": True, "dismissed": data}

            return {"success": True, "dismissed": None}

        except Exception as e:
            return {"success": False, "error": str(e), "dismissed": None}

    def start_update(self, wheel_only: bool = False) -> Dict[str, Any]:
        """
        Start the update process by spawning the update wrapper.

        This method:
        1. Spawns the update_wrapper.py script
        2. Returns immediately so GUI can exit
        3. The wrapper will wait for GUI to exit, run update, then relaunch

        Args:
            wheel_only: If True, only update whisperjav package (hot-patch mode)

        Returns:
            dict: Success status with instructions for GUI to exit
        """
        try:
            import os

            # Get current process ID for wrapper to wait on
            gui_pid = os.getpid()

            # Determine python executable
            install_dir = Path(sys.prefix)
            pythonw = install_dir / "pythonw.exe"
            if not pythonw.exists():
                pythonw = install_dir / "python.exe"
            if not pythonw.exists():
                pythonw = Path(sys.executable)

            # Build command
            cmd = [
                str(pythonw),
                "-m", "whisperjav.update_wrapper",
                "--pid", str(gui_pid)
            ]
            if wheel_only:
                cmd.append("--wheel-only")

            # Set UTF-8 encoding to prevent Unicode crashes on Windows cp1252 console
            # This propagates to upgrade.py subprocess for older versions with Unicode symbols
            env = os.environ.copy()
            env['PYTHONIOENCODING'] = 'utf-8'

            # Spawn update wrapper as detached process
            if sys.platform == "win32":
                subprocess.Popen(
                    cmd,
                    creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
                    close_fds=True,
                    cwd=str(install_dir),
                    env=env
                )
            else:
                subprocess.Popen(
                    cmd,
                    start_new_session=True,
                    cwd=str(install_dir),
                    env=env
                )

            return {
                "success": True,
                "message": "Update process started. GUI will exit for update.",
                "should_exit": True
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "should_exit": False
            }

    def open_url(self, url: str) -> Dict[str, Any]:
        """
        Open a URL in the system's default web browser.

        Args:
            url: The URL to open

        Returns:
            dict: Success status
        """
        try:
            webbrowser.open(url)
            return {"success": True}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def open_guide(self, guide_name: str = "qwen_guide") -> Dict[str, Any]:
        """Open a bundled HTML guide in the system browser."""
        try:
            guide_path = Path(__file__).parent / "assets" / f"{guide_name}.html"
            if not guide_path.exists():
                return {"success": False, "error": f"Guide not found: {guide_path.name}"}
            webbrowser.open(guide_path.as_uri())
            return {"success": True}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ========================================================================
    # Translation API (Phase 2 - Translator Tab Support)
    # ========================================================================

    def _init_translation_state(self):
        """Initialize translation-specific state if not already done."""
        if not hasattr(self, '_translate_process'):
            self._translate_process: Optional[subprocess.Popen] = None
            self._translate_status = "idle"
            self._translate_error: Optional[str] = None
            self._translate_log_queue: queue.Queue = queue.Queue()
            self._translate_thread: Optional[threading.Thread] = None
            self._translate_files_total = 0
            self._translate_files_current = 0
            self._translate_files_completed = 0
            self._translate_current_file = None

    def get_translation_providers(self) -> Dict[str, Any]:
        """
        Get available translation providers and their configurations.

        Returns:
            dict: Provider information including models and settings
        """
        try:
            from whisperjav.translate.providers import PROVIDER_CONFIGS, SUPPORTED_TARGETS

            providers = []
            for key, config in PROVIDER_CONFIGS.items():
                providers.append({
                    "id": key,
                    "name": key.upper() if key in ('glm', 'gpt') else key.title(),
                    "model": config.get('model'),
                    "env_var": config.get('env_var'),
                    "has_api_key": bool(os.getenv(config.get('env_var') or ''))
                })

            return {
                "success": True,
                "providers": providers,
                "target_languages": list(SUPPORTED_TARGETS)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_translation_settings(self) -> Dict[str, Any]:
        """
        Get saved translation settings, mapped to GUI camelCase format.

        Returns:
            dict: {success: bool, settings: {apiKey, targetLang, ...}}
        """
        try:
            from whisperjav.translate.settings import load_settings
            backend = load_settings()

            model_params = backend.get('model_params') or {}
            gui_settings = {
                'apiKey': backend.get('api_key', '') or '',
                'targetLang': backend.get('target_language', 'english'),
                'tone': backend.get('tone', 'standard'),
                'movieTitle': backend.get('movie_title', '') or '',
                'actress': backend.get('actress', '') or '',
                'plot': backend.get('movie_plot', '') or '',
                'sceneThreshold': backend.get('scene_threshold', 60),
                'maxBatchSize': backend.get('max_batch_size', 30),
                'temperature': model_params.get('temperature') or 0.5,
                'topP': model_params.get('top_p') or 0.9,
                'customEndpoint': backend.get('custom_endpoint', '') or '',
                'ollamaUrl': backend.get('ollama_url', '') or '',
                'provider': backend.get('provider', ''),
            }
            return {"success": True, "settings": gui_settings}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def saved_local_provider_notice(self, seen_in_browser: bool = False) -> Dict[str, Any]:
        """v1.10.0: the owner's line for a saved llama-cpp choice, for the GUI console.

        {text: ''} unless a saved 'local' choice was read as Ollama -- from the
        translate settings file (settings.py) or, when seen_in_browser, from the
        GUI's browser storage. The backend console gets the line once as well.
        """
        try:
            from whisperjav.translate.settings import saved_local_provider_notice
            return {"success": True, "text": saved_local_provider_notice(bool(seen_in_browser))}
        except Exception as e:
            return {"success": False, "text": "", "error": str(e)}

    # #435: the choices on the Ensemble translation row and the AI SRT Translate tab.
    # They lived only in browser storage, which private_mode (main.py, #236/#240)
    # clears at every launch, so they were forgotten. Kept in the translate settings
    # file under "gui_tab_state", a key the translate command line does not read.
    # Per-film fields (title, names, plot) and the AI SRT Translate API key are not kept.
    _TRANSLATION_TAB_FIELDS = {
        "ensemble": ("provider", "model", "modelOverride"),
        "srt": ("provider", "model", "customModel", "sourceLang", "targetLang", "tone",
                "customEndpoint", "maxBatchSize", "maxRetries", "rateLimit", "sceneThreshold"),
    }

    def get_translation_tab_state(self) -> Dict[str, Any]:
        """Saved translation choices per tab: {success, state: {ensemble: {...}, srt: {...}}}."""
        try:
            from whisperjav.translate.settings import load_settings
            saved = load_settings().get("gui_tab_state") or {}
            state = {}
            for tab, fields in self._TRANSLATION_TAB_FIELDS.items():
                values = saved.get(tab) if isinstance(saved.get(tab), dict) else {}
                state[tab] = {k: str(values[k]) for k in fields if values.get(k) not in (None, "")}
            return {"success": True, "state": state}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def save_translation_tab_state(self, tab: str, values: Dict[str, Any]) -> Dict[str, Any]:
        """Replace the saved choices of one tab ('ensemble' or 'srt'); unknown keys are ignored."""
        try:
            fields = self._TRANSLATION_TAB_FIELDS.get(tab)
            if fields is None:
                return {"success": False, "error": f"unknown tab: {tab}"}
            from whisperjav.translate.settings import load_settings, save_settings
            existing = load_settings()
            tabs = existing.get("gui_tab_state") if isinstance(existing.get("gui_tab_state"), dict) else {}
            tabs[tab] = {k: str(values[k]) for k in fields
                         if isinstance(values, dict) and values.get(k) not in (None, "")}
            existing["gui_tab_state"] = tabs
            if not save_settings(existing):
                return {"success": False, "error": "could not write the translate settings file"}
            return {"success": True}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def save_translation_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Save translation settings from GUI (camelCase) to file (snake_case).

        Merges with existing settings to preserve fields the modal doesn't
        manage (version, _comment, instructions_files, etc.).

        Args:
            settings: GUI settings dict with camelCase keys

        Returns:
            dict: Success status
        """
        try:
            from whisperjav.translate.settings import get_settings_path, load_settings
            import json

            # Load existing to preserve fields the modal doesn't touch
            existing = load_settings()

            # Map GUI camelCase → backend snake_case
            if 'apiKey' in settings:
                existing['api_key'] = settings['apiKey'] or None
            if 'targetLang' in settings:
                existing['target_language'] = settings['targetLang']
            if 'tone' in settings:
                existing['tone'] = settings['tone']
            if 'movieTitle' in settings:
                existing['movie_title'] = settings['movieTitle'] or None
            if 'actress' in settings:
                existing['actress'] = settings['actress'] or None
            if 'plot' in settings:
                existing['movie_plot'] = settings['plot'] or None
            if 'sceneThreshold' in settings:
                existing['scene_threshold'] = float(settings['sceneThreshold'])
            if 'maxBatchSize' in settings:
                existing['max_batch_size'] = int(settings['maxBatchSize'])
            if 'customEndpoint' in settings:
                existing['custom_endpoint'] = settings['customEndpoint'] or None
            if 'ollamaUrl' in settings:
                existing['ollama_url'] = settings['ollamaUrl'] or None
            if 'provider' in settings:
                existing['provider'] = settings['provider']

            # Nested model_params
            mp = existing.setdefault('model_params', {})
            if 'temperature' in settings:
                mp['temperature'] = float(settings['temperature'])
            if 'topP' in settings:
                mp['top_p'] = float(settings['topP'])

            settings_path = get_settings_path()
            settings_path.parent.mkdir(parents=True, exist_ok=True)

            with open(settings_path, 'w', encoding='utf-8') as f:
                json.dump(existing, f, indent=2, ensure_ascii=False)

            return {"success": True, "path": str(settings_path)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ------------------------------------------------------------------
    # GUI Settings Persistence
    # ------------------------------------------------------------------

    # Mapping: backend snake_case  ↔  frontend camelCase
    _GUI_SETTINGS_MAP = {
        # snake_case (backend)      camelCase (JS)
        "mode":                      "mode",
        "source_language":           "sourceLanguage",
        "subs_language":             "subsLanguage",
        "sensitivity":               "sensitivity",
        "model_override_enabled":    "modelOverrideEnabled",
        "model_override":            "modelOverride",
        "output_to_source":          "outputToSource",
        "output_dir":                "outputDir",
        "debug_logging":             "debugLogging",
        "save_metadata":             "saveMetadata",   # 1.10.4 (owner W842 INPUT2, W843)
        "output_format":             "outputFormat",
        "keep_temp":                 "keepTemp",
        "skip_existing":             "skipExisting",
        "remember_settings":         "rememberSettings",
        "fail_on_empty":             "failOnEmpty",
        "fail_on_suspect":           "failOnSuspect",
        "subs_sanitization_gate":    "subsSanitizationGate",   # 1.10.3 (owner W753 CL2, W754; name W772)
        "asr_telemetry":             "asrTelemetry",
        "model_refresh_audio_minutes": "modelRefreshAudioMinutes",
        "temp_dir":                  "tempDir",
        "offline_mode":              "offlineMode",
        "async_processing":          "asyncProcessing",
        "pass1_pipeline":            "pass1Pipeline",
        "pass1_sensitivity":         "pass1Sensitivity",
        "pass1_scene_detector":      "pass1SceneDetector",
        "pass1_speech_enhancer":     "pass1SpeechEnhancer",
        "pass1_enhance_for_vad":     "pass1EnhanceForVad",   # 1.10.2: "For VAD only" (owner W596 3)
        "pass1_speech_segmenter":    "pass1SpeechSegmenter",
        "pass1_model":               "pass1Model",
        "pass2_enabled":             "pass2Enabled",
        "pass2_pipeline":            "pass2Pipeline",
        "pass2_sensitivity":         "pass2Sensitivity",
        "pass2_scene_detector":      "pass2SceneDetector",
        "pass2_speech_enhancer":     "pass2SpeechEnhancer",
        "pass2_enhance_for_vad":     "pass2EnhanceForVad",
        "pass2_speech_segmenter":    "pass2SpeechSegmenter",
        "pass2_model":               "pass2Model",
        "merge_strategy":            "mergeStrategy",
        "ensemble_serial":           "ensembleSerial",   # "Finish each file" (owner W501)
        "pass1_preset":              "pass1Preset",
        "pass2_preset":              "pass2Preset",
        # 1.10.0 (item 6): read and saved through get_ui_language / set_ui_language, not
        # with the form; mapped so get_gui_settings reports it like every other key.
        "ui_language":               "uiLanguage",
    }
    # Reverse mapping (camelCase → snake_case)
    _GUI_SETTINGS_MAP_REV = {v: k for k, v in _GUI_SETTINGS_MAP.items()}

    def get_gui_settings(self) -> Dict[str, Any]:
        """
        Load persisted GUI settings and return them in camelCase for the frontend.
        """
        try:
            from whisperjav.settings.gui_settings import load_gui_settings
            backend = load_gui_settings()

            gui = {}
            for snake, camel in self._GUI_SETTINGS_MAP.items():
                if snake in backend:
                    gui[camel] = backend[snake]
            return {"success": True, "settings": gui}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def save_gui_settings(self, settings: Dict[str, Any]) -> Dict[str, Any]:
        """
        Save GUI settings from frontend (camelCase) to backend file (snake_case).
        """
        try:
            from whisperjav.settings.gui_settings import save_gui_settings

            backend_settings = {}
            for camel_key, value in settings.items():
                snake_key = self._GUI_SETTINGS_MAP_REV.get(camel_key)
                if snake_key:
                    backend_settings[snake_key] = value

            ok = save_gui_settings(backend_settings)
            return {"success": ok}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ------------------------------------------------------------------
    # Interface language (1.10.0, item 6, #448; owner W283)
    # ------------------------------------------------------------------

    UI_LANGUAGES = ("en", "zh-CN")

    @staticmethod
    def _display_language_is_chinese() -> bool:
        """True when the computer's display language is Chinese (any kind)."""
        try:
            if sys.platform == "win32":
                import ctypes
                langid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
                return (langid & 0x3FF) == 0x04  # primary language: Chinese
            import locale
            name = (locale.getlocale()[0] or os.environ.get("LC_ALL")
                    or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or "")
            return name.lower().startswith("zh")
        except Exception:
            return False

    def get_ui_language(self) -> Dict[str, Any]:
        """The language the GUI shows: the saved choice, or at the first start the
        computer's display language (Chinese -> "zh-CN", anything else -> "en")."""
        try:
            from whisperjav.settings.gui_settings import load_gui_settings
            saved = load_gui_settings().get("ui_language", "")
        except Exception:
            saved = ""
        if saved in self.UI_LANGUAGES:
            return {"success": True, "language": saved, "saved": True}
        language = "zh-CN" if self._display_language_is_chinese() else "en"
        return {"success": True, "language": language, "saved": False}

    def set_ui_language(self, language: str) -> Dict[str, Any]:
        """Save the language the user switched to. Kept whether Remember settings is
        on or off: save_gui_settings merges this one key into the file."""
        if language not in self.UI_LANGUAGES:
            return {"success": False, "error": f"Unknown interface language: {language!r}"}
        try:
            from whisperjav.settings.gui_settings import save_gui_settings
            return {"success": bool(save_gui_settings({"ui_language": language}))}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ------------------------------------------------------------------
    # Ensemble Parameter Presets
    # ------------------------------------------------------------------

    # Mapping: backend snake_case ↔ frontend camelCase for preset fields
    _PRESET_MAP = {
        "name":              "name",
        "pipeline":          "pipeline",
        "sensitivity":       "sensitivity",
        "scene_detector":    "sceneDetector",
        "speech_enhancer":   "speechEnhancer",
        "speech_segmenter":  "speechSegmenter",
        "vad_version":       "vadVersion",
        "model":             "model",
        "customized":        "customized",
        "params":            "params",       # nested dict — passed as-is
        "is_transformers":   "isTransformers",
        "is_qwen":           "isQwen",
        "is_anime_whisper":  "isAnimeWhisper",
        "is_cohere":         "isCohere",
        "framer":            "framer",
        "dsp_effects":       "dspEffects",
        "word_timestamps":   "wordTimestamps",  # a CrispASR pass's Timing tab (1.10.1; owner W418 3)
        "created_at":        "createdAt",
        "updated_at":        "updatedAt",
        "schema_version":    "schemaVersion",
    }
    _PRESET_MAP_REV = {v: k for k, v in _PRESET_MAP.items()}

    def _preset_to_camel(self, data: dict) -> dict:
        """Convert a preset dict from snake_case to camelCase."""
        out = {}
        for snake, camel in self._PRESET_MAP.items():
            if snake in data:
                out[camel] = data[snake]
        # Pass through any unmapped keys (e.g., extra params)
        for k, v in data.items():
            if k not in self._PRESET_MAP:
                out[k] = v
        return out

    def _preset_from_camel(self, data: dict) -> dict:
        """Convert a preset dict from camelCase to snake_case."""
        out = {}
        for camel, value in data.items():
            snake = self._PRESET_MAP_REV.get(camel, camel)
            out[snake] = value
        return out

    def list_presets(self) -> Dict[str, Any]:
        """List all saved ensemble parameter presets."""
        try:
            from whisperjav.settings.presets import list_presets
            presets = list_presets()
            return {
                "success": True,
                "presets": [self._preset_to_camel(p) for p in presets],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def load_preset(self, name: str) -> Dict[str, Any]:
        """Load a preset by name."""
        try:
            from whisperjav.settings.presets import load_preset
            data = load_preset(name)
            if data is None:
                return {"success": False, "error": f"Preset not found: {name}"}
            return {"success": True, "preset": self._preset_to_camel(data)}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def save_preset(self, name: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Save a preset.  *data* is camelCase from the frontend."""
        try:
            from whisperjav.settings.presets import save_preset
            backend = self._preset_from_camel(data)
            ok = save_preset(name, backend)
            return {"success": ok}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def delete_preset(self, name: str) -> Dict[str, Any]:
        """Delete a preset by name."""
        try:
            from whisperjav.settings.presets import delete_preset
            ok = delete_preset(name)
            return {"success": ok}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def test_provider_connection(self, provider: str, api_key: str = None) -> Dict[str, Any]:
        """
        Test connection to a translation provider.

        Args:
            provider: Provider ID (deepseek, glm, groq, local, etc.)
            api_key: Optional API key to test (uses env var if not provided)

        Returns:
            dict: Connection test result
        """
        try:
            from whisperjav.translate.providers import PROVIDER_CONFIGS
            import urllib.request
            import urllib.error
            import json

            config = PROVIDER_CONFIGS.get(provider)
            if not config:
                return {"success": False, "error": f"Unknown provider: {provider}"}

            # Ollama: test server connectivity instead of API key
            if provider == 'ollama':
                try:
                    from whisperjav.translate.ollama_manager import OllamaManager
                    mgr = OllamaManager(base_url=self._get_ollama_url())
                    if mgr.detect_server():
                        return {"success": True, "message": "Ollama server is running"}
                    elif mgr.detect_installation():
                        return {"success": False, "error": "Ollama installed but not running. Click 'Start Server'."}
                    else:
                        return {"success": False, "error": "Ollama not installed. Visit https://ollama.com to install."}
                except Exception as e:
                    return {"success": False, "error": f"Ollama check failed: {e}"}

            # Custom providers don't require API keys
            if provider == 'custom':
                return {
                    "success": True,
                    "message": "Custom provider - no API key required",
                }

            # Get API key
            env_var = config.get('env_var') or ''
            key = api_key or (os.getenv(env_var) if env_var else None)
            if not key:
                return {
                    "success": False,
                    "error": f"No API key. Set {config.get('env_var')} or provide key."
                }

            # Test with a minimal request at the provider's own models list (#465: Gemini, Claude, GLM and Groq
            # keys used to be checked at OpenAI's address). OpenCode is covered by the same path: its provider
            # entry names its own server, and key_check_request adds the routing header it requires.
            from whisperjav.translate.providers import (
                is_invalid_key_response, key_check_request, other_providers_key_line,
            )
            other_key = other_providers_key_line(provider, key)
            if other_key:
                return {"success": False, "error": other_key}
            test_url, headers = key_check_request(provider, key)
            req = urllib.request.Request(test_url, headers={**headers, "Content-Type": "application/json"})

            try:
                with urllib.request.urlopen(req, timeout=10) as response:
                    status_code = response.status
                # 1.10.3 (owner W624 A): the chat models the provider lists for this key, read again on every test;
                # the page adds them to the model menu.
                from whisperjav.translate.providers import PROVIDER_NAMES, fetch_model_ids
                return {
                    "success": True,
                    "message": f"Connected to {provider}",
                    "status_code": status_code,
                    "models": fetch_model_ids(provider, key, cache=False) or [],
                    # 1.10.3 (owner W772): the name the provider menu shows, for the menu heading and console line
                    "provider_name": PROVIDER_NAMES.get(provider, provider),
                }
            except urllib.error.HTTPError as e:
                try:
                    body = e.read().decode("utf-8", "replace")
                except Exception:
                    body = ""
                if is_invalid_key_response(provider, e.code, body):
                    return {"success": False, "error": "Invalid API key"}
                elif e.code == 403:
                    return {"success": False, "error": "API key lacks permissions"}
                else:
                    # Many APIs return 404 for /models but still work
                    return {
                        "success": True,
                        "message": f"API key accepted by {provider}",
                        "warning": f"Models endpoint returned {e.code}"
                    }

        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── Ollama-specific API methods ──────────────────────────────────────

    # Served when config/ollama_models.json cannot be read.  Must mirror that
    # file's instruct-only curation: v1.8.11 removed Qwen3-family *thinking*
    # models from the curated list because they emit chain-of-thought into the
    # SRT and break the format, but this fallback kept leading with
    # Shisa-v2.1-Qwen3-8B — so any user whose config failed to load was handed
    # the known-bad recommendation as option one.  #305's reporter was running
    # exactly that model when they reported English output in a Chinese
    # translation.  Kept in step by test_v192_small_fixes.py.
    _CURATED_MODELS_FALLBACK = [
        {"model": "gemma3:12b", "size": "8.1 GB", "label": "Gemma 3 12B (instruct)"},
        {"model": "qwen2.5:7b-instruct", "size": "4.7 GB", "label": "Qwen2.5-7B Instruct"},
        {"model": "huihui_ai/qwen2.5-abliterate:7b-instruct-q4_K_M", "size": "4.7 GB", "label": "Qwen2.5-7B-Abliterated Q4"},
        {"model": "dolphin-llama3:8b-256k-v2.9-q4_K_M", "size": "4.8 GB", "label": "Dolphin-Llama3-8B-256K Q4"},
    ]

    def get_ollama_curated_models(self) -> Dict[str, Any]:
        """Return the curated Ollama model list from config."""
        config_path = Path(__file__).parent.parent / 'config' / 'ollama_models.json'
        try:
            with open(config_path, 'r') as f:
                models = json.load(f)
            return {"success": True, "models": models}
        except (FileNotFoundError, json.JSONDecodeError) as e:
            # Fallback so the GUI doesn't break if the config is missing
            return {"success": True, "models": self._CURATED_MODELS_FALLBACK}

    def _get_ollama_url(self):
        """Get Ollama URL from settings or default."""
        try:
            from whisperjav.translate.settings import load_settings
            settings = load_settings()
            return settings.get('ollama_url') or None
        except Exception:
            return None

    def detect_ollama(self) -> Dict[str, Any]:
        """Check Ollama installation and server status."""
        try:
            from whisperjav.translate.ollama_manager import OllamaManager
            mgr = OllamaManager(base_url=self._get_ollama_url())
            server_running = mgr.detect_server()
            installation = mgr.detect_installation()
            return {
                "success": True,
                "installed": installation is not None,
                "running": server_running,
                "install_path": installation,
                "base_url": mgr.base_url,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def start_ollama_server(self) -> Dict[str, Any]:
        """Start the Ollama server if installed but not running."""
        try:
            from whisperjav.translate.ollama_manager import OllamaManager
            mgr = OllamaManager(base_url=self._get_ollama_url())
            started = mgr.start_server()
            return {"success": started}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def list_ollama_models(self) -> Dict[str, Any]:
        """List models available on the local Ollama server."""
        try:
            from whisperjav.translate.ollama_manager import OllamaManager
            mgr = OllamaManager(base_url=self._get_ollama_url())
            if not mgr.detect_server():
                return {"success": False, "error": "Ollama server is not running"}
            models = mgr.list_models()
            return {"success": True, "models": models}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def recommend_ollama_model(self) -> Dict[str, Any]:
        """Get VRAM-aware model recommendation."""
        try:
            from whisperjav.translate.ollama_manager import OllamaManager
            mgr = OllamaManager()
            rec = mgr.recommend_model()
            return {
                "success": True,
                "model": rec.name,
                "quality": rec.quality,
                "download_size": rec.download_size,
                "note": rec.note,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def pull_ollama_model(self, model_name: str) -> Dict[str, Any]:
        """Pull (download) a model from the Ollama registry."""
        try:
            from whisperjav.translate.ollama_manager import OllamaManager
            mgr = OllamaManager(base_url=self._get_ollama_url())
            success = mgr.pull_model(model_name)
            return {"success": success, "model": model_name}
        except Exception as e:
            return {"success": False, "error": str(e)}

    # ── File selection methods ───────────────────────────────────────────

    def select_srt_files(self) -> Dict[str, Any]:
        """
        Open file dialog to select SRT files for translation.

        Returns:
            dict: Selected file paths
        """
        windows = webview.windows
        if not windows:
            return {"success": False, "message": "No active window"}

        window = windows[0]

        file_types = [
            'Subtitle Files (*.srt)',
            'All Files (*.*)'
        ]

        result = window.create_file_dialog(
            FileDialog.OPEN,
            allow_multiple=True,
            file_types=file_types
        )

        if result and len(result) > 0:
            return {"success": True, "paths": list(result)}
        return {"success": False, "message": "No files selected"}

    def select_srt_folder(self) -> Dict[str, Any]:
        """
        Open folder dialog and find .srt files in the selected folder.

        Returns:
            dict: Found SRT file paths from the selected folder
        """
        windows = webview.windows
        if not windows:
            return {"success": False, "message": "No active window"}

        window = windows[0]
        result = window.create_file_dialog(FileDialog.FOLDER)

        if result and len(result) > 0:
            srt_files = srt_files_in(result[0])
            if srt_files:
                return {"success": True, "paths": srt_files, "folder": result[0]}
            return {"success": False, "message": "No .srt files found in selected folder"}
        return {"success": False, "message": "No folder selected"}

    @_one_start_at_a_time("_translate_start_lock", _TRANSLATION_START_BUSY)
    def start_translation(self, options: Dict[str, Any]) -> Dict[str, Any]:
        """
        Start translation process.

        Args:
            options: Translation options:
                - inputs: List[str] - Input SRT file paths
                - provider: str - Provider ID
                - target: str - Target language
                - model: str - Model override (optional)
                - api_key: str - API key (optional, uses env var)
                - tone: str - Translation tone (standard/pornify)
                - movie_title: str - Movie title context (optional)
                - actress: str - Actress name context (optional)
                - movie_plot: str - Plot summary context (optional)
                - output_dir: str - Output directory (optional)

        Returns:
            dict: Process start result
        """
        self._init_translation_state()

        if self._translate_process is not None:
            return {"success": False, "error": "Translation already in progress"}

        # Reset progress tracking
        self._translate_files_total = 0
        self._translate_files_current = 0
        self._translate_files_completed = 0
        self._translate_current_file = None

        try:
            # Build CLI arguments
            # Use -u flag for unbuffered stdout/stderr - critical for real-time streaming
            args = [sys.executable, "-u", "-m", "whisperjav.translate.cli"]

            # Input files
            inputs = options.get('inputs', [])
            if not inputs:
                return {"success": False, "error": "No input files specified"}

            args.append("-i")
            args.extend(inputs)

            # Provider
            provider = options.get('provider', 'deepseek')
            args.extend(["--provider", provider])

            # Ollama-specific: pass URL and auto-confirm model pull
            if provider == 'ollama':
                ollama_url = self._get_ollama_url()
                if ollama_url:
                    args.extend(["--ollama-url", ollama_url])
                args.append("--yes")  # Auto-confirm: GUI user has already chosen the model

            # Target language
            target = options.get('target_language', options.get('target', 'english'))
            args.extend(["--target", target])

            # Source language
            source = options.get('source_language', 'japanese')
            args.extend(["--source", source])

            # Optional arguments
            if options.get('model'):
                args.extend(["--model", options['model']])
            if options.get('api_key'):
                args.extend(["--api-key", options['api_key']])
            if options.get('tone'):
                args.extend(["--tone", options['tone']])
            if options.get('movie_title'):
                args.extend(["--movie-title", options['movie_title']])
            # Names field (multi-line) → --actress CLI arg
            if options.get('names'):
                args.extend(["--actress", options['names']])
            if options.get('movie_plot') or options.get('plot'):
                args.extend(["--movie-plot", options.get('movie_plot') or options['plot']])
            if options.get('endpoint'):
                args.extend(["--endpoint", options['endpoint']])
            if options.get('rate_limit'):
                args.extend(["--rate-limit", str(options['rate_limit'])])
            if options.get('scene_threshold'):
                args.extend(["--scene-threshold", str(options['scene_threshold'])])
            if options.get('max_batch_size'):
                args.extend(["--max-batch-size", str(options['max_batch_size'])])
            if options.get('max_retries'):
                args.extend(["--max-retries", str(options['max_retries'])])
            # Output directory — honor the shared Destination section.
            # 'source' is a sentinel meaning "save next to input file" (default).
            _out_dir = options.get('output_dir', '')
            if _out_dir and _out_dir.lower().strip() != 'source':
                args.extend(["-o", _out_dir])

            # Streaming — default True: prevents read timeout on slow MPS/CPU inference.
            # Non-streaming blocks the HTTP connection until the last token arrives; on
            # slow local backends this exceeds the timeout every batch. Streaming delivers
            # tokens incrementally so no read timeout can fire. See issue #196.
            if options.get('stream', True):
                args.append("--stream")

            # Debug logging — enables PySubtrans logging.debug() output.
            # Shows: messages sent to API, raw model responses, batch flow,
            # instruction loading. The checkbox is in GUI Advanced Options.
            if options.get('debug'):
                args.append("--debug")

            # Start process with unbuffered output for real-time streaming
            # PYTHONUNBUFFERED=1 ensures child process doesn't buffer stdout/stderr
            # UTF-8 encoding required: without explicit encoding, Popen uses the
            # system codec (GBK on Chinese Windows), which crashes when reading
            # non-ASCII translation output (e.g., Chinese characters). See #190.
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8:replace"

            self._translate_process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(REPO_ROOT),
                env=env
            )

            self._translate_status = "running"
            self._translate_error = None

            # Start output streaming thread
            self._translate_thread = threading.Thread(
                target=self._stream_translation_output,
                daemon=True
            )
            self._translate_thread.start()

            return {
                "success": True,
                "message": f"Translation started with {len(inputs)} file(s)",
                "pid": self._translate_process.pid
            }

        except Exception as e:
            self._translate_status = "error"
            return {"success": False, "error": str(e)}

    def _stream_translation_output(self):
        """Background thread to stream translation output and parse progress."""
        import re
        try:
            if self._translate_process and self._translate_process.stdout:
                for line in self._translate_process.stdout:
                    self._translate_log_queue.put(line)
                    # Parse progress: "Translating [1/3]: file_a.srt"
                    m = re.search(r'Translating \[(\d+)/(\d+)\]:\s+(.+)', line)
                    if m:
                        self._translate_files_current = int(m.group(1))
                        self._translate_files_total = int(m.group(2))
                        self._translate_current_file = m.group(3).strip()
                    # Parse completion: "Complete: file_a.english.srt"
                    if 'Complete:' in line:
                        self._translate_files_completed += 1
                    # Capture error messages for GUI display
                    if 'TRANSLATION FAILED' in line:
                        self._translate_error = 'Translation failed — no subtitles were translated'
                    elif line.startswith('Failed:') and not self._translate_error:
                        self._translate_error = line.strip()
                    elif 'Batch processing finished with' in line and 'error' in line:
                        self._translate_error = line.strip()
        except Exception as e:
            self._translate_log_queue.put(f"\n[ERROR] {e}\n")
        finally:
            if self._translate_process:
                self._translate_process.wait()

    def cancel_translation(self) -> Dict[str, Any]:
        """
        Cancel running translation process.

        Returns:
            dict: Cancellation result
        """
        self._init_translation_state()

        if self._translate_process is None:
            return {"success": False, "error": "No translation in progress"}

        try:
            self._translate_status = "cancelled"

            if PSUTIL_AVAILABLE:
                result = terminate_process_tree(self._translate_process.pid)
                if not result["success"]:
                    self._translate_process.terminate()
            else:
                self._translate_process.terminate()
                try:
                    self._translate_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._translate_process.kill()

            self._translate_log_queue.put("\n[CANCELLED] Translation cancelled.\n")
            self._translate_process = None

            return {"success": True, "message": "Translation cancelled"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_translation_status(self) -> Dict[str, Any]:
        """
        Get current translation status.

        Returns:
            dict: Translation status information
        """
        self._init_translation_state()

        # Check if process finished
        if self._translate_process is not None:
            poll = self._translate_process.poll()
            if poll is not None:
                exit_code = poll
                self._translate_process = None

                if self._translate_status != "cancelled":
                    if exit_code == 0:
                        self._translate_status = "completed"
                        self._translate_log_queue.put("\n[FINISHED] Translation completed (exit status 0).\n")
                    else:
                        self._translate_status = "error"
                        if not self._translate_error:
                            self._translate_error = f"Translation process exited with code {exit_code}"
                        self._translate_log_queue.put(f"\n[FINISHED WITH FAILURES] Translation exit status {exit_code}.\n")

        files_total = getattr(self, '_translate_files_total', 0)
        files_completed = getattr(self, '_translate_files_completed', 0)
        progress = int(100 * files_completed / max(files_total, 1)) if files_total > 0 else 0

        return {
            "status": self._translate_status,
            "progress": progress,
            "current_file": getattr(self, '_translate_current_file', None),
            "files_current": getattr(self, '_translate_files_current', 0),
            "files_completed": files_completed,
            "files_total": files_total,
            "has_logs": not self._translate_log_queue.empty(),
            "error": self._translate_error,
        }

    def get_translation_logs(self) -> List[str]:
        """
        Get new translation log lines.

        Returns:
            List of log lines
        """
        self._init_translation_state()

        logs = []
        while not self._translate_log_queue.empty():
            try:
                logs.append(self._translate_log_queue.get_nowait())
            except queue.Empty:
                break
        return logs
