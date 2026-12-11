"""
GUI settings persistence for WhisperJAV.

Stores user preferences so the GUI form state survives across sessions.
Follows the same pattern as whisperjav/translate/settings.py.

Safety features:
- Atomic writes via .tmp file (crash mid-write won't corrupt)
- Backup rotation before overwrite on version mismatch or corruption (keeps last 3)
- Schema migration: preserves user values across version changes when possible
"""

import json
import logging
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# pywebview runs each GUI call on its own thread: the form's save and the language switch
# (1.10.0, item 6) can arrive together, and each reads, merges and writes the whole file.
_SAVE_LOCK = threading.Lock()

SETTINGS_SCHEMA_VERSION = "1.0.0"
_MAX_BACKUPS = 3

# Default settings matching the GUI form's initial values.
# Keys use snake_case (backend convention); the API layer converts to/from
# camelCase for the JavaScript frontend.
#
# IMPORTANT: These values MUST match the `selected` attributes in
# whisperjav/webview_gui/assets/index.html.  On first launch (no settings
# file), loadFromBackend() returns these defaults and applies them to the
# form — a mismatch silently overrides the HTML-designed defaults.
DEFAULT_GUI_SETTINGS = {
    "version": SETTINGS_SCHEMA_VERSION,
    "_comment": "WhisperJAV GUI user preferences",

    # Tab 1 — Transcription  (values MUST match index.html `selected` attrs)
    "mode": "balanced",
    "source_language": "japanese",
    "subs_language": "native",
    "sensitivity": "aggressive",
    "model_override_enabled": False,
    "model_override": "",
    "output_to_source": True,
    "output_dir": "",
    "debug_logging": False,
    # 1.10.4 (owner W842 INPUT2, W843): the Advanced Options checkbox "Save metadata", off, sent with Ensemble runs.
    "save_metadata": False,
    "keep_temp": False,
    "skip_existing": False,
    "remember_settings": False,
    "fail_on_empty": False,
    "fail_on_suspect": False,
    # 1.10.3 (owner W753 CL2, W754; default strict W756 5): the subtitle sanitization gate. Without this entry a saved
    # "relaxed" was dropped at load (only keys named here are read back).
    "subs_sanitization_gate": "strict",
    "asr_telemetry": True,
    "model_refresh_audio_minutes": 20,
    "temp_dir": "",
    "offline_mode": False,
    "async_processing": False,

    # Tab 3 — Ensemble  (values MUST match index.html `selected` attrs)
    # 1.10.0 (owner W343, W344): pass 1 cohere-crispasr, balanced, FireRedVAD; pass 2
    # parakeet-crispasr, aggressive, TEN VAD; pass 2 off by default. The models are each
    # pipeline's default (crispasr/manifest.py PIPELINE_DEFAULT_MODEL), the first entry
    # app.js puts in the Model menu. Brought in line with the page in 1.10.1 (owner W526;
    # 1.9.5's Qwen3-ASR / anime-whisper values were left here when the page changed).
    "pass1_pipeline": "cohere-crispasr",
    "pass1_sensitivity": "balanced",
    "pass1_scene_detector": "semantic",
    "pass1_speech_enhancer": "none",
    # 1.10.2 (owner W596 3): "For VAD only" in the Speech Enhancer menu, ticked in index.html. A settings file from
    # before 1.10.2 has no such key and so takes this default.
    "pass1_enhance_for_vad": True,
    "pass1_speech_segmenter": "firered-vad",
    "pass1_model": "cohere-asr-ja-v0.1",
    "pass2_enabled": False,
    "pass2_pipeline": "parakeet-crispasr",
    "pass2_sensitivity": "aggressive",
    "pass2_scene_detector": "semantic",
    "pass2_speech_enhancer": "none",
    "pass2_enhance_for_vad": True,
    "pass2_speech_segmenter": "ten",
    "pass2_model": "parakeet-tdt-0.6b-ja",
    "merge_strategy": "pass1_primary",
    "ensemble_serial": True,      # "Finish each file", ticked in index.html (owner W493 1, W501)
    "pass1_preset": "",
    "pass2_preset": "",

    # 1.10.0 (item 6, #448; owner W283 3): the interface language, "en" or "zh-CN".
    # "" until the user first switches; the GUI then follows the computer's display
    # language. Saved whether Remember settings is on or off (save_gui_settings merges).
    "ui_language": "",
}


def get_gui_settings_path() -> Path:
    """Get platform-specific path for GUI settings file."""
    if sys.platform == "win32":
        base = Path(os.getenv("APPDATA", "~"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path.home() / ".config"

    path = (base / "WhisperJAV" / "gui_settings.json").expanduser()
    try:
        return path.resolve()
    except OSError:
        return path


def atomic_write_json(path, payload, logger_=None) -> None:
    """Write payload as JSON atomically; fall back to direct write on OSError (#309)."""
    import json as _json

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        _json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp_path, path)
    except OSError as exc:
        if logger_ is not None:
            logger_.warning("Atomic replace failed for %s (%s); direct write", path, exc)
        with open(path, "w", encoding="utf-8") as f:
            _json.dump(payload, f, indent=2, ensure_ascii=False)
        try:
            tmp_path.unlink()
        except OSError:
            pass


def _rotate_backups(settings_path: Path) -> Optional[Path]:
    """
    Create a numbered backup of *settings_path* and rotate old backups.

    Keeps the last ``_MAX_BACKUPS`` copies (.bak.1 = newest, .bak.N = oldest).
    Returns the backup path on success, None on failure.
    """
    if not settings_path.exists():
        return None

    try:
        # Rotate: .bak.3 → delete, .bak.2 → .bak.3, .bak.1 → .bak.2
        for i in range(_MAX_BACKUPS, 1, -1):
            older = settings_path.with_suffix(f".json.bak.{i}")
            newer = settings_path.with_suffix(f".json.bak.{i - 1}")
            if newer.exists():
                if older.exists():
                    older.unlink()
                newer.rename(older)

        # Current → .bak.1
        backup_path = settings_path.with_suffix(".json.bak.1")
        shutil.copy2(str(settings_path), str(backup_path))
        return backup_path

    except Exception as exc:
        logger.warning("Failed to create settings backup: %s", exc)
        return None


def _migrate_settings(settings: dict) -> dict:
    """
    Attempt to migrate settings from an older schema version.

    Instead of discarding all user values on version mismatch, we preserve
    every key that still exists in the current schema.  Only truly removed
    keys are dropped.  Returns a merged dict with the current version stamp.
    """
    merged = DEFAULT_GUI_SETTINGS.copy()
    preserved = 0
    for key, value in settings.items():
        if key in ("version", "_comment"):
            continue
        if key in merged:
            merged[key] = value
            preserved += 1

    logger.info(
        "Migrated GUI settings from v%s → v%s (%d/%d keys preserved)",
        settings.get("version", "?"),
        SETTINGS_SCHEMA_VERSION,
        preserved,
        len([k for k in merged if k not in ("version", "_comment")]),
    )
    return merged


def load_gui_settings() -> dict:
    """
    Load GUI settings from disk.

    Behaviour on error:
    - Missing file → returns defaults (no backup needed).
    - Version mismatch → backs up old file, migrates user values forward.
    - Corrupt JSON → backs up old file, returns defaults.
    - Other I/O error → returns defaults (file untouched).
    """
    settings_path = get_gui_settings_path()

    if not settings_path.exists():
        logger.debug("No GUI settings file found, using defaults")
        return DEFAULT_GUI_SETTINGS.copy()

    try:
        with open(settings_path, "r", encoding="utf-8") as f:
            settings = json.load(f)

        if settings.get("version") != SETTINGS_SCHEMA_VERSION:
            backup = _rotate_backups(settings_path)
            if backup:
                logger.warning(
                    "GUI settings version mismatch (got %s, expected %s). "
                    "Backed up to: %s",
                    settings.get("version"),
                    SETTINGS_SCHEMA_VERSION,
                    backup,
                )
            else:
                logger.warning(
                    "GUI settings version mismatch (got %s, expected %s), "
                    "migrating with defaults for new keys",
                    settings.get("version"),
                    SETTINGS_SCHEMA_VERSION,
                )
            return _migrate_settings(settings)

        # Merge with defaults so newly added keys are present
        merged = DEFAULT_GUI_SETTINGS.copy()
        for key, value in settings.items():
            if key in merged:
                merged[key] = value
        return merged

    except json.JSONDecodeError as exc:
        backup = _rotate_backups(settings_path)
        if backup:
            logger.warning(
                "Corrupt GUI settings file (JSON error: %s). Backed up to: %s",
                exc, backup,
            )
        else:
            logger.warning(
                "Corrupt GUI settings file (JSON error: %s), using defaults", exc,
            )
        return DEFAULT_GUI_SETTINGS.copy()

    except Exception as exc:
        logger.warning("Failed to load GUI settings: %s, using defaults", exc)
        return DEFAULT_GUI_SETTINGS.copy()


def save_gui_settings(settings: dict) -> bool:
    """
    Save GUI settings to disk.

    Merges *settings* into the existing file so that callers don't need to
    supply every key.  Uses atomic write (write to .tmp, then rename) so a
    crash mid-write won't corrupt the settings file.  Returns True on success.
    """
    settings_path = get_gui_settings_path()

    try:
        with _SAVE_LOCK:
            # Load existing to preserve keys the caller didn't touch
            existing = load_gui_settings()
            for key, value in settings.items():
                if key not in ("version", "_comment"):
                    existing[key] = value

            # Ensure metadata
            existing["version"] = SETTINGS_SCHEMA_VERSION
            existing["_comment"] = DEFAULT_GUI_SETTINGS["_comment"]

            # Atomic write with junction-safe fallback (#309)
            atomic_write_json(settings_path, existing, logger_=logger)

        logger.debug("GUI settings saved to %s", settings_path)
        return True

    except Exception as exc:
        logger.error("Failed to save GUI settings: %s", exc)
        # Clean up .tmp if it was left behind
        tmp_path = settings_path.with_suffix(".json.tmp")
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        return False
