#!/usr/bin/env python3
"""Audio extraction module using FFmpeg."""

import subprocess
import time
from typing import Union
from pathlib import Path
from typing import Optional, Tuple

import shutil
from whisperjav.utils.logger import logger
from whisperjav.modules.audio_integrity import IntegrityProbe, console_message, stop_requested

class AudioExtractor:
    """Extract audio from media files using FFmpeg."""

    def __init__(self,
                 sample_rate: int = 16000,
                 channels: str = "mono",
                 audio_codec: str = "pcm_s16le",
                 ffmpeg_path: Optional[str] = None,
                 check_integrity: bool = True):
        self.sample_rate = sample_rate
        self.channels = channels
        self.audio_codec = audio_codec
        self.ffmpeg_path = ffmpeg_path or self._find_ffmpeg()
        # 1.9.4 (REQ1): the audio check runs with every extraction. Its report
        # for the last extracted file is kept here for the pipeline to act on.
        self.check_integrity = check_integrity
        self.last_integrity = None

    def _find_ffmpeg(self) -> str:
        """Find FFmpeg executable in system PATH."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg not found. Please install FFmpeg.")
        logger.debug(f"Found FFmpeg at: {ffmpeg}")
        return ffmpeg

    def extract(self, input_file: Union[str, Path], output_path: Union[str, Path]) -> Tuple[Path, float]:
        """Extract audio from media file.

        Returns:
            Tuple of (output_path, duration_seconds)
        """
        input_file = Path(input_file)
        output_path = Path(output_path)

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # INFO, not debug (#429 group): on a long or slow-disk file this stage can run
        # for minutes with nothing else on screen, so the user needs to see it start.
        logger.info(f"Extracting the audio from {input_file.name}...")

        # Build FFmpeg command
        # "-loglevel level+info" tags each FFmpeg line with its level, so the
        # audio check can count real decoder errors ("[error]") without
        # guessing from the wording; the "Duration:" line read below is kept.
        # An FFmpeg too old to know the "level" flag rejects it; the command is
        # then run once more without it (see _run_ffmpeg).
        cmd = [
            self.ffmpeg_path,
            "-loglevel", "level+info",
            "-i", str(input_file),
            "-vn",  # No video
            # 1.9.4: put silence where the audio track has a hole, as a video
            # player does. Without it FFmpeg joins the sound on either side of a
            # hole and every later subtitle comes out early by the hole's length
            # (film A of docs/measurements/v1.9.4: five 2-second holes, up to 10 s early). Same single
            # FFmpeg pass, no extra time measured.
            # async=1 only fills holes and drops overlaps of 0.1 s or more
            # (aresample's min_hard_comp); smaller timing jitter is left alone.
            # NOT "first_pts=0": FFmpeg rebuilds the filter when the audio's
            # sample rate or channel layout changes partway through a file, and a
            # rebuilt filter with first_pts=0 inserts silence as long as the time
            # already played (adversary review 2026-10-05: a 20 s test file became
            # 30 s). Audio that starts after the video therefore keeps its 1.9.3
            # behaviour (not shifted); aligning it is a separate change.
            "-af", "aresample=async=1",
            "-acodec", self.audio_codec,
            "-ar", str(self.sample_rate),
            "-ac", "1" if self.channels == "mono" else "2",
            "-y",  # Overwrite output
            str(output_path)
        ]

        try:
            # Run FFmpeg. No timeout: extraction of a long file on a slow or sleeping
            # drive legitimately takes many minutes, and killing it would lose the run.
            started = time.monotonic()
            self.last_integrity = None
            probe = (IntegrityProbe(self._find_ffprobe(), input_file)
                     if self.check_integrity else None)
            try:
                result = self._run_ffmpeg(cmd)
            except subprocess.CalledProcessError:
                # 2026-12-21: a file with corrupted AAC packets makes FFmpeg's native
                # AAC decoder emit a wild channel layout (e.g. 46 channels), which
                # aborts aresample ("there is not enough information to do it") and
                # fails the whole extraction. Apple's AudioToolbox decoder (aac_at,
                # macOS only) conceals the damaged frames and decodes cleanly, so
                # retry once with it when the input audio is AAC.
                retry_cmd = self._aac_toolbox_retry_cmd(cmd, input_file)
                if retry_cmd is None:
                    raise
                logger.warning("FFmpeg audio extraction failed (possibly corrupted AAC); "
                               "retrying with the system AAC decoder (aac_at)")
                result = self._run_ffmpeg(retry_cmd)
            elapsed = time.monotonic() - started

            # Get duration. Never by decoding the extracted file again: ffprobe
            # reads it out of the header, and failing that FFmpeg already printed
            # it while extracting.
            duration = self._get_audio_duration(output_path, result.stderr)

            logger.info(f"Audio ready: {duration:.1f} seconds of audio, "
                        f"extracted in {elapsed:.1f} seconds")

            if probe is not None:
                report = probe.finish(duration, result.stderr)
                self.last_integrity = report
                message = console_message(report, input_file.name, stopping=stop_requested())
                if report.suspect:
                    logger.warning(message)
                else:
                    logger.info(message)
            return output_path, duration

        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg error: {e.stderr}")
            raise RuntimeError(f"Failed to extract audio: {e.stderr}")

    def _aac_toolbox_retry_cmd(self, cmd, input_file) -> Optional[list]:
        """Build an extraction command that forces FFmpeg's aac_at input decoder.

        Returns None unless the input's first audio stream is AAC and this FFmpeg
        build has the AudioToolbox decoder (aac_at, macOS only).
        """
        if "-c:a" in cmd or "-i" not in cmd:
            return None
        try:
            ffprobe = self._find_ffprobe()
            if not ffprobe:
                return None
            probe = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1",
                 str(input_file)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if probe.stdout.strip().lower() != "aac":
                return None
            decoders = subprocess.run(
                [self.ffmpeg_path, "-hide_banner", "-decoders"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            if " aac_at " not in (decoders.stdout or ""):
                return None
        except (OSError, subprocess.SubprocessError):
            return None
        i = cmd.index("-i")
        return cmd[:i] + ["-c:a", "aac_at"] + cmd[i:]

    @staticmethod
    def _run_ffmpeg(cmd):
        """Run the extraction. If this FFmpeg rejects "-loglevel level+info"
        (builds older than the "level" flag), run it once more without it: the
        extraction is unchanged, only the audio check's decoder-error count is
        then unavailable (untagged lines count as none)."""
        try:
            return subprocess.run(cmd, capture_output=True, text=True,
                                  encoding='utf-8', errors='replace', check=True)
        except subprocess.CalledProcessError as e:
            if "Invalid loglevel" not in (e.stderr or "") or "-loglevel" not in cmd:
                raise
            i = cmd.index("-loglevel")
            logger.debug("This FFmpeg does not accept '-loglevel level+info'; extracting without it")
            return subprocess.run(cmd[:i] + cmd[i + 2:], capture_output=True, text=True,
                                  encoding='utf-8', errors='replace', check=True)

    def _get_audio_duration(self, audio_file: Path, extract_stderr: Optional[str] = None) -> float:
        """Get duration of audio file in seconds.

        The duration lives in the file header. Until v1.9.3 this ran FFmpeg a
        second time with "-f null -", which decodes the whole extracted file from
        end to end and throws the samples away, purely to read one line off the
        front of its log -- a second pass over every byte of audio, on every file,
        in every pipeline. Nothing here decodes any more:

        1. ffprobe reads the extracted file's header and stops.
        2. If ffprobe is missing, the extracted file's own WAV header is read,
           which is also just a header read and is still about the right file.
        3. Failing both, the extraction run's own log is reused: FFmpeg prints
           the SOURCE's "Duration:" line before it starts work, so it costs
           nothing to read -- but it describes the source container, which is not
           always the same length as the audio stream taken out of it, and a
           source that prints "Duration: N/A" gives nothing at all. That is why
           it is the last resort rather than the first.

        Args:
            audio_file: The extracted audio file.
            extract_stderr: FFmpeg's output from the extraction run, if this is
                being called straight after one.

        Returns:
            Duration in seconds, or 0.0 if it could not be determined -- the
            same answer this returned on failure before.
        """
        ffprobe = self._find_ffprobe()
        if ffprobe:
            try:
                result = subprocess.run(
                    [ffprobe, "-v", "error",
                     "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1",
                     str(audio_file)],
                    capture_output=True, text=True,
                    encoding='utf-8', errors='replace', timeout=30)
                if result.returncode == 0 and result.stdout.strip():
                    return float(result.stdout.strip())
            except (subprocess.SubprocessError, ValueError) as e:
                logger.debug(f"ffprobe could not report the duration: {e}")

        try:
            import soundfile as sf

            info = sf.info(str(audio_file))
            if info.samplerate > 0 and info.frames > 0:
                logger.debug("Duration taken from the extracted file's own header")
                return info.frames / float(info.samplerate)
        except Exception as e:
            logger.debug(f"Could not read the extracted file's header: {e}")

        if extract_stderr:
            duration = self._parse_ffmpeg_duration(extract_stderr)
            if duration > 0.0:
                logger.debug("Duration taken from the extraction run's own output "
                             "(the source's, not the extracted file's)")
                return duration

        logger.debug(f"Could not determine the duration of {audio_file.name}")
        return 0.0

    def _find_ffprobe(self) -> Optional[str]:
        """Find ffprobe, which normally sits beside the ffmpeg we already found."""
        beside = Path(self.ffmpeg_path).with_name("ffprobe" + Path(self.ffmpeg_path).suffix)
        if beside.is_file():
            return str(beside)
        return shutil.which("ffprobe")

    @staticmethod
    def _parse_ffmpeg_duration(ffmpeg_output: str) -> float:
        """Read the 'Duration: 00:01:23.45' line out of FFmpeg's own output."""
        for line in ffmpeg_output.split('\n'):
            if "Duration:" not in line:
                continue
            duration_str = line.split("Duration:")[1].split(",")[0].strip()
            parts = duration_str.split(":")
            if len(parts) != 3:
                continue
            try:
                return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
            except ValueError:
                # "Duration: N/A" for a stream with no known length.
                continue
        return 0.0
