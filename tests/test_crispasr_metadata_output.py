"""
--save-metadata (1.10.4; owner W833, W834, W837): the GGUF chain's per-file metadata record, beside the pass's
subtitle file (whisperjav/pipelines/crispasr_pipeline.py: _write_metadata; the framer's keep switch in
whisperjav/modules/subtitle_pipeline/framers/vad_grouped.py; the pass worker's hand-over and move; main.py's switch,
run identifier and line; run_outcome.write_manifest).

What runs for real: the chain's process(), its scene and speech-segmentation steps, ChronosJAV's VadGroupedFramer, the
line rule, stitching and post-processing, the pass worker's name rule and move. Stand-ins: CrispASR's readiness and
model file, audio extraction, the scene detector (a fake that writes the scene WAVs and returns a real
SceneDetectionResult), the speech segmenter backend (a fake returning real SegmentationResults) and the engine. No model
is loaded and nothing is downloaded.

Run with: python -m pytest tests/test_crispasr_metadata_output.py -q
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from whisperjav.crispasr import install
from whisperjav.crispasr.engine import CrispSegment, CrispToken
from whisperjav.modules.scene_detection_backends import SceneDetectorFactory
from whisperjav.modules.scene_detection_backends.base import SceneDetectionResult, SceneInfo
from whisperjav.modules.speech_segmentation.base import SegmentationResult, SpeechSegment
from whisperjav.modules.speech_segmentation.factory import SpeechSegmenterFactory
from whisperjav.modules.subtitle_pipeline.framers.vad_grouped import VadGroupedFramer
from whisperjav.pipelines import crispasr_pipeline as chain
from whisperjav.pipelines.crispasr_pipeline import CrispASRPipeline
from whisperjav.pipelines.parakeet_crispasr_pipeline import ParakeetCrispASRPipeline

RATE = 16000
PARAMS = {"threshold": 0.3, "hop_size": 256, "max_speech_duration_s": float("inf"), "floor": np.float64("nan"),
          "pads": (100, 200), 7: "integer key"}


class Stage:
    """Everything outside the chain, replaced. ``segments`` per scene index: a list of (start, end) speech segments,
    an Exception the backend raises, or {"error": ...} for a backend that caught its own failure."""

    def __init__(self, monkeypatch, tmp_path):
        self.tmp = tmp_path
        from whisperjav.modules.hallucination_remover import HallucinationRemover

        def no_lists(remover):
            raise RuntimeError("no lists in tests")

        monkeypatch.setattr(HallucinationRemover, "_load_patterns", no_lists)
        runtime = install.RuntimeChoice(True, "cuda", None, False, "0.8.55+cuda", "cuda")
        model_file = tmp_path / "model.gguf"
        model_file.write_bytes(b"GGUF")
        monkeypatch.setattr(install, "prepare_runtime", lambda device, model: runtime)
        monkeypatch.setattr(install, "ensure_model", lambda model, offline=None: model_file)
        monkeypatch.setattr(install, "stage_model", lambda path, temp_dir, sha256: Path(path))
        import whisperjav.modules.analytics as analytics
        monkeypatch.setattr(analytics, "report", lambda *a, **k: None)

        def extract(pipe, input_file, basename):
            wav = pipe.temp_dir / f"{basename}_extracted.wav"
            sf.write(str(wav), np.zeros(20 * RATE, dtype=np.float32), RATE, subtype="PCM_16")
            return wav, 20.0

        monkeypatch.setattr(CrispASRPipeline, "_extract_audio", extract)

        stage = self
        self.method = "semantic"          # what the scene detector reports it ran
        self.semantic_record = {"segments": [{"asr_processing": {"start": 0.0}}], "score": float("-inf")}
        self.segments = {0: [(1.0, 2.0), (3.0, 4.5)], 1: [(0.5, 1.5)]}
        self.parameters = dict(PARAMS)

        class Adapter:
            semantic_metadata = None

        class Detector:
            def __init__(self):
                self._detector = type("Backend", (), {"_adapter": Adapter()})()

            def detect_scenes(self, wav, scenes_dir, basename, **kwargs):
                scenes = []
                for i, start in enumerate((0.0, 10.0)):
                    path = Path(scenes_dir) / f"{basename}_scene_{i:04d}.wav"
                    sf.write(str(path), np.full(10 * RATE, 0.01, dtype=np.float32), RATE, subtype="PCM_16")
                    scenes.append(SceneInfo(start_sec=start, end_sec=start + 10.0, scene_path=path,
                                            detection_pass=1, metadata={"context": {"label": f"c{i}"}}))
                self._detector._adapter.semantic_metadata = dict(stage.semantic_record)
                return SceneDetectionResult(scenes=scenes, method=stage.method, audio_duration_sec=20.0,
                                            parameters={"min_duration": 12, "max_duration": 48},
                                            processing_time_sec=0.5)

            def cleanup(self):
                self._detector._adapter = None

        monkeypatch.setattr(SceneDetectorFactory, "safe_create_from_legacy_kwargs", staticmethod(
            lambda **kwargs: Detector()))

        class Segmenter:
            def __init__(self):
                self.scene = 0

            def segment(self, audio, sample_rate=16000):
                answer = stage.segments.get(self.scene, [])
                self.scene += 1
                if isinstance(answer, Exception):
                    raise answer
                if isinstance(answer, dict):
                    return SegmentationResult(segments=[], groups=[], method="ten", audio_duration_sec=10.0,
                                              parameters=dict(stage.parameters), error=answer["error"])
                segs = [SpeechSegment(s, e, int(s * RATE), int(e * RATE), 0.75, {"raw_start": s - 0.1})
                        for s, e in answer]
                return SegmentationResult(segments=segs, groups=[[g] for g in segs], method="ten",
                                          audio_duration_sec=len(audio) / sample_rate,
                                          parameters=dict(stage.parameters), processing_time_sec=0.01)

            def cleanup(self):
                pass

        monkeypatch.setattr(SpeechSegmenterFactory, "create", staticmethod(lambda backend, **kwargs: Segmenter()))

        class Engine:
            def __init__(self, *args, **kwargs):
                self.n_threads = 8
                self.opened = self.closed = 0

            @property
            def is_open(self):
                return self.opened > self.closed

            def open(self):
                self.opened += 1

            def transcribe(self, audio):
                n = len(audio) / RATE
                tokens = (CrispToken("こんにちは", 0.0, n / 2, 1.0), CrispToken("。", n / 2, n, 1.0))
                return [CrispSegment("こんにちは。", 0.0, n, (), tokens)]

            def close(self):
                if self.is_open:
                    self.closed += 1

            def cleanup(self):
                self.close()

        monkeypatch.setattr(chain, "BindingEngine", Engine)

    def media(self, name="film"):
        path = self.tmp / f"{name}.mp4"
        path.write_bytes(b"")
        return {"path": str(path), "basename": name}


@pytest.fixture
def stage(monkeypatch, tmp_path):
    return Stage(monkeypatch, tmp_path)


def make(tmp_path, folder="out", **kwargs):
    kwargs.setdefault("scene_detector", "semantic")
    return ParakeetCrispASRPipeline(output_dir=str(tmp_path / folder), temp_dir=str(tmp_path / f"temp_{folder}"),
                                    **kwargs)


def as_pass(pipe, number=1, code="ja", config=None):
    """What the pass worker sets per file (pass_worker: _configure_trace and the --save-metadata lines)."""
    pipe.pass_tag = f"pass{number}"
    pipe.raw_subs_dir = str(pipe.output_dir / "raw_subs")
    if pipe.metadata_output:
        pipe.metadata_language_code = code
        pipe.metadata_pass_config = config if config is not None else {
            "pipeline": "parakeet-crispasr", "sensitivity": "aggressive", "speech_segmenter": None, "params": None,
            "xxl_exe": "C:/somewhere/xxl.exe", "xxl_args": "--secret-ish", "hf_token": "abc"}


def metadata_files(folder):
    return sorted(p.name for p in Path(folder).glob("*metadata*"))


def read_record(folder, name):
    text = (Path(folder) / name).read_text(encoding="utf-8")
    # Strict JSON: no NaN or Infinity literals.
    return json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))


def without_times(md):
    """The returned record without the values that differ from run to run."""
    md = json.loads(json.dumps(md, default=str))
    md["metadata_master"].pop("created_at"), md["metadata_master"].pop("updated_at")
    md.pop("total_time_sec")
    md["summary"].pop("total_processing_time_seconds")
    md["stages"].get("asr", {}).pop("seconds", None)
    md["stages"].get("asr", {}).pop("open_seconds", None)
    for key in ("input_file", "input_info", "output_files", "srt_path"):
        md.pop(key, None)
    md["config"]["crispasr"].pop("model_path", None)
    post = md["stages"].get("postprocessing", {})
    post.pop("seconds", None)
    if post.get("original_srt"):
        post["original_srt"] = Path(post["original_srt"]).name     # the two runs write into their own folders
    return md


# ---------------------------------------------------------------------------------------------------
# The framer's keep switch (owner W834 safeguard 1)
# ---------------------------------------------------------------------------------------------------

class TestFramerKeepSwitch:
    def test_off_by_default_stores_nothing(self, stage):
        framer = VadGroupedFramer(segmenter_backend="ten")
        framer.frame(np.zeros(RATE, dtype=np.float32), RATE)
        assert VadGroupedFramer.keep_last_result is False
        assert "last_result" not in vars(framer) and framer.last_result is None

    def test_on_keeps_the_last_result(self, stage):
        framer = VadGroupedFramer(segmenter_backend="ten")
        framer.keep_last_result = True
        result = framer.frame(np.zeros(10 * RATE, dtype=np.float32), RATE)
        assert isinstance(framer.last_result, SegmentationResult)
        assert [s.start_sec for s in framer.last_result.segments] == [1.0, 3.0]
        assert len(result.frames) == 2

    def test_a_failed_segment_call_leaves_no_earlier_result(self, stage):
        stage.segments = {0: [(1.0, 2.0)], 1: RuntimeError("backend broke")}
        framer = VadGroupedFramer(segmenter_backend="ten")
        framer.keep_last_result = True
        framer.frame(np.zeros(10 * RATE, dtype=np.float32), RATE)
        with pytest.raises(RuntimeError):
            framer.frame(np.zeros(10 * RATE, dtype=np.float32), RATE)
        assert framer.last_result is None


# ---------------------------------------------------------------------------------------------------
# Off: nothing changes
# ---------------------------------------------------------------------------------------------------

class TestSwitchOff:
    def test_off_writes_nothing_and_the_framer_keeps_nothing(self, stage, tmp_path, monkeypatch):
        made = []
        original = VadGroupedFramer.__init__

        def spy(self, *args, **kwargs):
            original(self, *args, **kwargs)
            made.append(self)

        monkeypatch.setattr(VadGroupedFramer, "__init__", spy)
        pipe = make(tmp_path)
        as_pass(pipe)
        md = pipe.process(stage.media())
        assert metadata_files(pipe.output_dir) == []
        assert made and all("keep_last_result" not in vars(f) and "last_result" not in vars(f) for f in made)
        assert md["metadata_master"]["structure_version"] == "1.0.0"
        assert "metadata_output" not in md and "speech_segmentation" not in md

    def test_on_and_off_give_the_same_subtitle_file_and_the_same_returned_record(self, stage, tmp_path):
        off = make(tmp_path, "off")
        as_pass(off)
        md_off = off.process(stage.media())
        on = make(tmp_path, "on", metadata_output=True, run_id="R1")
        as_pass(on)
        md_on = on.process(stage.media())
        srt_off = Path(md_off["output_files"]["final_srt"]).read_bytes()
        srt_on = Path(md_on["output_files"]["final_srt"]).read_bytes()
        assert srt_off == srt_on and srt_on
        assert without_times(md_off) == without_times(md_on)

    def test_debug_master_record_is_unchanged_by_the_switch(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1", save_metadata_json=True)
        as_pass(pipe)
        md = pipe.process(stage.media())
        master = json.loads((pipe.temp_dir / "film_master.json").read_text(encoding="utf-8"))
        assert master["metadata_master"]["structure_version"] == "1.0.0"
        assert set(master) == set(json.loads(json.dumps(md, default=str)))
        for key in ("metadata_output", "pass_settings", "scene_detection", "speech_segmentation"):
            assert key not in master


# ---------------------------------------------------------------------------------------------------
# On: the record
# ---------------------------------------------------------------------------------------------------

class TestRecord:
    def test_name_sections_and_association(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="20261202T101401.482113-18244")
        as_pass(pipe)
        md = pipe.process(stage.media())
        # Written under the worker's code with "whisperjav", which the worker renames to <name>.ja.pass1.metadata.json.
        assert metadata_files(pipe.output_dir) == ["film.ja.whisperjav.metadata.json"]
        rec = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")
        out = rec["metadata_output"]
        assert out["run_id"] == "20261202T101401.482113-18244" and out["pass"] == "pass1"
        assert out["status"] == "complete" and out["problems"] == []
        srt_bytes = Path(md["output_files"]["final_srt"]).read_bytes()
        import hashlib
        assert out["subtitle_file"]["name"] == "film.ja.pass1.srt"
        assert out["subtitle_file"]["sha256"] == hashlib.sha256(srt_bytes).hexdigest()
        assert rec["metadata_master"]["structure_version"] == "1.1.0"
        # Every key of the existing record is kept.
        assert set(json.loads(json.dumps(md, default=str))) <= set(rec)
        for key in ("pass_settings", "scene_detection", "speech_segmentation"):
            assert key in rec

    def test_pass_settings_complete_with_xxl_and_credentials_left_out(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        ps = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")["pass_settings"]
        assert ps["pass_config"] == {"pipeline": "parakeet-crispasr", "sensitivity": "aggressive",
                                     "speech_segmenter": None, "params": None}
        assert sorted(ps["left_out"]) == ["pass_config.hf_token", "pass_config.xxl_args", "pass_config.xxl_exe"]
        assert "main.py filled its defaults" in ps["pass_config_is"]
        resolved = ps["resolved"]
        assert resolved["crispasr"]["speech_segmenter_settings"] == pipe.segmenter.as_dict()
        assert resolved["crispasr"]["crispasr_version"] == "0.8.55+cuda"
        assert resolved["engine_row"]["line_rule"] == pipe.engine.line_rule
        assert resolved["scene_detector"] == pipe.scene_detector_kwargs()
        assert resolved["subs_sanitization_gate"] in ("strict", "relaxed")

    def test_scene_detection_native_values(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        sd = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")["scene_detection"]
        assert sd["configured"] == "semantic" and sd["ran"] == "semantic"
        assert sd["parameters_reported"] == {"min_duration": 12, "max_duration": 48}
        assert sd["audio"]["sample_rate_hz"] == RATE and sd["audio"]["frames"] == 20 * RATE
        second = sd["scenes"][1]
        assert (second["scene_id"], second["start_s"], second["end_s"]) == (1, 10.0, 20.0)
        assert second["origin_sample"] == 10 * RATE and second["wav_number"] == 1
        assert second["wav"] == "film_scene_0001.wav" and second["wav_frames"] == 10 * RATE
        assert second["detection_pass"] == 1 and second["metadata"] == {"context": {"label": "c1"}}
        # The semantic module's own record, as this detection held it; its -inf listed as converted.
        assert sd["detector_record"]["score"] == "-inf"

    def test_speech_segmentation_native_values_and_non_finite_numbers(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        rec = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")
        ss = rec["speech_segmentation"]
        assert ss["configured"] == "ten" and ss["basis"]["confidence"] == "mean of TEN's frame probabilities"
        assert ss["as_handed_to_factory"]["max_group_duration_s"] == pipe.segmenter.max_group_duration_s
        # Reported once per file, as the backend gave them; non-finite numbers as strings, listed with their path.
        reported = ss["backend_reported"]
        assert reported["threshold"] == 0.3 and reported["hop_size"] == 256 and reported["pads"] == [100, 200]
        assert reported["max_speech_duration_s"] == "inf" and reported["floor"] == "nan"
        assert reported["7"] == "integer key"
        converted = {c["path"]: c for c in rec["metadata_output"]["converted_values"]}
        assert converted["speech_segmentation.backend_reported.max_speech_duration_s"]["to"] == "inf"
        assert converted["speech_segmentation.backend_reported.floor"]["from"] == "float nan"
        assert converted["speech_segmentation.backend_reported.7"]["to"] == "string key"
        first = ss["scenes"][0]
        assert first["status"] == "completed" and first["backend_ran"] == "ten" and "backend_reported" not in first
        assert first["input_samples"] == 10 * RATE and first["wav_read"] == "film_scene_0000.wav"
        assert first["segments"][1] == {"start_sec": 3.0, "end_sec": 4.5, "start_sample": 48000, "end_sample": 72000,
                                         "confidence": 0.75, "metadata": {"raw_start": 2.9}}
        assert first["groups"] == [[0], [1]]
        assert first["vad_groups_sent"] == [
            {"start_s": 1.0, "end_s": 2.0, "from_group": 0, "samples": [16000, 32000]},
            {"start_s": 3.0, "end_s": 4.5, "from_group": 1, "samples": [48000, 72000]}]

    def test_completed_empty_failed_and_backend_error(self, stage, tmp_path):
        # A scene without speech is "completed" with no segments; a scene whose backend raised is "failed".
        stage.segments = {0: [], 1: RuntimeError("the backend raised")}
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        scenes = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")["speech_segmentation"]["scenes"]
        assert [s["status"] for s in scenes] == ["completed", "failed"]
        assert scenes[0]["segments"] == [] and scenes[0]["vad_groups_sent"] == []
        assert scenes[1]["error"] == "the backend raised"
        stage.segments = {0: [(1.0, 2.0)], 1: {"error": "TEN could not run"}, 2: []}
        pipe = make(tmp_path, "b", metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        scenes = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")["speech_segmentation"]["scenes"]
        assert [s["status"] for s in scenes] == ["completed", "failed"]
        assert scenes[1]["error"] == "TEN could not run" and scenes[1]["segments"] == []
        assert "vad_groups_sent" not in scenes[1]

    def test_a_file_whose_pass_fails_gets_no_record(self, stage, tmp_path, monkeypatch):
        # Owner W834 decision 4: no partial record; the next file of the pass starts its own capture.
        from whisperjav.crispasr.errors import CrispASRSetupError
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        monkeypatch.setattr(CrispASRPipeline, "_detect_scenes", lambda *a: (_ for _ in ()).throw(
            CrispASRSetupError("scene detection broke")))
        with pytest.raises(CrispASRSetupError):
            pipe.process(stage.media("one"))
        assert metadata_files(pipe.output_dir) == []

    def test_a_scene_whose_segmenter_raised_shows_no_earlier_segments(self, stage, tmp_path):
        stage.segments = {0: [(1.0, 2.0)], 1: RuntimeError("the backend raised")}
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        failed = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")["speech_segmentation"]["scenes"][1]
        assert failed["status"] == "failed" and failed["error"] == "the backend raised"
        assert "segments" not in failed and "backend_ran" not in failed

    def test_segmenter_none_is_not_invoked(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1", speech_segmenter="none")
        as_pass(pipe)
        pipe.process(stage.media())
        ss = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")["speech_segmentation"]
        assert ss["as_handed_to_factory"] is None and ss["backend_reported"] is None
        assert [s["status"] for s in ss["scenes"]] == ["not_invoked", "not_invoked"]
        assert ss["scenes"][0]["vad_groups_sent"] == [{"start_s": 0.0, "end_s": 10.0, "from_group": None,
                                                       "samples": [0, 10 * RATE]}]

    def test_fall_back_is_named_and_the_semantic_record_left_out(self, stage, tmp_path):
        stage.method = "auditok"            # the detector that ran is not the one configured
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media())
        rec = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")
        assert rec["scene_detection"]["configured"] == "semantic" and rec["scene_detection"]["ran"] == "auditok"
        assert "detector_record" not in rec["scene_detection"]
        assert any("semantic scene detector's own record" in u for u in rec["metadata_output"]["unavailable"])

    def test_direct_to_english_names_the_file_with_the_workers_code(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1", subs_language="direct-to-english")
        as_pass(pipe, code="en")
        pipe.process(stage.media())
        assert metadata_files(pipe.output_dir) == ["film.en.whisperjav.metadata.json"]
        rec = read_record(pipe.output_dir, "film.en.whisperjav.metadata.json")
        assert rec["metadata_output"]["subtitle_file"]["name"] == "film.en.pass1.srt"


# ---------------------------------------------------------------------------------------------------
# Isolation between media files and passes
# ---------------------------------------------------------------------------------------------------

class TestIsolation:
    def test_two_files_in_one_pass_keep_their_own_records(self, stage, tmp_path):
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        pipe.process(stage.media("one"))
        stage.segments = {0: [(2.0, 3.0)], 1: []}
        pipe.process(stage.media("two"))
        assert metadata_files(pipe.output_dir) == ["one.ja.whisperjav.metadata.json", "two.ja.whisperjav.metadata.json"]
        one = read_record(pipe.output_dir, "one.ja.whisperjav.metadata.json")
        two = read_record(pipe.output_dir, "two.ja.whisperjav.metadata.json")
        assert one["basename"] == "one" and two["basename"] == "two"
        assert len(two["speech_segmentation"]["scenes"]) == 2
        assert [s["start_sec"] for s in two["speech_segmentation"]["scenes"][0]["segments"]] == [2.0]
        assert two["scene_detection"]["scenes"][0]["wav"] == "two_scene_0000.wav"
        assert one["metadata_output"]["subtitle_file"]["name"] == "one.ja.pass1.srt"

    def test_two_passes_name_their_own_files(self, stage, tmp_path):
        from whisperjav.ensemble.pass_worker import _side_file_target
        first = make(tmp_path, "p1", metadata_output=True, run_id="R1")
        as_pass(first, 1)
        first.process(stage.media())
        second = make(tmp_path, "p2", metadata_output=True, run_id="R1")
        as_pass(second, 2)
        second.process(stage.media())
        assert read_record(first.output_dir, "film.ja.whisperjav.metadata.json")["metadata_output"]["pass"] == "pass1"
        assert read_record(second.output_dir, "film.ja.whisperjav.metadata.json")["metadata_output"]["pass"] == "pass2"
        assert _side_file_target("film.ja.whisperjav.metadata.json", "film", "ja", 1, "parakeet-crispasr",
                                 False) == "film.ja.pass1.metadata.json"
        assert _side_file_target("film.ja.whisperjav.metadata.json", "film", "ja", 2, "cohere-crispasr",
                                 False) == "film.ja.pass2.metadata.json"
        assert _side_file_target("film.en.whisperjav.metadata.json", "film", "en", 1, "parakeet-crispasr",
                                 False) == "film.en.pass1.metadata.json"
        # The temporary name never starts with the media file's name, so it is never moved as a side file.
        assert _side_file_target(".metadata-1-2.tmp", "film", "ja", 1, "parakeet-crispasr", False) is None


# ---------------------------------------------------------------------------------------------------
# Failures never reach the subtitles or the exit status
# ---------------------------------------------------------------------------------------------------

class TestFailures:
    def test_a_capture_failure_marks_the_record_incomplete_with_one_warning(self, stage, tmp_path, monkeypatch,
                                                                            caplog):
        def broken(self, *args):
            raise RuntimeError("capture broke")

        monkeypatch.setattr(CrispASRPipeline, "_capture_vad_scene", broken)
        off = make(tmp_path, "off")
        as_pass(off)
        srt_off = Path(off.process(stage.media())["output_files"]["final_srt"]).read_bytes()
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        with caplog.at_level("WARNING"):
            md = pipe.process(stage.media())
        assert Path(md["output_files"]["final_srt"]).read_bytes() == srt_off
        assert md["summary"]["degradations"] == [] and md["summary"]["notes"] == []
        rec = read_record(pipe.output_dir, "film.ja.whisperjav.metadata.json")
        assert rec["metadata_output"]["status"] == "incomplete"
        assert rec["metadata_output"]["problems"][0].startswith("speech segmentation: RuntimeError: capture broke")
        warnings = [r.getMessage() for r in caplog.records if "metadata" in r.getMessage()]
        assert warnings == ["Could not save all metadata to film.ja.pass1.metadata.json: speech segmentation: "
                            "RuntimeError: capture broke. Subtitle output is unaffected."]

    @pytest.mark.parametrize("where", ["serialise", "write", "rename"])
    def test_a_write_failure_gives_one_warning_and_leaves_no_file(self, stage, tmp_path, monkeypatch, caplog, where):
        if where == "serialise":
            monkeypatch.setattr(chain, "_json_safe", lambda *a: (_ for _ in ()).throw(ValueError("cannot serialise")))
        elif where == "write":
            original = Path.write_text

            def write_text(self, *args, **kwargs):
                if self.name.startswith(".metadata-"):
                    raise OSError("disk full")
                return original(self, *args, **kwargs)

            monkeypatch.setattr(Path, "write_text", write_text)
        else:
            monkeypatch.setattr(chain.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("locked")))
        pipe = make(tmp_path, metadata_output=True, run_id="R1")
        as_pass(pipe)
        with caplog.at_level("WARNING"):
            md = pipe.process(stage.media())
        assert Path(md["output_files"]["final_srt"]).read_bytes()
        assert md["summary"]["degradations"] == []
        assert [p.name for p in pipe.output_dir.iterdir() if "metadata" in p.name] == []
        warnings = [r.getMessage() for r in caplog.records if "metadata" in r.getMessage()]
        assert len(warnings) == 1 and warnings[0].startswith("Could not save metadata to film.ja.pass1.metadata.json: ")
        assert warnings[0].endswith(". Subtitle output is unaffected.")

    def test_a_failed_move_warns_and_the_pass_file_stays(self, tmp_path, monkeypatch, caplog):
        from whisperjav.ensemble import pass_worker
        source = tmp_path / "work"
        (source / "raw_subs").mkdir(parents=True)
        (source / "film.ja.whisperjav.metadata.json").write_text("{}", encoding="utf-8")
        (source / "raw_subs" / "film_stitched.original.srt").write_text("", encoding="utf-8")
        target = tmp_path / "final"
        target.mkdir()
        (target / "film.ja.pass1.srt").write_text("1\n", encoding="utf-8")

        def move(src, dst):
            raise OSError("access denied")

        monkeypatch.setattr(pass_worker.shutil, "move", move)
        with caplog.at_level("WARNING"):
            moved = pass_worker._move_side_files(source, target, "film", "ja", 1, "parakeet-crispasr")
        assert moved == 0 and (target / "film.ja.pass1.srt").read_text(encoding="utf-8") == "1\n"
        warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert warnings == ["Could not save metadata to film.ja.pass1.metadata.json: access denied. "
                            "Subtitle output is unaffected."]

    def test_the_move_carries_the_record_out_of_the_working_folder(self, tmp_path):
        from whisperjav.ensemble import pass_worker
        source = tmp_path / "work"
        source.mkdir()
        (source / "film.ja.whisperjav.metadata.json").write_text('{"a": 1}', encoding="utf-8")
        (source / ".metadata-1-2.tmp").write_text("", encoding="utf-8")
        target = tmp_path / "final"
        assert pass_worker._move_side_files(source, target, "film", "ja", 1, "parakeet-crispasr") == 1
        assert (target / "film.ja.pass1.metadata.json").read_text(encoding="utf-8") == '{"a": 1}'
        assert sorted(p.name for p in source.iterdir()) == [".metadata-1-2.tmp"]


# ---------------------------------------------------------------------------------------------------
# The switch's way in: main.py, the pass worker, the run summary file
# ---------------------------------------------------------------------------------------------------

class TestWiring:
    def test_the_pass_worker_hands_the_switch_and_run_id_to_a_gguf_pass(self, tmp_path):
        from whisperjav.ensemble.pass_worker import _build_pipeline
        from whisperjav.utils.parameter_tracer import NullTracer

        config = {"pipeline": "parakeet-crispasr", "sensitivity": "aggressive", "language": "ja"}

        def build(extra):
            return _build_pipeline(pass_config=dict(config), pass_number=1, output_dir=str(tmp_path / "o"),
                                   keep_temp_files=False, subs_language="native", extra_kwargs=extra,
                                   pass_temp_dir=tmp_path / "t", tracer=NullTracer())

        on = build({"save_metadata_json": False, "save_metadata": True, "metadata_run_id": "R9"})
        assert on.metadata_output is True and on.run_id == "R9"
        off = build({"save_metadata_json": False})
        assert off.metadata_output is False and off.run_id is None

    def test_run_identifier_and_support(self):
        import argparse
        import datetime as dt
        import os
        from whisperjav import main

        started = dt.datetime(2026, 12, 2, 10, 14, 1, 482113)
        assert main.metadata_run_id(started) == f"20261202T101401.482113-{os.getpid()}"
        args = argparse.Namespace(ensemble=True, pass1_pipeline="balanced", pass2_pipeline="parakeet-crispasr")
        assert main.save_metadata_supported(args)
        # 1.10.4 (owner W842 INPUT1): a ChronosJAV (qwen) Ensemble pass writes metadata too; fidelity does not.
        assert main.save_metadata_supported(argparse.Namespace(ensemble=True, pass1_pipeline="qwen",
                                                               pass2_pipeline=None))
        assert not main.save_metadata_supported(argparse.Namespace(ensemble=True, pass1_pipeline="fidelity",
                                                                   pass2_pipeline=None))
        assert not main.save_metadata_supported(argparse.Namespace(ensemble=False, mode="qwen",
                                                                   pass1_pipeline=None, pass2_pipeline=None))
        assert not main.save_metadata_supported(argparse.Namespace(ensemble=False, pass1_pipeline="parakeet-crispasr",
                                                                   pass2_pipeline=None))
        assert main.SAVE_METADATA_UNSUPPORTED == ("--save-metadata is not supported by any pipeline in this run. "
                                                  "Transcription will continue normally.")

    def test_the_run_summary_file_keys(self, tmp_path):
        import datetime as dt
        from whisperjav.utils.run_outcome import FileOutcome, write_manifest

        outcomes = [FileOutcome(path="a.mp4", state="done")]
        plain = write_manifest(outcomes, tmp_path / "a.json", mode="ensemble", fail_on=(), status=0,
                               started_at=dt.datetime.now(), version="x")
        keys = set(json.loads(plain.read_text(encoding="utf-8")))
        assert "run_id" not in keys and "metadata_output" not in keys
        with_meta = write_manifest(outcomes, tmp_path / "b.json", mode="ensemble", fail_on=(), status=0,
                                   started_at=dt.datetime.now(), version="x",
                                   metadata_output={"run_id": "R1", "save_metadata": True, "file_name": "rule"})
        data = json.loads(with_meta.read_text(encoding="utf-8"))
        assert set(data) == keys | {"run_id", "metadata_output"}
        assert data["run_id"] == "R1" and data["metadata_output"] == {"save_metadata": True, "file_name": "rule"}


def test_json_safe_keeps_ordinary_values_and_lists_every_change():
    converted = []
    out = chain._json_safe({"a": 1, "b": 0.5, "c": None, "d": np.int64(3), "e": np.float32(0.25),
                            "f": [float("inf"), -math.inf], "g": np.array([1, 2]), "h": Path("x"), "i": True},
                           "", converted)
    assert out == {"a": 1, "b": 0.5, "c": None, "d": 3, "e": 0.25, "f": ["inf", "-inf"], "g": [1, 2], "h": "x",
                   "i": True}
    assert type(out["d"]) is int and type(out["e"]) is float
    assert [(c["path"], c["to"]) for c in converted] == [("f[0]", "inf"), ("f[1]", "-inf"), ("h", "str")]
    json.dumps(out, allow_nan=False)
