"""--save-metadata for ChronosJAV Ensemble passes (1.10.4; owner W840-W843; design
docs/plans/design/2026-11-29-chronosjav-metadata-output-design.md, version 3).

No model is loaded: the orchestrator runs its framing step with a stub framer on a short WAV, QwenPipeline is built
without loading anything (as tests/test_chronosjav_timing_wiring.py does), and the pass worker's builder is stopped at
the QwenPipeline call.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("soundfile")

from whisperjav.modules.subtitle_pipeline import orchestrator as orch_mod
from whisperjav.modules.subtitle_pipeline.orchestrator import DecoupledSubtitlePipeline, framing_entry
from whisperjav.modules.subtitle_pipeline.types import FramingResult, HardeningConfig, TemporalFrame

REPORTED = {"threshold": 0.35, "max_speech_duration_s": float("inf")}


class _StubFramer:
    """Two VAD groups and one under the model minimum, with a vad-grouped framer's dictionary."""

    def __init__(self):
        self.calls = 0

    def frame(self, audio, sr, **kwargs):
        self.calls += 1
        return FramingResult(
            frames=[TemporalFrame(0.1, 0.4, source="vad-grouped"), TemporalFrame(0.5, 0.9, source="vad-grouped"),
                    TemporalFrame(0.92, 0.95, source="vad-grouped")],
            metadata={"strategy": "vad-grouped", "frame_count": 3, "groups_skipped": 0,
                      "speech_regions": [[(0.1, 0.4)], [(0.5, 0.9)], [(0.92, 0.95)]],
                      "segmenter_params": dict(REPORTED), "segmenter_error": None},
        )

    def reframe(self, audio, sr, max_group_duration_s, **kwargs):
        return self.frame(audio, sr)

    def cleanup(self):
        pass


class _StubGen:
    accepts_array = True

    def load(self):
        pass

    def unload(self):
        pass

    def cleanup(self):
        pass


def _wav(tmp_path: Path, name: str = "movie_scene_0000.wav") -> Path:
    import soundfile as sf

    path = tmp_path / name
    sf.write(str(path), np.linspace(-0.2, 0.2, 16000).astype(np.float32), 16000)
    return path


def _orchestrator(tmp_path: Path) -> DecoupledSubtitlePipeline:
    return DecoupledSubtitlePipeline(framer=_StubFramer(), generator=_StubGen(), cleaner=object(), aligner=None,
                                     hardening_config=HardeningConfig(), artifacts_dir=tmp_path)


# --- the orchestrator's capture ------------------------------------------------------------------------------------

class TestFramingCapture:
    def test_off_by_default_keeps_nothing(self, tmp_path):
        orch = _orchestrator(tmp_path)
        assert orch.keep_framing is False and orch.framing_record is None
        orch._step1_frame_and_slice([_wav(tmp_path)], [1.0])
        assert orch.framing_record is None

    def test_on_and_off_give_the_same_frames_and_audio(self, tmp_path):
        wav = _wav(tmp_path)
        off = _orchestrator(tmp_path)._step1_frame_and_slice([wav], [1.0])
        on_orch = _orchestrator(tmp_path)
        on_orch.framing_record = {"scenes": [], "problems": []}
        on = on_orch._step1_frame_and_slice([wav], [1.0])
        assert [[(f.start, f.end) for f in s] for s in off[0]] == [[(f.start, f.end) for f in s] for s in on[0]]
        assert all(np.array_equal(a, b) for a, b in zip(off[1][0], on[1][0]))
        assert off[2] == on[2] and off[3] == on[3]

    def test_one_entry_per_scene_with_the_cutters_expressions(self, tmp_path):
        orch = _orchestrator(tmp_path)
        orch.framing_record = {"scenes": [], "problems": []}
        orch._step1_frame_and_slice([_wav(tmp_path)], [1.0])
        (entry,) = orch.framing_record["scenes"]
        assert entry["scene_index"] == 0 and entry["wav_read"] == "movie_scene_0000.wav"
        assert entry["wav_sample_rate_hz"] == 16000 and entry["input_samples"] == 16000
        assert "framing_wav" not in entry
        assert [g["samples"] for g in entry["vad_groups_sent"]] == [[int(0.1 * 16000), int(0.4 * 16000)],
                                                                  [int(0.5 * 16000), int(0.9 * 16000)]]
        (short,) = entry["vad_groups_not_sent"]
        assert short["not_sent"].startswith("under ")
        assert entry["_reported"]["threshold"] == 0.35
        assert "segmenter_params" not in entry["framer"] and "segmenter_error" not in entry
        assert entry["framer"]["speech_regions"][0] == [(0.1, 0.4)]

    def test_step_down_framing_is_not_captured(self, tmp_path):
        orch = _orchestrator(tmp_path)
        orch.framing_record = {"scenes": [], "problems": []}
        orch._step1_frame_and_slice([_wav(tmp_path)], [1.0], framer_override_max_group=2.0)
        assert orch.framing_record["scenes"] == []

    @pytest.mark.parametrize("fallback", [2.0, None])
    def test_a_step_down_retry_is_not_captured_even_with_a_null_group_length(self, tmp_path, monkeypatch, fallback):
        from whisperjav.modules.subtitle_pipeline.types import StepDownConfig

        orch = _orchestrator(tmp_path)
        orch.stepdown_config = StepDownConfig(enabled=True, fallback_max_group_s=fallback)
        orch.framing_record = {"scenes": ["first pass"], "problems": []}
        seen = []

        def run_pass(*a, **k):
            seen.append(orch.framing_record)
            return []

        monkeypatch.setattr(orch, "_run_pass", run_pass)
        orch._run_stepdown_pass([0], [_wav(tmp_path)], [1.0])
        assert seen == [None]                                          # held off during the retry
        assert orch.framing_record == {"scenes": ["first pass"], "problems": []}   # and given back

    def test_a_capture_failure_is_kept_and_the_frames_are_unchanged(self, tmp_path, monkeypatch):
        wav = _wav(tmp_path)
        expected = _orchestrator(tmp_path)._step1_frame_and_slice([wav], [1.0])
        orch = _orchestrator(tmp_path)
        orch.framing_record = {"scenes": [], "problems": []}

        def broken(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(orch_mod, "framing_entry", broken)
        got = orch._step1_frame_and_slice([wav], [1.0])
        assert orch.framing_record["problems"] == ["scene 0 framing: RuntimeError: boom"]
        assert [[(f.start, f.end) for f in s] for s in got[0]] == [[(f.start, f.end) for f in s] for s in expected[0]]

    def test_process_scenes_starts_the_record_afresh_only_when_on(self, tmp_path, monkeypatch):
        orch = _orchestrator(tmp_path)
        monkeypatch.setattr(orch, "_run_pass", lambda *a, **k: [])
        orch.process_scenes([_wav(tmp_path)], [1.0])
        assert orch.framing_record is None
        orch.keep_framing = True
        orch.framing_record = {"scenes": ["stale"], "problems": ["stale"]}
        orch.process_scenes([_wav(tmp_path)], [1.0])
        assert orch.framing_record == {"scenes": [], "problems": []}

    def test_whole_scene_own_text_and_dual_track(self):
        whole = framing_entry(2, [TemporalFrame(0.0, 1.0, source="full-scene")], {"strategy": "full-scene"},
                              Path("orig.wav"), Path("enh.wav"), True, 16000, 16000)
        assert whole["framing_wav"] == "enh.wav" and whole["wav_read"] == "orig.wav"
        (g,) = whole["vad_groups_sent"]
        assert g["whole_scene"] is True and g["samples"] == [0, 16000]
        own = framing_entry(0, [TemporalFrame(0.1, 0.6, text="x")], {}, Path("a.wav"), None, False, 16000, 16000)
        assert own["vad_groups_sent"] == [] and own["vad_groups_not_sent"][0]["not_sent"] == "carries its own text"


# --- the pipeline's record -----------------------------------------------------------------------------------------

def _pipeline(tmp_path, **kwargs):
    from whisperjav.pipelines.qwen_pipeline import QwenPipeline

    return QwenPipeline(output_dir=str(tmp_path / "out"), temp_dir=str(tmp_path / "tmp"), **kwargs)


def _md():
    return {"metadata_master": {"structure_version": "1.0.0", "created_at": "2026-11-29T00:00:00Z"},
            "input_file": "movie.mp4", "basename": "movie", "pipeline": "qwen", "stages": {},
            "summary": {"final_subtitles_refined": 2, "quality_metrics": {"nonverbal_filtered": 1}}}


def _frames_for(pipeline, tmp_path):
    entry = framing_entry(0, [TemporalFrame(1.216, 3.904, source="vad-grouped"),
                              TemporalFrame(9.1, 9.15, source="vad-grouped")],
                          {"strategy": "vad-grouped", "frame_count": 2, "segmenter_params": dict(REPORTED)},
                          tmp_path / "movie_scene_0000.wav", None, False, 509440, 16000)
    pipeline._subtitle_pipeline.framing_record = {"scenes": [entry], "problems": []}


def _write(pipeline, tmp_path, md=None, orch_results=None):
    out = Path(pipeline.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    srt = out / "movie.ja.whisperjav.srt"
    srt.write_text("1\n00:00:01,216 --> 00:00:03,904\nあ\n", encoding="utf-8")
    md = md if md is not None else _md()
    scene_paths = [(str(tmp_path / "movie_scene_0000.wav"), 0.0, 31.84, 31.84)]
    pipeline._write_metadata(md, srt, "movie", scene_paths, orch_results or [(None, {})])
    return out, srt, md


class TestQwenPipelineRecord:
    def test_switch_off_is_the_default_and_keeps_nothing(self, tmp_path):
        p = _pipeline(tmp_path)
        assert p.metadata_output is False and p._metadata_arguments is None
        assert p._subtitle_pipeline.keep_framing is False

    def test_switch_on_keeps_the_arguments_and_sets_the_capture(self, tmp_path):
        p = _pipeline(tmp_path, metadata_output=True, run_id="R1", model_id="Qwen/Qwen3-ASR-1.7B")
        assert p._subtitle_pipeline.keep_framing is True and p.run_id == "R1"
        args = p._metadata_arguments
        assert args["model_id"] == "Qwen/Qwen3-ASR-1.7B" and args["metadata_output"] is True
        assert not {"self", "kwargs", "__class__"} & set(args)

    def test_the_record_in_an_ensemble_pass(self, tmp_path):
        p = _pipeline(tmp_path, metadata_output=True, run_id="R1")
        p.pass_tag = "pass1"
        p.metadata_language_code = "en"     # direct-to-english: the worker's code, which its move matches
        p.metadata_pass_config = {"pipeline": "qwen", "xxl_exe": "x.exe", "api_key": "k"}
        _frames_for(p, tmp_path)
        md_before = _md()
        out, srt, md = _write(p, tmp_path, md=_md(), orch_results=[(None, {"stepdown": {"attempted": True}})])
        assert md == md_before                                  # the returned record is not changed
        files = sorted(x.name for x in out.iterdir())
        assert files == ["movie.en.whisperjav.metadata.json", "movie.ja.whisperjav.srt"]   # no temporary left
        rec = json.loads((out / "movie.en.whisperjav.metadata.json").read_text(encoding="utf-8"))
        assert rec["metadata_master"]["structure_version"] == "1.1.0"
        mo = rec["metadata_output"]
        assert mo["run_id"] == "R1" and mo["pass"] == "pass1" and mo["status"] == "complete"
        assert mo["subtitle_file"]["name"] == "movie.en.pass1.srt" and mo["subtitle_file"]["subtitles"] == 2
        import hashlib
        assert mo["subtitle_file"]["sha256"] == hashlib.sha256(srt.read_bytes()).hexdigest()
        assert {"path": "speech_segmentation.backend_reported.max_speech_duration_s", "from": "float inf",
                "to": "inf"} in mo["converted_values"]
        ps = rec["pass_settings"]
        assert ps["pass_config"] == {"pipeline": "qwen"}
        assert {"pass_config.xxl_exe", "pass_config.api_key", "pipeline_arguments.progress_display"} <= set(
            ps["left_out"])
        assert ps["resolved"]["pipeline_arguments"]["run_id"] == "R1"
        assert ps["resolved"]["framer"] == "vad-grouped" and ps["resolved"]["asr_model"]["generator_backend"] == "qwen3"
        assert rec["scene_detection"]["scenes"] == [{"scene_id": 0, "start_s": 0.0, "end_s": 31.84,
                                                     "wav": "movie_scene_0000.wav"}]
        sp = rec["speech_segmentation"]
        assert sp["backend_reported"]["threshold"] == 0.35 and sp["as_handed_to_factory"]["framer"] == "vad-grouped"
        (scene,) = sp["scenes"]
        assert scene["scene_id"] == 0 and scene["stepdown_retried"] is True and "backend_reported" not in scene
        assert scene["vad_groups_sent"][0]["samples"] == [int(1.216 * 16000), int(3.904 * 16000)]
        assert "model_read_s" not in scene["vad_groups_sent"][0]                 # Qwen3-ASR: as given
        assert scene["vad_groups_not_sent"][0]["end_s"] == 9.15
        assert rec["summary"]["quality_metrics"] == {"nonverbal_filtered": 1}   # the existing record kept (D4)

    def test_anime_whisper_reads_30_s_at_most(self, tmp_path):
        p = _pipeline(tmp_path, metadata_output=True, generator_backend="anime-whisper")
        assert p.anime_leading_silence_ms == 200
        entry = framing_entry(0, [TemporalFrame(0.0, 40.0, source="full-scene")], {"strategy": "full-scene"},
                              tmp_path / "movie_scene_0000.wav", None, False, 640000, 16000)
        p._subtitle_pipeline.framing_record = {"scenes": [entry], "problems": []}
        out, _srt, _md_ = _write(p, tmp_path)
        rec = json.loads((out / "movie.ja.whisperjav.metadata.json").read_text(encoding="utf-8"))
        (g,) = rec["speech_segmentation"]["scenes"][0]["vad_groups_sent"]
        assert g["whole_scene"] is True and math.isclose(g["model_read_s"], 29.8)
        assert rec["pass_settings"]["resolved"]["anime_leading_silence_ms"] == 200

    def test_a_capture_problem_makes_it_incomplete_with_one_warning(self, tmp_path, monkeypatch):
        import whisperjav.pipelines.qwen_pipeline as qp

        warned = []
        monkeypatch.setattr(qp.logger, "warning", lambda msg, *a, **k: warned.append(msg % a if a else msg))
        p = _pipeline(tmp_path, metadata_output=True)
        _frames_for(p, tmp_path)
        p._subtitle_pipeline.framing_record["problems"].append("scene 3 framing: RuntimeError: boom")
        out, _srt, _md_ = _write(p, tmp_path)
        rec = json.loads((out / "movie.ja.whisperjav.metadata.json").read_text(encoding="utf-8"))
        assert rec["metadata_output"]["status"] == "incomplete"
        assert warned == ["Could not save all metadata to movie.ja.whisperjav.metadata.json: scene 3 framing: "
                          "RuntimeError: boom. Subtitle output is unaffected."]

    def test_a_write_failure_gives_one_warning_and_leaves_the_subtitles(self, tmp_path, monkeypatch):
        import whisperjav.pipelines.qwen_pipeline as qp

        warned = []
        monkeypatch.setattr(qp.logger, "warning", lambda msg, *a, **k: warned.append(msg % a if a else msg))
        p = _pipeline(tmp_path, metadata_output=True)
        _frames_for(p, tmp_path)
        monkeypatch.setattr(qp.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        out, srt, _md_ = _write(p, tmp_path)
        assert sorted(x.name for x in out.iterdir()) == ["movie.ja.whisperjav.srt"]   # no record, no temporary
        assert srt.read_text(encoding="utf-8").startswith("1\n")
        assert warned == ["Could not save metadata to movie.ja.whisperjav.metadata.json: disk full. Subtitle output "
                          "is unaffected."]

    def test_the_warning_is_the_gguf_text(self):
        from whisperjav.pipelines import crispasr_pipeline, qwen_pipeline

        assert qwen_pipeline._METADATA_WARNING == crispasr_pipeline.METADATA_WARNING


# --- the pass worker, main.py and the GUI -------------------------------------------------------------------------

class _Built(Exception):
    pass


def _qwen_kwargs(monkeypatch, tmp_path, extra_kwargs):
    import whisperjav.ensemble.pass_worker as pw

    seen = {}

    def recorder(**kwargs):
        seen.update(kwargs)
        raise _Built()

    monkeypatch.setattr(pw, "QwenPipeline", recorder)
    monkeypatch.setitem(pw.PIPELINE_CLASSES, "qwen", recorder)
    config = {"pipeline": "qwen", "sensitivity": "balanced", "scene_detector": None, "speech_segmenter": None,
              "speech_enhancer": None, "model": None, "params": None, "qwen_params": None, "language": "ja",
              "device": None}
    with pytest.raises(_Built):
        pw._build_pipeline(config, 1, str(tmp_path / "out"), False, "native", extra_kwargs, tmp_path / "pass")
    return seen


class TestWiring:
    def test_the_pass_worker_hands_the_switch_and_run_id(self, monkeypatch, tmp_path):
        on = _qwen_kwargs(monkeypatch, tmp_path, {"save_metadata": True, "metadata_run_id": "R9"})
        assert on["metadata_output"] is True and on["run_id"] == "R9" and on["progress_display"] is None
        off = _qwen_kwargs(monkeypatch, tmp_path, {})
        assert off["metadata_output"] is False and off["run_id"] is None

    def test_the_side_file_move_names_the_record(self):
        from whisperjav.ensemble.pass_worker import _side_file_target

        assert _side_file_target("movie.en.whisperjav.metadata.json", "movie", "en", 2, "qwen",
                                 False) == "movie.en.pass2.metadata.json"
        assert _side_file_target(".metadata-1-2.tmp", "movie", "en", 2, "qwen", False) is None

    def test_supported_for_a_qwen_ensemble_pass_only(self):
        import argparse
        from whisperjav import main

        assert main.save_metadata_supported(argparse.Namespace(ensemble=True, pass1_pipeline="qwen",
                                                               pass2_pipeline=None))
        assert main.save_metadata_supported(argparse.Namespace(ensemble=True, pass1_pipeline="balanced",
                                                               pass2_pipeline="qwen"))
        assert not main.save_metadata_supported(argparse.Namespace(ensemble=False, mode="qwen",
                                                                   pass1_pipeline=None, pass2_pipeline=None))

    @pytest.fixture
    def api(self):
        from whisperjav.webview_gui.api import WhisperJAVAPI

        return WhisperJAVAPI()

    def test_the_ensemble_tab_sends_it_only_when_ticked(self, api, tmp_path):
        inp = tmp_path / "a.mp4"
        inp.write_bytes(b"x")
        base = {"inputs": [str(inp)], "pass1": {"pipeline": "qwen", "isQwen": True}, "pass2": {"enabled": False}}
        assert "--save-metadata" in api._build_twopass_args({**base, "save_metadata": True})
        assert "--save-metadata" not in api._build_twopass_args({**base, "save_metadata": False})
        assert "--save-metadata" not in api._build_twopass_args(dict(base))

    def test_a_transcription_mode_run_does_not_send_it(self, api, tmp_path):
        inp = tmp_path / "a.mp4"
        inp.write_bytes(b"x")
        args = api.build_args({"inputs": [str(inp)], "mode": "balanced", "save_metadata": True})
        assert "--save-metadata" not in args

    def test_the_checkbox_its_texts_and_remembering(self):
        from whisperjav.settings.gui_settings import DEFAULT_GUI_SETTINGS
        from whisperjav.webview_gui.api import WhisperJAVAPI

        assets = Path(__file__).resolve().parents[1] / "whisperjav" / "webview_gui" / "assets"
        html = (assets / "index.html").read_text(encoding="utf-8")
        assert 'id="saveMetadata"' in html and "<span>Save metadata</span>" in html
        js = (assets / "app.js").read_text(encoding="utf-8")
        assert js.count("save_metadata: document.getElementById('saveMetadata')") == 1   # the Ensemble tab only
        assert "'saveMetadata':     { key: 'saveMetadata',   prop: 'checked' }" in js
        assert DEFAULT_GUI_SETTINGS["save_metadata"] is False
        assert WhisperJAVAPI._GUI_SETTINGS_MAP["save_metadata"] == "saveMetadata"
        zh = (assets / "i18n_zh.js").read_text(encoding="utf-8")
        assert '"Save metadata": "保存元数据"' in zh
