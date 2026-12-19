"""Exercise the probe's chunk loop without loading a model or reading real audio."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "ct2_degradation_probe.py"
spec = importlib.util.spec_from_file_location("ct2_degradation_probe", TOOL)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def _run_probe(tmp_path, monkeypatch, seconds, *, degrade_after=None, iterations=200):
    audio, reference = tmp_path / "audio.wav", tmp_path / "reference.wav"
    audio.touch()
    reference.touch()
    # One sample per second keeps the chunk lengths readable.
    clip = range(5)
    chunks = []

    def transcribe(samples, sample_rate):
        if samples is clip:
            return [] if len(chunks) == degrade_after else [{"text": "clear speech"}]
        chunks.append(len(samples))
        return []

    engine = SimpleNamespace(name="bare", transcribe=transcribe)
    monkeypatch.setattr(probe, "BareEngine", lambda args: engine)
    monkeypatch.setattr(probe, "_read_audio", lambda path: (clip if path == reference else range(seconds), 1))
    monkeypatch.setattr(probe, "_memory_snapshot", dict)
    paths = ["--audio", str(audio), "--reference", str(reference), "--out", str(tmp_path / "probe.jsonl")]
    probe.main([*paths, "--chunk-seconds", "30", "--iterations", str(iterations)])
    return chunks


@pytest.mark.parametrize(("seconds", "expected"), [(9, [9]), (31, [30, 1]), (60, [30, 30])])
def test_processes_the_entire_audio(tmp_path, monkeypatch, seconds, expected):
    assert _run_probe(tmp_path, monkeypatch, seconds) == expected


@pytest.mark.parametrize("degrade_after", [1, 3])
def test_stops_three_chunks_after_the_first_failed_probe(tmp_path, monkeypatch, degrade_after):
    assert _run_probe(tmp_path, monkeypatch, 300, degrade_after=degrade_after) == [30] * (degrade_after + 3)


def test_recovery_checks_respect_the_iteration_limit(tmp_path, monkeypatch):
    assert _run_probe(tmp_path, monkeypatch, 300, degrade_after=1, iterations=2) == [30, 30]


def test_recovery_checks_include_a_short_final_chunk(tmp_path, monkeypatch):
    assert _run_probe(tmp_path, monkeypatch, 61, degrade_after=1) == [30, 30, 1]
