"""TrustedRouter as a translation provider: its address, its key check, its public model list, and its key."""

import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import pytest

from whisperjav.translate import providers as p

REPO = Path(__file__).resolve().parents[1]
KEY = "sk-tr-" + "k" * 4
OTHER_KEY = "plain words standing in for a key"


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.delenv("TRUSTEDROUTER_API_KEY", raising=False)
    p._LISTS_READ.clear()
    p._LINES_SHOWN.clear()
    yield
    p._LISTS_READ.clear()
    p._LINES_SHOWN.clear()


@pytest.fixture
def requests_seen(monkeypatch):
    """A stand-in for the network: answers a small model list and records every request."""
    seen = []

    class Response(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(request, timeout=None):
        seen.append(request)
        payload = {"data": [{"id": "deepseek/deepseek-v4-flash"}, {"id": "vendor/text-embedding"}, {"name": "no id"}]}
        return Response(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return seen


def translate(monkeypatch, tmp_path, **kwargs):
    """Run translate_with_config and return what it hands to the translation itself."""
    from whisperjav.translate import service
    handed_on = {}
    monkeypatch.setattr(service, "translate_subtitle", lambda **kw: handed_on.update(kw))
    srt = tmp_path / "a.ja.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    try:
        service.translate_with_config(input_path=str(srt), **kwargs)
    except service.ConfigurationError:
        raise
    except Exception:  # noqa: BLE001 - only the config handed on is checked here
        pass
    return handed_on


def test_registered_with_its_own_address_and_key():
    config = p.PROVIDER_CONFIGS["trustedrouter"]
    assert config["server_address"] + config["endpoint"] == "https://api.trustedrouter.com/v1/chat/completions"
    assert config["env_var"] == "TRUSTEDROUTER_API_KEY"
    assert config["whisperjav_provider"] == "trustedrouter"
    assert p.PROVIDER_NAMES["trustedrouter"] == "TrustedRouter"


def test_the_key_is_checked_at_the_key_address_not_at_the_public_model_list():
    url, headers = p.key_check_request("trustedrouter", KEY)
    assert url == "https://api.trustedrouter.com/v1/key"
    assert headers["Authorization"] == f"Bearer {KEY}"


def test_the_model_list_is_read_without_the_key(requests_seen):
    assert p.fetch_model_ids("trustedrouter", KEY) == ["deepseek/deepseek-v4-flash"]
    [request] = requests_seen
    assert request.full_url == p.TRUSTEDROUTER_MODELS_URL
    assert [name.lower() for name in request.headers] == ["user-agent"]


@pytest.mark.parametrize("provider, key, refused", [
    ("trustedrouter", KEY, False),
    ("trustedrouter", OTHER_KEY, True),
    ("openrouter", KEY, True),
    ("gpt", KEY, True),
    ("openrouter", OTHER_KEY, False),
    ("custom", KEY, False),
    ("ollama", KEY, False),
    ("trustedrouter", "", False),
])
def test_a_key_is_refused_by_a_provider_it_does_not_belong_to(provider, key, refused):
    line = p.other_providers_key_line(provider, key)
    assert bool(line) == refused
    assert not line or key not in line


@pytest.mark.parametrize("provider, key", [("trustedrouter", OTHER_KEY), ("openrouter", KEY)])
def test_test_connection_sends_nothing_for_another_providers_key(requests_seen, provider, key):
    api = pytest.importorskip("whisperjav.webview_gui.api")
    result = api.WhisperJAVAPI.test_provider_connection(None, provider, key)
    assert result["success"] is False and "TrustedRouter" in result["error"]
    assert requests_seen == []


def test_test_connection_checks_the_key_and_lists_the_models(requests_seen):
    api = pytest.importorskip("whisperjav.webview_gui.api")
    result = api.WhisperJAVAPI.test_provider_connection(None, "trustedrouter", KEY)
    assert result["success"] is True and result["provider_name"] == "TrustedRouter"
    assert result["models"] == ["deepseek/deepseek-v4-flash"]
    assert [r.full_url for r in requests_seen] == [p.TRUSTEDROUTER_KEY_URL, p.TRUSTEDROUTER_MODELS_URL]


def test_translate_after_transcription_names_the_app(monkeypatch, tmp_path, requests_seen):
    config = translate(monkeypatch, tmp_path, provider="trustedrouter", api_key=KEY)["provider_config"]
    assert config["additional_headers"] == {"X-Title": "WhisperJAV"}


def test_the_header_stays_out_of_a_users_own_endpoint(monkeypatch, tmp_path, requests_seen):
    config = translate(monkeypatch, tmp_path, provider="trustedrouter", api_key=OTHER_KEY,
                       endpoint="https://example.invalid/v1")["provider_config"]
    assert config["server_address"] == "https://example.invalid"
    assert "additional_headers" not in config
    assert p.PROVIDER_CONFIGS["trustedrouter"]["additional_headers"], "the shared entry must keep its header"


def test_translate_after_transcription_stops_at_another_providers_key(monkeypatch, tmp_path, requests_seen):
    from whisperjav.translate.service import ConfigurationError
    with pytest.raises(ConfigurationError, match="sk-tr-"):
        translate(monkeypatch, tmp_path, provider="trustedrouter", api_key=OTHER_KEY)
    assert requests_seen == []


def test_the_translate_command_stops_at_another_providers_key(monkeypatch, tmp_path, capsys, requests_seen):
    from whisperjav.translate import cli
    srt = tmp_path / "a.ja.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["whisperjav-translate", "-i", str(srt), "--provider", "trustedrouter",
                                      "--api-key", OTHER_KEY])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 1
    assert "sk-tr-" in capsys.readouterr().err
    assert requests_seen == []


def test_the_transcription_run_and_both_menus_offer_it():
    main_py = (REPO / "whisperjav" / "main.py").read_text(encoding="utf-8")
    block = main_py.split('"--translate-provider",')[1].split("help=")[0]
    assert '"trustedrouter"' in block and "trustedrouter" in block.split("metavar=")[1]
    assets = REPO / "whisperjav" / "webview_gui" / "assets"
    assert (assets / "index.html").read_text(encoding="utf-8").count('<option value="trustedrouter">') == 2
    models = re.search(r"trustedrouter: \[([^\]]+)\]", (assets / "app.js").read_text(encoding="utf-8")).group(1)
    assert re.findall(r"'([^']+)'", models)[0] == p.PROVIDER_CONFIGS["trustedrouter"]["model"]
