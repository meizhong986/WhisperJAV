"""OpenCode as a translation provider: its routing header, its endpoint, and its key check.

The gateway answers a request without 'x-opencode-session' with 400 MissingSessionID, and
decides server-side which plan a key may use, so both are the provider's job, not the
user's.
"""

import urllib.error
import urllib.request

import pytest

from whisperjav.translate import providers
from whisperjav.translate.providers import (
    OPENCODE_DEFAULT_MODEL,
    OPENCODE_ENDPOINTS,
    PROVIDER_CONFIGS,
    PROVIDER_NAMES,
    key_check_request,
    models_list_request,
    opencode_endpoint,
    opencode_headers,
    opencode_provider_config,
)


@pytest.fixture(autouse=True)
def _no_probe(monkeypatch):
    """Never reach the network from these tests."""
    monkeypatch.delenv("WHISPERJAV_OPENCODE_ENDPOINT", raising=False)
    monkeypatch.delenv("WHISPERJAV_OPENCODE_SESSION", raising=False)


def test_registered_under_its_own_name():
    assert "opencode" in PROVIDER_CONFIGS
    assert PROVIDER_NAMES["opencode"] == "OpenCode"
    # It is a Custom Server at heart, like glm/groq/ollama.
    assert PROVIDER_CONFIGS["opencode"]["pysubtrans_name"] == "Custom Server"


def test_every_request_carries_the_routing_header():
    config = PROVIDER_CONFIGS["opencode"]
    headers = config["additional_headers"]
    assert headers[providers.OPENCODE_SESSION_HEADER]
    # The header is not a credential, so it must not carry the key.
    assert "Authorization" not in headers


def test_headers_add_the_key_only_when_given():
    assert "Authorization" not in opencode_headers()
    assert opencode_headers("K")["Authorization"] == "Bearer K"
    assert opencode_headers("K")[providers.OPENCODE_SESSION_HEADER]


def test_session_id_can_be_named(monkeypatch):
    monkeypatch.setenv("WHISPERJAV_OPENCODE_SESSION", "my-run")
    assert opencode_headers()[providers.OPENCODE_SESSION_HEADER] == "my-run"


def test_no_key_answers_the_first_endpoint():
    assert opencode_endpoint(None) == OPENCODE_ENDPOINTS[0]


def test_explicit_endpoint_wins(monkeypatch):
    monkeypatch.setenv("WHISPERJAV_OPENCODE_ENDPOINT", "https://example.invalid/v1/")
    assert opencode_endpoint("K") == "https://example.invalid/v1"


def test_provider_config_follows_the_resolved_endpoint(monkeypatch):
    monkeypatch.setenv("WHISPERJAV_OPENCODE_ENDPOINT", "https://opencode.ai/zen/v1")
    config = opencode_provider_config("K")
    assert config["server_address"] == "https://opencode.ai"
    assert config["endpoint"] == "/zen/v1/chat/completions"
    assert config["model"] == OPENCODE_DEFAULT_MODEL
    assert config["env_var"] == "OPENCODE_API_KEY"


def test_an_uncovered_key_falls_through_to_the_next_endpoint(monkeypatch):
    """A subscription key on the pay-as-you-go endpoint is answered 402, so move on."""
    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request.full_url)
        raise urllib.error.HTTPError(request.full_url, 402, "Insufficient balance", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    # Both endpoints refuse: the first is returned as the best guess, after both were tried.
    assert opencode_endpoint("K") == OPENCODE_ENDPOINTS[0]
    assert len(seen) == len(OPENCODE_ENDPOINTS)


def test_a_working_key_stops_at_the_endpoint_that_answers(monkeypatch):
    seen = []

    class _Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None):
        seen.append(request.full_url)
        return _Answer()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert opencode_endpoint("K") == OPENCODE_ENDPOINTS[0]
    assert seen == [f"{OPENCODE_ENDPOINTS[0]}/chat/completions"]


def test_key_check_names_opencode_not_openai():
    url, headers = key_check_request("opencode", "K")
    assert url.startswith("https://opencode.ai/")
    assert "api.openai.com" not in url
    assert headers["Authorization"] == "Bearer K"
    assert headers[providers.OPENCODE_SESSION_HEADER]


def test_models_list_uses_the_same_server():
    url, headers = models_list_request("opencode", "K")
    assert url.startswith("https://opencode.ai/") and url.endswith("/models")
    assert headers[providers.OPENCODE_SESSION_HEADER]


def test_the_header_reaches_the_client_through_the_provider_settings():
    """The mechanism core.py relies on: PySubtrans drops the header at construction but
    merges the settings handed to GetTranslationClient, and CustomClient reads it there."""
    PySubtrans = pytest.importorskip("PySubtrans")
    from PySubtrans.Options import SettingsType

    options = PySubtrans.init_options(
        server_address="https://opencode.ai",
        endpoint="/zen/go/v1/chat/completions",
        api_key="K",
        model=OPENCODE_DEFAULT_MODEL,
        instructions="i",
    )
    provider = PySubtrans.init_translation_provider("Custom Server", options)
    provider.settings["additional_headers"] = opencode_headers()
    client = provider.GetTranslationClient(SettingsType({"instructions": "i"}))
    assert client.headers[providers.OPENCODE_SESSION_HEADER]


# 1.10.4 corrections after the merge (owner W853): the Ensemble and Transcription tabs translate through
# main.py --translate-provider and translate/service.py, which the pull request did not reach.

def test_the_transcription_run_accepts_opencode():
    """main.py's --translate-provider is a fixed list; without 'opencode' the run stops at argparse."""
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "whisperjav" / "main.py").read_text(encoding="utf-8")
    block = source.split('"--translate-provider",')[1].split("help=")[0]
    assert '"opencode"' in block and "opencode" in block.split("metavar=")[1]


def test_translate_after_transcription_uses_the_keys_endpoint(monkeypatch, tmp_path):
    """translate_with_config (main.py's translate step) finds the endpoint with the key, as translate/cli.py does."""
    from whisperjav.translate import service
    monkeypatch.setenv("WHISPERJAV_OPENCODE_ENDPOINT", "https://opencode.ai/zen/v1")
    monkeypatch.setattr(providers, "missing_model_line_once", lambda *a, **k: None)
    seen = {}

    def fake_translate_subtitle(**kwargs):
        seen.update(kwargs)
        return None

    monkeypatch.setattr(service, "translate_subtitle", fake_translate_subtitle)
    srt = tmp_path / "a.ja.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    try:
        service.translate_with_config(input_path=str(srt), provider="opencode", api_key="K")
    except Exception:  # noqa: BLE001 - only the config handed on is checked here
        pass
    config = seen["provider_config"]
    assert config["endpoint"] == "/zen/v1/chat/completions"
    assert config["additional_headers"][providers.OPENCODE_SESSION_HEADER]
