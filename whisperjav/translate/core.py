"""
Core translation logic - PySubtrans wrapper.
"""

import os
import re
import sys
from pathlib import Path

# PySubtrans extracts only the last occurrence of each context tag. Some local
# models repeat these tags after every cue, leaving earlier copies in the SRT.
# 1.10.3 (owner W752 1, #460): a block opened by any of the three tags and closed by any of them is removed, as a
# model may close <scene> with </summary> (the poster's 10 lines); before, only a block closed by its own tag was.
# The text between such tags is the model's context note, never a subtitle. A block ends at its own closing tag when
# one comes before another opening tag of its kind (so a block holding another kind's block, <summary> ... <scene>
# ... </scene> ... </summary>, is removed whole, as in 1.10.2); otherwise at another closing tag, with no opening tag
# between (so a lone opening tag never reaches into the blocks after it; review 7.1 F6). The guard is unchanged: a
# block never runs past the next cue's "#number" line.
_CONTEXT_TAG_PAIR = re.compile(
    r"<(?P<tag>summary|scene|synopsis)>"
    r"(?:"
    r"(?P<own>(?:(?!\n[ \t]*#\d+\b)(?!<(?P=tag)>)[\s\S])*?)</(?P=tag)>"
    r"|"
    r"(?P<other>(?:(?!\n[ \t]*#\d+\b)(?!<(?:summary|scene|synopsis)>)[\s\S])*?)</(?:summary|scene|synopsis)>"
    r")",
    re.IGNORECASE,
)


def strip_translation_context_tags(text: str) -> tuple[str, dict[str, str], int]:
    """Remove complete context-tag blocks (opened and closed by any of the three tags) and retain the last value of
    each kind, named by its opening tag."""
    context = {}
    count = 0

    def remove(match):
        nonlocal count
        count += 1
        value = match.group("own") if match.group("own") is not None else match.group("other")
        context[match.group("tag").lower()] = value.strip()
        return ""

    return _CONTEXT_TAG_PAIR.sub(remove, text), context, count


# Some models (Gemma 3 through Ollama, bug report 2026-11-05) wrap their whole answer in Markdown code fences. The
# closing fence and the blank lines before it then become part of the last subtitle's text, which fails PySubtrans's
# check ("One or more lines contain more than 2 newlines"), and the retry often answers the same way. A line that is
# only a fence (``` with an optional language word) is never subtitle text.
_CODE_FENCE_LINE = re.compile(r"^[ \t]*```[\w+.-]*[ \t]*\r?$\n?", re.MULTILINE)


def strip_code_fences(text: str) -> tuple[str, int]:
    """Remove the lines that are only a Markdown code fence, and the blank lines this leaves at the start and end."""
    cleaned, count = _CODE_FENCE_LINE.subn("", text)
    return (cleaned.strip() if count else text), count


def apply_translation_context_filter(translator) -> bool:
    """Clean provider responses before PySubtrans parses them into subtitle lines: Markdown code-fence lines, and
    the context tags a model repeats."""
    client = getattr(translator, "client", None)
    if client is None or not hasattr(client, "RequestTranslation"):
        return False

    original = client.RequestTranslation

    def filtered_request(*args, **kwargs):
        translation = original(*args, **kwargs)
        content = getattr(translation, "content", None)
        if not isinstance(content, dict) or not isinstance(content.get("text"), str):
            return translation

        unfenced, fences = strip_code_fences(content["text"])
        cleaned_text, context, count = strip_translation_context_tags(unfenced)
        if not count and not fences:
            return translation
        if not count:
            return translation.__class__({**content, "text": unfenced})

        # Rebuild through PySubtrans's own Translation class so its other
        # metadata parsers still run. Restore the extracted context afterwards.
        cleaned = translation.__class__({**content, "text": cleaned_text})
        cleaned.content.update(context)
        if count > len(context):
            print(f"[TRANSLATE] Removed {count - len(context)} repeated context tags", file=sys.stderr)
        return cleaned

    client.RequestTranslation = filtered_request
    return True


# PySubtrans keeps a subtitle's text even when the model repeats the answer
# format inside it, e.g. "Hello.\nTranslation>\nHello." (#460). These labels
# are never translated text. The label word is PySubtrans's task type.
# A model may also write the labels in the target language, e.g. "原题>" and
# "翻译>" on lines of their own (#460, 2026-11-02): a line that is only one
# short word followed by ">" is never subtitle text either.
FORMAT_LABELS_TEXT = "Translation>, Original>, the same labels in another language such as 翻译>, or a #number line"

# 1.10.3 (owner W752 1 (b), W764 2: texts sheet item 8): a context tag the removal could not take (opened and not
# closed within one subtitle, or a closing tag alone) is named by the end-of-translation warning too. Only that warning:
# PySubtrans's retry check and the retry's instruction to the model keep FORMAT_LABELS_TEXT and _format_marker.
_CONTEXT_TAG_LEFT = re.compile(r"</?(?:summary|scene|synopsis)>", re.IGNORECASE)
END_LABELS_TEXT = FORMAT_LABELS_TEXT + ", or a <summary>, <scene> or <synopsis> tag"


def _format_marker(task_type: str = "Translation"):
    word = re.escape(task_type if isinstance(task_type, str) and task_type else "Translation")
    return re.compile(
        rf"^[ \t]*(?:(?:{word}|Original)>|</?{word}>|#[0-9]+[ \t\r]*$|[^\s<>#][^\s<>]{{0,11}}>[ \t\r]*$)",
        re.MULTILINE,
    )


def untranslated_numbers(project) -> tuple:
    """The subtitle numbers (as in the input file) that have no translation, and the number of subtitles.

    PySubtrans leaves a subtitle out of the written file when the model's answer for it was missing or could not be
    read (#460: "lines go missing while the run says TRANSLATION COMPLETE"); its project knows which ones.
    """
    from PySubtrans.SubtitleScene import UnbatchScenes

    scenes = getattr(getattr(project, "subtitles", None), "scenes", None) or []
    originals, _translated, untranslated = UnbatchScenes(scenes)
    return [line.number for line in untranslated], len(originals)


def format_marker_lines(lines, task_type: str = "Translation") -> list:
    """Return the numbers of the subtitles whose text holds an answer-format label."""
    marker = _format_marker(task_type)
    return [line.number for line in lines or ()
            if line.text and marker.search(line.text)]


def apply_format_marker_check(translator) -> bool:
    """Make PySubtrans's own check report format labels, so its retry asks again."""
    client = getattr(translator, "client", None)
    if client is None or not hasattr(client, "GetParser"):
        return False

    try:
        # PySubtrans 1.8.0 moved the class to PySubtrans.ValidationError (1.10.2's lock).
        from PySubtrans.ValidationError import TranslationValidationError
    except ImportError:
        from PySubtrans.SubtitleError import TranslationValidationError

    original = client.GetParser

    def get_parser(*args, **kwargs):
        parser = original(*args, **kwargs)
        validate = parser.ValidateTranslations

        def validate_translations():
            errors = validate()
            numbers = format_marker_lines(parser.translated, parser.task_type)
            if numbers:
                lines = [line for line in parser.translated if line.number in numbers]
                errors.append(TranslationValidationError(
                    f"Subtitles {', '.join(f'#{n}' for n in numbers)} contain the answer-format labels "
                    f"({FORMAT_LABELS_TEXT}) inside the translated text. Give each subtitle once, as #number, "
                    "then Translation>, then only its translation.",
                    lines=lines,
                ))
            return errors

        parser.ValidateTranslations = validate_translations
        return parser

    client.GetParser = get_parser
    return True


def srt_format_marker_entries(path, task_type: str = "Translation") -> list:
    """Entry numbers of the saved SRT whose text holds a format label or a context tag (END_LABELS_TEXT).

    Read from the written file: PySubtrans numbers the SRT entries again,
    so its own line numbers differ once an earlier line is untranslated.
    """
    import pysrt

    marker = _format_marker(task_type)
    return [item.index for item in pysrt.open(str(path), encoding="utf-8-sig")
            if marker.search(item.text) or _CONTEXT_TAG_LEFT.search(item.text)]


def clean_resumed_translation_tags(project) -> int:
    """Remove tags already saved in a .subtrans project before resume skips them."""
    changed = 0
    changed_originals = False
    subtitles = getattr(project, "subtitles", None)
    for scene in getattr(subtitles, "scenes", ()) or ():
        for batch in getattr(scene, "batches", ()) or ():
            for line in getattr(batch, "translated", ()) or ():
                if line.text:
                    cleaned, _, count = strip_translation_context_tags(line.text)
                    if count:
                        line.text = cleaned.strip()
                        changed += 1
            for line in getattr(batch, "originals", ()) or ():
                if line.translation:
                    cleaned, _, count = strip_translation_context_tags(line.translation)
                    if count:
                        line.translation = cleaned.strip()
                        changed_originals = True

    if changed or changed_originals:
        project.needs_writing = True
    return changed


def cap_batch_size_for_context(max_batch_size: int, n_ctx: int) -> int:
    """Cap translation batch size to fit within the LLM context window.

    Local LLMs (e.g., models run by Ollama) have limited context windows.
    PySubtrans formats each subtitle line with numbered headers, original text,
    and translation placeholders. Both the prompt (input) and the expected
    response must fit within n_ctx tokens.

    Japanese text is tokenized at ~2-3 tokens per character by byte-level
    tokenizers (LLaMA, Gemma). A typical subtitle line of 30-50 Japanese
    characters becomes 75-150 tokens. Combined with the response (translated
    text), PySubtrans formatting headers, and <summary>/<scene> tags, we
    budget for worst-case (long) lines:

    Per subtitle line (both directions):
    - Input: ~150 tokens (``#N\\nOriginal>\\n`` + Japanese text, long lines)
    - Output: ~100 tokens (``#N\\nTranslation>\\n`` + translated text)
    - Subtotal: ~250 tokens typical, 500 budget for worst-case long lines

    Fixed overhead:
    - System message: ~500 tokens
    - Translation instructions (standard.txt): ~700 tokens
    - Context from previous batches (<scene>/<summary>): ~500 tokens
    - Response summary/scene tags: ~200 tokens
    - Formatting, preamble, retry margin: ~600 tokens
    - Total: ~2500 tokens

    Revision history:
    - v1.8.6: overhead=2000, per_line=350 → 17 for 8K. Proved unsafe (#196).
    - v1.8.7: overhead=2500, per_line=500 → 11 for 8K. Accounts for long
      Japanese lines, PySubtrans context, and response summary tags.

    Results by context size:
    - 8K (8192):  11 lines per batch
    - 16K (16384): 27 lines per batch
    - 32K+: 30 (capped by max_batch_size default)

    Args:
        max_batch_size: Current batch size setting
        n_ctx: LLM context window in tokens

    Returns:
        Capped batch size (may be unchanged if already within limits)
    """
    overhead = 2500  # system message + instructions + context + response tags
    tokens_per_line = 500  # input + output per subtitle line (worst-case long lines)
    safe_max = max(5, (n_ctx - overhead) // tokens_per_line)
    return min(max_batch_size, safe_max)


# PySubtrans defaults min_batch_size to 10 (Options.py) and SubtitleBatcher
# raises "min_batch_size must be less than max_batch_size" when the floor
# exceeds the ceiling.
PYSUBTRANS_DEFAULT_MIN_BATCH = 10


def should_disable_deepseek_thinking(model: str) -> bool:
    """Whether to ask DeepSeek to turn reasoning off for *model* (#395).

    DeepSeek changed the server-side default so that v4 models reason before
    answering. For subtitle translation that is pure cost: it is slow, it burns
    rate limit, and the reasoning text can leak into the output and break the
    line-for-line format.

    Only ``-flash`` is switched off. ``-pro`` *is* the reasoning model, so a user
    who selects it has asked for reasoning and we leave their choice alone. Models
    outside the v4 family are untouched, except the current ``deepseek-flash``.
    """
    if not model:
        return False
    m = model.lower()
    return m == 'deepseek-flash' or ('deepseek-v4' in m and 'pro' not in m)


def apply_deepseek_thinking_patch(translator, model: str, debug: bool = False) -> bool:
    """Ask DeepSeek not to reason, by adding ``thinking`` to the request body.

    PySubtrans talks to DeepSeek's chat-completion endpoint directly rather than
    through the OpenAI SDK, so this is a plain top-level field in the request
    body — not the SDK's ``extra_body`` wrapper. ``CustomClient`` builds a fixed
    body with no extension point, so the method is wrapped on the client
    instance, mirroring the Qwen3 reasoning patch applied further down this file.

    Credit: diagnosed and prototyped by @mcdman on #395.

    Returns True if the patch was applied.
    """
    if not should_disable_deepseek_thinking(model):
        return False

    client = getattr(translator, 'client', None)
    if client is None or not hasattr(client, '_generate_request_body'):
        print("[TRANSLATE]   WARNING: could not disable DeepSeek thinking mode - "
              "translator.client._generate_request_body not found",
              file=sys.stderr)
        return False

    original = client._generate_request_body

    def _patched(request, temperature, _orig=original):
        body = _orig(request, temperature)
        try:
            body['thinking'] = {"type": "disabled"}
        except TypeError:
            return body
        if debug:
            print("[TRANSLATE]   [deepseek-patch] thinking disabled", file=sys.stderr)
        return body

    client._generate_request_body = _patched
    print(f"[TRANSLATE]   DeepSeek thinking mode: DISABLED for {model}", file=sys.stderr)
    return True


def apply_server_temperature_patch(translator, debug: bool = False) -> bool:
    """Leave the temperature to a custom server: drop it from the request body (#444).

    WhisperJAV sent its tone's temperature (standard 0.5, contextual 0.8, pornify
    1.2) with every request, and PySubtrans' CustomClient always sends one (0.0
    when none is set), so a server's own temperature never applied. Owner,
    2026-10-06: custom servers keep theirs. Used only for provider 'custom' when
    the user gave no --temperature. Same instance-level wrap as the DeepSeek patch.

    Returns True if the patch was applied.
    """
    client = getattr(translator, 'client', None)
    if client is None or not hasattr(client, '_generate_request_body'):
        print("[TRANSLATE]   WARNING: could not leave the temperature to the custom server - "
              "translator.client._generate_request_body not found", file=sys.stderr)
        return False

    original = client._generate_request_body

    def _patched(request, temperature, _orig=original):
        body = _orig(request, temperature)
        try:
            body.pop('temperature', None)
        except AttributeError:
            return body
        if debug:
            print("[TRANSLATE]   [server-temperature] temperature left out of the request", file=sys.stderr)
        return body

    client._generate_request_body = _patched
    print("[TRANSLATE]   Temperature: set by the custom server (not sent)", file=sys.stderr)
    return True


def target_language_name(target_lang: str) -> str:
    """'chinese' -> 'Chinese'; the name the instructions and the prompt use."""
    name = (target_lang or "").strip()
    return name[:1].upper() + name[1:] if name else "the target language"


def shared_text_path(path, text: str) -> Path:
    """The shared file for this text: ``path``'s name with a code made from the text
    (instructions_standard.txt -> instructions_standard_<8 hex>.txt), so one name
    always holds one text (1.10.2, owner W633 3)."""
    import hashlib
    path = Path(path)
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return path.with_name(f"{path.stem}_{digest}{path.suffix}")


def _read_as_written(path: Path):
    """The file's text without newline translation, or None when it cannot be read (missing, or refused)."""
    try:
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()
    except OSError:
        return None


def write_shared_text(path, text: str) -> str:
    """Write a temp file that other runs may be reading, and return the path to use.

    Two translations of the same tone at the same moment share these files (review
    finding, 2026-10-06). Rewriting one while another run reads it could hand that
    run an empty file; on Windows a file another run has open cannot be replaced at
    all. So: a file that already holds this text is left alone (the usual case:
    same tone, same bundled text); otherwise the text goes to a private temp file,
    which is put in place, and if that is refused the private file is used instead.

    1.10.2 (owner W633 3): the shared file's name carries a code made from its text
    (shared_text_path), and the private file is put in place with os.rename, which
    on Windows never replaces a file that exists; elsewhere it replaces in one step,
    and only a file of the same name, so of the same text. Before, every text of a
    tone shared one name, instructions_<tone>.txt: a run of another text (an install
    of 1.9.3 or older, or the Gist's text when a bundled file is missing) could
    replace the file while a run used it, and the command line reads it again for
    every file; and two runs creating it within milliseconds could have a read
    refused on Windows ("Permission denied"), which gave instructions with a literal
    {LANG} (fill_target_language) or a failed translation (PySubtrans's read). Now
    no run touches a file another text uses. A file of this name that reads as other
    text (edited by hand) is not in use by any run, so it is replaced; one whose read
    is refused is left alone. Written and compared without newline translation, so a
    text with CR LF matches its file.
    """
    import tempfile
    shared = shared_text_path(path, text)
    if _read_as_written(shared) == text:
        return str(shared)
    shared.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=shared.stem + "_", suffix=shared.suffix, dir=str(shared.parent))
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    try:
        os.rename(tmp, shared)
        return str(shared)
    except OSError:
        pass
    seen = _read_as_written(shared)
    if seen == text:                # another run put the same text in place first
        try:
            os.remove(tmp)
        except OSError:
            pass
        return str(shared)
    if seen is not None:            # it holds other text: no run uses it
        try:
            os.replace(tmp, shared)
            return str(shared)
        except OSError:
            pass
    return tmp          # the shared file cannot be used; this run reads its own copy


def fill_target_language(instruction_file, target_lang: str) -> str:
    """Write the target language into an instruction file that asks for it ({LANG}).

    WP-001 / #347 (owner, 2026-10-06): the instructions never named the target
    language and their example answered in English, so local models drifted into
    English. Tags inside the instructions are not filled in on this path, so
    WhisperJAV fills {LANG} itself and passes a filled copy. A file without {LANG}
    (a user's own) is passed unchanged.
    """
    import tempfile
    path = Path(instruction_file)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return str(instruction_file)
    if "{LANG}" not in text:
        return str(instruction_file)
    name = target_language_name(target_lang)
    out_dir = Path(tempfile.gettempdir()) / "whisperjav_translate"
    out_dir.mkdir(parents=True, exist_ok=True)
    import hashlib
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]   # different texts never share a copy
    out = out_dir / f"{path.stem}_{name.lower().replace(' ', '_')}_{digest}.txt"
    # The rule sentence is written as its meaning, not filled literally
    # ("unless Chinese is English" reads oddly): kept for other targets, dropped for English.
    rule = "Do not answer in English unless {LANG} is English."
    text = text.replace(" " + rule, "" if name.lower() == "english" else " Do not answer in English.")
    return write_shared_text(out, text.replace("{LANG}", name))


def resolve_batch_window(max_batch_size: int) -> tuple:
    """Return a (min_batch_size, max_batch_size) pair PySubtrans will accept.

    ``cap_batch_size_for_context`` lowers the ceiling to fit the model's context
    window, but nothing lowered the floor, which PySubtrans defaults to 10.  For
    any context of 4096 or less the ceiling comes out at 5, so the floor exceeded
    it and every translation aborted with::

        Error translating xxx.srt: min_batch_size must be less than max_batch_size

    That made small-context Ollama models (qwen2.5:3b and friends) unusable for
    translation, deterministically, with an error that pointed at a setting the
    user had not touched — the reported Max Batch Size of 30 was already being
    overridden by the cap (#341).

    Args:
        max_batch_size: the ceiling, typically from cap_batch_size_for_context().

    Returns:
        ``(min_batch_size, max_batch_size)`` with the floor guaranteed not to
        exceed the ceiling.  The default floor is preserved whenever it fits, so
        behaviour for ordinary context sizes is unchanged.
    """
    max_batch_size = max(1, int(max_batch_size))
    min_batch_size = min(PYSUBTRANS_DEFAULT_MIN_BATCH, max_batch_size)
    if min_batch_size == max_batch_size and max_batch_size > 1:
        # Keep a genuine window rather than a single admissible size.
        min_batch_size = max_batch_size - 1
    return max(1, min_batch_size), max_batch_size


def compute_max_output_tokens(batch_size: int, n_ctx: int) -> int:
    """Compute max_tokens for local LLM output to prevent context overflow (#196).

    Japanese/CJK tokenization in LLaMA/Gemma BPE tokenizers:
    - Each CJK character encodes as 3 UTF-8 bytes → typically 2-3 BPE tokens/char
    - A long JAV narration line (80-100 Japanese chars) = ~240-300 input tokens
    - We budget 300 tokens/line input as the worst-case (very long narration)

    English output per line:
    - PySubtrans markers (#N\\nTranslation>\\n): ~8 tokens
    - Translated English text for a typical subtitle: ~50-100 tokens
    - Budget: 120 tokens/line output (generous for long translated sentences)

    Fixed per-batch output overhead:
    - PySubtrans appends <summary>, <scene>, <synopsis> tags after translations
    - These can consume 200-400 tokens depending on model verbosity
    - Budget: 500 tokens fixed overhead

    Strategy: clamp to the smaller of (available context after worst-case input)
    and expected output. Previous versions used 2× expected, but this gave models
    too much room to produce verbose/garbled output (e.g., 2392 tokens of garbage
    instead of ~1200 tokens of translation). Tightening to 1× forces concise output
    and reduces "No matches found" failures caused by off-format model verbosity.

    Results:
    - 8K  (batch=11): ~1820 tokens max output (matches expected)
    - 16K (batch=27): ~3740 tokens max output (matches expected)
    - 32K (batch=30): ~4100 tokens max output (matches expected)

    Args:
        batch_size: Number of subtitle lines in the batch
        n_ctx: LLM context window in tokens

    Returns:
        max_tokens value to pass to the local LLM server
    """
    overhead = 2500          # matches cap_batch_size_for_context() — same fixed overhead
    input_per_line_cjk = 300  # JAV worst-case: 80-100 JP chars × ~3 BPE tokens/char
    output_per_line_en = 120  # English translation per line incl. PySubtrans markers
    output_fixed_tags = 500   # <summary>/<scene>/<synopsis> tags emitted per batch

    available = n_ctx - overhead - (batch_size * input_per_line_cjk)
    expected = (batch_size * output_per_line_en) + output_fixed_tags
    return max(512, min(available, expected))


def _normalize_api_base(url: str) -> str:
    """Strip API path suffixes — the OpenAI SDK appends them automatically.

    Users sometimes paste full endpoint URLs like
    ``https://api.example.com/v1/chat/completions``.  The ``openai`` SDK
    already appends ``/chat/completions`` to ``base_url``, so passing the
    full path results in a doubled suffix and a 404.
    """
    if not url:
        return url
    for suffix in ('/chat/completions', '/responses', '/completions'):
        if url.rstrip('/').endswith(suffix):
            url = url.rstrip('/')[:-len(suffix)]
    return url.rstrip('/')


def _api_base_to_custom_server(api_base: str) -> tuple:
    """Convert an api_base URL to Custom Server's (server_address, endpoint) pair.

    PySubtrans's CustomClient uses httpx.Client(base_url=server_address) and
    then client.post(endpoint, ...).  An absolute endpoint path (starting with /)
    replaces the base_url path, so server_address must be scheme+host only,
    and endpoint must be the full path including /chat/completions.
    """
    from urllib.parse import urlparse
    normalized = _normalize_api_base(api_base)
    parsed = urlparse(normalized)
    server_address = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path.rstrip('/')
    endpoint = f"{path}/chat/completions" if path else "/v1/chat/completions"
    return server_address, endpoint


def server_log_hint(provider_config: dict, verbose: bool = False):
    """
    Where this run's server keeps its own log, as lines to print.

    Which server that is depends on the provider the user chose: "ollama" is
    Ollama; a server the user gave an address for is theirs; anything else is a
    service on the internet with no local log at all.

    Read 'whisperjav_provider', never 'pysubtrans_name': the latter is the name
    of PySubtrans's client class, and ollama, glm, groq and custom are all
    'Custom Server' there.
    """
    name = str(provider_config.get('whisperjav_provider', '')).lower()

    if name == 'ollama':
        if verbose:
            return ["For Ollama's own server-side logs (model loading, GGUF errors):",
                    "  Windows: check the Ollama app log or run 'ollama logs'",
                    "  Linux/macOS: journalctl -u ollama or OLLAMA_DEBUG=1 ollama serve"]
        return ["Check Ollama's server logs for details: ollama logs"]

    # A cloud provider pointed at a --translate-endpoint on this machine is no
    # longer a cloud service, so ask the address, not the name.
    address = str(provider_config.get('server_address')
                  or provider_config.get('api_base') or '')
    if name == 'custom' or _address_is_on_this_machine(address):
        return ["The server at the address you gave is the one that failed; "
                "its logs are wherever you are running it."]

    return ["This is a cloud service, so there is no local log: the error "
            "above is what it returned."]


def _address_is_on_this_machine(address: str) -> bool:
    """True when a server address points at this computer rather than the internet."""
    if not address:
        return False
    try:
        from urllib.parse import urlparse
        host = (urlparse(address).hostname or '').lower()
    except Exception:
        return False
    return host in ('localhost', '127.0.0.1', '::1', '0.0.0.0')


def translate_subtitle(
    input_path: str,
    output_path: Path,
    provider_config: dict,
    model: str,
    api_key: str,
    source_lang: str = "japanese",
    target_lang: str = "english",
    instruction_file: str = None,
    scene_threshold: float = 120.0,
    max_batch_size: int = 30,
    stream: bool = False,
    debug: bool = False,
    provider_options: dict = None,
    extra_context: str = None,
    emit_raw_output: bool = True
):
    """
    Translate subtitle file using PySubtrans.

    Returns:
        Path to translated file
    """
    try:
        from PySubtrans import (
            init_options,
            init_translator,
            init_translation_provider,
            init_project
        )

        # =========================================================================
        # DIAGNOSTIC: Translation Configuration
        # =========================================================================
        print(f"\n[TRANSLATE] PySubtrans Configuration:", file=sys.stderr)
        print(f"[TRANSLATE]   Input: {input_path}", file=sys.stderr)
        print(f"[TRANSLATE]   Output: {output_path}", file=sys.stderr)
        print(f"[TRANSLATE]   Provider: {provider_config.get('pysubtrans_name', 'unknown')}", file=sys.stderr)
        print(f"[TRANSLATE]   Model: {model}", file=sys.stderr)
        print(f"[TRANSLATE]   Source lang: {source_lang} -> Target lang: {target_lang}", file=sys.stderr)
        print(f"[TRANSLATE]   Max batch size: {max_batch_size}", file=sys.stderr)
        print(f"[TRANSLATE]   Scene threshold: {scene_threshold}s", file=sys.stderr)
        print(f"[TRANSLATE]   Stream requested: {stream} (actual depends on provider)", file=sys.stderr)

        # Log provider-specific settings
        if 'server_address' in provider_config:
            print(f"[TRANSLATE]   Server address: {provider_config['server_address']}", file=sys.stderr)
        if 'endpoint' in provider_config:
            print(f"[TRANSLATE]   Endpoint: {provider_config['endpoint']}", file=sys.stderr)
        if 'api_base' in provider_config:
            print(f"[TRANSLATE]   API base: {provider_config['api_base']}", file=sys.stderr)

        # Build prompt
        prompt = (f"Translate these subtitles from {target_language_name(source_lang)} "
                  f"into {target_language_name(target_lang)}.")
        if extra_context:
            prompt += "\n" + extra_context
            print(f"[TRANSLATE]   Extra context: {extra_context[:200]}", file=sys.stderr)

        # Qwen3-family thinking model flag: consumed later by the response
        # parsing patch (after provider init). Remove from provider_options
        # so it doesn't get passed to PySubtrans as an unknown option.
        # Work on a copy: the translate CLI passes ONE provider_options dict for every
        # file of a run, and the pops below would strip the flags from file 2 onward
        # (found by review, 2026-10-06; it affected _thinking_model too).
        provider_options = dict(provider_options) if provider_options else provider_options
        _is_thinking_model = provider_options.pop('_thinking_model', False) if provider_options else False
        # #444: provider 'custom' with no --temperature leaves the temperature to the server.
        _server_temperature = provider_options.pop('_server_temperature', False) if provider_options else False
        if _server_temperature:
            provider_options.pop('temperature', None)
        if _is_thinking_model:
            print(f"[TRANSLATE]   Thinking model: YES (will patch response parsing)",
                  file=sys.stderr)

        # Resolve a batch window PySubtrans will accept.  The caller supplies
        # only a ceiling; if it has been capped below PySubtrans' default floor
        # of 10, passing that floor through raises before any translation runs
        # (#341).
        _resolved_min_batch, _resolved_max_batch = resolve_batch_window(max_batch_size)
        if _resolved_max_batch != max_batch_size or _resolved_min_batch != PYSUBTRANS_DEFAULT_MIN_BATCH:
            print(
                f"[TRANSLATE]   Batch window: min={_resolved_min_batch}, "
                f"max={_resolved_max_batch}",
                file=sys.stderr,
            )

        # Build provider options
        opt_kwargs = {
            'provider': provider_config['pysubtrans_name'],
            'model': model,
            'api_key': api_key,
            'target_language': target_lang.capitalize(),
            'prompt': prompt,
            'preprocess_subtitles': True,
            'scene_threshold': scene_threshold,
            'max_batch_size': _resolved_max_batch,
            'min_batch_size': _resolved_min_batch,
            'postprocess_translation': True
        }

        # Pass instruction file to PySubtrans so it can parse the
        # ### prompt / ### instructions / ### retry_instructions sections.
        # Previously this was handled via project.SetInstructions() which
        # does not exist in current PySubtrans — instructions were silently
        # dropped for ALL providers.
        if instruction_file:
            instruction_file = fill_target_language(instruction_file, target_lang)  # WP-001
            opt_kwargs['instruction_file'] = str(instruction_file)

        if 'api_base' in provider_config:
            opt_kwargs['api_base'] = _normalize_api_base(provider_config['api_base'])
        if stream:
            opt_kwargs['stream_responses'] = True

        # Custom Server provider settings (for local LLM)
        if 'server_address' in provider_config:
            opt_kwargs['server_address'] = provider_config['server_address']
        if 'endpoint' in provider_config:
            opt_kwargs['endpoint'] = provider_config['endpoint']
        if 'supports_conversation' in provider_config:
            opt_kwargs['supports_conversation'] = provider_config['supports_conversation']
        if 'supports_system_messages' in provider_config:
            opt_kwargs['supports_system_messages'] = provider_config['supports_system_messages']
            _sys_msg = provider_config['supports_system_messages']
            print(f"[TRANSLATE]   System messages: {'enabled' if _sys_msg else 'DISABLED (embedded in user msg)'}",
                  file=sys.stderr)
        if 'max_tokens' in provider_config:
            opt_kwargs['max_tokens'] = provider_config['max_tokens']
        if 'max_completion_tokens' in provider_config:
            opt_kwargs['max_completion_tokens'] = provider_config['max_completion_tokens']
        if 'supports_streaming' in provider_config:
            opt_kwargs['supports_streaming'] = provider_config['supports_streaming']
        # Extra request headers a server requires. PySubtrans's CustomClient reads
        # 'additional_headers' and merges it into every request; OpenCode needs its
        # routing header there, or the gateway answers 400 MissingSessionID.
        if 'additional_headers' in provider_config:
            opt_kwargs['additional_headers'] = provider_config['additional_headers']

        # Merge provider-specific options
        if provider_options:
            opt_kwargs.update(provider_options)
            _po_display = {k: v for k, v in provider_options.items() if k != 'api_key'}
            print(f"[TRANSLATE]   Provider options: {_po_display}", file=sys.stderr)

        # =========================================================================
        # DIAGNOSTIC: Final opt_kwargs (what PySubtrans actually receives)
        # =========================================================================
        if debug:
            print(f"[TRANSLATE] Full opt_kwargs for PySubtrans:", file=sys.stderr)
            for k, v in opt_kwargs.items():
                # Don't log API key
                if k == 'api_key':
                    print(f"[TRANSLATE]   {k}: {'*' * 8 if v else '(empty)'}", file=sys.stderr)
                elif k == 'prompt':
                    print(f"[TRANSLATE]   {k}: {v[:50]}...", file=sys.stderr)
                else:
                    print(f"[TRANSLATE]   {k}: {v}", file=sys.stderr)

        # Initialize options and provider
        print(f"[TRANSLATE] Initializing PySubtrans options...", file=sys.stderr)
        options = init_options(**opt_kwargs)

        # =========================================================================
        # DIAGNOSTIC: Instruction Loading Verification (always-on)
        # =========================================================================
        # Verify that PySubtrans actually loaded and parsed the instructions.
        # The instruction_file dead-path bug (commit 56315f2) went undetected
        # for months because nothing inspected what init_options() produced.
        _loaded_inst_file = options.get('instruction_file')
        _has_instructions = bool(options.get('instructions'))
        _has_retry = bool(options.get('retry_instructions'))
        if instruction_file:
            # We asked for a specific instruction file — verify it was loaded
            if _loaded_inst_file:
                print(f"[TRANSLATE]   Instructions loaded: {_loaded_inst_file}", file=sys.stderr)
                print(f"[TRANSLATE]   Sections: instructions={'YES' if _has_instructions else 'MISSING'}, "
                      f"retry={'YES' if _has_retry else 'MISSING'}", file=sys.stderr)
            else:
                print(f"[TRANSLATE]   WARNING: instruction_file='{instruction_file}' was passed "
                      f"but PySubtrans did not load it!", file=sys.stderr)
        else:
            print(f"[TRANSLATE]   Instructions: (default — no instruction file specified)", file=sys.stderr)

        # Debug-only: instruction content preview
        if debug:
            _inst_text = options.get('instructions', '')
            if _inst_text:
                print(f"[TRANSLATE]   Instructions preview: {_inst_text[:150]}...", file=sys.stderr)
            _prompt_text = options.get('prompt', '')
            if _prompt_text:
                print(f"[TRANSLATE]   Prompt: {_prompt_text[:150]}", file=sys.stderr)

        # Initialize provider
        print(f"[TRANSLATE] Initializing provider: {provider_config['pysubtrans_name']}...", file=sys.stderr)
        try:
            provider = init_translation_provider(provider_config['pysubtrans_name'], options)
        except Exception as init_err:
            if "Unknown translation provider" in str(init_err):
                # PySubtrans silently skips providers whose SDK isn't installed.
                # Surface the likely missing package so users know what to install.
                _PROVIDER_DEPS = {
                    'Gemini': 'google-genai',
                    'Claude': 'anthropic',
                    'OpenAI': 'openai',
                    'DeepSeek': 'openai',
                    'OpenRouter': 'openai',
                    'Custom Server': None,
                }
                pkg = _PROVIDER_DEPS.get(provider_config['pysubtrans_name'])
                hint = f"  Hint: install the provider SDK:  pip install {pkg}" if pkg else ""
                raise RuntimeError(
                    f"PySubtrans does not have the '{provider_config['pysubtrans_name']}' provider registered.\n"
                    f"  This usually means its SDK package is not installed.\n"
                    f"{hint}"
                ) from init_err
            raise

        # Validate provider settings
        if hasattr(provider, 'ValidateSettings') and not provider.ValidateSettings():
            msg = getattr(provider, 'validation_message', 'Invalid provider settings')
            print(f"[TRANSLATE] ERROR: Provider validation failed: {msg}", file=sys.stderr)
            return None

        # Extra request headers a server requires (OpenCode's routing header). PySubtrans's
        # CustomServerProvider rebuilds its settings from a fixed list, so a header handed to
        # it at construction is dropped; GetTranslationClient, however, merges the settings it
        # is called with, and CustomClient reads 'additional_headers' from them. Putting the
        # headers on the provider's own settings is therefore what makes them reach the wire.
        _extra_headers = provider_config.get('additional_headers')
        if _extra_headers and hasattr(provider, 'settings'):
            try:
                provider.settings['additional_headers'] = dict(_extra_headers)
                print(f"[TRANSLATE]   Extra request headers: {', '.join(sorted(_extra_headers))}",
                      file=sys.stderr)
            except Exception as header_err:  # noqa: BLE001 - never stop a run over this
                print(f"[TRANSLATE]   WARNING: could not set extra request headers: {header_err}",
                      file=sys.stderr)
        print(f"[TRANSLATE]   Provider initialized and validated", file=sys.stderr)

        # Log provider internals for debugging (if available)
        if debug:
            if hasattr(provider, 'client') and provider.client:
                client = provider.client
                if hasattr(client, 'settings'):
                    settings = client.settings
                    print(f"[TRANSLATE]   Client timeout: {getattr(settings, 'timeout', 'unknown')}", file=sys.stderr)
                    print(f"[TRANSLATE]   Client server_address: {getattr(settings, 'server_address', 'unknown')}", file=sys.stderr)
                    print(f"[TRANSLATE]   Client endpoint: {getattr(settings, 'endpoint', 'unknown')}", file=sys.stderr)

        # =========================================================================
        # A2 FIX: Delete stale .subtrans files from previous failed attempts
        # =========================================================================
        # .subtrans files store project state including batch_size and other
        # settings from previous runs. When settings change (e.g., user adjusts
        # batch_size via CLI), the stale .subtrans file overrides the new CLI
        # settings via options.update(project_settings). This is a known bug
        # where "batch size not taking effect" (#212, zhstark's report).
        #
        # Fix: Delete .subtrans if WhisperJAV version changed (indicates user
        # upgraded and old settings are likely stale/incompatible).
        _subtrans_path = Path(str(input_path) + '.subtrans')
        if _subtrans_path.exists():
            _delete_stale = False
            try:
                import json as _json
                with open(_subtrans_path, 'r', encoding='utf-8') as _sf:
                    _subtrans_data = _json.load(_sf)
                _old_version = _subtrans_data.get('whisperjav_version', '')
                try:
                    from whisperjav.__version__ import __version__ as _current_version
                except ImportError:
                    _current_version = ''
                if _old_version and _current_version and _old_version != _current_version:
                    _delete_stale = True
                    print(f"[TRANSLATE]   Deleting stale .subtrans file (version changed: "
                          f"{_old_version} -> {_current_version})", file=sys.stderr)
            except (ValueError, KeyError, OSError):
                # If we can't read the .subtrans file, it may be corrupt — delete it
                _delete_stale = True
                print(f"[TRANSLATE]   Deleting unreadable .subtrans file", file=sys.stderr)

            if _delete_stale:
                try:
                    _subtrans_path.unlink()
                except OSError as _e:
                    print(f"[TRANSLATE]   Warning: Could not delete .subtrans: {_e}", file=sys.stderr)

        # Initialize project (PySubtrans 1.5.x expects subtitle path in 'filepath' kwarg)
        print(f"[TRANSLATE] Loading subtitle project...", file=sys.stderr)
        project = init_project(options, filepath=str(input_path), persistent=True)

        if provider_config.get('whisperjav_provider') == 'ollama':
            cleaned_resumed = clean_resumed_translation_tags(project)
            if cleaned_resumed:
                print(
                    f"[TRANSLATE] Cleaned context tags from {cleaned_resumed} saved subtitle lines",
                    file=sys.stderr,
                )

        # Set output path immediately so ALL intermediate saves (SaveProject
        # after each batch) go to the user's desired location.  Without this,
        # PySubtrans defaults to writing in the input directory — either as
        # *.translated.srt (new project) or *.{target_lang}.srt (resumed from
        # .subtrans) — which can overwrite existing translations.  (#259)
        if hasattr(project, 'subtitles') and project.subtitles:
            project.subtitles.outputpath = str(output_path)

        # Check if resuming from existing project
        if hasattr(project, 'existing_project') and project.existing_project:
            print("[TRANSLATE]   Resuming from existing project file (.subtrans)", file=sys.stderr)
            if hasattr(project, 'subtitles') and project.subtitles:
                if hasattr(project.subtitles, 'any_translated') and project.subtitles.any_translated:
                    print("[TRANSLATE]   Found previously translated content - will skip already-translated batches", file=sys.stderr)
        else:
            print(f"[TRANSLATE]   New project created", file=sys.stderr)

        # Log subtitle count
        if hasattr(project, 'subtitles') and project.subtitles:
            subtitle_count = getattr(project.subtitles, 'linecount', None)
            if subtitle_count is None:
                subtitle_count = 'unknown'
            print(f"[TRANSLATE]   Subtitle lines: {subtitle_count}", file=sys.stderr)

        # Instructions are verified in the post-init_options() block above.
        # The old project.SetInstructions() path was dead code — that method
        # does not exist in current PySubtrans versions.

        # Register auto-save handler to save project after each batch
        if hasattr(project, 'events') and hasattr(project.events, 'batch_translated'):
            def _auto_save_handler(sender, **kwargs):
                """Auto-save project state after each translated batch."""
                try:
                    if hasattr(project, 'SaveProject'):
                        project.SaveProject()
                except Exception:
                    pass  # Don't fail translation due to save errors

            project.events.batch_translated.connect(_auto_save_handler)

        # Initialize translator and translate
        print(f"[TRANSLATE] Initializing translator...", file=sys.stderr)
        translator = init_translator(options, translation_provider=provider)

        # =====================================================================
        # DeepSeek: turn reasoning off for flash (deepseek-flash, deepseek-v4-flash) (#395)
        # =====================================================================
        # DeepSeek made v4 models reason by default server-side, which is slow,
        # rate-limit hungry, and can leak reasoning text into the subtitles.
        if provider_config.get('pysubtrans_name') == 'DeepSeek':
            apply_deepseek_thinking_patch(translator, model, debug=debug)

        # Custom server keeps its own temperature (#444)
        if _server_temperature:
            apply_server_temperature_patch(translator, debug=debug)

        # =====================================================================
        # Qwen3 thinking model workaround: patch response parsing
        # =====================================================================
        # Ollama returns thinking output in 'reasoning' field with empty
        # 'content'. PySubtrans checks for 'reasoning_content' (OpenAI
        # convention) — field name mismatch means translations are silently
        # lost. This patch intercepts the response parsing to move
        # 'reasoning' → 'content' when content is empty.
        # Upstream fix: PySubtrans should also check 'reasoning' field.
        if _is_thinking_model:
            _client = getattr(translator, 'client', None)
            if _client and hasattr(_client, '_process_api_response'):
                _original_process = _client._process_api_response

                def _patched_process_api_response(content, result, _orig=_original_process):
                    """Patched to extract thinking model output from 'reasoning' field."""
                    import copy
                    patched_content = copy.deepcopy(content)
                    choices = patched_content.get('choices', [])
                    for choice in choices:
                        msg = choice.get('message', {})
                        if not msg.get('content') and msg.get('reasoning'):
                            msg['content'] = msg['reasoning']
                            if debug:
                                print(f"[TRANSLATE]   [thinking-patch] Moved 'reasoning' → 'content' "
                                      f"({len(msg['content'])} chars)", file=sys.stderr)
                    return _orig(patched_content, result)

                _client._process_api_response = _patched_process_api_response
                print(f"[TRANSLATE]   Thinking model patch: ACTIVE (reasoning→content fallback)",
                      file=sys.stderr)
            else:
                print(f"[TRANSLATE]   WARNING: Could not patch thinking model — "
                      f"translator.client not found", file=sys.stderr)

        # Enable resume mode to skip already-translated batches when resuming
        # This is critical for interrupted translations - without it, the translator
        # will re-translate everything from the beginning even if a .subtrans file exists
        if provider_config.get('whisperjav_provider') == 'ollama':
            if not apply_translation_context_filter(translator):
                print("[TRANSLATE]   WARNING: Could not install context tag filter", file=sys.stderr)

        # #460: a subtitle holding Translation>/Original> is an error, so PySubtrans retries the batch
        if not apply_format_marker_check(translator):
            print("[TRANSLATE]   WARNING: Could not install format marker check", file=sys.stderr)

        translator.resume = True
        print(f"[TRANSLATE]   Resume mode: enabled (will skip already-translated batches)", file=sys.stderr)

        if emit_raw_output:
            def _emit_raw(message):
                if message is None:
                    return
                try:
                    print(message, file=sys.stderr, flush=True)
                except Exception:
                    pass

            def _make_wrapper():
                def _wrapper(sender, message=None, **kwargs):
                    msg = message
                    if msg is None and kwargs:
                        msg = kwargs.get('message')
                        if msg is None and kwargs:
                            msg = " ".join(str(v) for v in kwargs.values())
                    _emit_raw(msg)
                return _wrapper

            translator.events._default_error_wrapper = _make_wrapper()
            translator.events._default_warning_wrapper = _make_wrapper()
            translator.events._default_info_wrapper = _make_wrapper()

            # Connect the wrappers to the Blinker signals - this was missing!
            # Without this, the wrappers are replaced but never actually receive events
            translator.events.connect_default_loggers()

        # =========================================================================
        # A1: Diagnostic token logging — track batch results and failures
        # =========================================================================
        _batch_stats = {'total': 0, 'success': 0, 'no_matches': 0, 'errors': 0}

        def _diagnostic_batch_handler(sender, **kwargs):
            """Track batch translation results for diagnostic summary.

            batch_translated fires for every batch attempt, regardless of whether
            translations were extracted. We count it as 'total' only — success is
            determined by subtracting known failures.
            """
            _batch_stats['total'] += 1

        def _diagnostic_warning_handler(sender, message=None, **kwargs):
            """Capture translation warnings with context."""
            msg = message or kwargs.get('message', '')
            if msg is None:
                return
            msg_str = str(msg)
            if 'No matches' in msg_str or 'no matches' in msg_str:
                _batch_stats['no_matches'] += 1
                # Warning fires before batch_translated increments total, so +1
                print(f"\n[TRANSLATE] *** NO MATCHES DETECTED (batch #{_batch_stats['total'] + 1}) ***",
                      file=sys.stderr)
                print(f"[TRANSLATE]   The model's response didn't match PySubtrans's expected format.",
                      file=sys.stderr)
                print(f"[TRANSLATE]   Raw warning: {msg_str[:500]}", file=sys.stderr)
                if provider_config.get('max_tokens'):
                    print(f"[TRANSLATE]   max_tokens was set to: {provider_config['max_tokens']}",
                          file=sys.stderr)
                print(f"[TRANSLATE]   Consider: smaller --max-batch-size, different model, or cloud provider",
                      file=sys.stderr)

        def _server_log_hint(verbose: bool = False):
            return server_log_hint(provider_config, verbose=verbose)

        def _diagnostic_error_handler(sender, message=None, **kwargs):
            """Track all translation errors — not just HTTP errors."""
            _batch_stats['errors'] += 1
            msg = message or kwargs.get('message', '')
            if msg:
                msg_str = str(msg)
                # Error count serves as attempt number (includes retries on same batch)
                _err_num = _batch_stats['errors']
                # Categorize known failure modes and give relevant advice
                if any(code in msg_str for code in ('502', '500', '503', 'Server Error', 'timed out')):
                    print(f"\n[TRANSLATE] *** SERVER ERROR (attempt #{_err_num}) ***",
                          file=sys.stderr)
                    print(f"[TRANSLATE]   {msg_str[:500]}", file=sys.stderr)
                    # Parse the error to give relevant advice
                    msg_lower = msg_str.lower()
                    if 'unable to load model' in msg_lower:
                        print(f"[TRANSLATE]   The model blob failed to load. Possible causes:",
                              file=sys.stderr)
                        print(f"[TRANSLATE]     - Corrupt download — try: ollama rm <model> then re-pull",
                              file=sys.stderr)
                        print(f"[TRANSLATE]     - Ollama version too old for this GGUF format — try: ollama update",
                              file=sys.stderr)
                        print(f"[TRANSLATE]     - Insufficient VRAM — try a smaller quantization (Q4 instead of Q6/Q8)",
                              file=sys.stderr)
                    elif 'context length' in msg_lower or 'too long' in msg_lower:
                        print(f"[TRANSLATE]   Context overflow — reduce --max-batch-size or use a model with larger context.",
                              file=sys.stderr)
                    elif 'timed out' in msg_lower or 'timeout' in msg_lower:
                        print(f"[TRANSLATE]   Request timed out — the model may be too slow. Try a smaller model or smaller batch size.",
                              file=sys.stderr)
                    else:
                        # Owner, 2026-09-17: this used to tell every provider to
                        # "check Ollama server logs". The advice now matches the
                        # server in use.
                        _where = _server_log_hint()
                        for _line in _where:
                            print(f"[TRANSLATE]   {_line}", file=sys.stderr)
                    # A server's own logs (model loading, GGUF parsing, VRAM
                    # allocation) never travel over the HTTP API, so the client
                    # cannot show them. Point at them when debug is on.
                    if debug and _err_num == 1:
                        print(f"[TRANSLATE]   NOTE: WhisperJAV debug shows client-side HTTP traffic only.",
                              file=sys.stderr)
                        for _line in _server_log_hint(verbose=True):
                            print(f"[TRANSLATE]     {_line}", file=sys.stderr)
                elif 'No text returned' in msg_str or 'no text' in msg_str.lower():
                    print(f"\n[TRANSLATE] *** EMPTY RESPONSE (attempt #{_err_num}) ***",
                          file=sys.stderr)
                    print(f"[TRANSLATE]   The model returned no text. Possible causes:",
                          file=sys.stderr)
                    print(f"[TRANSLATE]     - Model failed to generate (out of memory, crashed)",
                          file=sys.stderr)
                    print(f"[TRANSLATE]     - Streaming response contained no content chunks",
                          file=sys.stderr)
                    print(f"[TRANSLATE]     - Model is too large for available VRAM",
                          file=sys.stderr)
                    print(f"[TRANSLATE]   Try: smaller model, reduce --max-batch-size, or check Ollama logs",
                          file=sys.stderr)
                else:
                    print(f"\n[TRANSLATE] *** ERROR (attempt #{_err_num}): {msg_str[:300]} ***",
                          file=sys.stderr)

        # Connect diagnostic handlers to translator events
        if hasattr(translator, 'events'):
            if hasattr(translator.events, 'batch_translated'):
                translator.events.batch_translated.connect(_diagnostic_batch_handler)
            # Also hook warning/error signals for "No matches" detection
            if hasattr(translator.events, 'warning'):
                translator.events.warning.connect(_diagnostic_warning_handler)
            if hasattr(translator.events, 'error'):
                translator.events.error.connect(_diagnostic_error_handler)

        # =========================================================================
        # DIAGNOSTIC: Translation Start
        # =========================================================================
        import time as _time
        _translation_start = _time.time()
        _translation_success = False
        print(f"\n[TRANSLATE] Starting translation...", file=sys.stderr)
        print(f"[TRANSLATE]   This may take several minutes depending on batch size and model speed.", file=sys.stderr)
        print(f"[TRANSLATE]   If using local LLM, watch for timeout errors (consider smaller batch size).", file=sys.stderr)
        print(f"", file=sys.stderr)

        # Translate subtitles (with timing regardless of success/failure)
        try:
            project.TranslateSubtitles(translator)
            _translation_success = True
        finally:
            _translation_elapsed = _time.time() - _translation_start

            # =====================================================================
            # P1/P2: Ground-truth success detection via PySubtrans project state
            # =====================================================================
            # The event-signal approach (counting batch_translated / error signals)
            # is unreliable: PySubtrans catches TranslationResponseError internally
            # and fires batch_translated anyway — errors counter stays at 0 even
            # when ALL batches fail. Instead, check what PySubtrans actually stored.
            _any_translated = False
            _all_translated = False
            if hasattr(project, 'subtitles') and project.subtitles:
                _any_translated = getattr(project.subtitles, 'any_translated', False)
                _all_translated = getattr(project.subtitles, 'all_translated', False)

            if _translation_success:
                print(f"\n[TRANSLATE] Translation completed in {_translation_elapsed:.1f}s", file=sys.stderr)
            else:
                print(f"\n[TRANSLATE] Translation FAILED after {_translation_elapsed:.1f}s", file=sys.stderr)

            # Batch event stats (advisory — may undercount failures)
            print(f"[TRANSLATE] Batch statistics:", file=sys.stderr)
            print(f"[TRANSLATE]   Batches processed: {_batch_stats['total']}", file=sys.stderr)
            if _batch_stats['errors'] > 0:
                print(f"[TRANSLATE]   Errors (signal-based): {_batch_stats['errors']}", file=sys.stderr)
            if _batch_stats['no_matches'] > 0:
                print(f"[TRANSLATE]   'No matches' failures: {_batch_stats['no_matches']}", file=sys.stderr)
                print(f"[TRANSLATE]   The LLM produced output PySubtrans couldn't parse.", file=sys.stderr)
                print(f"[TRANSLATE]   Try: smaller --max-batch-size, different model, or cloud provider",
                      file=sys.stderr)
            # Successful batch count — cross-check signal-based counter with
            # ground truth. Signal counters undercount failures (PySubtrans
            # fires batch_translated even on server errors), so if ground
            # truth says nothing was translated, don't claim any succeeded.
            _successful = _batch_stats['total'] - _batch_stats['errors'] - _batch_stats['no_matches']
            if _successful > 0 and _batch_stats['total'] > 0:
                if _any_translated:
                    print(f"[TRANSLATE]   Successful batches: {_successful}/{_batch_stats['total']}", file=sys.stderr)
                else:
                    # Signal counters say N succeeded but ground truth disagrees
                    print(f"[TRANSLATE]   Successful batches: 0/{_batch_stats['total']} "
                          f"(signal counters reported {_successful}, but no subtitles were translated)",
                          file=sys.stderr)

            # Ground-truth: what PySubtrans actually stored in the project
            print(f"[TRANSLATE] Translation result (ground truth):", file=sys.stderr)
            print(f"[TRANSLATE]   Any subtitles translated: {'YES' if _any_translated else 'NO'}",
                  file=sys.stderr)
            print(f"[TRANSLATE]   All subtitles translated: {'YES' if _all_translated else 'NO'}",
                  file=sys.stderr)

            # Override success based on ground truth — if TranslateSubtitles()
            # didn't raise but nothing was actually translated, it's a failure.
            if _translation_success and not _any_translated and _batch_stats['total'] > 0:
                _translation_success = False
                print(f"[TRANSLATE] *** ALL {_batch_stats['total']} BATCHES FAILED — "
                      f"no subtitles were translated ***", file=sys.stderr)
                print(f"[TRANSLATE]   Common causes: model returned empty content (thinking mode),",
                      file=sys.stderr)
                print(f"[TRANSLATE]   output format not parseable, or server errors.", file=sys.stderr)

        # Save final project state
        print(f"[TRANSLATE] Saving project state...", file=sys.stderr)
        if hasattr(project, 'SaveProject'):
            try:
                project.SaveProject()
                print(f"[TRANSLATE]   Project state saved (.subtrans file)", file=sys.stderr)
                # Stamp WhisperJAV version into .subtrans for A2 stale detection
                _subtrans_save_path = Path(str(input_path) + '.subtrans')
                if _subtrans_save_path.exists():
                    try:
                        import json as _json
                        from whisperjav.__version__ import __version__ as _ver
                        with open(_subtrans_save_path, 'r', encoding='utf-8') as _sf:
                            _data = _json.load(_sf)
                        _data['whisperjav_version'] = _ver
                        with open(_subtrans_save_path, 'w', encoding='utf-8') as _sf:
                            _json.dump(_data, _sf, indent=2, ensure_ascii=False)
                    except Exception:
                        pass  # Best-effort version stamping
            except Exception as e:
                print(f"[TRANSLATE]   Warning: Could not save project state: {e}", file=sys.stderr)

        # Save translation
        print(f"[TRANSLATE] Saving translated subtitles...", file=sys.stderr)
        saved_path = None
        try:
            saved_path = project.SaveTranslation(str(output_path))
        except TypeError:
            saved_path = project.SaveTranslation()
        except Exception as e:
            print(f"[TRANSLATE]   Warning: SaveTranslation error: {e}", file=sys.stderr)
            saved_path = None

        # Convert to Path if needed
        if isinstance(saved_path, (str, Path)):
            output_path = Path(saved_path)

        # Verify the save actually produced a file.
        # PySubtrans' SubtitleProject.SaveTranslation() catches exceptions
        # internally (logging.error) and returns None — we never see the error.
        # Check the filesystem to know if the save actually worked.
        _save_succeeded = output_path.is_file()
        if not _save_succeeded:
            print(f"[TRANSLATE]   WARNING: SaveTranslation did not produce output at: {output_path}",
                  file=sys.stderr)

        # =====================================================================
        # Issue 2: Clean up PySubtrans' default .translated.srt artifact
        # =====================================================================
        # PySubtrans creates a .translated.srt file next to the input during
        # SaveProject() (line 303-304 of SubtitleProject.py) using the default
        # self.outputpath. When we then call SaveTranslation(output_path) with
        # a different path (e.g., .english.srt or a user-specified directory),
        # we end up with TWO output files. Clean up the redundant artifact.
        # IMPORTANT: Only clean up if the intended save succeeded — otherwise
        # the artifact is the ONLY copy of the translation.
        if hasattr(project, 'subtitles') and project.subtitles:
            _default_outpath = getattr(project.subtitles, 'outputpath', None)
            if _default_outpath:
                _default_outpath = Path(_default_outpath)
                if _default_outpath.exists() and _default_outpath.resolve() != output_path.resolve():
                    if _save_succeeded:
                        try:
                            _default_outpath.unlink()
                            print(f"[TRANSLATE]   Cleaned up intermediate artifact: {_default_outpath.name}",
                                  file=sys.stderr)
                        except OSError as _e:
                            print(f"[TRANSLATE]   Warning: Could not remove artifact {_default_outpath.name}: {_e}",
                                  file=sys.stderr)
                    else:
                        # The intended save failed but the artifact exists —
                        # this IS the translation. Report it as the output.
                        output_path = _default_outpath
                        print(f"[TRANSLATE]   Using fallback output: {_default_outpath.name}",
                              file=sys.stderr)

        # #460 (W279 2): labels the retry did not remove (or a resumed batch kept)
        # stay in the text; name the entries of the file actually written
        if output_path.is_file():
            try:
                _marked = srt_format_marker_entries(output_path, options.get('task_type'))
            except Exception as _e:
                _marked = []
                print(f"[TRANSLATE]   Warning: Could not check {output_path.name} for format labels: {_e}",
                      file=sys.stderr)
            if _marked:
                _shown = ", ".join(f"#{n}" for n in _marked[:20]) + (", …" if len(_marked) > 20 else "")
                print(f"[TRANSLATE] WARNING: {len(_marked)} translated subtitles still contain answer-format "
                      f"labels ({END_LABELS_TEXT}): {_shown} — "
                      f"check them in {output_path.name}", file=sys.stderr)

        # #460: subtitles without a translation are left out of the written file; say how many and which
        _missing, _total = [], 0
        if _translation_success:
            try:
                _missing, _total = untranslated_numbers(project)
            except Exception as _e:
                print(f"[TRANSLATE]   Warning: Could not count the untranslated subtitles: {_e}", file=sys.stderr)
            if _missing:
                _shown = ", ".join(f"#{n}" for n in _missing[:20]) + (", …" if len(_missing) > 20 else "")
                print(f"[TRANSLATE] WARNING: {len(_missing)} of {_total} subtitles have no translation (the "
                      f"model's answer for them was missing or could not be read), so {output_path.name} leaves "
                      f"them out: {_shown} (numbers as in {Path(str(input_path)).name})", file=sys.stderr)

        # =========================================================================
        # DIAGNOSTIC: Final Summary — truthful status
        # =========================================================================
        print(f"", file=sys.stderr)
        print(f"[TRANSLATE] " + "=" * 50, file=sys.stderr)
        if _translation_success and _missing:
            print(f"[TRANSLATE]   TRANSLATION INCOMPLETE: {len(_missing)} of {_total} subtitles not translated",
                  file=sys.stderr)
            print(f"[TRANSLATE]   Output: {output_path}", file=sys.stderr)
        elif _translation_success:
            print(f"[TRANSLATE]   TRANSLATION COMPLETE", file=sys.stderr)
            print(f"[TRANSLATE]   Output: {output_path}", file=sys.stderr)
        else:
            print(f"[TRANSLATE]   TRANSLATION FAILED", file=sys.stderr)
            print(f"[TRANSLATE]   All batches returned errors — no subtitles translated.", file=sys.stderr)
            print(f"[TRANSLATE]   Output file may be empty or contain only originals.", file=sys.stderr)
        print(f"[TRANSLATE] " + "=" * 50, file=sys.stderr)
        print(f"", file=sys.stderr)

        # Return None on total failure so cli.py reports it as failed
        return output_path if _translation_success else None

    except Exception as e:
        # Save project state before propagating error
        if 'project' in locals() and hasattr(project, 'SaveProject'):
            try:
                project.SaveProject()
                print("WARNING: Translation failed, project state saved to .subtrans file", file=sys.stderr)
            except Exception as save_err:
                if debug:
                    print(f"Warning: Failed to save project on error: {save_err}", file=sys.stderr)

        if debug:
            import traceback
            traceback.print_exc()
        raise
