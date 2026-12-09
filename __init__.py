"""Deterministic delivery gate for Hermes.

Three mechanical checkers (language markers, non-ASCII/mojibake, secrets) run on:
  - final reply text   -> transform_llm_output hook
  - file-writing tools -> pre_tool_call hook (write_file / patch / terminal)

Step 1 of 3 (operator rule, 09.12.2026): target_language (ISO code, default
"" = off) adds a foreign-script layer to the REPLY GATE only -- RED for
scripts that do not belong to the target, WARN (log-only, never blocking)
for Latin letters outside the target alphabet. The file gate never runs it.

Step 2a (operator rule, 09.12.2026): model_patterns values may name the
TARGET language (ISO code, e.g. "*qwen4*": "en"); the reply gate then runs
the script layer for that model. The old denied-language form (a marker
list key, e.g. "norwegian") keeps working and logs a one-time deprecation
WARNING per pattern/value per process.

Step 3a (operator rule, 09.12.2026): leakage_severity ("warn" default,
or "red") weights the word-list layer on the reply gate WHEN a target
language is set: marker words from non-target languages are WARN
(log-only, counted as leak= in the turn log) or RED (banner) per the
key. No target set: the word-list layer keeps its current RED
behaviour. Fenced code blocks stay exempt from the word lists.

Gap fix (operator rule, 09.12.2026, before step 3b): marker-list names
map to ISO codes (MARKER_NAME_TO_ISO). When a target language is set,
the reply-gate word-list layer checks ONLY lists for languages other
than the target -- the target's own list is never flagged; an unmapped
list name logs one WARNING per name per process and is skipped.

Hard invariant (operator rule): FAIL OPEN on internal errors. Every checker runs
in its own try/except; an internal exception is logged and the text passes
through unchanged. A crash in this plugin must never mute the agent or withhold
a reply -- especially with hold_stream=True, where a raising hook would make the
runtime deliver a "reply withheld" notice instead of the original.

Detection (as opposed to error) is what blocks/replaces: that is the gate doing
its job, not a crash.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from typing import Any

log = logging.getLogger("plugins.text-delivery-gate")

# ---------------------------------------------------------------------------
# Built-in deterministic patterns
# ---------------------------------------------------------------------------

# Secret shapes that are unambiguous enough to act on. Case-insensitive.
BUILTIN_SECRET_PATTERNS = [
    r"\bsk-[A-Za-z0-9_-]{16,}\b",                      # OpenAI-style keys
    r"\bghp_[A-Za-z0-9]{20,}\b",                       # GitHub PAT
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",               # GitHub fine-grained PAT
    r"\bglpat-[A-Za-z0-9_-]{20,}\b",                   # GitLab PAT
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",               # Slack tokens
    r"\bAKIA[0-9A-Z]{16}\b",                           # AWS access key id
    r"\bAIza[0-9A-Za-z_-]{35}\b",                      # Google API key
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",             # PEM private keys
    r"\bbearer\s+[A-Za-z0-9._~+/-]{16,}=*",            # Bearer headers
    r"(?i)\b(api[_-]?key|secret|passwd|password|token)\s*[:=]\s*[\"']?[A-Za-z0-9._~+/-]{12,}[\"']?",
]

# Ranges considered mojibake/suspicious in English-or-configured-language text.
# Deliberately narrow: CJK, Cyrillic, Arabic, Hebrew, Devanagari, Thai, Greek,
# replacement char, zero-width and bidi controls, private use area. Normal
# Western European punctuation (em dash, quotes, ellipsis, accents) is allowed.
SUSPICIOUS_RANGES = [
    (0x0370, 0x03FF, "Greek"),
    (0x0400, 0x04FF, "Cyrillic"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0900, 0x097F, "Devanagari"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x200B, 0x200F, "zero-width/bidi controls"),
    (0x202A, 0x202E, "bidi embedding"),
    (0x2060, 0x206F, "invisible operators"),
    (0x3040, 0x30FF, "kana"),
    (0x4E00, 0x9FFF, "CJK unified"),
    (0xAC00, 0xD7AF, "Hangul"),
    (0xE000, 0xF8FF, "private use"),
    (0xFFFD, 0xFFFD, "replacement char"),
    (0xFFF9, 0xFFFB, "interlinear annotations"),
]

DEFAULT_LANGUAGE_MARKERS = {
    "norwegian": [
        "æ", "ø", "å", "Æ", "Ø", "Å",
        "ikke", "når", "seg", "noe", "ingen", "skal", "blir", "snart",
        "alltid", "aldri", "kanskje", "fordi", "hva", "hvordan", "derfor",
        "meg", "deg", "dere", "til", "fra", "med", "uten", "og", "eller",
        "på", "noen", "enn", "etter", "før", "den", "det", "dette",
    ],
}


# Step A (operator rule, 09.12.2026): the default is now EMPTY -- a fresh
# install has no model-keyed rule and no deprecation warning. Operators add
# their own rules (preferred: the ISO target form, e.g. {"*qwen4*": "en"});
# with a target language set, the word-list union checks every non-target
# list regardless of model_patterns.
DEFAULT_MODEL_PATTERNS = {}

# Gap fix (operator rule, 09.12.2026, before step 3b): marker-list names
# -> ISO codes in one small table. The reply-gate word-list layer uses it
# when a target language is set: only lists for languages OTHER than the
# target are checked (the target's own list is never flagged). Unmapped
# list names: one WARNING per name per process, and the list is skipped.
# Extend this table when adding marker lists under new names.
MARKER_NAME_TO_ISO = {
    "norwegian": "nb",
    "english": "en",
}
_unmapped_marker_logged: set = set()

# Step 2a (operator rule, 09.12.2026): a model_patterns value may name the
# TARGET language (ISO code). The old form names a denied language (a key of
# the configured or built-in marker lists) and keeps working; each pattern/
# value logs a deprecation WARNING once per process.
_deprecation_logged: set = set()


def _is_denied_language_form(value, markers_by_lang) -> bool:
    """True when a model_patterns value uses the old denied-language form:
    it names a language that has a marker list (configured or built-in)."""
    if not isinstance(value, str) or not value:
        return False
    markers = markers_by_lang if isinstance(markers_by_lang, dict) else {}
    return value in markers or value in DEFAULT_LANGUAGE_MARKERS


def _log_model_patterns_deprecation(pattern, value) -> None:
    """One deprecation WARNING per (pattern, value) per process."""
    key = (pattern, value)
    if key in _deprecation_logged:
        return
    _deprecation_logged.add(key)
    log.warning(
        "text-delivery-gate: model_patterns pattern %r value %r uses the "
        "deprecated denied-language form; prefer the target-language form "
        "(ISO code, e.g. \"*qwen4*\": \"en\"). The old form keeps working.",
        pattern,
        value,
    )


def _log_unmapped_marker_name(lang) -> None:
    """One WARNING per unmapped marker-list name per process (gap fix,
    operator rule 09.12.2026): the name cannot be compared to the target
    ISO, so the list is skipped while a target language is set."""
    if lang in _unmapped_marker_logged:
        return
    _unmapped_marker_logged.add(lang)
    log.warning(
        "text-delivery-gate: marker list name %r is not in MARKER_NAME_TO_ISO; "
        "the list is skipped while a target language is set (add the name to "
        "the table to check it)",
        lang,
    )


def _model_target_language(model: str, settings: dict) -> str:
    """Step 2a: the target language for the responding model.

    The FIRST matching model_patterns entry wins. A new-form value (not a
    marker list key) names the target and is returned. An old-form value
    logs the deprecation WARNING and falls back to the global
    target_language setting. No match: the global setting applies.
    """
    markers = settings.get("language_markers", DEFAULT_LANGUAGE_MARKERS)
    for pattern, value in (settings.get("model_patterns", DEFAULT_MODEL_PATTERNS) or {}).items():
        if not fnmatch.fnmatch(model or "", pattern):
            continue
        if _is_denied_language_form(value, markers):
            _log_model_patterns_deprecation(pattern, value)
            break  # old form: no per-model target -> global fallback
        if isinstance(value, str) and value:
            return value
        break  # unusable value -> global fallback
    return str(settings.get("target_language", "") or "")

# target_language (step 1 of 3, operator rule 09.12.2026): when set to an ISO
# code (e.g. "en", "nb"), the reply gate gains a script layer:
#   RED   -- any character from a script that does not belong to the target
#            language (CJK, Cyrillic, Arabic, Greek, Hebrew, ...), reported
#            with line + U+codepoint.
#   WARN  -- Latin letters outside the target alphabet (ae-o-a-with-ring,
#            u-with-diaeresis and friends). WARN findings are logged only;
#            they never block or rewrite (the step-3 leakage severity knob
#            may promote them later).
# Default "" keeps today's behaviour exactly: no script layer at all.
DEFAULT_TARGET_LANGUAGE = ""

# Step 3a (operator rule, 09.12.2026): when a target language is set for
# the responding model, word-list marker hits in a reply are leakage
# findings; this key decides their weight. "warn" (default) = log-only
# (counted as leak= in the turn log, never blocks); "red" = the current
# RED behaviour. No target set: the word-list layer is unchanged.
DEFAULT_LEAKAGE_SEVERITY = "warn"

# Scripts that BELONG to the target languages, as Unicode block ranges.
# Anything else in the foreign-script list below is RED for that target.
# Ranges follow SUSPICIOUS_RANGES style: (lo, hi, name).
TARGET_SCRIPT_BLOCKS = {
    # English: basic + Latin-1 supplement + Latin Extended-A (accents) +
    # spacing modifiers + currency/punctuation blocks used by prose.
    "en": [
        (0x0041, 0x005A, "Latin upper"),
        (0x0061, 0x007A, "Latin lower"),
        (0x00C0, 0x00FF, "Latin-1 Supplement"),
        (0x0100, 0x017F, "Latin Extended-A"),
        (0x02B0, 0x02FF, "Spacing Modifiers"),
        (0x2000, 0x206F, "General Punctuation"),
        (0x0020, 0x003F, "ASCII punctuation"),
        (0x0030, 0x0039, "Digits"),
    ],
    # Norwegian/Bokmal: same as English plus the Nordic letters (already in
    # Latin-1 Supplement / Latin Extended-A ranges above).
    "nb": [
        (0x0041, 0x005A, "Latin upper"),
        (0x0061, 0x007A, "Latin lower"),
        (0x00C0, 0x00FF, "Latin-1 Supplement"),
        (0x0100, 0x017F, "Latin Extended-A"),
        (0x02B0, 0x02FF, "Spacing Modifiers"),
        (0x2000, 0x206F, "General Punctuation"),
        (0x0020, 0x003F, "ASCII punctuation"),
        (0x0030, 0x0039, "Digits"),
    ],
}

# Foreign scripts checked against every configured target: if a character's
# codepoint falls in one of these ranges and NOT in the target's allowed
# blocks, it is RED.
FOREIGN_SCRIPT_RANGES = [
    (0x0370, 0x03FF, "Greek"),
    (0x0400, 0x04FF, "Cyrillic"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0900, 0x097F, "Devanagari"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x3040, 0x30FF, "Kana"),
    (0x4E00, 0x9FFF, "CJK Unified"),
    (0xAC00, 0xD7AF, "Hangul"),
]

# Latin letters OUTSIDE the target alphabet -> WARN (not RED). Master set
# plus per-target overrides: for "nb" the Nordic letters ARE part of the
# alphabet (no WARN); ü stays a WARN (not standard Norwegian).
LATIN_WARN_CHARS = set("æøåÆØÅüÜ")
TARGET_WARN_CHARS = {
    "en": set("æøåÆØÅüÜ"),
    "nb": set("üÜ"),
}

DEFAULT_FILE_GATE_TOOLS = ["write_file", "patch", "terminal"]

# Per-checker path rules for the file gate (operator rule, 09.12.2026):
# DEFAULT [] = no skips anywhere. With project_roots=["~/projects"], a
# "tests/" rule would only ever match ~/projects/tests/, never a project's
# own tests/ dir — so rules ship empty and each operator adds rules for
# their actual layout. A rule is {"paths": [...], "skip": [...]}; patterns
# match the realpath-resolved write target RELATIVE TO THE CONFIGURED ROOT
# that contains it (root-anchored prefix for "*/"-suffixed patterns, fnmatch
# otherwise). No substring containment anywhere: "tests/../../.env" is judged
# by where the realpath actually points, and a "/tests/" segment outside
# every configured root matches nothing.
DEFAULT_FILE_GATE_PATH_RULES: list = []

# Project roots the path rules are measured against (operator rule,
# 09.12.2026). Each entry is expanduser'd and realpath'd at use time. The
# first root containing the resolved write target wins. Outside every root,
# an empty list, or no target path at all: apply all checks (no skip).
DEFAULT_PROJECT_ROOTS = ["~/projects"]

# Fallback defaults when ctx.get_config is unavailable; kept in sync with
# plugin.yaml config_schema defaults.
SETTINGS_DEFAULTS = {
    "hold_stream": True,
    "model_patterns": DEFAULT_MODEL_PATTERNS,
    "target_language": DEFAULT_TARGET_LANGUAGE,
    "leakage_severity": DEFAULT_LEAKAGE_SEVERITY,
    "language_markers": DEFAULT_LANGUAGE_MARKERS,
    "secret_patterns": [],
    "secret_allowlist": [],
    "file_gate_enabled": True,
    "file_gate_tools": DEFAULT_FILE_GATE_TOOLS,
    "file_gate_path_rules": DEFAULT_FILE_GATE_PATH_RULES,
    "project_roots": DEFAULT_PROJECT_ROOTS,
    "language_check_on_files": False,
    "banner_action": "banner",
    "secret_action": "replace",
}

GATE_BANNER = "\U0001F6A7 **TEXT-DELIVERY-GATE: RED**\n"


# ---------------------------------------------------------------------------
# Pure checkers -- each returns a list of finding strings; empty list = clean.
# They must never raise: callers wrap them anyway, but purity keeps tests easy.
# ---------------------------------------------------------------------------

def _compile(patterns: list[str]) -> list[re.Pattern]:
    out = []
    for p in patterns:
        try:
            out.append(re.compile(p, re.IGNORECASE))
        except re.error as exc:  # bad user regex must not kill the gate
            log.warning("text-delivery-gate: skipping invalid secret pattern %r: %s", p, exc)
    return out


def scan_secrets(text: str, extra_patterns: list[str], allowlist: list[str]) -> list[str]:
    """Return findings for secret-shaped content. One finding per matched line."""
    findings: list[str] = []
    compiled = _compile(BUILTIN_SECRET_PATTERNS + list(extra_patterns or []))
    if not compiled:
        return findings
    allow = [a.lower() for a in (allowlist or []) if a]
    for lineno, line in enumerate(text.splitlines(), 1):
        low = line.lower()
        if any(a in low for a in allow):
            continue
        for rx in compiled:
            m = rx.search(line)
            if m:
                snippet = m.group(0)
                # Never echo the secret itself into the banner.
                masked = snippet[:4] + "..." + snippet[-2:] if len(snippet) > 8 else "..."
                findings.append(f"line {lineno}: secret shape ({masked})")
                break
    return findings


def scan_non_ascii(text: str) -> list[str]:
    """Return findings for suspicious non-ASCII ranges (mojibake/garble)."""
    findings: list[str] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for ch in line:
            cp = ord(ch)
            for lo, hi, name in SUSPICIOUS_RANGES:
                if lo <= cp <= hi:
                    findings.append(f"line {lineno}: U+{cp:04X} ({name})")
                    break
            else:
                continue
            break  # one finding per line is enough signal
    return findings


def _scan_one_language(text: str, lang: str, markers_by_lang: dict) -> list[str]:
    """Scan one configured language's markers. Single chars match anywhere,
    words match at word boundaries. Capped at 5 findings + an ellipsis."""
    markers = (markers_by_lang or {}).get(lang) or DEFAULT_LANGUAGE_MARKERS.get(lang) or []
    if not markers:
        return []
    findings: list[str] = []
    lowered = text.lower()
    for marker in markers:
        m_low = marker.lower()
        if len(marker) == 1:
            # Single characters (ae o a-with-ring) match anywhere.
            idx = lowered.find(m_low)
            if idx >= 0:
                findings.append(f"'{marker}' ({lang} marker)")
        else:
            # Word-boundary match, case-insensitive.
            if re.search(rf"(?<![A-Za-z0-9ÆØÅæøå]){re.escape(m_low)}(?![A-Za-z0-9ÆØÅæøå])", lowered):
                findings.append(f"'{marker}' ({lang} marker)")
        if len(findings) >= 5:
            findings.append("...")
            break
    return findings


def _blank_fenced(text: str) -> str:
    """Blank out CLOSED ``` fenced regions, line-based.

    Operator rule (09.12.2026, reply gate): the word-list language markers
    are not scanned inside fenced code blocks -- quoting a marker list in a
    config example must not trip the gate. This blanked copy is used ONLY
    by the reply-gate language checker; the secret and non-ASCII checkers
    still scan the FULL text (run_checkers never sees this copy). A line
    whose stripped form starts with ``` (any indent) opens or closes a
    region; fence lines themselves are blanked too. Only CLOSED pairs are
    blanked: an unclosed fence exempts nothing -- the rest of the text
    stays outside every fence (strictest reading, same pattern as the
    path-rule anchoring rule).
    """
    lines = text.splitlines()
    fenced = [False] * len(lines)
    open_at = -1
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            if open_at < 0:
                open_at = i
            else:
                for j in range(open_at, i + 1):
                    fenced[j] = True
                open_at = -1
    # open_at >= 0 here = unclosed trailing fence: it marked nothing.
    return "\n".join("" if f else ln for f, ln in zip(fenced, lines))


def scan_language_markers(text: str, model: str, model_patterns: dict, markers_by_lang: dict,
                          target: str = "") -> list[str]:
    """Reply-gate language check.

    Operator rule (09.12.2026, v0.3.3): closed ``` fenced regions are
    exempt from the word-list markers (see _blank_fenced). The secret and
    non-ASCII checkers are unaffected -- they run on the full text.

    Step A2 (operator rule, 09.12.2026): when ``target`` (an ISO code) is
    set, EVERY marker list whose mapped ISO code (MARKER_NAME_TO_ISO) is
    not the target is checked -- this restores word-level detection for
    the preferred ISO form, which names no list of its own. The target's
    own list is never checked; an unmapped list name logs one WARNING per
    name per process and its list is skipped. Findings flow into the same
    leakage_severity weighting as before. Without a target, the deprecated
    per-pattern form works exactly as before: the FIRST configured
    pattern matching the model wins and its list is scanned.
    """
    blanked = _blank_fenced(text)
    if target:
        # Step A2 (operator rule, 09.12.2026): union of configured +
        # built-in lists whose mapped ISO != target, deterministic sorted
        # order, capped at 5 findings + an ellipsis (same cap as the file
        # gate union). The callback's leakage_severity block weights the
        # result when a target is set.
        markers = markers_by_lang if isinstance(markers_by_lang, dict) else {}
        findings: list[str] = []
        for name in sorted(set(markers) | set(DEFAULT_LANGUAGE_MARKERS)):
            iso = MARKER_NAME_TO_ISO.get(name)
            if iso is None:
                _log_unmapped_marker_name(name)
                continue
            if iso == target:
                continue  # the target's own language: not leakage
            findings.extend(_scan_one_language(blanked, name, markers_by_lang))
            if len(findings) >= 5:
                break
        if len(findings) > 5:
            findings = findings[:5] + ["..."]
        return findings
    # No target set: the deprecated per-pattern form, exactly as before.
    for pattern, lang in (model_patterns or {}).items():
        if fnmatch.fnmatch(model or "", pattern):
            return _scan_one_language(blanked, lang, markers_by_lang)
    return []


def scan_language_for_langs(text: str, langs, markers_by_lang: dict) -> list[str]:
    """File-gate language check: the pre_tool_call payload carries NO model
    field, so there is nothing to pattern-match. The operator decides with
    language_check_on_files whether files are checked at all; when they are,
    every language configured in model_patterns is enforced (union)."""
    findings: list[str] = []
    for lang in langs or []:
        findings.extend(_scan_one_language(text, lang, markers_by_lang))
        if len(findings) >= 5:
            break
    if len(findings) > 5:
        findings = findings[:5] + ["..."]
    return findings


def scan_target_script(text: str, target_language: str) -> tuple[list[str], list[str]]:
    """Step 1 of 3 (operator rule 09.12.2026): the foreign-script layer.

    Returns (red_findings, warn_findings). RED = a character from a script
    that does not belong to ``target_language`` (CJK, Cyrillic, Arabic,
    Greek, Hebrew, ...), reported with line + U+codepoint. WARN = a Latin
    letter outside the target alphabet (ae-o-a-with-ring, u-diaeresis);
    WARN findings are logged only and never block or rewrite.

    Empty ``target_language`` (the default) disables the layer entirely:
    both lists are empty and today's behaviour is unchanged.
    """
    red: list[str] = []
    warn: list[str] = []
    if not target_language:
        return red, warn
    allowed = TARGET_SCRIPT_BLOCKS.get(target_language)
    if allowed is None:
        # Unknown ISO code: log one WARNING and treat the layer as off
        # (fail-open). Never guess a script map -> never RED on everything.
        log.warning(
            "text-delivery-gate: target_language %r has no script map; "
            "foreign-script layer disabled for this call",
            target_language,
        )
        return red, warn
    warn_chars = TARGET_WARN_CHARS.get(target_language, LATIN_WARN_CHARS)
    for lineno, line in enumerate(text.splitlines(), 1):
        for ch in line:
            cp = ord(ch)
            if ch in warn_chars:
                # Warn check FIRST: the allowed blocks include the whole
                # Latin-1 Supplement, so æ ø å ü would otherwise slip
                # through as "allowed" for en.
                warn.append(f"line {lineno}: '{ch}' (U+{cp:04X}, outside target alphabet)")
                continue
            in_allowed = any(lo <= cp <= hi for lo, hi, _ in allowed)
            if in_allowed:
                continue
            foreign = next((name for lo, hi, name in FOREIGN_SCRIPT_RANGES
                            if lo <= cp <= hi), None)
            if foreign is not None:
                red.append(f"line {lineno}: U+{cp:04X} ({foreign}, not in {target_language})")
    return red, warn


def run_checkers(text: str, model: str, settings: dict, *,
                 file_langs: "list[str] | None" = None,
                 skip: "frozenset[str]" = frozenset(),
                 target: str = "") -> dict[str, list[str]]:
    """Run all three checkers, each isolated. Returns {'language': [...], 'non_ascii': [...], 'secrets': [...]}.

    A checker that raises internally is recorded as a pass-through (empty list)
    with a warning -- fail-open per operator rule.

    file_langs=None -> reply gate: the language checker resolves the denied
    language from ``model`` via model_patterns. ``target`` (gap fix, ISO
    code) makes the word-list layer skip the target's own language list.
    file_langs=list (possibly empty) -> file gate: no model field exists, the
    caller passes the explicit language list (empty = language check off).
    skip: checker names suppressed for this call (path rules).
    """
    results: dict[str, list[str]] = {"language": [], "non_ascii": [], "secrets": []}
    if not isinstance(text, str) or not text:
        return results

    if "language" not in skip:
        try:
            if file_langs is None:
                results["language"] = scan_language_markers(
                    text, model,
                    settings.get("model_patterns", DEFAULT_MODEL_PATTERNS),
                    settings.get("language_markers", DEFAULT_LANGUAGE_MARKERS),
                    target=target,
                )
            else:
                results["language"] = scan_language_for_langs(
                    text, file_langs,
                    settings.get("language_markers", DEFAULT_LANGUAGE_MARKERS),
                )
        except Exception:
            log.exception("text-delivery-gate: language checker failed open")

    if "non_ascii" not in skip:
        try:
            results["non_ascii"] = scan_non_ascii(text)
        except Exception:
            log.exception("text-delivery-gate: non-ASCII checker failed open")

    if "secrets" not in skip:
        try:
            results["secrets"] = scan_secrets(
                text,
                settings.get("secret_patterns", []),
                settings.get("secret_allowlist", []),
            )
        except Exception:
            log.exception("text-delivery-gate: secret checker failed open")

    return results


def _format_report(results: dict[str, list[str]]) -> str:
    parts = []
    for name in ("language", "non_ascii", "secrets", "script"):
        hits = results.get(name) or []
        if hits:
            shown = "; ".join(hits[:5])
            more = f" (+{len(hits) - 5} more)" if len(hits) > 5 else ""
            parts.append(f"{name}: {shown}{more}")
    return GATE_BANNER + "\n".join(f"- {p}" for p in parts) + "\n"


# ---------------------------------------------------------------------------
# Hook callbacks -- every entry point wrapped end-to-end; never raises.
# ---------------------------------------------------------------------------

def _settings(ctx) -> dict:
    """Read config_schema values with schema defaults; never raises."""
    out: dict[str, Any] = {}
    for key, default in SETTINGS_DEFAULTS.items():
        try:
            value = ctx.get_config(key, default)
        except Exception:
            value = default
        out[key] = default if value is None else value
    return out


def make_transform_callback(ctx):
    def callback(response_text: str = "", model: str = "", **kwargs):
        try:
            settings = _settings(ctx)
            # Step 2a: the target is resolved per model from model_patterns
            # first (new-form ISO values); the global target_language
            # setting is the fallback. Resolution happens BEFORE the
            # word-list scan: the gap fix (operator rule, 09.12.2026)
            # needs it to skip the target's own language list.
            target = ""
            try:
                target = _model_target_language(model, settings)
            except Exception:
                log.exception("text-delivery-gate: target resolution failed open; word lists unfiltered")
            results = run_checkers(response_text, model, settings, target=target)
            # Step 1 of 3 (operator rule, 09.12.2026): the foreign-script
            # layer is REPLY-GATE ONLY (the file gate never calls it). Its
            # own try/except per the fail-open invariant: a raising layer
            # logs and passes through instead of muting the reply.
            script_red: list[str] = []
            script_warn: list[str] = []
            try:
                script_red, script_warn = scan_target_script(response_text, target)
            except Exception:
                log.exception("text-delivery-gate: script layer failed open")
            # Step 3a (operator rule, 09.12.2026): when a target language is
            # set for this model, word-list marker hits are leakage findings
            # and leakage_severity decides their weight: "warn" (default) =
            # log-only (counted as leak= in the turn log, never blocks),
            # "red" = the current RED behaviour. No target set (or an
            # internal error): the word-list layer keeps its current
            # behaviour -- the knob never silently downgrades on failure.
            # Fenced code blocks stay exempt from the word lists (the
            # exemption lives in scan_language_markers, upstream of here).
            leak_warn = 0
            if target and results["language"]:
                try:
                    severity = str(settings.get("leakage_severity", DEFAULT_LEAKAGE_SEVERITY) or "").strip().lower()
                    if severity not in ("warn", "red"):
                        log.warning(
                            "text-delivery-gate: leakage_severity %r is not warn/red; using warn",
                            settings.get("leakage_severity"),
                        )
                        severity = "warn"
                    if severity != "red":
                        leak_warn = len(results["language"])
                        results["language"] = []
                except Exception:
                    log.exception("text-delivery-gate: leakage severity read failed open; markers stay RED")
            # Operator rule (09.12.2026): log the model field the hook received
            # and the hit count per checker on EVERY gated turn, including
            # zero counts. WARN hits are counted here and NEVER block.
            # Never log matched text -- counts and names only.
            log.info(
                "text-delivery-gate: turn model=%r language=%d non_ascii=%d secrets=%d script=%d warn=%d leak=%d",
                model,
                len(results["language"]), len(results["non_ascii"]), len(results["secrets"]),
                len(script_red), len(script_warn), leak_warn,
            )
            has_secret = bool(results["secrets"])
            has_other = bool(results["language"] or results["non_ascii"] or script_red)
            if not has_secret and not has_other:
                # WARN-only turns pass through untouched (log-only by design).
                return None  # clean: leave text untouched (None = no rewrite)
            report = _format_report({**results, "script": script_red})
            action = settings["secret_action"] if has_secret else settings["banner_action"]
            if action == "replace":
                log.warning("text-delivery-gate: RED (%s) -> replacing reply", "secrets" if has_secret else "style")
                return report
            log.warning("text-delivery-gate: RED (%s) -> banner prepended", "secrets" if has_secret else "style")
            return report + (response_text or "")
        except Exception:
            # Fail-open invariant: a bug here must NEVER withhold the reply.
            log.exception("text-delivery-gate: transform hook failed open; passing text through")
            return None
    return callback


def _payload_texts(tool_name: str, args: dict) -> list[tuple[str, str]]:
    """Extract (label, text) pairs worth scanning for a gated tool call."""
    pairs: list[tuple[str, str]] = []
    if not isinstance(args, dict):
        return pairs
    if tool_name == "write_file":
        for key in ("content",):
            v = args.get(key)
            if isinstance(v, str):
                pairs.append((key, v))
    elif tool_name == "patch":
        for key in ("new_string", "content"):
            v = args.get(key)
            if isinstance(v, str):
                pairs.append((key, v))
    elif tool_name == "terminal":
        v = args.get("command")
        if isinstance(v, str):
            pairs.append(("command", v))
    return pairs


def _expand_roots(raw) -> list[str]:
    """expanduser + realpath every configured root; drop unusable entries.
    Never raises: a bad entry is skipped, the rest still apply."""
    roots: list[str] = []
    for r in raw or []:
        if not isinstance(r, str) or not r.strip():
            continue
        try:
            p = os.path.realpath(os.path.expanduser(r.strip()))
        except (OSError, ValueError):
            continue
        if p and p not in roots:
            roots.append(p)
    return roots


def _root_relative_path(resolved: str, roots: list[str]) -> "str | None":
    """Path of the resolved target relative to the FIRST configured root that
    contains it. None = outside every root (-> apply all checks)."""
    for root in roots:
        if resolved == root:
            return ""
        if resolved.startswith(root + os.sep):
            return resolved[len(root) + 1:]
    return None


def _skipped_checkers(path: str, rules: list, roots: list[str]) -> frozenset:
    """Union of the skip lists of every rule matching the write target.

    ``path`` MUST be absolute (already resolved against the tool's cwd by the
    caller). The target is realpath-resolved FIRST (so "tests/../../.env" is
    judged by where it actually points), then matched against the path
    relative to the configured project root that contains it. No substring
    containment: a "/tests/" segment outside every configured root matches
    nothing. No path, no roots, or outside every root -> all checks run.
    """
    if not path or not roots:
        return frozenset()
    if not os.path.isabs(path):
        # The pre_tool_call payload carries no cwd and the tool's own workdir
        # arg is the only reliable anchor; a relative path with no anchor is
        # root-unknown -> all checks run (strictest reading, operator rule).
        return frozenset()
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        return frozenset()
    rel = _root_relative_path(resolved, roots)
    if rel is None:
        return frozenset()
    skip: set[str] = set()
    for rule in rules or []:
        if not isinstance(rule, dict):
            continue
        names = [str(n) for n in (rule.get("skip") or [])
                 if n in ("language", "non_ascii", "secrets")]
        if not names:
            continue
        for pattern in rule.get("paths") or []:
            pattern = str(pattern)
            if not pattern:
                continue
            if pattern.endswith("/"):
                # Root-anchored prefix match (never mid-path containment).
                if rel.startswith(pattern) or rel == pattern.rstrip("/"):
                    skip.update(names)
                    break
            elif fnmatch.fnmatch(rel, pattern):
                skip.update(names)
                break
    return frozenset(skip)


def make_pre_tool_callback(ctx):
    def callback(tool_name: str = "", args: dict = None, **kwargs):
        try:
            settings = _settings(ctx)
            if not settings.get("file_gate_enabled", True):
                return None
            tools = settings.get("file_gate_tools") or DEFAULT_FILE_GATE_TOOLS
            if tool_name not in tools:
                return None
            path = ""
            if isinstance(args, dict):
                path = str(args.get("path") or args.get("file_path") or "")
            # Terminal commands carry no write path of their own and are
            # ALWAYS fully checked: a workdir under a skip rule must never
            # disable the secret/non-ASCII scan of the command text (the
            # command can write anywhere). Workdir is logged for context only.
            workdir = ""
            if tool_name == "terminal":
                wd = args.get("workdir") or args.get("cwd")
                if isinstance(wd, str) and wd.strip() and os.path.isabs(wd):
                    workdir = wd
            # Only write_file/patch targets can anchor path-rule skips, and
            # only when the path is absolute (a relative path has no reliable
            # anchor: the payload carries no cwd -> root unknown -> no skip).
            scan_text = path if tool_name != "terminal" else ""
            # An explicit empty list stays empty: rules=[] -> no skips,
            # project_roots=[] -> all checks everywhere (operator rule).
            rules = settings.get("file_gate_path_rules", DEFAULT_FILE_GATE_PATH_RULES)
            roots = _expand_roots(settings.get("project_roots", DEFAULT_PROJECT_ROOTS))
            skip = _skipped_checkers(scan_text, rules, roots)
            # Explicit config key, NOT an empty-model trick: pre_tool_call
            # carries no model field, so fnmatch("", pattern) behaviour must
            # never decide whether files get language-checked.
            lang_on_files = bool(settings.get("language_check_on_files", False))
            if lang_on_files:
                # settings.get default (not `or`): an explicit empty model_patterns
                # dict means "language check disabled" and must stay disabled here.
                raw_patterns = settings.get("model_patterns", DEFAULT_MODEL_PATTERNS) or {}
                markers = settings.get("language_markers", DEFAULT_LANGUAGE_MARKERS)
                # Step 2a: old-form values still name denied languages here
                # (the file gate scans marker lists only); log the
                # deprecation once per pattern/value. New-form ISO values
                # contribute no markers and are passed through harmlessly.
                for _pattern, _value in raw_patterns.items():
                    if _is_denied_language_form(_value, markers):
                        _log_model_patterns_deprecation(_pattern, _value)
                file_langs = list(dict.fromkeys(raw_patterns.values()))
            else:
                file_langs = []
            merged: dict[str, list[str]] = {}
            counts = {"language": 0, "non_ascii": 0, "secrets": 0}
            for label, text in _payload_texts(tool_name, args or {}):
                results = run_checkers(text, "", settings, file_langs=file_langs, skip=skip)
                for name, hits in results.items():
                    counts[name] += len(hits)
                    if hits:
                        merged.setdefault(name, []).extend(f"[{label}] {h}" for h in hits)
            # Operator rule (09.12.2026): counts per checker on every gated
            # call, including zero. Never log matched text -- counts and names
            # (and the target path / checker names) only.
            log.info(
                "text-delivery-gate: file gate tool=%s path=%r language=%d non_ascii=%d secrets=%d skip=%s",
                tool_name, scan_text or workdir or "-", counts["language"], counts["non_ascii"], counts["secrets"],
                ",".join(sorted(skip)) or "-",
            )
            if not merged:
                return None
            report = _format_report(merged)
            action = settings["secret_action"] if merged.get("secrets") else settings["banner_action"]
            log.warning("text-delivery-gate: RED on %s -> %s", tool_name, action)
            # Any detection blocks: the write would land, so the banner text
            # goes back as the block message telling the operator why.
            return {"action": "block", "message": report}
        except Exception:
            log.exception("text-delivery-gate: pre_tool_call failed open; allowing tool")
            return None
    return callback


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def register(ctx):
    """Register hooks. hold_stream is read once at registration (config key)."""
    try:
        hold = bool(_settings(ctx).get("hold_stream", True))
    except Exception:
        hold = True
    callback = make_transform_callback(ctx)
    if hold:
        ctx.register_hook("transform_llm_output", callback, hold_stream=True)
    else:
        ctx.register_hook("transform_llm_output", callback)
    ctx.register_hook("pre_tool_call", make_pre_tool_callback(ctx))
    log.info("text-delivery-gate: registered (hold_stream=%s)", hold)
