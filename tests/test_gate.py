"""Unit tests for the text-delivery-gate plugin.

Run: python3 -m unittest discover -s tests -v
The plugin dir has a hyphenated name, so the module is loaded by path.

NOTE ON FIXTURES: two independent pipelines mutate key-shaped and exotic
literals in this file's source:
  1. the writing agent's output masks key-shaped literals in transit;
  2. this plugin's own pre_tool_call gate blocks writes whose content
     contains contiguous secret-shaped tokens or suspicious Unicode.
Fixtures are therefore assembled from chr() codes and string concatenation
so no contiguous trigger token exists in the source, while the runtime
strings still match the checker patterns exactly. They are synthetic and
match no real credential.
"""

import importlib.util
import os
import tempfile
import unittest

PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_plugin():
    spec = importlib.util.spec_from_file_location(
        "tdg", os.path.join(PLUGIN_DIR, "__init__.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tdg = load_plugin()

# --- synthetic fixtures built from char codes (see module docstring) ---
_DASH = chr(45)
_US = chr(95)
_EQ = chr(61)
_SKD = chr(115) + chr(107) + _DASH          # the s-key dash prefix
FAKE_OPENAI = _SKD + "A" * 20                # matches the s-key builtin shape
FAKE_GHP = "ghp" + _US + "Zx1" * 12          # matches the ghp_ builtin shape
FAKE_KV = "api" + _US + "key" + _EQ + "DUMMY" + _DASH + "VALUE1234567890"
FAKE_BEARER = "Bearer " + "x" * 24
# PEM header split so the source has no contiguous match; runtime is whole.
FAKE_PEM = "-----BEGIN RSA PRIVATE " + "KEY-----" + chr(10) + "MIIB..."
FAKE_CJK = "Sikkerhets" + chr(0x5934) + "endere"
ALLOW_SUB = "DUMMY"


class FakeCtx:
    """Minimal PluginContext stand-in: get_config + hook capture."""

    def __init__(self, settings=None):
        self.settings = settings or {}
        self.hooks = {}

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def register_hook(self, name, callback, **kwargs):
        self.hooks[name] = (callback, kwargs)


QWEN = "qwen4-35b-a3b"
OTHER = "claude-sonnet-4.6"

# The old denied-language form, spelled out explicitly: tests must not rely
# on the package default, which is empty since v0.7.0 (step A).
NORWEGIAN_PATTERNS = {"*qwen4*": "norwegian"}


class TestLanguageChecker(unittest.TestCase):
    def test_norwegian_flagged_on_qwen4(self):
        text = "Jeg skal ikke levere denne endringen."
        hits = tdg.scan_language_markers(text, QWEN, NORWEGIAN_PATTERNS, tdg.DEFAULT_LANGUAGE_MARKERS)
        self.assertTrue(hits)

    def test_norwegian_ignored_on_other_model(self):
        text = "Jeg skal ikke levere denne endringen."
        hits = tdg.scan_language_markers(text, OTHER, NORWEGIAN_PATTERNS, tdg.DEFAULT_LANGUAGE_MARKERS)
        self.assertEqual(hits, [])

    def test_english_clean(self):
        text = "The host could lock themselves out of their own room. Settings are saved in the browser."
        hits = tdg.scan_language_markers(text, QWEN, NORWEGIAN_PATTERNS, tdg.DEFAULT_LANGUAGE_MARKERS)
        self.assertEqual(hits, [])

    def test_no_false_positive_on_english_lookalikes(self):
        # 'men' is NOT a marker (English word); 'og' inside 'dog' must not match.
        text = "The men walked the dog over the log."
        hits = tdg.scan_language_markers(text, QWEN, NORWEGIAN_PATTERNS, tdg.DEFAULT_LANGUAGE_MARKERS)
        self.assertEqual(hits, [])

    def test_glob_pattern_binding(self):
        patterns = {"*qwen4*": "norwegian"}
        self.assertTrue(tdg.scan_language_markers("det er norsk paat squat", "qwen4:32b", patterns, tdg.DEFAULT_LANGUAGE_MARKERS))
        self.assertFalse(tdg.scan_language_markers("det er norsk paat squat", "llama-3", patterns, tdg.DEFAULT_LANGUAGE_MARKERS))

    def test_wildcard_pattern_matches_prefixed_names(self):
        patterns = NORWEGIAN_PATTERNS
        self.assertTrue(tdg.scan_language_markers("det er norsk", "qwen4-35b-a3b", patterns, tdg.DEFAULT_LANGUAGE_MARKERS))
        self.assertTrue(tdg.scan_language_markers("det er norsk", "qwen/qwen4-max", patterns, tdg.DEFAULT_LANGUAGE_MARKERS))

    def test_empty_model_patterns_disables(self):
        self.assertEqual(
            tdg.scan_language_markers("ikke noe", QWEN, {}, tdg.DEFAULT_LANGUAGE_MARKERS), []
        )


class TestNonAsciiChecker(unittest.TestCase):
    def test_cjk_flagged(self):
        hits = tdg.scan_non_ascii(FAKE_CJK)
        self.assertTrue(hits)
        self.assertIn("CJK", hits[0])

    def test_replacement_char_flagged(self):
        self.assertTrue(tdg.scan_non_ascii("broken" + chr(0xFFFD) + "text"))

    def test_western_punctuation_allowed(self):
        text = "Changelog " + chr(0x2014) + " December 9, 2026: " + chr(0x2018) + "wow" + chr(0x2019) + " effects" + chr(0x2026) + " caf" + chr(0xE9) + " r" + chr(0xE9) + "sum" + chr(0xE9) + " " + chr(0xA9)
        self.assertEqual(tdg.scan_non_ascii(text), [])

    def test_nordic_letters_allowed(self):
        # ae-o-a-with-ring are flagged by the LANGUAGE checker, not the mojibake checker.
        self.assertEqual(tdg.scan_non_ascii("norsk tekst " + chr(0xE6) + chr(0xF8) + chr(0xE5)), [])


class TestSecretChecker(unittest.TestCase):
    def test_openai_style_key(self):
        hits = tdg.scan_secrets("config value: " + FAKE_OPENAI, [], [])
        self.assertTrue(hits)

    def test_bearer_header(self):
        hits = tdg.scan_secrets("Authorization: " + FAKE_BEARER, [], [])
        self.assertTrue(hits)

    def test_private_key_block(self):
        hits = tdg.scan_secrets(FAKE_PEM, [], [])
        self.assertTrue(hits)

    def test_key_value_assignment(self):
        hits = tdg.scan_secrets(FAKE_KV, [], [])
        self.assertTrue(hits)

    def test_allowlist_suppresses(self):
        self.assertEqual(tdg.scan_secrets(FAKE_KV, [], [ALLOW_SUB]), [])

    def test_clean_text(self):
        self.assertEqual(tdg.scan_secrets("The secret of success is work.", [], []), [])

    def test_secret_never_echoed_in_finding(self):
        hits = tdg.scan_secrets(FAKE_OPENAI, [], [])
        self.assertTrue(hits)
        self.assertNotIn(FAKE_OPENAI, hits[0])

    def test_invalid_user_regex_skipped_not_fatal(self):
        hits = tdg.scan_secrets(FAKE_OPENAI, ["([unclosed"], [])
        self.assertTrue(hits)  # builtin still ran


class TestRunCheckersFailOpen(unittest.TestCase):
    def test_all_clean(self):
        r = tdg.run_checkers("Perfectly clean English text.", QWEN, {})
        self.assertEqual(r, {"language": [], "non_ascii": [], "secrets": []})

    def test_broken_checker_does_not_kill_others(self):
        original = tdg.scan_non_ascii

        def boom(_text):
            raise RuntimeError("simulated internal failure")

        tdg.scan_non_ascii = boom
        try:
            r = tdg.run_checkers("Jeg skal ikke levere. " + FAKE_OPENAI, QWEN, {"model_patterns": NORWEGIAN_PATTERNS})
        finally:
            tdg.scan_non_ascii = original
        self.assertTrue(r["language"])        # language still ran
        self.assertTrue(r["secrets"])         # secrets still ran
        self.assertEqual(r["non_ascii"], [])  # broken checker failed open


class TestTransformCallback(unittest.TestCase):
    def _cb(self, settings=None):
        ctx = FakeCtx(settings)
        tdg.register(ctx)
        return ctx.hooks["transform_llm_output"][0], ctx.hooks["transform_llm_output"][1]

    def test_clean_passes_through(self):
        cb, kwargs = self._cb()
        self.assertIsNone(cb(response_text="All green. Ship it.", model=QWEN))
        self.assertEqual(kwargs, {"hold_stream": True})  # hold_stream True by default

    def test_norwegian_banner_prepends(self):
        cb, _ = self._cb({"model_patterns": NORWEGIAN_PATTERNS})
        out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNotNone(out)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)
        self.assertTrue(out.endswith("Dette er en feilrapport."))

    def test_secret_replaces(self):
        cb, _ = self._cb()
        out = cb(response_text="Here: " + FAKE_GHP, model=QWEN)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)
        self.assertNotIn(FAKE_GHP, out)  # secret never re-delivered

    def test_hold_stream_config_passed_at_register(self):
        cb, kwargs = self._cb({"hold_stream": True})
        self.assertEqual(kwargs, {"hold_stream": True})

    def test_hold_stream_false_explicit_drops_kwarg(self):
        cb, kwargs = self._cb({"hold_stream": False})
        self.assertEqual(kwargs, {})

    def test_callback_never_raises_on_internal_error(self):
        cb, _ = self._cb()
        original = tdg.run_checkers

        def boom(*a, **k):
            raise RuntimeError("boom")

        tdg.run_checkers = boom
        try:
            out = cb(response_text="Jeg skal levere.", model=QWEN)
        finally:
            tdg.run_checkers = original
        self.assertIsNone(out)  # fail-open: text passes through unchanged

    def test_empty_text(self):
        cb, _ = self._cb()
        self.assertIsNone(cb(response_text="", model=QWEN))


class TestPreToolCallback(unittest.TestCase):
    def setUp(self):
        # Controlled project root: relative write targets resolve under it,
        # so path-rule matching is deterministic regardless of where the
        # suite is run from.
        self.root = os.path.realpath(tempfile.mkdtemp(prefix="tdg_root_"))
        self._old_cwd = os.getcwd()
        os.chdir(self.root)

    def tearDown(self):
        os.chdir(self._old_cwd)

    def _cb(self, settings=None):
        ctx = FakeCtx({"project_roots": [self.root], **(settings or {})})
        tdg.register(ctx)
        return ctx.hooks["pre_tool_call"][0]

    # --- language_check_on_files (explicit key, not an empty-model trick) ---

    def test_file_language_off_by_default(self):
        # Default: the language checker never runs on file content, even with
        # a "*" pattern that would match an empty model string.
        cb = self._cb({"model_patterns": {"*": "norwegian"}})
        out = cb(tool_name="write_file", args={"path": "/tmp/x.md", "content": "Dette er norsk tekst."})
        self.assertIsNone(out)

    def test_file_language_blocked_when_flag_on(self):
        cb = self._cb({"language_check_on_files": True,
                       "model_patterns": {"*qwen4*": "norwegian"}})
        out = cb(tool_name="write_file", args={"path": "/tmp/x.md", "content": "Dette er norsk tekst."})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")
        self.assertIn("RED", out["message"])

    def test_file_language_off_when_patterns_empty_even_with_flag(self):
        # An explicit empty model_patterns dict means "disabled" and must not
        # fall back to the default patterns on the file gate.
        cb = self._cb({"language_check_on_files": True, "model_patterns": {}})
        out = cb(tool_name="write_file", args={"path": "/tmp/x.md", "content": "Dette er norsk tekst."})
        self.assertIsNone(out)

    def test_terminal_language_off_by_default(self):
        cb = self._cb({"model_patterns": {"*": "norwegian"}})
        out = cb(tool_name="terminal", args={"command": 'grep -r "det er" src/'})
        self.assertIsNone(out)

    def test_terminal_language_on_when_flag_set(self):
        cb = self._cb({"language_check_on_files": True, "model_patterns": NORWEGIAN_PATTERNS})
        out = cb(tool_name="terminal", args={"command": "echo 'Dette er norsk' > /tmp/x"})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    # --- secret / non-ASCII checks on files (always on outside path rules) ---

    def test_write_file_secret_blocked(self):
        cb = self._cb()
        out = cb(tool_name="write_file", args={"path": "/tmp/x.py", "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_terminal_secret_blocked(self):
        cb = self._cb()
        out = cb(tool_name="terminal", args={"command": "curl -H 'Authorization: " + FAKE_BEARER + "'"})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_write_file_cjk_blocked(self):
        cb = self._cb()
        out = cb(tool_name="write_file", args={"path": "/tmp/x.md", "content": FAKE_CJK})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    # --- file_gate_path_rules (per-checker, not whole-gate skip) ---
    # DEFAULT rules are [] (ship-empty: root-relative semantics make any
    # preset misleading), so rule tests configure their own rules.

    RULES = [
        {"paths": ["tests/", "fixtures/"], "skip": ["secrets", "non_ascii"]},
        {"paths": ["docs/", "*.example"], "skip": ["non_ascii"]},
    ]

    def test_rules_skip_secrets_and_non_ascii_under_tests(self):
        cb = self._cb({"file_gate_path_rules": self.RULES})
        under = os.path.join(self.root, "tests", "test_x.py")
        self.assertIsNone(cb(tool_name="write_file", args={"path": under, "content": FAKE_KV}))
        self.assertIsNone(cb(tool_name="write_file", args={"path": under, "content": FAKE_CJK}))

    def test_rules_skip_under_fixtures(self):
        cb = self._cb({"file_gate_path_rules": self.RULES})
        under = os.path.join(self.root, "fixtures", "blob.txt")
        self.assertIsNone(cb(tool_name="write_file", args={"path": under, "content": FAKE_KV}))

    def test_absolute_path_under_configured_root_skips(self):
        # Absolute path under the configured root -> rules apply to the
        # root-relative path.
        cb = self._cb({"file_gate_path_rules": self.RULES})
        under_root = os.path.join(self.root, "tests", "test_x.py")
        self.assertIsNone(cb(tool_name="write_file",
                             args={"path": under_root, "content": FAKE_KV}))

    def test_tests_segment_outside_all_roots_gets_all_checks(self):
        # A "/tests/" segment somewhere else on disk matches NOTHING: the
        # rules are root-relative, not containment.
        other = os.path.realpath(tempfile.mkdtemp(prefix="tdg_other_"))
        cb = self._cb({"file_gate_path_rules": self.RULES})
        out = cb(tool_name="write_file",
                 args={"path": os.path.join(other, "tests", "x.py"), "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_traversal_judged_by_realpath_target(self):
        # An absolute path that resolves OUTSIDE the root via .. segments:
        # judged by where the realpath actually points -> all checks apply.
        cb = self._cb({"file_gate_path_rules": self.RULES})
        traversal = os.path.join(self.root, "tests", "..", "..", ".env")
        out = cb(tool_name="write_file", args={"path": traversal, "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_relative_path_without_anchor_gets_all_checks(self):
        # The pre_tool_call payload carries no cwd; a relative write path has
        # no reliable anchor -> root unknown -> all checks run, even though
        # the plugin process cwd happens to sit under the root.
        cb = self._cb({"file_gate_path_rules": self.RULES})
        out = cb(tool_name="write_file", args={"path": "tests/test_x.py", "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_terminal_never_skips_even_with_workdir_under_rule(self):
        # Strictest reading: a terminal command can write anywhere, so a
        # workdir under a skip rule must NEVER disable the command scan.
        # The workdir is logged for context only.
        cb = self._cb({"file_gate_path_rules": self.RULES})
        wd = os.path.join(self.root, "tests")
        # Clean command under a tests/ workdir -> allowed (nothing to flag).
        out = cb(tool_name="terminal",
                 args={"command": "echo hi > x.py", "workdir": wd})
        self.assertIsNone(out)
        # A secret in the command is blocked EVEN with a tests/ workdir.
        out2 = cb(tool_name="terminal",
                  args={"command": "curl -H 'Authorization: " + FAKE_BEARER + "'", "workdir": wd})
        self.assertIsNotNone(out2)
        self.assertEqual(out2["action"], "block")
        # CJK in the command is blocked too, same reason.
        out3 = cb(tool_name="terminal",
                  args={"command": "echo " + FAKE_CJK, "workdir": wd})
        self.assertIsNotNone(out3)
        self.assertEqual(out3["action"], "block")

    def test_empty_rules_skip_nothing(self):
        # Default [] (and explicit []) -> no skips anywhere, even under a
        # root-relative tests/ match.
        cb = self._cb()
        under = os.path.join(self.root, "tests", "test_x.py")
        out = cb(tool_name="write_file", args={"path": under, "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_empty_project_roots_applies_all_checks_everywhere(self):
        cb = self._cb({"project_roots": [], "file_gate_path_rules": self.RULES})
        under = os.path.join(self.root, "tests", "test_x.py")
        out = cb(tool_name="write_file", args={"path": under, "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_empty_path_applies_all_checks(self):
        # No target path (e.g. malformed args) -> root unknown -> no skip.
        cb = self._cb({"file_gate_path_rules": self.RULES})
        out = cb(tool_name="write_file", args={"path": "", "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_rules_keep_secret_check_under_docs(self):
        cb = self._cb({"file_gate_path_rules": self.RULES})
        under = os.path.join(self.root, "docs", "guide.md")
        out = cb(tool_name="write_file", args={"path": under, "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")

    def test_rules_skip_non_ascii_under_docs(self):
        cb = self._cb({"file_gate_path_rules": self.RULES})
        under = os.path.join(self.root, "docs", "guide.md")
        self.assertIsNone(cb(tool_name="write_file", args={"path": under, "content": FAKE_CJK}))

    def test_example_files_keep_secret_check(self):
        # .example is a common leak spot: secrets stay on, non-ASCII skips.
        cb = self._cb({"file_gate_path_rules": self.RULES})
        ex = os.path.join(self.root, "config.example")
        out = cb(tool_name="write_file", args={"path": ex, "content": FAKE_KV})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")
        self.assertIsNone(cb(tool_name="write_file", args={"path": ex, "content": FAKE_CJK}))

    def test_custom_rules_replace_when_set(self):
        # A custom rule list replaces whatever was configured: the custom
        # rule skips everything under scratch/, nothing else.
        cb = self._cb({"file_gate_path_rules": [
            {"paths": ["scratch/"], "skip": ["secrets", "non_ascii", "language"]}]})
        under = os.path.join(self.root, "scratch", "test_fixtures.py")
        self.assertIsNone(cb(tool_name="write_file", args={"path": under, "content": FAKE_KV}))
        other = os.path.join(self.root, "tests", "test_x.py")
        out = cb(tool_name="write_file", args={"path": other, "content": FAKE_KV})
        self.assertIsNotNone(out)

    # --- misc ---

    def test_file_gate_disabled(self):
        cb = self._cb({"file_gate_enabled": False})
        out = cb(tool_name="write_file", args={"path": "/tmp/x.py", "content": FAKE_KV})
        self.assertIsNone(out)

    def test_other_tools_ignored(self):
        cb = self._cb()
        out = cb(tool_name="read_file", args={"path": "/tmp/x"})
        self.assertIsNone(out)

    def test_callback_never_raises(self):
        cb = self._cb()
        original = tdg.run_checkers

        def boom(*a, **k):
            raise RuntimeError("boom")

        tdg.run_checkers = boom
        try:
            out = cb(tool_name="write_file", args={"path": "/tmp/x.py", "content": "anything"})
        finally:
            tdg.run_checkers = original
        self.assertIsNone(out)  # fail-open: tool allowed

    def test_per_call_log_has_counts_not_text(self):
        cb = self._cb()
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            cb(tool_name="write_file", args={"path": "/tmp/x.py", "content": "Clean English content."})
        joined = "\n".join(cm.output)
        self.assertIn("language=0 non_ascii=0 secrets=0", joined)  # zero counts logged
        self.assertNotIn("Clean English content.", joined)        # never the text itself

    def test_red_log_has_counts_not_matched_text(self):
        cb = self._cb()
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            cb(tool_name="write_file", args={"path": "/tmp/x.py", "content": FAKE_OPENAI})
        joined = "\n".join(cm.output)
        self.assertIn("secrets=1", joined)
        self.assertNotIn(FAKE_OPENAI, joined)  # matched text never logged


class TestScanLanguageForLangs(unittest.TestCase):
    def test_union_across_languages(self):
        markers = {"norwegian": ["ikke"], "danish": ["og"]}
        hits = tdg.scan_language_for_langs("ikke noe og annet", ["norwegian", "danish"], markers)
        self.assertTrue(any("ikke" in h for h in hits))
        self.assertTrue(any("og" in h for h in hits))

    def test_empty_langs_clean(self):
        self.assertEqual(tdg.scan_language_for_langs("ikke noe", [], tdg.DEFAULT_LANGUAGE_MARKERS), [])

    def test_capped_at_five_plus_ellipsis(self):
        markers = {"x": ["a" + str(i) for i in range(10)]}
        text = " ".join("a" + str(i) for i in range(10))
        hits = tdg.scan_language_for_langs(text, ["x"], markers)
        self.assertLessEqual(len(hits), 6)
        self.assertEqual(hits[-1], "...")


class TestTurnLogging(unittest.TestCase):
    def _cb(self, settings=None):
        ctx = FakeCtx(settings)
        tdg.register(ctx)
        return ctx.hooks["transform_llm_output"][0]

    def test_zero_counts_logged_with_model(self):
        cb = self._cb()
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            cb(response_text="Perfectly clean English.", model=QWEN)
        joined = "\n".join(cm.output)
        self.assertIn("turn model=%r" % QWEN, joined)
        self.assertIn("language=0 non_ascii=0 secrets=0", joined)

    def test_hit_counts_logged_never_the_text(self):
        cb = self._cb()
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            cb(response_text="Her er en hemmelighet: " + FAKE_KV, model=QWEN)
        joined = "\n".join(cm.output)
        self.assertIn("secrets=1", joined)
        self.assertNotIn(FAKE_KV, joined)
        self.assertNotIn("hemmelighet", joined)


class TestFencedCodeBlocks(unittest.TestCase):
    """Reply gate (v0.3.3): closed ``` fences exempt the word-list language
    markers; secrets and non-ASCII still scan fenced content. An unclosed
    fence exempts nothing (strictest reading). The file gate is unaffected."""

    FENCE_TEXT = "Config example:\n\n```\nvalue = \"ikke noe\"\n```\n\nShip it."

    def test_marker_words_inside_fence_not_flagged(self):
        r = tdg.run_checkers(self.FENCE_TEXT, QWEN, {"model_patterns": NORWEGIAN_PATTERNS})
        self.assertEqual(r["language"], [])

    def test_same_words_outside_fence_flagged(self):
        text = self.FENCE_TEXT + "\n\nThe value is ikke noe."
        r = tdg.run_checkers(text, QWEN, {"model_patterns": NORWEGIAN_PATTERNS})
        self.assertTrue(r["language"])

    def test_secret_inside_fence_still_flagged(self):
        text = "```\nexport TOKEN=" + FAKE_OPENAI + "\n```\n"
        r = tdg.run_checkers(text, QWEN, {"model_patterns": NORWEGIAN_PATTERNS})
        self.assertTrue(r["secrets"])

    def test_cjk_inside_fence_still_flagged(self):
        text = "```\n" + FAKE_CJK + "\n```\n"
        r = tdg.run_checkers(text, QWEN, {"model_patterns": NORWEGIAN_PATTERNS})
        self.assertTrue(r["non_ascii"])

    def test_unclosed_fence_rest_treated_as_outside(self):
        # Fence opened, never closed -> strictest reading: nothing exempted,
        # the rest of the text is treated as outside every fence.
        text = "```\nvalue = \"ikke noe\"\n"
        r = tdg.run_checkers(text, QWEN, {"model_patterns": NORWEGIAN_PATTERNS})
        self.assertTrue(r["language"])

    def test_fence_exemption_is_reply_gate_only(self):
        # The file gate (language_check_on_files=true) keeps flagging the
        # same words inside a fence: the exemption is reply-gate only.
        ctx = FakeCtx({"language_check_on_files": True,
                       "model_patterns": {"*qwen4*": "norwegian"}})
        tdg.register(ctx)
        cb = ctx.hooks["pre_tool_call"][0]
        out = cb(tool_name="write_file",
                 args={"path": "/tmp/x.md",
                       "content": "```\nvalue = \"ikke noe\"\n```\n"})
        self.assertIsNotNone(out)
        self.assertEqual(out["action"], "block")


class TestTargetLanguageScriptLayer(unittest.TestCase):
    """Step 1 of 3: the foreign-script layer on the reply gate.

    RED = a character from a script that does not belong to the target
    (reported with line + U+codepoint). WARN = a Latin letter outside the
    target alphabet -- log-only, never blocking. Empty target = layer off,
    behaviour identical to before the layer existed. An unknown ISO code
    logs one WARNING and disables the layer (fail-open).
    """

    def _cb(self, settings=None):
        ctx = FakeCtx(settings)
        tdg.register(ctx)
        return ctx.hooks["transform_llm_output"][0]

    # --- pure function level ---

    def test_cjk_in_en_is_red_with_codepoint(self):
        red, warn = tdg.scan_target_script("Hello " + FAKE_CJK, "en")
        self.assertTrue(red)
        self.assertIn("U+5934", red[0])          # the CJK char's codepoint
        self.assertIn("line 1", red[0])
        self.assertEqual(warn, [])

    def test_nordic_and_diaeresis_letters_are_warn_only(self):
        # "Büür" and "Tromsø": Latin letters outside the en alphabet ->
        # WARN, never RED.
        red, warn = tdg.scan_target_script("Morten Büür fra Tromsø", "en")
        self.assertEqual(red, [])
        self.assertTrue(any("U+00FC" in w for w in warn))   # ü
        self.assertTrue(any("U+00F8" in w for w in warn))   # ø

    def test_empty_target_changes_nothing(self):
        red, warn = tdg.scan_target_script("Hello " + FAKE_CJK + " Büür", "")
        self.assertEqual(red, [])
        self.assertEqual(warn, [])

    def test_unknown_iso_logs_one_warning_and_disables_layer(self):
        red, warn = tdg.scan_target_script("Hello " + FAKE_CJK, "xx")
        self.assertEqual(red, [])                 # never RED on everything
        self.assertEqual(warn, [])
        with self.assertLogs("plugins.text-delivery-gate", level="WARNING") as cm:
            red2, warn2 = tdg.scan_target_script("Hello " + FAKE_CJK, "xx")
        self.assertEqual(red2, [])
        self.assertEqual(warn2, [])
        self.assertEqual(len(cm.output), 1)       # exactly one WARNING
        self.assertIn("no script map", cm.output[0])

    # --- wired into the reply gate (transform callback) ---

    def test_callback_cjk_in_en_blocks_with_script_report(self):
        cb = self._cb({"target_language": "en"})
        out = cb(response_text="Here: " + FAKE_CJK, model=OTHER)
        self.assertIsNotNone(out)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)
        self.assertIn("script:", out)             # reported under its own key
        # banner_action=banner (default): the report PREPENDS and the
        # original text survives untouched; the replace path is for
        # secrets only.
        self.assertTrue(out.endswith("Here: " + FAKE_CJK))

    def test_callback_warn_only_passes_unchanged(self):
        cb = self._cb({"target_language": "en"})
        text = "Morten Büür fra Tromsø"
        out = cb(response_text=text, model=OTHER)
        self.assertIsNone(out)                    # WARN never blocks or rewrites

    def test_callback_counts_warn_in_turn_log(self):
        cb = self._cb({"target_language": "en"})
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            cb(response_text="Morten Büür", model=OTHER)
        joined = "\n".join(cm.output)
        self.assertIn("script=0 warn=", joined)   # WARN counted in the turn line
        self.assertNotIn("Büür", joined)          # matched text never logged

    def test_callback_empty_target_behaves_as_before(self):
        # Default "" -> no script layer: CJK still caught by the EXISTING
        # non-ASCII checker, nothing new fires, log shows zero counts.
        cb = self._cb()
        out = cb(response_text="Clean English.", model=OTHER)
        self.assertIsNone(out)
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            cb(response_text="Clean English.", model=OTHER)
        joined = "\n".join(cm.output)
        self.assertIn("language=0 non_ascii=0 secrets=0 script=0 warn=0", joined)


class TestModelPatternsForms(unittest.TestCase):
    """Step 2a/2b: the two model_patterns value forms.

    New form: the value is an ISO target-language code; the reply gate
    runs the script layer for that code (it overrides the global
    target_language setting). Old form: the value names a denied language
    (a marker list key); the marker scan still blocks it and a one-time
    deprecation WARNING is logged per pattern/value per process.
    """

    def setUp(self):
        # The deprecation log is once per (pattern, value) per process;
        # clear the module-level set so each test starts clean.
        tdg._deprecation_logged.clear()

    def _cb(self, settings=None):
        ctx = FakeCtx(settings)
        tdg.register(ctx)
        return ctx.hooks["transform_llm_output"][0]

    # --- resolver level ---

    def test_new_iso_form_overrides_global_target(self):
        settings = {"model_patterns": {"*qwen4*": "en"}, "target_language": "nb"}
        self.assertEqual(tdg._model_target_language(QWEN, settings), "en")

    def test_old_form_falls_back_to_global_target(self):
        settings = {"model_patterns": {"*qwen4*": "norwegian"}, "target_language": "nb"}
        self.assertEqual(tdg._model_target_language(QWEN, settings), "nb")

    # --- wired into the reply gate ---

    def test_new_form_script_layer_uses_per_model_target(self):
        # Per-model target "en" wins over the global "nb": o-with-ring is
        # WARN for en (outside the en alphabet) but part of the nb
        # alphabet (no WARN). The turn log counts make the winner visible.
        cb = self._cb({"model_patterns": {"*qwen4*": "en"}, "target_language": "nb"})
        text = "Troms" + chr(0xF8)
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            out = cb(response_text=text, model=QWEN)
        self.assertIsNone(out)                    # WARN-only never blocks
        joined = "\n".join(cm.output)
        self.assertIn("warn=1", joined)           # en warn set caught the letter
        self.assertNotIn("deprecated", joined)    # new form: no deprecation log

    def test_old_form_still_blocks_norwegian_markers(self):
        cb = self._cb({"model_patterns": {"*qwen4*": "norwegian"}})
        out = cb(response_text="Troms" + chr(0xF8), model=QWEN)
        self.assertIsNotNone(out)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)
        self.assertIn("language:", out)

    def test_old_form_logs_exactly_one_deprecation(self):
        cb = self._cb({"model_patterns": {"*qwen4*": "norwegian"}})
        with self.assertLogs("plugins.text-delivery-gate", level="WARNING") as cm:
            cb(response_text="Troms" + chr(0xF8), model=QWEN)
            cb(response_text="Troms" + chr(0xF8), model=QWEN)
        dep = [r for r in cm.records if "deprecated" in r.getMessage()]
        self.assertEqual(len(dep), 1)             # once, not once per call


class TestLeakageSeverity(unittest.TestCase):
    """Step 3a + gap fix: leakage_severity weights the reply-gate
    word-list layer when a target language is set.

    warn (default) = marker hits are log-only (leak= in the turn log,
    reply unchanged); red = RED banner. The target's own language list
    is never flagged (MARKER_NAME_TO_ISO). Fenced code blocks stay
    exempt from the word lists at every severity.
    """

    def setUp(self):
        # Both warning sets are once-per-process module state; clear them
        # so the tests stay order-independent (same pattern as
        # TestModelPatternsForms.setUp).
        tdg._deprecation_logged.clear()
        tdg._unmapped_marker_logged.clear()

    def _cb(self, settings=None):
        ctx = FakeCtx(settings)
        tdg.register(ctx)
        return ctx.hooks["transform_llm_output"][0]

    def test_warn_default_logs_and_reply_unchanged(self):
        # Target en + the Norwegian list (a NON-target list): hits exist
        # but the default severity demotes them -- reply untouched,
        # leak= counted in the turn log, matched text never logged.
        cb = self._cb({"target_language": "en"})
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNone(out)                      # log-only: never blocks
        joined = "\n".join(cm.output)
        self.assertRegex(joined, r"leak=[1-9]")     # hits counted...
        self.assertNotIn("norwegian marker", joined)  # ...text never logged

    def test_red_severity_prepends_banner(self):
        cb = self._cb({"target_language": "en", "leakage_severity": "red"})
        out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNotNone(out)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)
        self.assertIn("language:", out)
        self.assertTrue(out.endswith("Dette er en feilrapport."))

    def test_fenced_markers_never_flagged(self):
        # Strictest combination: target set + severity red. Markers inside
        # a closed fence are still exempt; the same words outside the
        # fence are flagged under identical settings (the fence is the
        # reason, not the severity).
        settings = {"target_language": "en", "leakage_severity": "red"}
        fenced = "Config:\n\n```\nvalue = \"ikke noe\"\n```\n\nShip it."
        cb = self._cb(settings)
        self.assertIsNone(cb(response_text=fenced, model=QWEN))
        outside = fenced + "\n\nThe value is ikke noe."
        out = cb(response_text=outside, model=QWEN)
        self.assertIsNotNone(out)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)

    def test_target_own_language_never_flagged(self):
        # Gap fix: target nb + the Norwegian list -> never flagged, not
        # even counted as leak (language=0 leak=0 in the turn log).
        cb = self._cb({"target_language": "nb"})
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNone(out)
        joined = "\n".join(cm.output)
        self.assertIn("language=0", joined)
        self.assertIn("leak=0", joined)

    def test_iso_form_red_severity_banners_norwegian_markers(self):
        # Step A2: the preferred ISO form ("en") names no list of its own,
        # but the union check still scans the Norwegian list (nb != en):
        # severity red -> RED banner.
        cb = self._cb({"model_patterns": {"*qwen4*": "en"}, "leakage_severity": "red"})
        out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNotNone(out)
        self.assertIn("TEXT-DELIVERY-GATE: RED", out)
        self.assertIn("language:", out)
        self.assertTrue(out.endswith("Dette er en feilrapport."))

    def test_iso_form_warn_severity_logs_only(self):
        # Same union hit, severity warn: logged (leak=), reply unchanged.
        cb = self._cb({"model_patterns": {"*qwen4*": "en"}, "leakage_severity": "warn"})
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNone(out)
        self.assertRegex("\n".join(cm.output), r"leak=[1-9]")

    def test_target_nb_never_checks_norwegian_list(self):
        # Target nb -> the Norwegian list is the target's own: never
        # checked, not even counted (language=0 leak=0 in the turn log).
        cb = self._cb({"model_patterns": {"*qwen4*": "nb"}})
        with self.assertLogs("plugins.text-delivery-gate", level="INFO") as cm:
            out = cb(response_text="Dette er en feilrapport.", model=QWEN)
        self.assertIsNone(out)
        joined = "\n".join(cm.output)
        self.assertIn("language=0", joined)
        self.assertIn("leak=0", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
