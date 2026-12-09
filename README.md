![text-delivery-gate](assets/banner.png)

# text-delivery-gate

Keeps your agent's replies in your language: set `target_language` and stray foreign scripts get flagged.

A deterministic delivery gate for Hermes Agent. It runs mechanical checks - no model calls, no network - on every final reply and on file-writing tool calls: it flags, blocks or rewrites, depending on settings.

## What it does

- **Language markers**: per-language word and character lists are denied for configured model patterns (default `{}` - no model-keyed rule; e.g. `{"*qwen4*": "norwegian"}` denies the built-in Norwegian list for qwen4 models). On a reply, a hit is a RED finding; when a target language is set, hits from non-target lists are weighted by `leakage_severity` (default `warn`: logged, reply unchanged; `red`: banner).
- **Foreign-script layer** (`target_language`): characters from scripts that do not belong to the target (CJK, Cyrillic, Greek, ...) are RED, reported with line number and U+codepoint. Latin letters outside the target alphabet are WARN: counted in the turn log, never blocking.
- **Non-ASCII / mojibake**: suspicious Unicode ranges (CJK, Cyrillic, replacement char, zero-width/bidi controls, private use). Western European punctuation and accents are allowed.
- **Secrets**: built-in regex shapes (provider key prefixes, Bearer headers, PEM private-key blocks, secret-shaped `key=value` assignments) plus optional user patterns. Detected secrets are never re-delivered (`secret_action: replace` by default).
- **File gate**: the same three checkers run on `write_file` / `patch` content and `terminal` commands; detection blocks the call.
- **Fail-open**: every checker runs in its own try/except. Plugin errors are caught and logged, and the text or call passes through unchanged.

## What it does NOT do

- It is not a semantic judge. It matches characters, word lists and regexes; it does not understand meaning and never calls a model.
- It does not see content generated at runtime by scripts (see Known limitations).
- Fail-open is a hard rule, not an oversight: a crashing plugin passes text through. This is a quality backstop, not a security boundary.

## Hooks registered

- `transform_llm_output` - gates the final reply text.
- `pre_tool_call` - gates `write_file` / `patch` content and `terminal` commands.

The plugin registers no tools, makes no network calls and runs no model.

## Install

Requires Hermes >= 0.21.4.

Repository: https://github.com/MORTEN-BUUR/text-delivery-gate

From a Git URL or `owner/repo` shorthand:

```bash
hermes plugins install MORTEN-BUUR/text-delivery-gate
```

From a local clone (manual copy; the plugin needs `plugin.yaml` and `__init__.py`):

```bash
mkdir -p ~/.hermes/plugins/text-delivery-gate
cp plugin.yaml __init__.py ~/.hermes/plugins/text-delivery-gate/
```

Then enable the plugin. A reload is `disable` followed by `enable` - no gateway restart needed:

```bash
hermes plugins enable text-delivery-gate
# reload:
hermes plugins disable text-delivery-gate
hermes plugins enable text-delivery-gate
```

Verify:

```bash
hermes plugins list
hermes plugins doctor
```

Configure with `hermes plugins config text-delivery-gate` (interactive editor for the manifest's `config_schema`) or via Settings -> Plugins -> text-delivery-gate in the desktop app.

From a clone you can run the test suite:

```bash
python3 -m unittest discover -s tests
```

## Minimal config

Set a target language:

```yaml
target_language: en
```

Every reply now gets the foreign-script layer for English: foreign scripts are RED with line + U+codepoint, Latin letters outside the English alphabet are WARN (log-only). Everything else stays at defaults.

Per-model rules override the global target for the matching model (first match wins):

```yaml
model_patterns:
  "*qwen4*": en
```

The older denied-language form (`"*qwen4*": "norwegian"` - the value names a marker list whose words are denied) still works and logs a one-time deprecation WARNING per pattern/value per process.

## Full config reference

Every key from `plugin.yaml`, with its default:

| Key | Default | Meaning |
| --- | --- | --- |
| `hold_stream` | `true` | Hold the reply until gated: the user never sees ungated text (typing indicator until checks pass; interim commentary is dropped). `false` = text streams normally and a red gate prepends a banner; not recommended. |
| `model_patterns` | `{}` | Glob -> language rule per responding model. Default `{}` = no model-keyed rules; add e.g. `{"*qwen4*": "norwegian"}`. Target-language form (preferred): the value is an ISO code naming the model's target; the reply gate runs the script layer for that model. Denied-language form (deprecated, still works): the value names a marker list denied in that model's output. |
| `target_language` | `""` | ISO code enabling the foreign-script layer on the reply gate: foreign scripts = RED (line + U+codepoint); Latin letters outside the target alphabet = WARN (log-only, never blocks). Unknown code = one WARNING + layer off (fail-open). Empty = off. When a target is set, every word list whose mapped language is not the target is checked, weighted by `leakage_severity`. The file gate never runs this layer. |
| `leakage_severity` | `warn` | Applies only when a target language is set: every word list whose mapped language is not the target is checked, and its hits are `warn` = log-only (`leak=` count in the turn log, reply never blocked) or `red` = RED banner (`banner_action` applies). No target set: the word-list layer keeps its RED behaviour. Unrecognised value = one WARNING, behaves as `warn`. |
| `language_markers` | built-in Norwegian list | Per-language marker lists. Case-insensitive word-boundary matches; single characters (æ ø å) match anywhere. Keep lists tight: every English-looking word is a false-positive risk. |
| `secret_patterns` | `[]` | Extra case-insensitive Python regexes appended to the built-in secret shapes. |
| `secret_allowlist` | `[]` | Substrings that suppress secret findings on matching lines (documentation examples, placeholders). |
| `file_gate_enabled` | `true` | Run the checkers on file-writing tool calls; detection blocks the call. |
| `file_gate_tools` | `["write_file", "patch", "terminal"]` | Tool names the file gate inspects. |
| `language_check_on_files` | `false` | When `true`, every language configured in `model_patterns` is enforced on `write_file`/`patch` content and terminal commands (the payload carries no model field; terminal quoted strings and grep patterns are a false-positive risk). The reply gate's language check is unaffected. |
| `file_gate_path_rules` | `[]` | Per-checker path skips for the file gate; see Path rules below. |
| `project_roots` | `["~/projects"]` | Roots the path rules are measured against; expanduser + realpath at use time, first containing root wins. Targets outside every root get all checks. |
| `banner_action` | `banner` | `banner` = prepend a red gate report and keep the text; `replace` = deliver only the gate report. |
| `secret_action` | `replace` | `replace` = never re-deliver a detected secret (deliver only the report); `banner` = keep text with a warning banner. |

### Path rules

Each rule is `{paths: [...], skip: [...]}` where `skip` names checkers (`language`, `non_ascii`, `secrets`). Patterns are matched against the write target's path **relative to the configured project root** (`project_roots`) that contains it - never by substring containment anywhere on disk. A pattern ending in `/` is a root-anchored prefix match; any other pattern is fnmatched against the root-relative path. The target is realpath-resolved first, so `tests/../../.env` is judged by where it actually points. Write targets outside every root, an empty `project_roots` list, or no target path at all: all checks apply. The default is `[]` - no skips ship; add rules for your own layout only if you understand the root-relative semantics.

## Fenced code blocks

Closed ``` regions in a reply are exempt from the word-list marker scan only: quoting a marker list in a config example must not trip the gate. The secret and non-ASCII checkers scan fenced content, and the file gate has no exemption (the marker exemption is reply-gate only). An unclosed fence exempts nothing - the rest of the text is treated as outside every fence.

## Privacy

- Every gated turn logs the model field and the hit count per checker, including zero counts (`language=`, `non_ascii=`, `secrets=`, `script=`, `warn=`, `leak=`). File-gate calls log the tool, the target path and skipped checkers.
- Matched text is never logged - only counts and checker names.
- The plugin makes no network calls and runs no model; every check is local character-range, word-list or regex matching.

## Known limitations

- **Runtime script output is not seen.** The gate inspects final reply text and file-writing tool arguments. Content a script produces while running - command stdout, files written by tools outside `file_gate_tools` - never passes the hooks and is not checked.
- **Registration is snapshotted at session start.** `hold_stream` and the hook chain are fixed when a session registers the plugin. Syncing or reloading a new plugin version applies to new sessions only; a long-lived session keeps running the version it registered with.
- **Reply ordering with fish-audio in voice sessions.** fish-audio also registers `transform_llm_output`. The Hermes transform chain takes the first non-empty result and stops, and hooks fire in registration order - so in a voice session where both plugins are active, the final text depends on plugin load order, and the two transforms are not guaranteed to both apply.
- **Not a sandbox.** Deliberate workarounds are out of scope; a generated-content bypass was observed during testing.
- **Quoted fences.** A reply that quotes a diff or Markdown containing its own ``` lines can confuse fence detection, so fenced markers may be flagged.

## License

MIT, see LICENSE

## Issues

https://github.com/MORTEN-BUUR/text-delivery-gate/issues
