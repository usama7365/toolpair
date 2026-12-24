# toolpair

[![CI](https://github.com/usama7365/toolpair/actions/workflows/ci.yml/badge.svg)](https://github.com/usama7365/toolpair/actions/workflows/ci.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![No dependencies](https://img.shields.io/badge/dependencies-0-brightgreen)
[![MIT](https://img.shields.io/badge/license-MIT-lightgrey)](https://github.com/usama7365/toolpair/blob/main/LICENSE)

**One interrupted tool call, and every later request fails:**

```
messages.16: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_01...
An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'.
messages with role 'tool' must be a response to a preceding message with 'tool_calls'.
```

toolpair repairs the history so the conversation can continue. It supports Anthropic Messages and
OpenAI Chat Completions, in one Python file with no dependencies.

```python
from toolpair import repair

messages, issues = repair(messages)
```

## The problem

Providers reject a history where a tool call and its result are not paired exactly. An agent breaks
that rule easily: the user presses stop, a tool times out, the process restarts, or old messages
are cut to save tokens. The bad history is then saved, so retrying never helps.

[anthropics/claude-code#6836](https://github.com/anthropics/claude-code/issues/6836) counts more than 150 reports in one project alone. See also
[anthropics/claude-code#1894](https://github.com/anthropics/claude-code/issues/1894), [pydantic/pydantic-ai#562](https://github.com/pydantic/pydantic-ai/issues/562) and
[langchain-ai/langchain#29637](https://github.com/langchain-ai/langchain/issues/29637).

## Install

```sh
pipx install git+https://github.com/usama7365/toolpair
```

or run it once without installing:

```sh
uvx --from git+https://github.com/usama7365/toolpair toolpair
```

It needs Python 3.9 or newer and has no dependencies.

To use it as a library, `pip install git+https://github.com/usama7365/toolpair`, or copy
[`src/toolpair.py`](https://github.com/usama7365/toolpair/blob/main/src/toolpair.py) into your project.

## Library

### `repair(messages, format="auto", *, placeholder=..., keep_pending=False)`

Returns `(messages, issues)`. The input is never modified. A valid history comes back as the same
object, so it is cheap to call before every request.

| Found | Done |
| --- | --- |
| `missing-result`: a call that never got a result | an error result is added, so the model knows it was interrupted |
| `misplaced-result`: something was written between call and result | the result moves back to its call |
| `orphan-result`: the call was trimmed away | the result is dropped |
| `duplicate-result`: the same call answered twice | the first one is kept |

Use `keep_pending=True` when saving a history whose last tools are still running.

### `validate(messages)`

Returns the list of issues only. Useful in tests: `assert not validate(history)`.

### `trim(messages, max_tokens, *, count=...)`

Drops the oldest turns until the rest fits, and only ever cuts where a user message starts, so a
tool call is never separated from its result. System messages and the newest turn are always kept.

```python
from toolpair import trim

messages = trim(messages, 100_000, count=my_token_counter)
```

Without `count`, it uses a rough estimate of four characters per token.

## Command line

Inspect or rescue a saved conversation:

```console
$ toolpair history.json
messages[1]: missing-result call_1

$ toolpair --fix history.json > fixed.json
```

The file can be a list of messages or a whole request body with a `messages` key.

## How it is tested

Besides the unit tests, 8,000 randomly damaged histories are repaired and then checked by a separate
implementation of the pairing rules, so the repair code does not grade itself. The tests do not call
the live provider APIs.

## Limits

- OpenAI's Responses API is not supported yet.
- `trim` measures with your `count` function. It does not summarise what it removes.

For JavaScript, see [tool-history-repair](https://github.com/A5omics/tool-history-repair), an
independent project with a similar goal.

## Development

```sh
python -m unittest discover -s tests
```

Bug reports with a small reproducing file are very welcome.

## License

[MIT](https://github.com/usama7365/toolpair/blob/main/LICENSE)
