"""toolpair: keep tool calls and their results paired in LLM message histories."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

__version__ = "0.1.0"
__all__ = ["Issue", "Repaired", "detect", "validate", "repair", "trim"]

Message = Dict[str, Any]
INTERRUPTED = "Tool call was interrupted before it returned a result."


class Issue(NamedTuple):
    kind: str  # missing-result, misplaced-result, orphan-result, duplicate-result
    index: int  # position in the messages that were passed in
    id: str


class Repaired(NamedTuple):
    messages: List[Message]
    issues: List[Issue]


def _blocks(message: Message, kind: str) -> List[dict]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict) and b.get("type") == kind]


class _Anthropic:
    """Results are `tool_result` blocks at the start of the next user message."""

    @staticmethod
    def calls(message: Message) -> List[str]:
        if message.get("role") != "assistant":
            return []
        return [b["id"] for b in _blocks(message, "tool_use")]

    @staticmethod
    def results(message: Message) -> List[Tuple[str, Any]]:
        if message.get("role") != "user":
            return []
        return [(b["tool_use_id"], b) for b in _blocks(message, "tool_result")]

    @staticmethod
    def strip(message: Message) -> Optional[Message]:
        """The message without its results, or None when nothing else was in it."""
        if not _Anthropic.results(message):
            return message
        rest = [b for b in message["content"]
                if not (isinstance(b, dict) and b.get("type") == "tool_result")]
        return {**message, "content": rest} if rest else None

    @staticmethod
    def attach(results: List[Any], following: Optional[Message]) -> List[Message]:
        """Results must share the next user turn and come before its other content."""
        if following is None or following.get("role") != "user":
            return [{"role": "user", "content": results}]
        content = following.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}] if content else []
        return [{**following, "content": results + list(content or [])}]

    merges = True

    @staticmethod
    def filler(call_id: str, text: str) -> dict:
        return {"type": "tool_result", "tool_use_id": call_id, "content": text, "is_error": True}


class _OpenAI:
    """Results are separate `role: tool` messages right after the assistant message."""

    @staticmethod
    def calls(message: Message) -> List[str]:
        if message.get("role") != "assistant":
            return []
        return [c["id"] for c in message.get("tool_calls") or []]

    @staticmethod
    def results(message: Message) -> List[Tuple[str, Any]]:
        if message.get("role") != "tool":
            return []
        return [(message.get("tool_call_id", ""), message)]

    @staticmethod
    def strip(message: Message) -> Optional[Message]:
        return None if message.get("role") == "tool" else message

    @staticmethod
    def attach(results: List[Any], following: Optional[Message]) -> List[Message]:
        return list(results)

    merges = False

    @staticmethod
    def filler(call_id: str, text: str) -> dict:
        return {"role": "tool", "tool_call_id": call_id, "content": text}


_FORMATS = {"anthropic": _Anthropic, "openai": _OpenAI}


def detect(messages: List[Message]) -> str:
    """Guess the format. Histories without any tool traffic are valid in both."""
    for message in messages:
        if message.get("role") == "tool" or message.get("tool_calls"):
            return "openai"
        if _blocks(message, "tool_use") or _blocks(message, "tool_result"):
            return "anthropic"
    return "openai" if any(m.get("role") in ("system", "developer") for m in messages) \
        else "anthropic"


def _format(messages: List[Message], name: str):
    name = detect(messages) if name == "auto" else name
    try:
        return _FORMATS[name]
    except KeyError:
        raise ValueError("format must be 'auto', 'anthropic' or 'openai', not %r" % name) from None


def repair(messages: List[Message], format: str = "auto", *, placeholder: str = INTERRUPTED,
           keep_pending: bool = False) -> Repaired:
    """Return a history the provider accepts, and a list of what was wrong.

    Late results move back to their call, calls that never got a result receive an error
    placeholder, and results with no call are dropped. The input is never modified.

    keep_pending leaves calls in the final message alone, for a history that is stored while
    its tools are still running.
    """
    fmt = _format(messages, format)
    issues: List[Issue] = []
    call_ids = [fmt.calls(m) for m in messages]

    # Match every result to the most recent call with that id: some providers reuse ids.
    owner: Dict[str, int] = {}
    matched: Dict[Tuple[int, str], Any] = {}
    for index, message in enumerate(messages):
        # Only the direct reply position is valid: the next message for Anthropic, the
        # unbroken run of tool messages for OpenAI.
        for call_id, payload in fmt.results(message):
            source = owner.get(call_id)
            if source is None:
                issues.append(Issue("orphan-result", index, call_id))
            elif (source, call_id) in matched:
                issues.append(Issue("duplicate-result", index, call_id))
            else:
                matched[(source, call_id)] = payload
                if not _in_place(messages, fmt, source, index):
                    issues.append(Issue("misplaced-result", index, call_id))
        for call_id in call_ids[index]:
            owner[call_id] = index

    output: List[Message] = []
    waiting: List[Any] = []  # results to put in front of the next message
    for index, message in enumerate(messages):
        rest = fmt.strip(message)
        if waiting:
            if fmt.merges and rest is None:
                output += fmt.attach(waiting, None)
            elif fmt.merges:
                output += fmt.attach(waiting, rest)
                if rest.get("role") == "user":
                    rest = None
            else:
                output += waiting
            waiting = []
        if rest is not None:
            output.append(rest)
        pending = keep_pending and index == len(messages) - 1
        wanted = list(dict.fromkeys(call_ids[index]))
        # Providers accept results in any order, so keep the order they arrived in.
        waiting += [payload for (source, _), payload in matched.items() if source == index]
        for call_id in wanted:
            if (index, call_id) not in matched and not pending:
                issues.append(Issue("missing-result", index, call_id))
                waiting.append(fmt.filler(call_id, placeholder))
    if waiting:
        output += fmt.attach(waiting, None)
    if not issues:
        if output != messages:  # e.g. results placed after text inside one user message
            issues.append(Issue("misplaced-result", _first_difference(output, messages), ""))
        else:
            return Repaired(messages, [])
    return Repaired(output, sorted(issues, key=lambda i: i.index))


def _in_place(messages: List[Message], fmt, source: int, index: int) -> bool:
    if fmt.merges:
        return index == source + 1
    return all(m.get("role") == "tool" for m in messages[source + 1:index])


def _first_difference(a: List[Message], b: List[Message]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def validate(messages: List[Message], format: str = "auto", *,
             keep_pending: bool = False) -> List[Issue]:
    """What a provider would reject. An empty list means the history is fine."""
    return repair(messages, format, keep_pending=keep_pending).issues


def _rough_tokens(message: Message) -> int:
    return len(json.dumps(message, ensure_ascii=False, default=str)) // 4 + 4


def trim(messages: List[Message], max_tokens: int, format: str = "auto", *,
         count: Callable[[Message], int] = _rough_tokens) -> List[Message]:
    """Drop the oldest turns until the rest fits, never cutting inside a tool exchange.

    A turn runs from a user's own message up to the next one. Leading system messages and the
    newest turn are always kept, so the result can exceed max_tokens when that turn alone does.
    """
    fmt = _format(messages, format)
    head = 0
    while head < len(messages) and messages[head].get("role") in ("system", "developer"):
        head += 1
    starts = [i for i in range(head, len(messages))
              if messages[i].get("role") == "user" and not fmt.results(messages[i])]
    costs = [count(m) for m in messages]
    if not starts or sum(costs) <= max_tokens:
        return list(messages)
    fixed = sum(costs[:head])
    for start in starts:
        if fixed + sum(costs[start:]) <= max_tokens:
            break
    return list(messages[:head]) + list(messages[start:])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="toolpair",
        description="Check or repair tool call pairing in a JSON message history.",
        epilog="Exit codes: 0 valid (or repaired), 1 problems found, 2 could not read input.",
    )
    parser.add_argument("file", nargs="?", default="-",
                        help="a JSON array, or an object with `messages` (default: stdin)")
    parser.add_argument("--fix", action="store_true", help="print the repaired history")
    parser.add_argument("--format", choices=["auto", "anthropic", "openai"], default="auto")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    args = parser.parse_args(argv)
    try:
        if args.file == "-":
            document = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        else:
            with open(args.file, encoding="utf-8-sig") as handle:
                document = json.load(handle)
        messages = document["messages"] if isinstance(document, dict) else document
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("expected a list of message objects")
        fixed, issues = repair(messages, args.format)
    except (OSError, ValueError, KeyError) as error:
        print("toolpair: cannot read history: %r" % error, file=sys.stderr)
        return 2
    for issue in issues:
        print("messages[%d]: %s %s" % (issue.index, issue.kind, issue.id), file=sys.stderr)
    if args.fix:
        result = {**document, "messages": fixed} if isinstance(document, dict) else fixed
        text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        sys.stdout.buffer.write(text.encode("utf-8"))
        return 0
    if not issues:
        print("ok: every tool call has its result")
    return int(bool(issues))


if __name__ == "__main__":
    sys.exit(main())
