import copy
import json
import os
import random
import subprocess
import sys
import unittest

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)
from toolpair import detect, repair, trim, validate


def use(*ids):
    return {"role": "assistant", "content": [
        {"type": "tool_use", "id": i, "name": "t", "input": {}} for i in ids]}


def res(*ids, text=None):
    content = [{"type": "tool_result", "tool_use_id": i, "content": "r" + i} for i in ids]
    return {"role": "user", "content": content + ([{"type": "text", "text": text}] if text else [])}


def calls(*ids):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "t", "arguments": "{}"}} for i in ids]}


def tool(i):
    return {"role": "tool", "tool_call_id": i, "content": "r" + i}


def user(text="hi"):
    return {"role": "user", "content": text}


def say(text="ok"):
    return {"role": "assistant", "content": text}


def accepts(messages, fmt):
    """An independent model of the provider rule, so repair is not graded by its own code."""
    i = 0
    while i < len(messages):
        m = messages[i]
        if fmt == "anthropic":
            content = m["content"] if isinstance(m["content"], list) else []
            got = [b["tool_use_id"] for b in content if b["type"] == "tool_result"]
            previous = messages[i - 1] if i else {"role": "", "content": ""}
            want = [b["id"] for b in previous["content"] if b["type"] == "tool_use"] \
                if isinstance(previous["content"], list) else []
            if sorted(got) != sorted(set(want)):
                return False
            types = [b["type"] == "tool_result" for b in content]
            if types != sorted(types, reverse=True):
                return False
        else:
            want = {c["id"] for c in m.get("tool_calls") or []}
            if m["role"] == "tool":
                return False
            while i + 1 < len(messages) and messages[i + 1]["role"] == "tool":
                if messages[i + 1]["tool_call_id"] not in want:
                    return False
                want.discard(messages[i + 1]["tool_call_id"])
                i += 1
            if want:
                return False
        i += 1
    if fmt == "anthropic" and messages and isinstance(messages[-1]["content"], list):
        return not any(b["type"] == "tool_use" for b in messages[-1]["content"])
    return True


class Anthropic(unittest.TestCase):
    def kinds(self, messages):
        fixed, issues = repair(messages, "anthropic")
        self.assertTrue(accepts(fixed, "anthropic"), fixed)
        return [i.kind for i in issues], fixed

    def test_valid_history_is_returned_untouched(self):
        history = [user(), use("a", "b"), res("a", "b", text="next"), say()]
        self.assertIs(repair(history).messages, history)

    def test_interrupted_call(self):
        kinds, fixed = self.kinds([user(), use("a"), user("stop")])
        self.assertEqual(kinds, ["missing-result"])
        self.assertEqual(len(fixed), 3)
        self.assertTrue(fixed[2]["content"][0]["is_error"])
        self.assertEqual(fixed[2]["content"][1], {"type": "text", "text": "stop"})

    def test_call_at_the_end(self):
        history = [user(), use("a")]
        self.assertEqual(self.kinds(history)[0], ["missing-result"])
        self.assertEqual(validate(history, keep_pending=True), [])

    def test_orphan(self):
        kinds, fixed = self.kinds([res("a"), say()])
        self.assertEqual((kinds, fixed), (["orphan-result"], [say()]))

    def test_late_result_moves_back(self):
        kinds, fixed = self.kinds([user(), use("a", "b"), res("a"), say(), res("b")])
        self.assertEqual(kinds, ["misplaced-result"])
        self.assertEqual([b["content"] for b in fixed[2]["content"]], ["ra", "rb"])

    def test_text_before_result(self):
        swapped = {"role": "user", "content": res("a", text="t")["content"][::-1]}
        self.assertEqual(self.kinds([user(), use("a"), swapped])[0], ["misplaced-result"])

    def test_reused_ids(self):
        history = [user(), use("a"), res("a"), use("a"), res("a")]
        self.assertEqual(validate(history), [])

    def test_duplicate(self):
        self.assertEqual(self.kinds([user(), use("a"), res("a", "a")])[0], ["duplicate-result"])


class OpenAI(unittest.TestCase):
    def kinds(self, messages):
        fixed, issues = repair(messages, "openai")
        self.assertTrue(accepts(fixed, "openai"), fixed)
        return [i.kind for i in issues], fixed

    def test_valid(self):
        history = [user(), calls("a", "b"), tool("b"), tool("a"), say()]
        self.assertEqual(validate(history), [])

    def test_missing_one_of_two(self):
        kinds, fixed = self.kinds([user(), calls("a", "b"), tool("a"), user()])
        self.assertEqual(kinds, ["missing-result"])
        self.assertEqual(fixed[3]["tool_call_id"], "b")

    def test_interleaved_notice(self):
        kinds, _ = self.kinds([user(), calls("a", "b"), tool("a"), user("notice"), tool("b")])
        self.assertEqual(kinds, ["misplaced-result"])

    def test_orphan(self):
        self.assertEqual(self.kinds([tool("a"), user()])[0], ["orphan-result"])


class Everything(unittest.TestCase):
    def test_detect(self):
        self.assertEqual(detect([user(), calls("a")]), "openai")
        self.assertEqual(detect([user(), use("a")]), "anthropic")
        with self.assertRaises(ValueError):
            repair([], "nope")

    def test_random_damage_is_always_repaired(self):
        rng = random.Random(7)
        for fmt, call, result in (("anthropic", use, res), ("openai", calls, tool)):
            for _ in range(4000):
                parts = [user(), say(), call("a"), call("b", "c"), result("a"), result("b"),
                         result("c")]
                history = [copy.deepcopy(rng.choice(parts)) for _ in range(rng.randint(0, 9))]
                before = copy.deepcopy(history)
                fixed, issues = repair(history, fmt)
                self.assertEqual(history, before)
                self.assertTrue(accepts(fixed, fmt), (history, fixed))
                self.assertEqual(not issues, accepts(history, fmt), history)
                self.assertEqual(repair(fixed, fmt).issues, [])

    def test_trim_keeps_exchanges_whole(self):
        turn = [user(), calls("a"), tool("a"), say()]
        history = [{"role": "system", "content": "s"}] + turn * 5
        for limit in range(0, 25):
            kept = trim(history, limit, count=lambda m: 1)
            self.assertEqual(kept[0]["role"], "system")
            self.assertEqual(kept[1], user())
            self.assertEqual(validate(kept), [])
            self.assertLessEqual(len(kept), max(limit, 5))
        self.assertEqual(len(trim(history, 12, count=lambda m: 1)), 9)

    def test_cli(self):
        def run(*args, data):
            return subprocess.run([sys.executable, os.path.join(SRC, "toolpair.py"), *args],
                                  input=json.dumps(data).encode(), capture_output=True)
        broken = {"model": "m", "messages": [user("سلام"), use("a")]}
        self.assertEqual(run(data=broken).returncode, 1)
        fixed = run("--fix", data=broken)
        self.assertEqual(fixed.returncode, 0)
        document = json.loads(fixed.stdout.decode("utf-8"))
        self.assertEqual((document["model"], validate(document["messages"])), ("m", []))
        self.assertEqual(run(data="nope").returncode, 2)


if __name__ == "__main__":
    unittest.main()
