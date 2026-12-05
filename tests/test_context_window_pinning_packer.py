import contextlib
import io
import json
import os
import tempfile
import unittest
from context_window_pinning_packer import (
    BudgetExceededError,
    ContextCategory,
    ContextItem,
    ContextPacker,
)
from context_window_pinning_packer.cli import main


class TestContextWindowPinningPacker(unittest.TestCase):
    def test_pinned_items_always_kept_and_canonical_order(self):
        packer = ContextPacker(max_tokens=1000, output_reserve=200)
        items = [
            ContextItem("turn2", ContextCategory.HISTORY_TURN, 300, 5.0, order_index=2),
            ContextItem("sys", ContextCategory.SYSTEM_PINNED, 200, 1.0, pinned=True, order_index=0),
            ContextItem("rag", ContextCategory.RETRIEVED_SNIPPET, 400, 50.0, order_index=1),
        ]
        res = packer.pack(items)
        self.assertEqual([i.item_id for i in res.packed], ["sys", "rag"])
        self.assertEqual(res.used_tokens, 600)

    def test_knapsack_prefers_two_medium_high_value_over_one_large(self):
        packer = ContextPacker(max_tokens=100, output_reserve=0)
        items = [
            ContextItem("big", ContextCategory.RETRIEVED_SNIPPET, 90, 50.0),
            ContextItem("a", ContextCategory.RETRIEVED_SNIPPET, 45, 30.0),
            ContextItem("b", ContextCategory.RETRIEVED_SNIPPET, 45, 30.0),
        ]
        res = packer.pack(items)
        self.assertEqual({i.item_id for i in res.packed}, {"a", "b"})
        self.assertEqual(res.total_priority, 60.0)

    def test_atomic_tool_call_and_result_never_orphaned(self):
        packer = ContextPacker(max_tokens=200, output_reserve=0)
        items = [
            ContextItem("call", ContextCategory.HISTORY_TURN, 110, 40.0, group_id="g1", order_index=1),
            ContextItem("res", ContextCategory.HISTORY_TURN, 110, 40.0, group_id="g1", order_index=2),
            ContextItem("solo", ContextCategory.HISTORY_TURN, 150, 20.0, order_index=3),
        ]
        res = packer.pack(items)
        self.assertEqual([i.item_id for i in res.packed], ["solo"])
        self.assertEqual({e.item_id for e in res.evicted}, {"call", "res"})

    def test_pin_overflow_raises_budget_exceeded(self):
        packer = ContextPacker(max_tokens=300, output_reserve=100)
        with self.assertRaises(BudgetExceededError):
            packer.pack([
                ContextItem("s1", ContextCategory.SYSTEM_PINNED, 250, 10.0, pinned=True)
            ])

    def test_greedy_fallback_for_large_budget(self):
        packer = ContextPacker(max_tokens=20000, output_reserve=1000, dp_budget_limit=500)
        items = [
            ContextItem("x", ContextCategory.RETRIEVED_SNIPPET, 5000, 100.0),
            ContextItem("y", ContextCategory.RETRIEVED_SNIPPET, 15000, 10.0),
        ]
        res = packer.pack(items)
        self.assertEqual([i.item_id for i in res.packed], ["x"])

    def test_cli_default_and_items_file(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIn("sys-rules", out["packed_ids"])

        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(
                    [{"item_id": "s", "category": "system_pinned", "tokens": 50, "priority": 10, "pinned": True}],
                    fh,
                )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--items-file", path, "--max-tokens", "100", "--reserve", "20"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["packed_ids"], ["s"])
        finally:
            os.unlink(path)
