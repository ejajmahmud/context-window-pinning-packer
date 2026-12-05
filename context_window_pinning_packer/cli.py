"""CLI for Context Window Pinning Packer."""
import argparse
import json
from typing import List, Optional
from .core import BudgetExceededError, ContextCategory, ContextItem, ContextPacker


def _default_items() -> List[ContextItem]:
    return [
        ContextItem("sys-rules", ContextCategory.SYSTEM_PINNED, 250, 100.0, pinned=True, order_index=0),
        ContextItem("tool-search", ContextCategory.TOOL_DEF, 180, 30.0, pinned=True, order_index=1),
        ContextItem("rag-arch", ContextCategory.RETRIEVED_SNIPPET, 420, 45.0, order_index=2),
        ContextItem("rag-noise", ContextCategory.RETRIEVED_SNIPPET, 600, 12.0, order_index=3),
        ContextItem("tc-call", ContextCategory.HISTORY_TURN, 140, 28.0, order_index=4, group_id="tc1"),
        ContextItem("tc-res", ContextCategory.HISTORY_TURN, 160, 26.0, order_index=5, group_id="tc1"),
        ContextItem("old-turn", ContextCategory.HISTORY_TURN, 500, 10.0, order_index=0),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack pinned constraints, tool defs, RAG snippets, and turns into token budgets"
    )
    parser.add_argument("--items-file", help="Path to JSON list of context items")
    parser.add_argument("--max-tokens", type=int, default=1600, help="Total context window size")
    parser.add_argument("--reserve", type=int, default=256, help="Output token reserve")
    args = parser.parse_args(argv)

    if args.items_file:
        with open(args.items_file, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        items = [
            ContextItem(
                item_id=x["item_id"],
                category=ContextCategory(x["category"]),
                tokens=int(x["tokens"]),
                priority=float(x["priority"]),
                pinned=bool(x.get("pinned", False)),
                order_index=int(x.get("order_index", 0)),
                group_id=x.get("group_id"),
                content=str(x.get("content", "")),
            )
            for x in raw
        ]
    else:
        items = _default_items()

    try:
        packer = ContextPacker(max_tokens=args.max_tokens, output_reserve=args.reserve)
        res = packer.pack(items)
    except (BudgetExceededError, KeyError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "available_budget": res.available_budget,
                "used_tokens": res.used_tokens,
                "utilization": round(res.utilization, 4),
                "total_priority": res.total_priority,
                "packed_ids": [i.item_id for i in res.packed],
                "evicted_ids": [e.item_id for e in res.evicted],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
