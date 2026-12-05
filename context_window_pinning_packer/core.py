"""Core context window pinning packer with atomic grouping and knapsack eviction."""
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple


class BudgetExceededError(ValueError):
    """Raised when pinned items plus output reserve exceed max_tokens."""


class ContextCategory(str, Enum):
    SYSTEM_PINNED = "system_pinned"
    TOOL_DEF = "tool_def"
    RETRIEVED_SNIPPET = "retrieved_snippet"
    HISTORY_TURN = "history_turn"


_CATEGORY_ORDER: Dict[ContextCategory, int] = {
    ContextCategory.SYSTEM_PINNED: 0,
    ContextCategory.TOOL_DEF: 1,
    ContextCategory.RETRIEVED_SNIPPET: 2,
    ContextCategory.HISTORY_TURN: 3,
}


@dataclass
class ContextItem:
    """Single candidate block competing for context window budget."""

    item_id: str
    category: ContextCategory
    tokens: int
    priority: float
    pinned: bool = False
    order_index: int = 0
    group_id: Optional[str] = None
    content: str = ""


@dataclass
class EvictedItem:
    """Audit record for an item dropped during packing."""

    item_id: str
    category: ContextCategory
    tokens: int
    reason: str


@dataclass
class PackResult:
    """Outcome of context packing."""

    max_tokens: int
    available_budget: int
    used_tokens: int
    packed: List[ContextItem]
    evicted: List[EvictedItem]
    total_priority: float

    @property
    def utilization(self) -> float:
        return (self.used_tokens / self.available_budget) if self.available_budget else 0.0


@dataclass
class _CandidateUnit:
    unit_id: str
    items: List[ContextItem]
    tokens: int
    priority: float
    pinned: bool
    min_order: int


class ContextPacker:
    """Packs pinned constraints and optional context units via knapsack optimization."""

    def __init__(
        self,
        max_tokens: int = 4096,
        output_reserve: int = 512,
        dp_budget_limit: int = 8192,
    ) -> None:
        if max_tokens <= 0:
            raise BudgetExceededError("max_tokens must be positive")
        if output_reserve < 0 or output_reserve >= max_tokens:
            raise BudgetExceededError("output_reserve must be in [0, max_tokens)")
        self.max_tokens = max_tokens
        self.output_reserve = output_reserve
        self.dp_budget_limit = dp_budget_limit

    @property
    def available_budget(self) -> int:
        return self.max_tokens - self.output_reserve

    def _build_units(self, items: Sequence[ContextItem]) -> List[_CandidateUnit]:
        groups: Dict[str, List[ContextItem]] = {}
        singles: List[ContextItem] = []
        for it in items:
            if it.tokens < 0:
                raise BudgetExceededError(f"Item {it.item_id!r} has negative tokens")
            if it.group_id:
                groups.setdefault(it.group_id, []).append(it)
            else:
                singles.append(it)

        units: List[_CandidateUnit] = []
        for it in singles:
            units.append(
                _CandidateUnit(
                    unit_id=it.item_id,
                    items=[it],
                    tokens=it.tokens,
                    priority=it.priority,
                    pinned=it.pinned,
                    min_order=it.order_index,
                )
            )
        for gid, grp in sorted(groups.items()):
            units.append(
                _CandidateUnit(
                    unit_id=f"group:{gid}",
                    items=list(grp),
                    tokens=sum(x.tokens for x in grp),
                    priority=sum(x.priority for x in grp),
                    pinned=any(x.pinned for x in grp),
                    min_order=min(x.order_index for x in grp),
                )
            )
        return units

    def _select_knapsack_dp(
        self,
        units: Sequence[_CandidateUnit],
        capacity: int,
    ) -> Set[int]:
        n = len(units)
        # 1D DP with parent reconstruction table
        dp = [0.0] * (capacity + 1)
        keep = [[False] * (capacity + 1) for _ in range(n)]
        for i, u in enumerate(units):
            w = u.tokens
            v = u.priority
            if w > capacity:
                continue
            for c in range(capacity, w - 1, -1):
                cand = dp[c - w] + v
                if cand > dp[c] + 1e-9:
                    dp[c] = cand
                    keep[i][c] = True

        chosen: set = set()
        rem = capacity
        for i in range(n - 1, -1, -1):
            if keep[i][rem]:
                chosen.add(i)
                rem -= units[i].tokens
        return chosen

    def _select_greedy(
        self,
        units: Sequence[_CandidateUnit],
        capacity: int,
    ) -> Set[int]:
        ranked = sorted(
            enumerate(units),
            key=lambda iu: (
                iu[1].priority / max(1, iu[1].tokens),
                iu[1].priority,
                iu[1].min_order,
            ),
            reverse=True,
        )
        chosen: set = set()
        used = 0
        for idx, u in ranked:
            if used + u.tokens <= capacity:
                chosen.add(idx)
                used += u.tokens
        return chosen

    def pack(self, items: Sequence[ContextItem]) -> PackResult:
        """Select optimal context items within available_budget and sort canonically."""
        budget = self.available_budget
        units = self._build_units(items)

        pinned_units = [u for u in units if u.pinned]
        optional_units = [u for u in units if not u.pinned]

        pinned_tokens = sum(u.tokens for u in pinned_units)
        if pinned_tokens > budget:
            raise BudgetExceededError(
                f"Pinned items require {pinned_tokens} tokens, exceeding available budget {budget}"
            )

        remaining = budget - pinned_tokens
        evicted: List[EvictedItem] = []

        feasible_opt: List[_CandidateUnit] = []
        for u in optional_units:
            if u.tokens > remaining:
                for it in u.items:
                    evicted.append(
                        EvictedItem(it.item_id, it.category, it.tokens, "exceeds_remaining_budget")
                    )
            else:
                feasible_opt.append(u)

        if feasible_opt and remaining > 0:
            if remaining <= self.dp_budget_limit:
                chosen_indices = self._select_knapsack_dp(feasible_opt, remaining)
            else:
                chosen_indices = self._select_greedy(feasible_opt, remaining)
        else:
            chosen_indices = set()

        packed_items: List[ContextItem] = []
        for u in pinned_units:
            packed_items.extend(u.items)

        for idx, u in enumerate(feasible_opt):
            if idx in chosen_indices:
                packed_items.extend(u.items)
            else:
                for it in u.items:
                    evicted.append(
                        EvictedItem(it.item_id, it.category, it.tokens, "lower_priority_knapsack")
                    )

        packed_items.sort(key=lambda it: (_CATEGORY_ORDER[it.category], it.order_index, it.item_id))
        used = sum(it.tokens for it in packed_items)
        total_prio = sum(it.priority for it in packed_items)

        return PackResult(
            max_tokens=self.max_tokens,
            available_budget=budget,
            used_tokens=used,
            packed=packed_items,
            evicted=evicted,
            total_priority=round(total_prio, 4),
        )
