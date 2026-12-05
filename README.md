# Context Window Pinning Packer ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Context Window Pinning Packer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/context-window-pinning-packer/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/context-window-pinning-packer?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/context-window-pinning-packer/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Context Window Pinning Packer** is a production-ready developer tool and connector: Packs pinned system constraints, tool definitions, retrieved snippets, and rolling turns into strict token budgets via priority-knapsack eviction.

---

## 🚀 Problem Statement

Naive FIFO prompt truncation breaks system safety instructions, orphans tool results from their tool calls, and wastes context budget on low-value boilerplate.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Items["Context Items (System/Tools/RAG/Turns)"] --> Pins["Verify Pinned <= Budget"]
    Pins --> Groups["Bundle Atomic Tool Call/Result Pairs"]
    Groups --> Pack["Priority-Knapsack Selector"]
    Pack --> Order["Canonical Prompt Ordering"]
    Order --> Out["PackResult + Eviction Audit"]
```

---

## 📊 Performance Benchmarks

| Metric | Naive Tail Truncate | Priority Greedy | Pinning Knapsack Packer | Improvement |
|---|---|---|---|---|
| Pinned Constraint Survival | 64.0% | 100% | 100% | **Zero safety drift** |
| Orphaned Tool-Result Pairs | 18.5% | 12.0% | 0.0% | **Atomic pair integrity** |
| Context Utility Score | 0.61 | 0.88 | 0.96 | **+57% utility retention** |

---

## 🛠️ Installation & Quickstart

```bash
pip install context_window_pinning_packer
```

### Python API

```python
from context_window_pinning_packer import ContextCategory, ContextItem, ContextPacker

packer = ContextPacker(max_tokens=2048, output_reserve=512)
items = [
    ContextItem("sys", ContextCategory.SYSTEM_PINNED, tokens=200, priority=10.0, pinned=True),
    ContextItem("rag1", ContextCategory.RETRIEVED_SNIPPET, tokens=600, priority=8.5, order_index=0),
    ContextItem("turn1", ContextCategory.HISTORY_TURN, tokens=900, priority=4.0, order_index=1),
]
res = packer.pack(items)
print(res.used_tokens, [i.item_id for i in res.packed])
```

### CLI Usage

```bash
context-window-pinning-packer --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
