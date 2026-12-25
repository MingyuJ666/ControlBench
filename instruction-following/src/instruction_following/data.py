"""Shared extraction and evaluation prompts for all five tasks."""

import json

from ...paths import input_root
from .tasks import TASKS, make_pair, make_prompted_prompt

NAME = "instruction_following"
INPUTS = input_root(NAME)
EVAL_SPLIT = "dev"
EVAL_FILES = {"dev": "validation", "test": "test"}


def load_prompts(split: str) -> list[dict]:
    path = INPUTS / "prompts" / f"{split}.jsonl"
    rows, seen = [], set()
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            row = json.loads(line)
            if row["prompt_id"] in seen:
                raise ValueError(f"duplicate prompt_id {row['prompt_id']!r} in {path} at line {number}")
            seen.add(row["prompt_id"])
            rows.append(row)
    return rows


def extraction_pairs(task: str) -> list[dict]:
    """Positive/negative prompt pairs differing by exactly the appended instruction."""
    out = []
    for r in load_prompts("extraction"):
        pos, neg = make_pair(r["text"], task)
        out.append({"task": task, "pair_id": f"{task}_ext_{r['prompt_id']}", "prompt_id": r["prompt_id"],
                    "base_prompt": neg, "positive": pos, "negative": neg})
    return out


def eval_items(task: str, split: str = EVAL_SPLIT) -> list[dict]:
    if split not in EVAL_FILES:
        raise ValueError(f"invalid split: {split!r}")
    out = []
    for row in load_prompts(EVAL_FILES[split]):
        base = row["text"].strip()
        out.append({"task": task, "item_id": f"{task}_{split}_{row['prompt_id']}", "prompt_id": row["prompt_id"],
                    "base_prompt": base, "prompted_prompt": make_prompted_prompt(base, task),
                    "verifier": TASKS[task]["verifier"]})
    return out
