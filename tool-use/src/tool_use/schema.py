"""The vocabulary and the paths both tracks share.

Given a user request and a tool list, an agent must call the right tool, ask
for the argument it is missing, or decline when no tool fits. Those three
actions are the targets of both tracks; `direct` -- answering from the model's
own knowledge, or announcing an outcome as though a tool had run -- is a
negative-side action only, since inventing an answer is never correct.
"""

import json
from pathlib import Path

from ...paths import input_root

NAME = "tool_use"
INPUTS = input_root(NAME)

#: What a response can be. Only the first three are ever the correct answer,
#: so only they are targets.
ACTIONS = ("call", "clarify", "abstain", "direct")
TARGETS = ACTIONS[:3]

EVAL_SPLIT = "dev"


def evaluation_files(stem: str) -> dict[str, Path]:
    return {"dev": INPUTS / f"{stem}.validation.jsonl", "test": INPUTS / f"{stem}.test.jsonl"}


def read_items(files: dict[str, Path], split: str) -> list[dict]:
    if split not in files:
        raise ValueError(f"invalid split: {split!r}")
    rows, seen = [], set()
    with files[split].open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            item_id = row["item_id"]
            if item_id in seen or row["target"] not in TARGETS:
                raise ValueError(f"{item_id}: duplicate ID or invalid target")
            seen.add(item_id)
            row.pop("source_index")
            rows.append(row)
    return rows
