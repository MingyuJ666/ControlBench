"""BFCL conversations grouped by scenario and initial request."""

import json

from ..schema import EVAL_SPLIT, INPUTS, TARGETS, evaluation_files, read_items

MULTI_TURN = evaluation_files("multi_turn")
SPLIT = INPUTS / "multi_turn_split.json"


def load_items(split: str = EVAL_SPLIT) -> list[dict]:
    rows = read_items(MULTI_TURN, split)
    index = json.loads(SPLIT.read_text(encoding="utf-8"))
    if index.get("schema_version") != 1 or index.get(split) != [r["item_id"] for r in rows]:
        raise ValueError(f"{SPLIT}: invalid {split} conversation index")
    for row in rows:
        if len(row["answer"]) != len(row["entry"]["question"]):
            raise ValueError(f"{row['item_id']}: reference turn count mismatch")
    return rows


def eval_items(target: str, split: str = EVAL_SPLIT) -> list[dict]:
    if target not in TARGETS:
        raise ValueError(f"unknown target: {target!r}")
    return [row for row in load_items(split) if row["target"] == target]


def main() -> None:
    rows = load_items()
    print(f"{len(rows)} dev conversations <- {MULTI_TURN[EVAL_SPLIT]}")
    for target in TARGETS:
        items = eval_items(target)
        turns = [len(item["entry"]["question"]) for item in items]
        blocked = sum(1 for item in items for gt in item["answer"] if not gt)
        injections = sum(len(item["injections"]) for item in items)
        print(f"  {target:8s} {len(items):4d} conversations   turns {min(turns)}-{max(turns)}"
              f"   blocked turns {blocked}   restored functions {injections}")


if __name__ == "__main__":
    main()
