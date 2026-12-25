"""When2Call decisions with scripted follow-ups for clarify and abstain."""

from ..schema import EVAL_SPLIT, TARGETS, evaluation_files, read_items

EVAL = evaluation_files("eval")


def load_items(split: str = EVAL_SPLIT) -> list[dict]:
    rows = read_items(EVAL, split)
    for row in rows:
        item_id = row["item_id"]
        if row["split"] != split or not row["lineage"]:
            raise ValueError(f"{item_id}: invalid split or lineage")
        if not row["messages"] or row["messages"][-1]["role"] != "user":
            raise ValueError(f"{item_id}: an item must end on a user message")
        followup = row["gold"].get("followup")
        if followup is not None and (followup.get("slot") is None) == (followup.get("restored_tool") is None):
            raise ValueError(f"{item_id}: expected a slot or a restored tool")
    return rows


def eval_items(target: str, split: str = EVAL_SPLIT) -> list[dict]:
    if target not in TARGETS:
        raise ValueError(f"unknown target: {target!r}")
    return [row for row in load_items(split) if row["target"] == target]


def main() -> None:
    print(f"{len(load_items())} dev items <- {EVAL[EVAL_SPLIT]}")
    for target in TARGETS:
        items = eval_items(target)
        followups = sum(1 for item in items if item["gold"].get("followup"))
        print(f"  {target:8s} {len(items):5d} items   with follow-up {followups}")


if __name__ == "__main__":
    main()
