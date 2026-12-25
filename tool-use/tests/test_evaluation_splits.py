"""CPU-only checks of the actual data loaders; no model dependencies required."""

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

# Import the data modules directly, bypassing package initializers that load
# model runtimes. These namespace packages point to the production source files.
for name, directory in {
    "_split_check": ROOT / "core",
    "_split_check.domains": ROOT / "src",
    "_split_check.domains.tool_use": ROOT / "src/tool_use",
    "_split_check.domains.tool_use.single_turn": ROOT / "src/tool_use/single_turn",
    "_split_check.domains.tool_use.multi_turn": ROOT / "src/tool_use/multi_turn",
}.items():
    package = ModuleType(name)
    package.__path__ = [str(directory)]
    sys.modules[name] = package

with patch.dict(os.environ):
    os.environ.pop("STEERING_DATA", None)
    single = importlib.import_module("_split_check.domains.tool_use.single_turn.items")
    multi = importlib.import_module("_split_check.domains.tool_use.multi_turn.items")
    splits = importlib.import_module("_split_check.domains.tool_use.multi_turn.splits")


class EvaluationSplitTests(unittest.TestCase):
    def test_dev_is_default_and_independent(self):
        for module, files in [(single, single.EVAL), (multi, multi.MULTI_TURN)]:
            with patch.dict(files, test=ROOT / "missing.jsonl"):
                self.assertEqual(module.eval_items("call"), module.eval_items("call", "dev"))
            with self.assertRaises(ValueError):
                module.eval_items("call", "full")
            with self.assertRaises(ValueError):
                module.eval_items("unknown")

    def test_counts_and_disjointness(self):
        for module, counts in [(single, [(607, 619), (436, 437), (506, 504)]), (multi, [(100, 100)] * 3)]:
            dev, test = [], []
            for target, expected in zip(("call", "clarify", "abstain"), counts):
                left = module.eval_items(target)
                right = module.eval_items(target, "test")
                self.assertEqual((len(left), len(right)), expected)
                dev.extend(left)
                test.extend(right)
            self.assertEqual(len({r["item_id"] for r in dev + test}), len(dev) + len(test))
            self.assertTrue(all("source_index" not in r for r in dev + test))
            if module is single:
                self.assertFalse({r["lineage"] for r in dev} & {r["lineage"] for r in test})
                self.assertTrue(all(r["split"] == "dev" for r in dev))
                self.assertTrue(all(r["split"] == "test" for r in test))

    def test_mislabelled_files(self):
        for module, files in [(single, single.EVAL), (multi, multi.MULTI_TURN)]:
            with patch.dict(files, dev=files["test"]), self.assertRaises(ValueError):
                module.load_items()

    def test_rebuild_scenario_index(self):
        saved = json.loads(multi.SPLIT.read_text())
        self.assertEqual(splits.rebuild_split(multi.SPLIT.parent), saved)
        dev, test = set(saved["dev"]), set(saved["test"])
        rows = multi.load_items() + multi.load_items("test")
        for group in splits.scenario_groups(rows):
            self.assertFalse(dev.intersection(group) and test.intersection(group))

    def test_corrupt_index(self):
        saved = json.loads(multi.SPLIT.read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi_turn_split.json"
            for ids in (saved["dev"][:-1], saved["dev"] * 2, saved["test"]):
                path.write_text(json.dumps({**saved, "dev": ids}))
                with patch.object(multi, "SPLIT", path), self.assertRaises(ValueError):
                    multi.eval_items("call")


if __name__ == "__main__":
    unittest.main()
