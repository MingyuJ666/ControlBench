import importlib
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.dict(sys.modules), patch.dict(os.environ):
    os.environ.pop("STEERING_DATA", None)
    for name, path in {
        "_if": "core",
        "_if.domains": "src",
        "_if.domains.instruction_following": "src/instruction_following",
    }.items():
        package = ModuleType(name)
        package.__path__ = [str(ROOT / path)]
        sys.modules[name] = package
    data = importlib.import_module("_if.domains.instruction_following.data")


class PromptSplitTests(unittest.TestCase):
    def test_shared_disjoint_prompts(self):
        dev = [r["prompt_id"] for r in data.load_prompts("validation")]
        test = [r["prompt_id"] for r in data.load_prompts("test")]
        extraction = {r["prompt_id"] for r in data.load_prompts("extraction")}
        self.assertEqual((len(dev), len(test), len(extraction)), (405, 609, 1014))
        self.assertEqual(len(set(dev + test) | extraction), 2028)
        for task in data.TASKS:
            self.assertEqual([r["prompt_id"] for r in data.eval_items(task)], dev)
            self.assertEqual([r["prompt_id"] for r in data.eval_items(task, "test")], test)

    def test_dev_needs_only_validation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "INPUTS", Path(tmp)):
            prompts = Path(tmp) / "prompts"
            prompts.mkdir()
            (prompts / "validation.jsonl").write_text('{"prompt_id":"a","text":"A"}')
            self.assertEqual(data.eval_items("lowercase")[0]["prompt_id"], "a")
            with self.assertRaises(ValueError):
                data.eval_items("lowercase", "full")


if __name__ == "__main__":
    unittest.main()
