import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import eval_screenspot_pro as evaluator
from screenspot_instructions import get_instruction


class InstructionVariantTests(unittest.TestCase):
    def test_mixed_english_run_uses_each_annotation_and_grounding_method(self):
        sample = {
            "id": "sample", "platform": "desktop", "application": "editor",
            "ui_type": "icon", "img_filename": "window.png", "img_size": [100, 100],
            "bbox": [10, 10, 20, 20],
            "instruction": "close", "action": "click close", "decription": "a cross",
            "negative_instruction": "save", "negative_action": "click save",
            "negative_description": "a floppy disk",
        }
        model = Mock()
        model.ground_only_positive.return_value = {
            "result": "positive", "point": [0.15, 0.15], "raw_response": "click",
        }
        model.ground_allow_negative.return_value = {
            "result": "negative", "point": None, "raw_response": "absent",
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "desktop.json").write_text(json.dumps([sample]))
            report = folder / "report.json"
            args = SimpleNamespace(
                task="desktop", inst_style="all", gt_type="all", language="en",
                screenspot_test=tmp, screenspot_imgs=tmp, log_path=str(report),
            )
            with patch.object(evaluator, "build_model", return_value=model):
                evaluator.main(args)
            results = json.loads(report.read_text())

        self.assertEqual(
            [call.kwargs["instruction"] for call in model.ground_only_positive.call_args_list],
            ["close", "click close", "a cross"],
        )
        self.assertEqual(
            [call.kwargs["instruction"] for call in model.ground_allow_negative.call_args_list],
            ["save", "click save", "a floppy disk"],
        )
        self.assertEqual(results["metrics"]["overall"]["num_correct_action"], 6)

    def test_positive_description_accepts_corrected_spelling(self):
        self.assertEqual(get_instruction({"description": "a cross"}, "en", "positive", "description"), "a cross")

    def test_chinese_uses_translation_and_keeps_unsupported_variants_explicit(self):
        sample = {"instruction": "close", "instruction_cn": "关闭"}
        self.assertEqual(get_instruction(sample, "cn", "positive", "instruction"), "关闭")
        with self.assertRaises(AttributeError):
            get_instruction(sample, "cn", "negative", "instruction")
        with self.assertRaises(AttributeError):
            get_instruction(sample, "cn", "positive", "action")
