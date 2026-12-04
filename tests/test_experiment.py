import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from experiment import POSITIONS, build_document_order, load_dataset, validate_positions
from prepare_neutral_dataset import neutralize_ids


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = load_dataset(PROJECT_DIR / "data" / "questions.json")

    def test_expected_dataset_shape(self):
        self.assertEqual(len(self.questions), 10)
        self.assertTrue(all(len(q["documents"]) == 30 for q in self.questions))

    def test_relevant_document_moves_to_each_target_position(self):
        for question in self.questions:
            for position in POSITIONS:
                arranged = build_document_order(question, position)
                self.assertEqual(
                    arranged[position - 1]["id"],
                    question["relevant_document_id"],
                )
                self.assertEqual(len(arranged), 30)

    def test_neutral_ids_remove_descriptive_id_pattern_without_changing_text(self):
        neutral = neutralize_ids(self.questions, seed=20261204)
        self.assertEqual(len(neutral), len(self.questions))
        for original, rewritten in zip(self.questions, neutral):
            self.assertEqual(
                [doc["text"] for doc in original["documents"]],
                [doc["text"] for doc in rewritten["documents"]],
            )
            self.assertTrue(all("_DOC_" in doc["id"] for doc in rewritten["documents"]))
            self.assertTrue(
                rewritten["relevant_document_id"].startswith(original["question_id"] + "_DOC_")
            )

    def test_distractor_order_is_preserved(self):
        for question in self.questions:
            arrangements = validate_positions(question)
            distractor_orders = []
            for docs in arrangements.values():
                distractor_orders.append(
                    [doc["id"] for doc in docs if doc["id"] != question["relevant_document_id"]]
                )
            self.assertTrue(all(order == distractor_orders[0] for order in distractor_orders))


if __name__ == "__main__":
    unittest.main()
