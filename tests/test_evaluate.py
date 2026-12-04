import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from evaluate import extract_answer, extract_evidence, normalize_answer, evaluate_records


class EvaluateTests(unittest.TestCase):
    def test_extracts_full_descriptive_document_id(self):
        response = "ANSWER: 18.6 °C\nEVIDENCE: LUMEN4_FINAL_ACCEPTANCE"
        self.assertEqual(extract_evidence(response), "LUMEN4_FINAL_ACCEPTANCE")

    def test_accepts_optional_document_id_prefix(self):
        response = "ANSWER: Kestrel-41\nEVIDENCE: Document ID: KESTREL_FINAL_RELEASE_REGISTER"
        self.assertEqual(extract_evidence(response), "KESTREL_FINAL_RELEASE_REGISTER")

    def test_extracts_answer(self):
        self.assertEqual(
            extract_answer("ANSWER: 34.7\nEVIDENCE: DELTA6_FINAL_LAB_ASSAY"),
            "34.7",
        )

    def test_answer_normalization(self):
        self.assertEqual(normalize_answer("18.6 °C"), normalize_answer("18.6 C"))

    def test_evaluates_answer_and_evidence(self):
        trial = {
            "question_id": "Q1",
            "target_position": 1,
            "relevant_document_id": "LUMEN4_FINAL_ACCEPTANCE",
            "expected_answer": "18.6 °C",
            "acceptable_answers": ["18.6 °C", "18.6 C"],
            "model_response": "ANSWER: 18.6 °C\nEVIDENCE: LUMEN4_FINAL_ACCEPTANCE",
            "response_seconds": 1.2,
        }
        row = evaluate_records([trial])[0]
        self.assertTrue(row["answer_correct"])
        self.assertTrue(row["evidence_correct"])


if __name__ == "__main__":
    unittest.main()
