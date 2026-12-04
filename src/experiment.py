"""Dataset loading and controlled document-position manipulation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "questions.json"
POSITIONS = (1, 8, 15, 23, 30)
EXPECTED_DOCUMENTS = 30

REQUIRED_QUESTION_FIELDS = (
    "question_id",
    "question",
    "ground_truth",
    "acceptable_answers",
    "relevant_document_id",
    "documents",
)


def load_dataset(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load a JSON list of questions or an object containing ``questions``."""
    dataset_path = Path(path) if path is not None else DATA_PATH
    with dataset_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        questions = data
    elif isinstance(data, dict) and isinstance(data.get("questions"), list):
        questions = data["questions"]
    else:
        raise ValueError(
            "Dataset must be a JSON list or an object with a 'questions' list."
        )

    validate_dataset(questions)
    return questions


def validate_dataset(
    questions: list[dict[str, Any]],
    expected_documents: int | None = EXPECTED_DOCUMENTS,
) -> None:
    """Raise ValueError when the dataset cannot support this experiment."""
    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain at least one question.")

    seen_question_ids: set[str] = set()

    for index, question in enumerate(questions, start=1):
        if not isinstance(question, dict):
            raise ValueError(f"Question {index} must be a JSON object.")

        missing = [field for field in REQUIRED_QUESTION_FIELDS if field not in question]
        if missing:
            raise ValueError(
                f"Question {question.get('question_id', index)} is missing: "
                + ", ".join(missing)
            )

        question_id = str(question["question_id"])
        if question_id in seen_question_ids:
            raise ValueError(f"Duplicate question_id: {question_id}")
        seen_question_ids.add(question_id)

        if not isinstance(question["question"], str) or not question["question"].strip():
            raise ValueError(f"{question_id}: question must be a non-empty string.")

        if not isinstance(question["acceptable_answers"], list) or not question["acceptable_answers"]:
            raise ValueError(f"{question_id}: acceptable_answers must be a non-empty list.")

        documents = question["documents"]
        if not isinstance(documents, list) or not documents:
            raise ValueError(f"{question_id}: documents must be a non-empty list.")

        if expected_documents is not None and len(documents) != expected_documents:
            raise ValueError(
                f"{question_id}: expected {expected_documents} documents, "
                f"found {len(documents)}."
            )

        ids: list[str] = []
        for doc_index, document in enumerate(documents, start=1):
            if not isinstance(document, dict):
                raise ValueError(f"{question_id}: document {doc_index} must be an object.")
            if not isinstance(document.get("id"), str) or not document["id"].strip():
                raise ValueError(f"{question_id}: document {doc_index} has an invalid id.")
            if not isinstance(document.get("text"), str) or not document["text"].strip():
                raise ValueError(f"{question_id}: document {doc_index} has empty text.")
            ids.append(document["id"])

        if len(ids) != len(set(ids)):
            raise ValueError(f"{question_id}: duplicate document IDs found.")

        relevant_id = question["relevant_document_id"]
        if sum(doc_id == relevant_id for doc_id in ids) != 1:
            raise ValueError(
                f"{question_id}: relevant_document_id must match exactly one document."
            )


def build_document_order(
    question: dict[str, Any],
    target_position: int,
) -> list[dict[str, Any]]:
    """Move the answer-bearing document to a 1-based position.

    The relative order of all distractor documents is preserved.
    """
    documents = question["documents"]
    if not isinstance(target_position, int) or isinstance(target_position, bool):
        raise ValueError("target_position must be an integer.")
    if not 1 <= target_position <= len(documents):
        raise ValueError(
            f"target_position must be between 1 and {len(documents)}."
        )

    relevant_id = question["relevant_document_id"]
    relevant_documents = [doc for doc in documents if doc["id"] == relevant_id]
    if len(relevant_documents) != 1:
        raise ValueError(
            f"{question.get('question_id', 'Question')}: expected exactly one "
            "answer-bearing document."
        )

    relevant_document = relevant_documents[0]
    distractors = [doc for doc in documents if doc["id"] != relevant_id]
    arranged = distractors.copy()
    arranged.insert(target_position - 1, relevant_document)
    return arranged


def validate_positions(question: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    """Check document count, uniqueness, target placement and distractor order."""
    documents = question["documents"]
    if len(documents) != EXPECTED_DOCUMENTS:
        raise ValueError(
            f"{question.get('question_id', 'Question')}: expected "
            f"{EXPECTED_DOCUMENTS} documents, found {len(documents)}."
        )

    original_ids = [doc["id"] for doc in documents]
    if len(set(original_ids)) != len(original_ids):
        raise ValueError(
            f"{question.get('question_id', 'Question')}: duplicate document IDs."
        )

    arrangements = {
        position: build_document_order(question, position)
        for position in POSITIONS
    }

    reference_distractor_order: list[str] | None = None
    for position, arranged_docs in arrangements.items():
        ids = [doc["id"] for doc in arranged_docs]
        if len(ids) != EXPECTED_DOCUMENTS or len(set(ids)) != EXPECTED_DOCUMENTS:
            raise ValueError("A position arrangement changed document count or uniqueness.")
        if ids[position - 1] != question["relevant_document_id"]:
            raise ValueError(f"Relevant document is not at requested position {position}.")

        distractor_order = [
            doc_id for doc_id in ids if doc_id != question["relevant_document_id"]
        ]
        if reference_distractor_order is None:
            reference_distractor_order = distractor_order
        elif distractor_order != reference_distractor_order:
            raise ValueError("Distractor order changed between position conditions.")

    return arrangements


def main() -> None:
    questions = load_dataset()
    print(f"Loaded questions: {len(questions)}")
    print(f"Documents per question: {EXPECTED_DOCUMENTS}")
    print(f"Target positions: {list(POSITIONS)}")
    total = 0

    for question in questions:
        arrangements = validate_positions(question)
        print(f"\n{question['question_id']}")
        for position, documents in arrangements.items():
            print(f"  Position {position:2}: {documents[position - 1]['id']}")
            total += 1

    print(f"\nValidation passed. Planned trials: {total}")


if __name__ == "__main__":
    main()
