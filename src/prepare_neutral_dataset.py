"""Create a copy of the baseline dataset with opaque, deterministic document IDs.

This script changes document identifiers only. It does not change document text,
question wording, document order, or ground-truth answers.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]


def neutralize_ids(
    questions: list[dict[str, Any]],
    seed: int = 20261204,
) -> list[dict[str, Any]]:
    result = json.loads(json.dumps(questions))
    rng = random.Random(seed)

    for question in result:
        documents = question["documents"]
        labels = [
            f"{question['question_id']}_DOC_{index:02d}"
            for index in range(1, len(documents) + 1)
        ]
        rng.shuffle(labels)

        mapping = {
            document["id"]: labels[index]
            for index, document in enumerate(documents)
        }

        for document in documents:
            document["id"] = mapping[document["id"]]

        question["relevant_document_id"] = mapping[question["relevant_document_id"]]

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Replace descriptive IDs with neutral IDs.")
    parser.add_argument("--input", type=Path, default=PROJECT_DIR / "data/questions.json")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "data/questions_neutral_ids.json")
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as file:
        source = json.load(file)
    questions = source if isinstance(source, list) else source.get("questions")
    if not isinstance(questions, list):
        raise ValueError("Input must be a JSON list or an object with a 'questions' list.")

    neutral = neutralize_ids(questions, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(neutral, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Created {args.output}")
    print(f"Questions: {len(neutral)} | seed: {args.seed}")
    print("Document text and question wording were not modified.")


if __name__ == "__main__":
    main()
