"""Evaluate raw Ollama responses and produce trial-level and position summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "results" / "raw_results.json"
DEFAULT_OUTPUT = PROJECT_DIR / "results" / "evaluation.csv"
DEFAULT_SUMMARY = PROJECT_DIR / "results" / "position_summary.csv"


def normalize_answer(text: str) -> str:
    """Case-fold and remove spacing/punctuation for simple exact-match scoring."""
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return "".join(character for character in normalized if character.isalnum())


def extract_answer(response: str) -> str:
    """Read the answer field, stopping before the evidence field."""
    match = re.search(
        r"^\s*ANSWER\s*:\s*(.*?)(?=^\s*EVIDENCE\s*:|\Z)",
        response,
        flags=re.IGNORECASE | re.MULTILINE | re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def extract_evidence(response: str) -> str:
    """Extract a full evidence ID; tolerate an optional 'Document ID:' prefix."""
    match = re.search(
        r"^\s*EVIDENCE\s*:\s*(.*?)\s*$",
        response,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if not match:
        return ""

    evidence = match.group(1).strip()
    evidence = re.sub(r"^\s*document\s+id\s*:\s*", "", evidence, flags=re.IGNORECASE)
    return evidence.strip().strip("`'\" ")


def load_raw_results(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        results = json.load(file)
    if not isinstance(results, list):
        raise ValueError("Raw results must be a JSON list of trial records.")
    if not results:
        raise ValueError("Raw results file contains no trial records.")
    return results


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Return a two-sided Wilson score interval as proportions."""
    if trials <= 0:
        return (float("nan"), float("nan"))
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt((p * (1 - p) / trials) + (z * z / (4 * trials * trials)))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def evaluate_records(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evaluated: list[dict[str, Any]] = []

    for index, result in enumerate(results, start=1):
        for required in (
            "question_id",
            "target_position",
            "relevant_document_id",
            "acceptable_answers",
            "model_response",
        ):
            if required not in result:
                raise ValueError(f"Trial {index} is missing field {required!r}.")

        response = result["model_response"]
        predicted_answer = extract_answer(response)
        predicted_evidence = extract_evidence(response)
        acceptable = result["acceptable_answers"]

        answer_correct = bool(predicted_answer) and any(
            normalize_answer(predicted_answer) == normalize_answer(answer)
            for answer in acceptable
        )
        evidence_correct = (
            bool(predicted_evidence)
            and predicted_evidence == result["relevant_document_id"]
        )

        evaluated.append(
            {
                "question_id": result["question_id"],
                "position": int(result["target_position"]),
                "expected_answer": result.get("expected_answer", ""),
                "predicted_answer": predicted_answer,
                "answer_correct": answer_correct,
                "expected_evidence": result["relevant_document_id"],
                "predicted_evidence": predicted_evidence,
                "evidence_correct": evidence_correct,
                "response_seconds": result.get("response_seconds", ""),
                "prompt_tokens": result.get("prompt_tokens", ""),
                "output_tokens": result.get("output_tokens", ""),
                "model": result.get("model", ""),
            }
        )

    return evaluated


def summarize_by_position(evaluated: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in evaluated:
        grouped[row["position"]].append(row)

    summary: list[dict[str, Any]] = []
    for position in sorted(grouped):
        rows = grouped[position]
        trials = len(rows)
        answer_correct = sum(bool(row["answer_correct"]) for row in rows)
        evidence_correct = sum(bool(row["evidence_correct"]) for row in rows)
        lower, upper = wilson_interval(answer_correct, trials)

        latencies = [
            float(row["response_seconds"])
            for row in rows
            if row["response_seconds"] not in ("", None)
        ]
        prompt_tokens = [
            int(row["prompt_tokens"])
            for row in rows
            if row["prompt_tokens"] not in ("", None)
        ]
        output_tokens = [
            int(row["output_tokens"])
            for row in rows
            if row["output_tokens"] not in ("", None)
        ]

        summary.append(
            {
                "position": position,
                "trials": trials,
                "answer_correct": answer_correct,
                "answer_accuracy_percent": round(100 * answer_correct / trials, 2),
                "answer_accuracy_wilson_95_lower_percent": round(100 * lower, 2),
                "answer_accuracy_wilson_95_upper_percent": round(100 * upper, 2),
                "evidence_correct": evidence_correct,
                "evidence_accuracy_percent": round(100 * evidence_correct / trials, 2),
                "mean_response_seconds": round(sum(latencies) / len(latencies), 3) if latencies else "",
                "median_response_seconds": round(statistics.median(latencies), 3) if latencies else "",
                "mean_prompt_tokens": round(sum(prompt_tokens) / len(prompt_tokens), 2) if prompt_tokens else "",
                "mean_output_tokens": round(sum(output_tokens) / len(output_tokens), 2) if output_tokens else "",
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate long-context position experiment results.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = load_raw_results(args.input)
    evaluated = evaluate_records(raw)
    summary = summarize_by_position(evaluated)

    write_csv(args.output, evaluated)
    write_csv(args.summary_output, summary)

    total = len(evaluated)
    answer_correct = sum(row["answer_correct"] for row in evaluated)
    evidence_correct = sum(row["evidence_correct"] for row in evaluated)

    print(f"Trials evaluated: {total}")
    print(f"Answer accuracy: {answer_correct}/{total} ({100 * answer_correct / total:.1f}%)")
    print(f"Evidence-ID match: {evidence_correct}/{total} ({100 * evidence_correct / total:.1f}%)")
    print("\nBy-position summary:")
    for row in summary:
        print(
            f"  {row['position']:>2}: "
            f"answer {row['answer_correct']}/{row['trials']}; "
            f"evidence ID {row['evidence_correct']}/{row['trials']}; "
            f"mean time {row['mean_response_seconds']} s"
        )

    print(f"\nDetailed evaluation: {args.output}")
    print(f"Position summary:   {args.summary_output}")


if __name__ == "__main__":
    main()
