"""Run controlled position trials against a local Ollama chat endpoint."""

from __future__ import annotations

import argparse
import json
import platform
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiment import POSITIONS, build_document_order, load_dataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "qwen3.5:4b"
DEFAULT_URL = "http://localhost:11434/api/chat"


def build_prompt(question: dict[str, Any], documents: list[dict[str, str]], profile: str) -> str:
    document_text = "\n\n".join(
        f"Document ID: {doc['id']}\n{doc['text']}" for doc in documents
    )

    if profile == "baseline":
        instructions = (
            "You are answering a question using a collection of documents.\n\n"
            "Read all documents carefully before answering.\n\n"
            "Use only information supported by the documents.\n"
            "Pay attention to final reports and distinguish them from\n"
            "drafts, preliminary measurements, outdated records,\n"
            "and rejected proposals.\n\n"
            "Do not guess if the answer cannot be established."
        )
    else:
        instructions = (
            "You are answering a question using a collection of documents.\n\n"
            "Read the documents and identify the passage that directly supports "
            "your answer. Consider the full collection, including documents that "
            "contain similar or conflicting values. Do not treat a document ID "
            "as evidence of relevance. Use only information supported by the "
            "document text. If the answer cannot be established, say so."
        )

    return f"""{instructions}

Question:
{question['question']}

Documents:
{document_text}

Return exactly this format:

ANSWER: your answer
EVIDENCE: document ID
"""


def ask_model(
    question: dict[str, Any],
    documents: list[dict[str, str]],
    *,
    model: str,
    url: str,
    context_size: int,
    max_output_tokens: int,
    temperature: float,
    prompt_profile: str,
    timeout: int,
) -> tuple[str, float, int | None, int | None, str | None]:
    prompt = build_prompt(question, documents, prompt_profile)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_ctx": context_size,
            "num_predict": max_output_tokens,
        },
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {body}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to Ollama at {url}: {error.reason}. "
            "Check that Ollama is running and the model is available."
        ) from error

    elapsed = round(time.perf_counter() - started, 2)
    message = result.get("message", {})
    response_text = message.get("content")
    if not isinstance(response_text, str):
        raise RuntimeError(f"Unexpected Ollama response structure: {result!r}")

    prompt_tokens = result.get("prompt_eval_count")
    output_tokens = result.get("eval_count")
    returned_model = result.get("model")

    return (
        response_text,
        elapsed,
        int(prompt_tokens) if prompt_tokens is not None else None,
        int(output_tokens) if output_tokens is not None else None,
        str(returned_model) if returned_model is not None else None,
    )


def save_results(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the long-context document-position experiment with Ollama."
    )
    parser.add_argument("--dataset", type=Path, default=PROJECT_DIR / "data/questions.json")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "results/raw_results_new.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--context-size", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on total trials.")
    parser.add_argument(
        "--prompt-profile",
        choices=("baseline", "neutral"),
        default="baseline",
        help="baseline reproduces the original prompt; neutral removes its status-based hint.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing output file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.context_size <= 0 or args.max_output_tokens <= 0 or args.timeout <= 0:
        raise SystemExit("Context size, output token limit and timeout must be positive.")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be positive.")

    output_path = args.output.resolve()
    if output_path.exists() and not args.overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing file: {output_path}\n"
            "Choose a new --output path or pass --overwrite explicitly."
        )

    questions = load_dataset(args.dataset)
    planned = len(questions) * len(POSITIONS)
    trial_limit = min(args.limit, planned) if args.limit is not None else planned

    metadata = {
        "run_started_utc": datetime.now(timezone.utc).isoformat(),
        "model_requested": args.model,
        "ollama_url": args.url,
        "context_size": args.context_size,
        "max_output_tokens": args.max_output_tokens,
        "temperature": args.temperature,
        "prompt_profile": args.prompt_profile,
        "dataset": str(args.dataset),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "planned_trials": planned,
        "trial_limit": trial_limit,
    }

    print("EXPERIMENT CONFIGURATION")
    for key, value in metadata.items():
        print(f"{key}: {value}")

    results: list[dict[str, Any]] = []
    trial_number = 0

    for question in questions:
        for position in POSITIONS:
            if trial_number >= trial_limit:
                break

            trial_number += 1
            documents = build_document_order(question, position)
            print(
                f"\nTrial {trial_number}/{trial_limit} | "
                f"{question['question_id']} | relevant position {position}"
            )

            response, elapsed, prompt_tokens, output_tokens, returned_model = ask_model(
                question,
                documents,
                model=args.model,
                url=args.url,
                context_size=args.context_size,
                max_output_tokens=args.max_output_tokens,
                temperature=args.temperature,
                prompt_profile=args.prompt_profile,
                timeout=args.timeout,
            )

            record = {
                "question_id": question["question_id"],
                "target_position": position,
                "relevant_document_id": question["relevant_document_id"],
                "expected_answer": question["ground_truth"],
                "acceptable_answers": question["acceptable_answers"],
                "model": args.model,
                "returned_model": returned_model,
                "context_size": args.context_size,
                "temperature": args.temperature,
                "max_output_tokens": args.max_output_tokens,
                "prompt_profile": args.prompt_profile,
                "model_response": response,
                "response_seconds": elapsed,
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "run_started_utc": metadata["run_started_utc"],
            }
            results.append(record)
            save_results(output_path, results)

            print(f"Response time: {elapsed:.2f}s")
            print(f"Prompt tokens: {prompt_tokens}; output tokens: {output_tokens}")
            print(response)

    print(f"\nCompleted {len(results)}/{trial_limit} trials.")
    print(f"Raw results saved to: {output_path}")


if __name__ == "__main__":
    main()
