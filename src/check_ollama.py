"""Small connectivity check for a local Ollama chat model."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local Ollama connectivity.")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--url", default="http://localhost:11434/api/chat")
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": "Reply with exactly: Ollama is ready."}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 20},
    }
    request = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
        print("Ollama connection successful.")
        print("Returned model:", result.get("model", "not reported"))
        print("Response:", result.get("message", {}).get("content", ""))
    except urllib.error.URLError as error:
        raise SystemExit(
            f"Could not reach Ollama at {args.url}: {error.reason}\n"
            "Start Ollama and check that the model is installed."
        ) from error


if __name__ == "__main__":
    main()
