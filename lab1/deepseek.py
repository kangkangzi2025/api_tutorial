from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent
QUESTIONS_DIR = ROOT / "simple_question"
OUTPUT_DIR = ROOT / "simple_answer_output_deepseek"
API_KEY_PATH = ROOT.parent / ".deepseekapi"

DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"


def load_questions(files: Iterable[Path]) -> list[str]:
    """Return stripped question text for each path."""
    return [path.read_text(encoding="utf-8").strip() for path in files]


def read_api_key(path: Path) -> str:
    """Read the DeepSeek API key, ensuring the file exists and is not empty."""
    if not path.exists():
        raise FileNotFoundError(f"Missing API key file at {path}")
    api_key = path.read_text(encoding="utf-8").strip()
    if not api_key:
        raise ValueError("DeepSeek API key file is empty.")
    return api_key


def question_index(path: Path) -> int:
    """Extract the numeric suffix from a question filename (e.g., q3 -> 3)."""
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    if not digits:
        raise ValueError(f"Question filename must contain a number: {path.name}")
    return int(digits)


def iter_question_files(directory: Path) -> list[Path]:
    """List question files sorted by their numeric suffix."""
    paths = list(directory.glob("q*.txt"))
    if not paths:
        raise FileNotFoundError(f"No question files found in {directory}")
    return sorted(paths, key=question_index)


def call_deepseek_api(prompt: str, api_key: str) -> str:
    """Call the DeepSeek chat completion API and return the model response."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    response = requests.post(DEEPSEEK_ENDPOINT, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]["message"]["content"]
    return choice.strip()


def main() -> None:
    api_key = read_api_key(API_KEY_PATH)
    question_files = iter_question_files(QUESTIONS_DIR)
    questions = load_questions(question_files)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path, question in zip(question_files, questions):
        index = question_index(path)
        answer = call_deepseek_api(question, api_key)
        output_path = OUTPUT_DIR / f"o{index}.txt"
        output_path.write_text(answer, encoding="utf-8")


if __name__ == "__main__":
    main()
