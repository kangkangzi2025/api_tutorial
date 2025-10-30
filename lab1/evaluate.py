from __future__ import annotations

from collections.abc import Iterable
from statistics import mean
from typing import Final

from deepseek import (
    API_KEY_PATH,
    OUTPUT_DIR,
    QUESTIONS_DIR,
    call_deepseek_api,
    iter_question_files,
    question_index,
    read_api_key,
)

ROOT = QUESTIONS_DIR.parent
GROUND_TRUTH_DIR = ROOT / "simple_answer_groundtruth"

PROMPT_TEMPLATE: Final[str] = """You are an impartial grader.
Evaluate how well the candidate answer matches the ground truth answer for the given question.
Return only a numeric score between 0 and 1 inclusive, where 1 is a perfect match."""


def iter_answer_files(prefix: str) -> Iterable[tuple[int, str]]:
    """Yield (question_index, answer_text) pairs for the given prefix."""
    directory = GROUND_TRUTH_DIR if prefix == "a" else OUTPUT_DIR
    paths = list(directory.glob(f"{prefix}*.txt"))
    if not paths:
        raise FileNotFoundError(f"No files found with prefix '{prefix}' in {directory}")

    for path in sorted(paths, key=question_index):
        yield question_index(path), path.read_text(encoding="utf-8").strip()


def build_prompt(question: str, reference: str, candidate: str) -> str:
    """Construct the grading prompt for the DeepSeek model."""
    return (
        f"{PROMPT_TEMPLATE}\n\n"
        f"Question:\n{question}\n\n"
        f"Ground truth answer:\n{reference}\n\n"
        f"Candidate answer:\n{candidate}\n\n"
        "Score:"
    )


def parse_score(raw: str) -> float:
    """Extract a float score in the [0, 1] range from the model response."""
    for token in raw.replace(",", " ").split():
        try:
            score = float(token)
        except ValueError:
            continue
        if 0.0 <= score <= 1.0:
            return score
    raise ValueError(f"Could not parse score from response: {raw!r}")


def main() -> None:
    api_key = read_api_key(API_KEY_PATH)

    questions = {
        question_index(path): path.read_text(encoding="utf-8").strip()
        for path in iter_question_files(QUESTIONS_DIR)
    }
    ground_truth = dict(iter_answer_files("a"))
    candidates = dict(iter_answer_files("o"))

    indices = sorted(questions.keys())
    missing = [idx for idx in indices if idx not in ground_truth or idx not in candidates]
    if missing:
        raise ValueError(f"Missing answers for question indices: {missing}")

    scores: list[float] = []
    for idx in indices:
        prompt = build_prompt(
            questions[idx],
            ground_truth[idx],
            candidates[idx],
        )
        response = call_deepseek_api(prompt, api_key)
        score = parse_score(response)
        print(f"q{idx}: {score:.3f}")
        scores.append(score)

    if not scores:
        raise ValueError("No scores were generated; verify input files.")

    print(f"Average score: {mean(scores):.3f}")


if __name__ == "__main__":
    main()
