"""Load and validate saved exam papers and student answer payloads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.evaluation.schemas import AnswerSubmission, SavedExam, StudentAnswer


def _load_json(text: str, label: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {label} JSON: {exc}") from exc


def load_exam_from_json_text(text: str) -> SavedExam:
    """Parse paper.json text into a SavedExam."""
    payload = _load_json(text, "exam")
    if not isinstance(payload, dict):
        raise ValueError("Exam JSON must be an object.")
    return SavedExam.model_validate(payload)


def load_exam_from_path(path: str | Path) -> SavedExam:
    """Load a SavedExam from a paper.json file path."""
    return load_exam_from_json_text(Path(path).read_text(encoding="utf-8"))


def exam_to_paper_json(exam: SavedExam) -> str:
    """Serialize a SavedExam as pretty JSON suitable for paper.json download."""
    return json.dumps(exam.model_dump(mode="json"), indent=2, ensure_ascii=False)


def load_answers_from_dict(
    data: dict[str, Any],
    *,
    expected_exam_id: str | None = None,
) -> list[StudentAnswer]:
    """Load student answers from a JSON object (list/object/flat-map shapes)."""
    if not isinstance(data, dict):
        raise ValueError("Answer JSON must be an object.")
    exam_id = data.get("exam_id")
    if (
        expected_exam_id is not None
        and exam_id is not None
        and str(exam_id).strip() != expected_exam_id
    ):
        raise ValueError(
            f"Answer JSON exam_id '{exam_id}' does not match selected exam "
            f"'{expected_exam_id}'."
        )

    if "answers" not in data:
        reserved = {"exam_id", "student_id", "attempt"}
        answers = [
            StudentAnswer(question_id=str(key), answer_text=str(value or ""))
            for key, value in data.items()
            if key not in reserved and not isinstance(value, (dict, list))
        ]
    elif isinstance(data["answers"], list):
        answers = [StudentAnswer.model_validate(item) for item in data["answers"]]
    elif isinstance(data["answers"], dict):
        answers = [
            StudentAnswer(question_id=str(qid), answer_text=str(text or ""))
            for qid, text in data["answers"].items()
        ]
    else:
        raise ValueError("'answers' must be a list or object.")

    if len({item.question_id for item in answers}) != len(answers):
        raise ValueError("Answer payload contains duplicate question_id values.")
    return answers


def load_answers_from_json_text(
    text: str,
    *,
    expected_exam_id: str | None = None,
) -> list[StudentAnswer]:
    return load_answers_from_dict(
        _load_json(text, "answer"), expected_exam_id=expected_exam_id
    )


def build_submission(
    *,
    exam_id: str,
    student_id: str,
    attempt: int,
    answers: list[StudentAnswer],
) -> AnswerSubmission:
    return AnswerSubmission(
        exam_id=exam_id,
        student_id=student_id,
        attempt=attempt,
        answers=answers,
    )
