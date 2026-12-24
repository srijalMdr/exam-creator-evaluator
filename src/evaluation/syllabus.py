"""Syllabus objective extraction and question-to-objective mapping."""

from __future__ import annotations

import re

from src.evaluation.schemas import SavedExamQuestion
from src.generation.schemas import LearningObjective, Question


def _objective(objective_id: str, description: str, idx: int) -> LearningObjective:
    return LearningObjective(
        objective_id=objective_id,
        topic=description.split(".")[0][:80].strip() or f"Topic {idx}",
        description=description,
    )


def _heuristic_extract_objectives(syllabus_text: str) -> list[LearningObjective]:
    """Extract objectives from numbered, bulleted, or paragraph syllabus lines."""
    objectives: list[LearningObjective] = []
    numbered = re.compile(
        r"^(?:obj(?:ective)?\s*)?([A-Za-z]?\d+)[):\].\-]\s*(.+)$", re.IGNORECASE
    )
    bullet = re.compile(r"^[-*•]\s+(.+)$")

    for idx, line in enumerate(
        (line.strip() for line in syllabus_text.splitlines() if line.strip()), start=1
    ):
        match = numbered.match(line)
        if match:
            obj_id = match.group(1).strip()
            if not obj_id.upper().startswith("O"):
                obj_id = f"O{obj_id}"
            objectives.append(_objective(obj_id, match.group(2).strip(), idx))
            continue
        match = bullet.match(line)
        if match:
            objectives.append(_objective(f"O{idx}", match.group(1).strip(), idx))

    if objectives:
        return objectives

    # Fallback: treat non-trivial paragraphs as objectives.
    for idx, paragraph in enumerate(
        (p.strip() for p in re.split(r"\n\s*\n", syllabus_text) if p.strip()), start=1
    ):
        if len(paragraph) >= 12:
            objectives.append(_objective(f"O{idx}", paragraph, idx))
    return objectives


def extract_objectives(syllabus_text: str) -> list[LearningObjective]:
    """Extract learning objectives from pasted/uploaded syllabus text."""
    cleaned = (syllabus_text or "").strip()
    if not cleaned:
        raise ValueError("Syllabus text is empty.")
    return _heuristic_extract_objectives(cleaned)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def map_questions_to_objectives(
    questions: list[Question] | list[SavedExamQuestion],
    objectives: list[LearningObjective],
) -> dict[str, str]:
    """Map each question to the objective with the highest keyword overlap."""
    if not questions:
        return {}
    if not objectives:
        raise ValueError("At least one learning objective is required for mapping.")
    scored = [(obj, _tokens(f"{obj.topic} {obj.description}")) for obj in objectives]
    mapping: dict[str, str] = {}
    for question in questions:
        question_tokens = _tokens(question.question_text)
        mapping[question.question_id] = max(
            scored,
            key=lambda item: len(question_tokens & item[1]) / max(1, len(item[1])),
        )[0].objective_id
    return mapping


def apply_objective_mapping(
    questions: list[Question],
    mapping: dict[str, str],
) -> list[Question]:
    """Return question copies with objective_id applied from the mapping."""
    missing = next((q.question_id for q in questions if not mapping.get(q.question_id)), None)
    if missing:
        raise ValueError(f"Missing objective mapping for '{missing}'.")
    return [
        question.model_copy(update={"objective_id": mapping[question.question_id]})
        for question in questions
    ]
