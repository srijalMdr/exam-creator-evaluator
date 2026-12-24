"""Answer grading: Python for MCQ/True-False; Gemini for written answers."""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

from config.settings import get_evaluator_prompt_version, get_gemini_model
from src.evaluation.prompts import (
    build_written_grading_prompt,
    collect_written_items,
    split_written_questions,
)
from src.evaluation.schemas import (
    AnswerSubmission,
    BloomScoreSummary,
    CriterionScore,
    EvaluationReport,
    EvaluationStatus,
    GeminiBatchGradingPayload,
    GeminiQuestionResult,
    ObjectiveScoreSummary,
    OverrideRecord,
    QuestionGrade,
    SavedExam,
    SavedExamQuestion,
    StudentAnswer,
    utc_now,
)
from src.generation.gemini_client import invoke_structured
from src.generation.schemas import BloomLevel, QuestionType


def _normalize_choice(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).upper()


def _normalize_tf(text: str) -> str | None:
    cleaned = (text or "").strip().lower()
    if cleaned in {"true", "t", "yes", "y"}:
        return "True"
    if cleaned in {"false", "f", "no", "n"}:
        return "False"
    # Accept answers like "A. True" / "True."
    if re.search(r"\btrue\b", cleaned):
        return "True"
    if re.search(r"\bfalse\b", cleaned):
        return "False"
    return None


def _is_blank(answer_text: str | None) -> bool:
    return not (answer_text or "").strip()


def _make_grade(
    question: SavedExamQuestion,
    criterion_scores: list[CriterionScore],
    *,
    marks_awarded: float = 0.0,
    needs_review: bool = False,
    what_was_right: str = "",
    what_was_missing_or_wrong: str = "",
    revision_objective_id: str | None = None,
) -> QuestionGrade:
    return QuestionGrade(
        question_id=question.question_id,
        objective_id=question.objective_id,
        bloom_level=question.bloom_level,
        question_type=question.question_type,
        marks_awarded=marks_awarded,
        marks_max=question.marks,
        criterion_scores=criterion_scores,
        what_was_right=what_was_right,
        what_was_missing_or_wrong=what_was_missing_or_wrong,
        revision_objective_id=revision_objective_id,
        source_references=question.source_references,
        needs_review=needs_review,
    )


def _unscored_grade(
    question: SavedExamQuestion,
    reason: str | None = None,
    *,
    needs_review: bool,
) -> QuestionGrade:
    return _make_grade(
        question,
        [
            CriterionScore(
                criterion_id=item.criterion_id,
                marks_awarded=0.0,
                marks_max=item.marks,
                rationale=reason or "Blank answer.",
                needs_review=needs_review,
            )
            for item in question.rubric
        ],
        needs_review=needs_review,
        what_was_missing_or_wrong=reason or "No answer was provided.",
        revision_objective_id=question.objective_id,
    )


def grade_objective_question(
    question: SavedExamQuestion,
    answer_text: str,
) -> QuestionGrade:
    """Grade MCQ or True/False in Python only (no API call)."""
    if _is_blank(answer_text):
        return _unscored_grade(question, needs_review=False)

    criterion = question.rubric[0]
    if question.question_type == QuestionType.MCQ:
        student = _normalize_choice(answer_text)
        expected = _normalize_choice(question.correct_answer)
        correct = student == expected or any(
            option.label.upper() == expected
            and student
            in {
                _normalize_choice(option.text),
                f"{option.label}. {_normalize_choice(option.text)}",
            }
            for option in (question.options or [])
        )
        rationale = (
            "Selected the correct option."
            if correct
            else f"Incorrect. Expected {question.correct_answer}."
        )
    elif question.question_type == QuestionType.TRUE_FALSE:
        correct = _normalize_tf(answer_text) == question.correct_answer
        rationale = (
            "Correct True/False judgment."
            if correct
            else f"Incorrect. Expected {question.correct_answer}."
        )
    else:
        raise ValueError(
            "grade_objective_question only supports MCQ/True-False, got "
            f"{question.question_type.value}."
        )

    awarded = criterion.marks if correct else 0.0
    return _make_grade(
        question,
        [
            CriterionScore(
                criterion_id=criterion.criterion_id,
                marks_awarded=awarded,
                marks_max=criterion.marks,
                rationale=rationale,
            )
        ],
        marks_awarded=awarded,
        what_was_right=rationale if correct else "",
        what_was_missing_or_wrong="" if correct else rationale,
        revision_objective_id=None if correct else question.objective_id,
    )


def validate_gemini_question_result(
    question: SavedExamQuestion,
    result: GeminiQuestionResult,
) -> QuestionGrade:
    """Validate Gemini criterion scores against the rubric; raise ValueError if invalid."""
    expected_ids = {item.criterion_id: item.marks for item in question.rubric}
    seen: set[str] = set()
    criterion_scores: list[CriterionScore] = []

    for raw in result.criterion_scores:
        cid = raw.criterion_id
        if cid not in expected_ids:
            raise ValueError(f"Unknown criterion_id '{cid}' for {question.question_id}.")
        if cid in seen:
            raise ValueError(f"Duplicate criterion_id '{cid}' for {question.question_id}.")
        seen.add(cid)
        awarded = float(raw.marks_awarded)
        max_marks = expected_ids[cid]
        if awarded < 0 or awarded > max_marks + 1e-9:
            raise ValueError(f"Invalid marks_awarded {awarded} for {cid} (max {max_marks}).")
        if not math.isfinite(awarded):
            raise ValueError(f"Non-finite marks for criterion '{cid}'.")
        criterion_scores.append(
            CriterionScore(
                criterion_id=cid,
                marks_awarded=awarded,
                marks_max=max_marks,
                rationale=raw.rationale,
                needs_review=raw.needs_review,
            )
        )

    missing = set(expected_ids) - seen
    if missing:
        raise ValueError(
            f"Missing criterion scores for {question.question_id}: {sorted(missing)}"
        )

    awarded_total = sum(item.marks_awarded for item in criterion_scores)
    return _make_grade(
        question,
        criterion_scores,
        marks_awarded=awarded_total,
        needs_review=result.needs_review or any(
            item.needs_review for item in criterion_scores
        ),
        what_was_right=result.what_was_right,
        what_was_missing_or_wrong=result.what_was_missing_or_wrong,
        revision_objective_id=(
            question.objective_id if awarded_total < question.marks else None
        ),
    )


def _grade_written_batch(
    exam: SavedExam,
    batch: list[SavedExamQuestion],
    answers_by_id: dict[str, str],
    client: Any,
) -> dict[str, QuestionGrade]:
    payload = invoke_structured(
        prompt=build_written_grading_prompt(exam, batch, answers_by_id),
        schema=GeminiBatchGradingPayload,
        client=client,
    )
    expected_ids = {question.question_id for question in batch}
    results: dict[str, GeminiQuestionResult] = {}
    for item in payload.question_results:
        qid = item.question_id
        if qid in results:
            raise ValueError(f"Gemini returned duplicate question_id '{qid}'.")
        if qid not in expected_ids:
            raise ValueError(f"Gemini returned unexpected question_id '{qid}'.")
        results[qid] = item
    for question in batch:
        if question.question_id not in results:
            raise ValueError(f"Gemini omitted question_id '{question.question_id}'.")
    return {
        question.question_id: validate_gemini_question_result(
            question, results[question.question_id]
        )
        for question in batch
    }


def grade_written_questions(
    exam: SavedExam,
    answers: list[StudentAnswer],
    *,
    client: Any,
) -> tuple[dict[str, QuestionGrade], str | None]:
    """Grade non-blank written answers for one student in one or more API batches."""
    written, answers_by_id = collect_written_items(exam, answers)
    if not written:
        return {}, None

    batches = split_written_questions(exam, written, answers_by_id)
    graded: dict[str, QuestionGrade] = {}
    api_error: str | None = None

    for batch in batches:
        try:
            graded.update(_grade_written_batch(exam, batch, answers_by_id, client))
        except Exception as first_exc:
            # Retry invalid/malformed output once.
            try:
                graded.update(_grade_written_batch(exam, batch, answers_by_id, client))
            except Exception as second_exc:
                api_error = str(second_exc) or str(first_exc)
                if len(api_error) > 300:
                    api_error = api_error[:300] + "..."
                for question in batch:
                    graded[question.question_id] = _unscored_grade(
                        question,
                        (
                            "Automatic grading could not be validated after retry. "
                            "Teacher review required. The answer was not scored as zero "
                            "due to an API/validation failure."
                        ),
                        needs_review=True,
                    )

    return graded, api_error


def _summarize_grades(
    grades: list[QuestionGrade],
    topic_lookup: dict[str, str],
) -> tuple[list[ObjectiveScoreSummary], list[BloomScoreSummary]]:
    objective_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    bloom_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])

    for grade in grades:
        objective = objective_totals[grade.objective_id]
        objective[0] += grade.marks_awarded
        objective[1] += grade.marks_max
        bloom = bloom_totals[grade.bloom_level.value]
        bloom[0] += grade.marks_awarded
        bloom[1] += grade.marks_max

    objective_summaries = [
        ObjectiveScoreSummary(
            objective_id=oid,
            topic=topic_lookup.get(oid, oid),
            marks_awarded=values[0],
            marks_max=values[1],
        )
        for oid, values in sorted(objective_totals.items())
    ]
    bloom_summaries = [
        BloomScoreSummary(
            bloom_level=BloomLevel(level_name),
            marks_awarded=values[0],
            marks_max=values[1],
        )
        for level_name, values in sorted(bloom_totals.items())
    ]
    return objective_summaries, bloom_summaries


def _build_summaries(
    exam: SavedExam,
    grades: list[QuestionGrade],
) -> tuple[list[ObjectiveScoreSummary], list[BloomScoreSummary], str]:
    topic_lookup = {obj.objective_id: obj.topic for obj in exam.objectives}
    for grade in grades:
        if grade.revision_objective_id is None and grade.marks_awarded < grade.marks_max:
            grade.revision_objective_id = grade.objective_id
        if grade.revision_objective_id:
            grade.revision_topic = topic_lookup.get(grade.revision_objective_id)

    objective_summaries, bloom_summaries = _summarize_grades(grades, topic_lookup)
    return (
        objective_summaries,
        bloom_summaries,
        _overall_feedback(objective_summaries),
    )


def _overall_feedback(objective_summaries: list[ObjectiveScoreSummary]) -> str:
    weak = [
        summary
        for summary in objective_summaries
        if summary.marks_max > 0 and summary.marks_awarded < summary.marks_max
    ]
    if weak:
        weakest = min(weak, key=lambda item: item.marks_awarded / item.marks_max)
        return (
            f"Review syllabus area '{weakest.topic}' ({weakest.objective_id}); "
            f"scored {weakest.marks_awarded}/{weakest.marks_max} there."
        )
    return "Strong performance across mapped syllabus objectives."


def evaluate_submission(
    exam: SavedExam,
    submission: AnswerSubmission,
    *,
    client: Any | None = None,
    model_name: str | None = None,
) -> EvaluationReport:
    """Grade one student's attempt. Never mixes students in one Gemini call."""
    if submission.exam_id != exam.exam_id:
        raise ValueError(
            f"Submission exam_id '{submission.exam_id}' does not match exam '{exam.exam_id}'."
        )

    answers_by_id: dict[str, StudentAnswer] = {}
    for answer in submission.answers:
        if answer.question_id in answers_by_id:
            raise ValueError(f"Duplicate question_id in submission: '{answer.question_id}'.")
        answers_by_id[answer.question_id] = answer

    unknown = set(answers_by_id) - {q.question_id for q in exam.questions}
    if unknown:
        raise ValueError(f"Submission contains unknown question ids: {sorted(unknown)}")

    grades: dict[str, QuestionGrade] = {}
    non_blank_answers: list[StudentAnswer] = []
    api_error: str | None = None
    for question in exam.questions:
        answer = answers_by_id.get(question.question_id)
        text = answer.answer_text if answer else ""
        if question.question_type != QuestionType.SHORT_ANSWER:
            grades[question.question_id] = grade_objective_question(question, text)
        elif _is_blank(text):
            grades[question.question_id] = _unscored_grade(question, needs_review=False)
        elif client is None:
            api_error = "Written grading client unavailable; teacher review required."
            grades[question.question_id] = _unscored_grade(
                question, api_error, needs_review=True
            )
        else:
            non_blank_answers.append(
                StudentAnswer(question_id=question.question_id, answer_text=text)
            )

    if non_blank_answers:
        written_grades, api_error = grade_written_questions(
            exam, non_blank_answers, client=client
        )
        grades.update(written_grades)

    ordered_grades = [grades[question.question_id] for question in exam.questions]
    objective_summaries, bloom_summaries, overall = _build_summaries(exam, ordered_grades)
    needs_review = bool(api_error) or any(g.needs_review for g in ordered_grades)
    now = utc_now()

    return EvaluationReport(
        exam_id=exam.exam_id,
        student_id=submission.student_id,
        attempt=submission.attempt,
        status=EvaluationStatus.NEEDS_REVIEW if needs_review else EvaluationStatus.COMPLETED,
        model_name=model_name or get_gemini_model(),
        prompt_version=get_evaluator_prompt_version(),
        created_at=now,
        updated_at=now,
        question_grades=ordered_grades,
        total_marks_awarded=sum(g.marks_awarded for g in ordered_grades),
        total_marks_max=sum(g.marks_max for g in ordered_grades),
        objective_summaries=objective_summaries,
        bloom_summaries=bloom_summaries,
        overall_feedback=overall,
        api_error=api_error,
    )


def _validate_override_criteria(
    saved_question: SavedExamQuestion,
    criterion_scores: list[CriterionScore],
) -> tuple[list[CriterionScore], float]:
    if not criterion_scores:
        raise ValueError("Override criterion_scores cannot be empty.")
    rubric_marks = {item.criterion_id: item.marks for item in saved_question.rubric}
    seen: set[str] = set()
    validated: list[CriterionScore] = []
    for item in criterion_scores:
        cid = item.criterion_id
        if cid not in rubric_marks:
            raise ValueError(f"Unknown override criterion_id '{cid}'.")
        if cid in seen:
            raise ValueError(f"Duplicate override criterion_id '{cid}'.")
        seen.add(cid)
        expected_max = rubric_marks[cid]
        if not math.isclose(item.marks_max, expected_max, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"Override marks_max for '{cid}' must be {expected_max}.")
        if item.marks_awarded < 0 or item.marks_awarded > expected_max + 1e-9:
            raise ValueError(
                f"Override marks for '{cid}' must be between 0 and the criterion maximum."
            )
        validated.append(item.model_copy(update={"marks_max": expected_max}))
    missing = set(rubric_marks) - seen
    if missing:
        raise ValueError(f"Missing override criterion ids: {sorted(missing)}")
    awarded = sum(item.marks_awarded for item in validated)
    if awarded > saved_question.marks + 1e-9:
        raise ValueError("Override marks exceed question maximum.")
    return validated, awarded


def _distribute_override_marks(
    saved_question: SavedExamQuestion,
    new_marks: float,
    reason: str,
) -> tuple[list[CriterionScore], float]:
    if new_marks < 0 or new_marks > saved_question.marks + 1e-9:
        raise ValueError("Override marks must be between 0 and the question maximum.")
    rationale = f"Teacher override: {reason}"
    rubric = saved_question.rubric
    if len(rubric) == 1:
        item = rubric[0]
        return [
            CriterionScore(
                criterion_id=item.criterion_id,
                marks_awarded=new_marks,
                marks_max=item.marks,
                rationale=rationale,
            )
        ], new_marks

    total_max = sum(item.marks for item in rubric)
    remaining = new_marks
    distributed: list[CriterionScore] = []
    for idx, item in enumerate(rubric):
        if idx == len(rubric) - 1:
            awarded = remaining
        else:
            awarded = round(new_marks * (item.marks / total_max), 4)
            remaining = round(remaining - awarded, 4)
        if awarded > item.marks + 1e-9:
            awarded = item.marks
        distributed.append(
            CriterionScore(
                criterion_id=item.criterion_id,
                marks_awarded=awarded,
                marks_max=item.marks,
                rationale=rationale,
            )
        )
    return distributed, sum(item.marks_awarded for item in distributed)


def apply_mark_override(
    report: EvaluationReport,
    *,
    exam: SavedExam,
    question_id: str,
    new_marks: float | None = None,
    criterion_scores: list[CriterionScore] | None = None,
    reason: str,
) -> EvaluationReport:
    """Override marks for one question and recalculate totals/summaries."""
    if new_marks is None and criterion_scores is None:
        raise ValueError("Provide new_marks or criterion_scores for an override.")
    if exam.exam_id != report.exam_id:
        raise ValueError(
            f"Exam '{exam.exam_id}' does not match report exam '{report.exam_id}'."
        )
    saved_question = next(
        (q for q in exam.questions if q.question_id == question_id), None
    )
    if saved_question is None:
        raise ValueError(f"Question '{question_id}' not found in saved exam.")
    try:
        index = next(
            i for i, g in enumerate(report.question_grades) if g.question_id == question_id
        )
    except StopIteration:
        raise ValueError(
            f"Question '{question_id}' not found in evaluation report."
        ) from None

    grade = report.question_grades[index]
    previous_marks = grade.marks_awarded
    previous_criteria = [item.model_copy() for item in grade.criterion_scores]
    if criterion_scores is not None:
        override_criteria, awarded = _validate_override_criteria(
            saved_question, criterion_scores
        )
    else:
        assert new_marks is not None
        override_criteria, awarded = _distribute_override_marks(
            saved_question, new_marks, reason
        )
    updated_grade = grade.model_copy(
        update={
            "marks_awarded": awarded,
            "marks_max": saved_question.marks,
            "criterion_scores": override_criteria,
            "teacher_override": True,
            "override_reason": reason,
            "needs_review": False,
        }
    )
    updated_grades = list(report.question_grades)
    updated_grades[index] = updated_grade

    topic_lookup = {s.objective_id: s.topic for s in report.objective_summaries}
    objective_summaries, bloom_summaries = _summarize_grades(updated_grades, topic_lookup)
    topic_by_objective = {s.objective_id: s.topic for s in objective_summaries}
    updated_grades = [
        grade.model_copy(
            update={
                "revision_objective_id": (
                    grade.objective_id if grade.marks_awarded < grade.marks_max else None
                ),
                "revision_topic": (
                    topic_by_objective.get(grade.objective_id, grade.revision_topic)
                    if grade.marks_awarded < grade.marks_max
                    else None
                ),
            }
        )
        for grade in updated_grades
    ]
    still_needs_review = any(g.needs_review for g in updated_grades)

    return report.model_copy(
        update={
            "question_grades": updated_grades,
            "total_marks_awarded": sum(g.marks_awarded for g in updated_grades),
            "total_marks_max": sum(g.marks_max for g in updated_grades),
            "objective_summaries": objective_summaries,
            "bloom_summaries": bloom_summaries,
            "overall_feedback": _overall_feedback(objective_summaries),
            "override_history": [
                *report.override_history,
                OverrideRecord(
                    question_id=question_id,
                    previous_marks=previous_marks,
                    new_marks=updated_grade.marks_awarded,
                    reason=reason,
                    criterion_scores=previous_criteria,
                ),
            ],
            "status": (
                EvaluationStatus.NEEDS_REVIEW
                if still_needs_review
                else EvaluationStatus.OVERRIDDEN
            ),
            "updated_at": utc_now(),
        }
    )
