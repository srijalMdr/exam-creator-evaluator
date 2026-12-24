"""Deterministic objective grading and batched Gemini short-answer evaluation."""

import json
import math
import re

from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import get_gemini_model
from src.evaluation.schemas import (
    EvaluationReport,
    EvaluationStatus,
    GeminiBatchEvaluationPayload,
    GeminiShortAnswerGrade,
    MarkingPointEvaluation,
    QuestionEvaluation,
    QuestionTypeSummary,
    StudentAnswer,
    StudentSubmission,
)
from src.generation.gemini_client import get_gemini_client, invoke_structured
from src.generation.schemas import ExamResult, MarkingPoint, Question, QuestionType


_FLOAT_TOLERANCE = 1e-6


def _normalize_optional_answer(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _normalize_criterion_text(value: str) -> str:
    """Normalize marking-point text for resilient matching without losing words."""
    lowered = value.lower().strip()
    collapsed = re.sub(r"\s+", " ", lowered)
    return collapsed.rstrip(".;:")


def _format_mcq_option(question: Question, label: str) -> str:
    if not question.options:
        return label
    for opt in question.options:
        if opt.label == label:
            return f"{opt.label}. {opt.text}"
    return label


def _format_error_safely(exc: Exception) -> str:
    """Produce a safe, concise error message without leaking API credentials."""
    raw = str(exc)
    lowered = raw.lower()

    if "gemini_api_key" in lowered or "google_api_key" in lowered or "api key" in lowered:
        return (
            "Gemini API key is missing or invalid. Configure GEMINI_API_KEY in .env "
            "to evaluate short-answer questions."
        )
    if any(token in lowered for token in ("429", "quota", "rate limit", "resource_exhausted")):
        return "Gemini API rate limit or quota was reached during short-answer evaluation."
    if any(
        token in lowered
        for token in (
            "connection",
            "timeout",
            "timed out",
            "unavailable",
            "503",
            "502",
            "name or service not known",
            "nodename nor servname",
        )
    ):
        return "Unable to reach the Gemini API for short-answer evaluation."
    if "malformed structured output" in lowered:
        return "Gemini returned malformed structured output during short-answer evaluation."
    if "aiza" in lowered or "secret" in lowered or len(raw) > 220:
        return "Short-answer evaluation failed due to an invalid or unexpected AI response."
    return raw


def _resolve_model_name(client: ChatGoogleGenerativeAI | None) -> str:
    if client is not None and getattr(client, "model", None):
        return str(client.model)
    return get_gemini_model()


def _build_unanswered_evaluation(question: Question) -> QuestionEvaluation:
    """Create a 0-mark evaluation record for any unanswered question."""
    display_correct = (
        (question.expected_answer or question.correct_answer)
        if question.question_type == QuestionType.SHORT_ANSWER
        else question.correct_answer
    )
    marking_point_evals = None
    if question.question_type == QuestionType.SHORT_ANSWER and question.marking_points:
        marking_point_evals = [
            MarkingPointEvaluation(
                point=mp.point,
                max_marks=mp.marks,
                awarded_marks=0.0,
                met=False,
                feedback="Not attempted (no answer submitted).",
            )
            for mp in question.marking_points
        ]

    return QuestionEvaluation(
        question_id=question.question_id,
        question_type=question.question_type,
        question_text=question.question_text,
        student_answer=None,
        correct_answer=display_correct,
        explanation=question.explanation,
        source_references=list(question.source_references),
        max_marks=question.marks,
        awarded_marks=0.0,
        status=EvaluationStatus.UNANSWERED,
        feedback="No answer was submitted for this question.",
        deduction_explanation="Full marks deducted because the question was left unanswered.",
        marking_point_evaluations=marking_point_evals,
    )


def _build_failed_evaluation(
    question: Question,
    student_answer: str,
    error_message: str,
) -> QuestionEvaluation:
    """Create an explicit failed-evaluation record without silently awarding marks."""
    display_correct = question.expected_answer or question.correct_answer
    return QuestionEvaluation(
        question_id=question.question_id,
        question_type=question.question_type,
        question_text=question.question_text,
        student_answer=student_answer,
        correct_answer=display_correct,
        explanation=question.explanation,
        source_references=list(question.source_references),
        max_marks=question.marks,
        awarded_marks=None,
        status=EvaluationStatus.EVALUATION_FAILED,
        feedback=(
            "Automated semantic evaluation could not be completed for this response. "
            "No marks were awarded."
        ),
        deduction_explanation=None,
        marking_point_evaluations=None,
        error_message=error_message,
    )


def grade_objective_question(
    question: Question,
    raw_answer: str | None,
) -> QuestionEvaluation:
    """Deterministically grade an MCQ or True/False question in Python."""
    if question.question_type not in {QuestionType.MCQ, QuestionType.TRUE_FALSE}:
        raise ValueError(
            f"Question '{question.question_id}' has type "
            f"'{question.question_type.value}' and cannot be graded objectively."
        )

    cleaned_answer = _normalize_optional_answer(raw_answer)
    if cleaned_answer is None:
        return _build_unanswered_evaluation(question)

    if question.question_type == QuestionType.MCQ:
        submitted_norm = cleaned_answer.upper()
        expected_norm = question.correct_answer.strip().upper()
        is_correct = submitted_norm == expected_norm
        stored_student_answer = (
            submitted_norm if submitted_norm in {"A", "B", "C", "D"} else cleaned_answer
        )
        correct_display = _format_mcq_option(question, expected_norm)
        if is_correct:
            feedback = f"Correct! Option {correct_display} matches the answer key."
            deduction = None
        else:
            submitted_display = (
                _format_mcq_option(question, submitted_norm)
                if submitted_norm in {"A", "B", "C", "D"}
                else cleaned_answer
            )
            feedback = f"Incorrect. You selected {submitted_display}."
            deduction = (
                f"Full marks deducted because '{submitted_display}' does not match "
                f"the correct option '{correct_display}'."
            )
    else:
        submitted_lower = cleaned_answer.lower()
        expected_lower = question.correct_answer.strip().lower()
        is_correct = submitted_lower == expected_lower
        if submitted_lower == "true":
            stored_student_answer = "True"
        elif submitted_lower == "false":
            stored_student_answer = "False"
        else:
            stored_student_answer = cleaned_answer

        if is_correct:
            feedback = f"Correct! '{question.correct_answer}' matches the answer key."
            deduction = None
        else:
            feedback = f"Incorrect. You answered '{stored_student_answer}'."
            deduction = (
                f"Full marks deducted because '{stored_student_answer}' does not match "
                f"the correct answer '{question.correct_answer}'."
            )

    return QuestionEvaluation(
        question_id=question.question_id,
        question_type=question.question_type,
        question_text=question.question_text,
        student_answer=stored_student_answer,
        correct_answer=question.correct_answer,
        explanation=question.explanation,
        source_references=list(question.source_references),
        max_marks=question.marks,
        awarded_marks=float(question.marks) if is_correct else 0.0,
        status=EvaluationStatus.CORRECT if is_correct else EvaluationStatus.INCORRECT,
        feedback=feedback,
        deduction_explanation=deduction,
    )


def _build_short_answer_batch_prompt(items: list[tuple[Question, str]]) -> str:
    """Build one compact prompt containing only required grading inputs."""
    payload_items = []
    for question, student_answer in items:
        payload_items.append(
            {
                "question_id": question.question_id,
                "question_text": question.question_text,
                "max_marks": question.marks,
                "expected_answer": question.expected_answer or question.correct_answer,
                "explanation": question.explanation,
                "marking_points": [
                    {"point": mp.point, "marks": mp.marks}
                    for mp in (question.marking_points or [])
                ],
                "student_answer": student_answer,
            }
        )

    serialized = json.dumps(payload_items, indent=2, ensure_ascii=False)
    return f"""You are a strict, fair, accurate exam answer evaluator.
Grade each short-answer student response semantically against its expected answer, explanation, and marking points.

## Grading Rules
1. Return exactly one evaluation per item using the exact `question_id` provided. Do NOT add or omit questions.
2. Award marks ONLY when the student's answer actually demonstrates the specific concept required by a marking point.
3. Accept semantically correct answers even when their wording differs from the expected answer (accurate paraphrases and equivalent terminology).
4. Do NOT award marks based solely on keyword overlap, vague phrasing, or loosely related wording.
5. Do NOT infer, extrapolate, or assume knowledge that the student has not explicitly demonstrated.
6. Distinguish closely related but different concepts carefully — for example, connecting individual devices/computers within a single network is NOT the same concept as connecting different networks.
7. Ignore irrelevant or nonsensical statements when evaluating any relevant portion of the answer; irrelevant claims neither earn marks nor automatically erase genuinely demonstrated points.
8. Award partial marks ONLY when the answer gives genuine, concrete evidence of partial understanding of that specific marking point — never as a consolation for mentioning a related word.
9. For each question, score EVERY marking point listed in `marking_points`:
   - Copy each marking point's exact `point` text into `marking_point_scores`.
   - Set `awarded_marks` between `0` and that marking point's `marks`.
   - Set `met` to `true` ONLY when the student earned full marks for that point, otherwise `false`.
   - Give concise, specific `feedback` explaining why marks were earned or deducted.
10. Set the question's `awarded_marks` equal to the exact sum of its `marking_point_scores` `awarded_marks`.
11. Never exceed `max_marks` or award negative marks.
12. Provide concise overall `feedback` for each answer. Whenever `awarded_marks < max_marks`, set `deduction_explanation` to clearly explain what was missing, imprecise, or incorrect. When full marks are earned, set `deduction_explanation` to `null`.

## Short-Answer Items to Evaluate
{serialized}
"""


def _match_marking_point_scores(
    expected_points: list[MarkingPoint],
    grade: GeminiShortAnswerGrade,
) -> list[MarkingPointEvaluation]:
    """Validate and align Gemini marking-point scores with authoritative rubric items."""
    if len(grade.marking_point_scores) != len(expected_points):
        raise ValueError(
            f"Question '{grade.question_id}' returned {len(grade.marking_point_scores)} "
            f"marking point scores, expected {len(expected_points)}."
        )

    expected_by_norm: dict[str, list[tuple[int, MarkingPoint]]] = {}
    for idx, mp in enumerate(expected_points):
        key = _normalize_criterion_text(mp.point)
        expected_by_norm.setdefault(key, []).append((idx, mp))

    matched: dict[int, MarkingPointEvaluation] = {}
    for score in grade.marking_point_scores:
        key = _normalize_criterion_text(score.point)
        candidates = expected_by_norm.get(key)
        if not candidates:
            raise ValueError(
                f"Question '{grade.question_id}' returned unrecognized marking point "
                f"'{score.point}'."
            )

        idx, expected_mp = candidates.pop(0)
        if score.awarded_marks < 0 or score.awarded_marks > expected_mp.marks + _FLOAT_TOLERANCE:
            raise ValueError(
                f"Question '{grade.question_id}' marking point score "
                f"({score.awarded_marks}) exceeds max marks ({expected_mp.marks})."
            )

        clamped = min(float(score.awarded_marks), float(expected_mp.marks))
        if math.isclose(clamped, 0.0, abs_tol=_FLOAT_TOLERANCE):
            clamped = 0.0

        matched[idx] = MarkingPointEvaluation(
            point=expected_mp.point,
            max_marks=expected_mp.marks,
            awarded_marks=round(clamped, 4),
            met=score.met,
            feedback=score.feedback,
        )

    if len(matched) != len(expected_points):
        raise ValueError(
            f"Question '{grade.question_id}' is missing scores for one or more marking points."
        )

    return [matched[idx] for idx in range(len(expected_points))]


def _validate_and_convert_short_answer_grade(
    question: Question,
    student_answer: str,
    grade: GeminiShortAnswerGrade,
) -> QuestionEvaluation:
    """Validate Gemini's structured grade against Question rules and build QuestionEvaluation."""
    if grade.question_id != question.question_id:
        raise ValueError(
            f"Mismatched question_id in grade: expected '{question.question_id}', "
            f"got '{grade.question_id}'."
        )

    expected_points = question.marking_points or []
    if not expected_points:
        raise ValueError(
            f"Question '{question.question_id}' has no marking_points for evaluation."
        )

    point_evals = _match_marking_point_scores(expected_points, grade)
    points_awarded_sum = sum(mp.awarded_marks for mp in point_evals)

    if grade.awarded_marks < 0 or grade.awarded_marks > question.marks + _FLOAT_TOLERANCE:
        raise ValueError(
            f"Question '{question.question_id}' awarded_marks ({grade.awarded_marks}) "
            f"is out of range [0, {question.marks}]."
        )

    if not math.isclose(
        points_awarded_sum, grade.awarded_marks, rel_tol=1e-6, abs_tol=_FLOAT_TOLERANCE
    ):
        raise ValueError(
            f"Question '{question.question_id}' awarded_marks ({grade.awarded_marks}) "
            f"does not match sum of marking point scores ({points_awarded_sum})."
        )

    final_awarded = round(min(points_awarded_sum, float(question.marks)), 4)
    if math.isclose(final_awarded, 0.0, abs_tol=_FLOAT_TOLERANCE):
        final_awarded = 0.0

    if math.isclose(final_awarded, question.marks, abs_tol=_FLOAT_TOLERANCE):
        final_awarded = float(question.marks)
        status = EvaluationStatus.CORRECT
        deduction = None
    elif math.isclose(final_awarded, 0.0, abs_tol=_FLOAT_TOLERANCE):
        status = EvaluationStatus.INCORRECT
        deduction = grade.deduction_explanation
    else:
        status = EvaluationStatus.PARTIAL
        deduction = grade.deduction_explanation

    if status != EvaluationStatus.CORRECT and not deduction:
        missed = [mp.point for mp in point_evals if mp.awarded_marks < mp.max_marks - _FLOAT_TOLERANCE]
        if missed:
            deduction = "Marks were deducted for incomplete coverage of: " + "; ".join(missed) + "."

    return QuestionEvaluation(
        question_id=question.question_id,
        question_type=question.question_type,
        question_text=question.question_text,
        student_answer=student_answer,
        correct_answer=question.expected_answer or question.correct_answer,
        explanation=question.explanation,
        source_references=list(question.source_references),
        max_marks=question.marks,
        awarded_marks=final_awarded,
        status=status,
        feedback=grade.feedback,
        deduction_explanation=deduction,
        marking_point_evaluations=point_evals,
    )


def evaluate_short_answers_batch(
    items: list[tuple[Question, str]],
    client: ChatGoogleGenerativeAI | None = None,
) -> tuple[dict[str, QuestionEvaluation], str | None, str | None]:
    """Evaluate all answered short-answer questions in a single batched Gemini call.

    Returns:
        Tuple of (evaluations_by_question_id, batch_error_message, model_name).
    """
    if not items:
        return {}, None, None

    item_map = {question.question_id: (question, answer) for question, answer in items}
    prompt = _build_short_answer_batch_prompt(items)
    model_name: str | None = None

    try:
        active_client = client if client is not None else get_gemini_client()
        model_name = _resolve_model_name(active_client)
        payload = invoke_structured(
            prompt=prompt,
            schema=GeminiBatchEvaluationPayload,
            client=active_client,
        )
    except Exception as exc:
        safe_error = _format_error_safely(exc)
        failed = {
            qid: _build_failed_evaluation(question, answer, safe_error)
            for qid, (question, answer) in item_map.items()
        }
        return failed, safe_error, model_name

    grades_by_id: dict[str, GeminiShortAnswerGrade] = {}
    duplicate_ids: set[str] = set()
    unexpected_ids: list[str] = []

    for grade in payload.evaluations:
        if grade.question_id not in item_map:
            unexpected_ids.append(grade.question_id)
            continue
        if grade.question_id in grades_by_id:
            duplicate_ids.add(grade.question_id)
            continue
        grades_by_id[grade.question_id] = grade

    results: dict[str, QuestionEvaluation] = {}
    errors: list[str] = []

    if unexpected_ids:
        errors.append(
            "Gemini returned evaluation(s) for unexpected question ID(s): "
            + ", ".join(sorted(set(unexpected_ids)))
            + "."
        )

    for qid, (question, student_answer) in item_map.items():
        if qid in duplicate_ids:
            msg = f"Gemini returned duplicate evaluation entries for '{qid}'."
            errors.append(msg)
            results[qid] = _build_failed_evaluation(question, student_answer, msg)
            continue

        grade = grades_by_id.get(qid)
        if grade is None:
            msg = f"Gemini omitted the evaluation for short-answer question '{qid}'."
            errors.append(msg)
            results[qid] = _build_failed_evaluation(question, student_answer, msg)
            continue

        try:
            results[qid] = _validate_and_convert_short_answer_grade(
                question=question,
                student_answer=student_answer,
                grade=grade,
            )
        except Exception as exc:
            safe_error = _format_error_safely(exc)
            errors.append(safe_error)
            results[qid] = _build_failed_evaluation(question, student_answer, safe_error)

    batch_error = " ".join(dict.fromkeys(errors)) if errors else None
    return results, batch_error, model_name


def _build_type_summaries(
    evaluations: list[QuestionEvaluation],
) -> list[QuestionTypeSummary]:
    ordered_types: list[QuestionType] = []
    for item in evaluations:
        if item.question_type not in ordered_types:
            ordered_types.append(item.question_type)

    summaries: list[QuestionTypeSummary] = []
    for q_type in ordered_types:
        group = [item for item in evaluations if item.question_type == q_type]
        evaluated = [
            item for item in group if item.status != EvaluationStatus.EVALUATION_FAILED
        ]
        summaries.append(
            QuestionTypeSummary(
                question_type=q_type,
                question_count=len(group),
                evaluated_count=len(evaluated),
                failed_count=len(group) - len(evaluated),
                unanswered_count=sum(
                    1 for item in group if item.status == EvaluationStatus.UNANSWERED
                ),
                awarded_marks=round(
                    sum(item.awarded_marks for item in evaluated if item.awarded_marks is not None),
                    4,
                ),
                possible_marks=round(sum(item.max_marks for item in evaluated), 4),
                max_marks=round(sum(item.max_marks for item in group), 4),
            )
        )
    return summaries


def _build_overall_feedback(
    total_awarded: float,
    total_max: float,
    evaluated_max: float,
    unanswered_count: int,
    failed_count: int,
    type_summaries: list[QuestionTypeSummary],
) -> str:
    if failed_count > 0:
        parts = [
            f"Evaluation is incomplete: {failed_count} short-answer question(s) could not be evaluated."
        ]
        if evaluated_max > 0:
            parts.append(
                f"Currently graded questions score {total_awarded:g} / {evaluated_max:g} marks."
            )
        if unanswered_count > 0:
            parts.append(f"{unanswered_count} question(s) were left unanswered (0 marks).")
        parts.append("Review the failed question details and retry evaluation.")
        return " ".join(parts)

    pct = (total_awarded / total_max * 100.0) if total_max > 0 else 0.0
    parts = [f"You scored {total_awarded:g} / {total_max:g} marks ({pct:.1f}%)."]

    if unanswered_count > 0:
        parts.append(
            f"{unanswered_count} question(s) were left unanswered and received 0 marks."
        )

    weak_types = [
        summary.question_type.value
        for summary in type_summaries
        if summary.possible_marks > 0 and (summary.awarded_marks / summary.possible_marks) < 0.6
    ]
    strong_types = [
        summary.question_type.value
        for summary in type_summaries
        if summary.possible_marks > 0 and (summary.awarded_marks / summary.possible_marks) >= 0.8
    ]

    if strong_types:
        parts.append(f"Strong performance on: {', '.join(strong_types)}.")
    if weak_types:
        parts.append(
            f"Focus review on: {', '.join(weak_types)} (see per-question explanations and deductions)."
        )
    elif not unanswered_count and pct >= 80.0:
        parts.append("Great understanding of the chapter material.")

    return " ".join(parts)


def _normalize_submission(
    exam_result: ExamResult,
    submission: StudentSubmission | dict[str, str | None],
) -> dict[str, str | None]:
    if isinstance(submission, dict):
        validated = StudentSubmission(
            answers=[
                StudentAnswer(question_id=qid, answer=ans)
                for qid, ans in submission.items()
            ]
        )
    elif isinstance(submission, StudentSubmission):
        validated = submission
    else:
        raise ValueError(
            "submission must be a StudentSubmission or dict mapping question_id to answer."
        )

    answer_map = validated.to_answer_map()
    valid_qids = {question.question_id for question in exam_result.questions}
    unknown_qids = sorted(set(answer_map.keys()) - valid_qids)
    if unknown_qids:
        raise ValueError(
            "Submission contains unknown question_id(s): " + ", ".join(unknown_qids) + "."
        )
    return answer_map


def evaluate_exam_submission(
    exam_result: ExamResult,
    submission: StudentSubmission | dict[str, str | None],
    client: ChatGoogleGenerativeAI | None = None,
) -> EvaluationReport:
    """Evaluate a student submission against an ExamResult, matching by question_id."""
    if not isinstance(exam_result, ExamResult):
        raise ValueError("exam_result must be an ExamResult instance.")

    answer_map = _normalize_submission(exam_result, submission)
    evaluations_by_qid: dict[str, QuestionEvaluation] = {}
    short_answer_batch: list[tuple[Question, str]] = []

    for question in exam_result.questions:
        raw_answer = answer_map.get(question.question_id)
        cleaned = _normalize_optional_answer(raw_answer)

        if question.question_type in {QuestionType.MCQ, QuestionType.TRUE_FALSE}:
            evaluations_by_qid[question.question_id] = grade_objective_question(
                question, cleaned
            )
        elif question.question_type == QuestionType.SHORT_ANSWER:
            if cleaned is None:
                evaluations_by_qid[question.question_id] = _build_unanswered_evaluation(
                    question
                )
            else:
                short_answer_batch.append((question, cleaned))
        else:
            raise ValueError(f"Unsupported question type: '{question.question_type}'.")

    gemini_called = False
    batch_error: str | None = None
    model_name: str | None = None

    if short_answer_batch:
        gemini_called = True
        sa_evals, batch_error, model_name = evaluate_short_answers_batch(
            items=short_answer_batch,
            client=client,
        )
        evaluations_by_qid.update(sa_evals)

    ordered_evals = [
        evaluations_by_qid[question.question_id] for question in exam_result.questions
    ]
    total_max = round(sum(item.max_marks for item in ordered_evals), 4)
    evaluated_items = [
        item for item in ordered_evals if item.status != EvaluationStatus.EVALUATION_FAILED
    ]
    evaluated_max = round(sum(item.max_marks for item in evaluated_items), 4)
    total_awarded = round(
        sum(item.awarded_marks for item in evaluated_items if item.awarded_marks is not None),
        4,
    )
    unanswered_count = sum(
        1 for item in ordered_evals if item.status == EvaluationStatus.UNANSWERED
    )
    failed_count = sum(
        1 for item in ordered_evals if item.status == EvaluationStatus.EVALUATION_FAILED
    )
    is_complete = failed_count == 0
    percentage = (
        round((total_awarded / total_max) * 100.0, 2)
        if is_complete and total_max > 0
        else None
    )
    type_summaries = _build_type_summaries(ordered_evals)
    overall_feedback = _build_overall_feedback(
        total_awarded=total_awarded,
        total_max=total_max,
        evaluated_max=evaluated_max,
        unanswered_count=unanswered_count,
        failed_count=failed_count,
        type_summaries=type_summaries,
    )

    return EvaluationReport(
        question_evaluations=ordered_evals,
        total_max_marks=total_max,
        evaluated_max_marks=evaluated_max,
        total_awarded_marks=total_awarded,
        percentage=percentage,
        unanswered_count=unanswered_count,
        failed_count=failed_count,
        is_complete=is_complete,
        gemini_called=gemini_called,
        type_summaries=type_summaries,
        overall_feedback=overall_feedback,
        error_message=batch_error,
        model_name=model_name,
    )
