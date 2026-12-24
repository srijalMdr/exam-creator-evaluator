"""Answer checking, semantic evaluation, and report generation module."""

from src.evaluation.evaluator import (
    evaluate_exam_submission,
    evaluate_short_answers_batch,
    grade_objective_question,
)
from src.evaluation.schemas import (
    EvaluationReport,
    EvaluationStatus,
    GeminiBatchEvaluationPayload,
    GeminiMarkingPointScore,
    GeminiShortAnswerGrade,
    MarkingPointEvaluation,
    QuestionEvaluation,
    QuestionTypeSummary,
    StudentAnswer,
    StudentSubmission,
)

__all__ = [
    "EvaluationReport",
    "EvaluationStatus",
    "GeminiBatchEvaluationPayload",
    "GeminiMarkingPointScore",
    "GeminiShortAnswerGrade",
    "MarkingPointEvaluation",
    "QuestionEvaluation",
    "QuestionTypeSummary",
    "StudentAnswer",
    "StudentSubmission",
    "evaluate_exam_submission",
    "evaluate_short_answers_batch",
    "grade_objective_question",
]
