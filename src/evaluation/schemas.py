"""Pydantic schemas for saved exams, submissions, grading, and evaluation reports."""

from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from src.generation.schemas import (
    BloomLevel,
    Difficulty,
    ExamGenerationRequest,
    ExamResult,
    LearningObjective,
    MCQOption,
    MarkingPoint,
    Question,
    QuestionType,
    RubricCriterion,
    SourceReference,
    enrich_question_for_evaluation,
)


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_exam_id() -> str:
    """Generate a unique exam identifier."""
    return f"exam_{uuid4().hex[:12]}"


def _clean_required(value: str, message: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(message)
    return cleaned


def _require_unique(values: list[str], message: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(message)


class EvaluationStatus(str, Enum):
    """Lifecycle status for a stored evaluation."""

    PENDING = "pending"
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    OVERRIDDEN = "overridden"


class SavedExamQuestion(BaseModel):
    """Question shape persisted in paper.json / MongoDB exams collection."""

    question_id: str
    question_type: QuestionType
    difficulty: Difficulty
    question_text: str
    marks: float = Field(..., gt=0)
    correct_answer: str
    explanation: str
    source_references: list[SourceReference] = Field(..., min_length=1)
    objective_id: str
    bloom_level: BloomLevel
    rubric: list[RubricCriterion] = Field(..., min_length=1)
    options: list[MCQOption] | None = None
    expected_answer: str | None = None
    marking_points: list[MarkingPoint] | None = None

    @model_validator(mode="after")
    def validate_saved_question(self) -> "SavedExamQuestion":
        _require_unique(
            [item.criterion_id for item in self.rubric],
            "Rubric criterion ids must be unique.",
        )
        rubric_total = sum(item.marks for item in self.rubric)
        if not math.isclose(rubric_total, self.marks, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Rubric total ({rubric_total}) must equal max marks ({self.marks})."
            )
        if (
            self.question_type in {QuestionType.MCQ, QuestionType.TRUE_FALSE}
            and len(self.rubric) != 1
        ):
            raise ValueError(
                f"{self.question_type.value} must have exactly one rubric criterion."
            )
        return self


class SavedExam(BaseModel):
    """Canonical saved exam paper offered as paper.json and stored in MongoDB."""

    exam_id: str
    title: str
    source_filename: str
    created_at: datetime = Field(default_factory=utc_now)
    request: ExamGenerationRequest
    objectives: list[LearningObjective] = Field(..., min_length=1)
    questions: list[SavedExamQuestion] = Field(..., min_length=1)
    total_marks: float = Field(..., ge=0)
    model_name: str
    insufficient_context: bool = False
    message: str | None = None

    @model_validator(mode="after")
    def validate_saved_exam(self) -> "SavedExam":
        _require_unique(
            [q.question_id for q in self.questions],
            "Saved exam questions must have unique question_id values.",
        )
        objective_ids = {obj.objective_id for obj in self.objectives}
        if len(objective_ids) != len(self.objectives):
            raise ValueError("Saved exam objectives must have unique objective_id values.")
        for question in self.questions:
            if question.objective_id not in objective_ids:
                raise ValueError(
                    f"Question '{question.question_id}' maps to unknown objective_id "
                    f"'{question.objective_id}'."
                )
            if not any(ref.chunk_text for ref in question.source_references):
                raise ValueError(
                    f"Question '{question.question_id}' is missing cited chunk text."
                )
        computed = sum(q.marks for q in self.questions)
        if not math.isclose(computed, self.total_marks, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"total_marks ({self.total_marks}) does not match question sum ({computed})."
            )
        return self


class StudentRecord(BaseModel):
    """Registered student used for submissions and history."""

    student_id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    class_section: str = Field(..., min_length=1)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("student_id", "name", "class_section")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        return _clean_required(value, "Student fields cannot be blank.")


class StudentAnswer(BaseModel):
    """One student response for a single question."""

    question_id: str
    answer_text: str = ""

    @field_validator("question_id")
    @classmethod
    def validate_question_id(cls, value: str) -> str:
        return _clean_required(value, "question_id cannot be blank.")


class AnswerSubmission(BaseModel):
    """Student answers for one exam attempt."""

    exam_id: str
    student_id: str
    attempt: int = Field(..., ge=1)
    answers: list[StudentAnswer] = Field(default_factory=list)
    submitted_at: datetime = Field(default_factory=utc_now)

    @field_validator("exam_id", "student_id")
    @classmethod
    def validate_ids(cls, value: str) -> str:
        return _clean_required(value, "exam_id and student_id cannot be blank.")

    @model_validator(mode="after")
    def validate_unique_answers(self) -> "AnswerSubmission":
        _require_unique(
            [item.question_id for item in self.answers],
            "Submission contains duplicate question_id values.",
        )
        return self


class CriterionScore(BaseModel):
    """Score awarded for one rubric criterion."""

    criterion_id: str
    marks_awarded: float = Field(..., ge=0)
    marks_max: float = Field(..., gt=0)
    rationale: str = ""
    needs_review: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> "CriterionScore":
        if self.marks_awarded > self.marks_max + 1e-9:
            raise ValueError(
                f"marks_awarded ({self.marks_awarded}) exceeds marks_max ({self.marks_max})."
            )
        return self


class QuestionGrade(BaseModel):
    """Per-question grading result with feedback and references."""

    question_id: str
    objective_id: str
    bloom_level: BloomLevel
    question_type: QuestionType
    marks_awarded: float = Field(..., ge=0)
    marks_max: float = Field(..., gt=0)
    criterion_scores: list[CriterionScore] = Field(default_factory=list)
    what_was_right: str = ""
    what_was_missing_or_wrong: str = ""
    revision_objective_id: str | None = None
    revision_topic: str | None = None
    needs_review: bool = False
    source_references: list[SourceReference] = Field(default_factory=list)
    teacher_override: bool = False
    override_reason: str | None = None

    @model_validator(mode="after")
    def validate_question_grade(self) -> "QuestionGrade":
        if self.marks_awarded > self.marks_max + 1e-9:
            raise ValueError("Question marks_awarded cannot exceed marks_max.")
        if self.criterion_scores:
            computed = sum(item.marks_awarded for item in self.criterion_scores)
            if not math.isclose(computed, self.marks_awarded, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"Question '{self.question_id}' marks_awarded ({self.marks_awarded}) "
                    f"does not match criterion sum ({computed})."
                )
        return self


class OverrideRecord(BaseModel):
    """Teacher override history entry."""

    question_id: str
    previous_marks: float
    new_marks: float
    reason: str
    overridden_at: datetime = Field(default_factory=utc_now)
    criterion_scores: list[CriterionScore] | None = None

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        return _clean_required(value, "Override reason is required.")


class ObjectiveScoreSummary(BaseModel):
    """Aggregated marks for one syllabus objective."""

    objective_id: str
    topic: str
    marks_awarded: float
    marks_max: float


class BloomScoreSummary(BaseModel):
    """Aggregated marks for one Bloom level."""

    bloom_level: BloomLevel
    marks_awarded: float
    marks_max: float


class EvaluationReport(BaseModel):
    """Full evaluation report for one student attempt."""

    evaluation_id: str = Field(default_factory=lambda: f"eval_{uuid4().hex[:12]}")
    exam_id: str
    student_id: str
    attempt: int = Field(..., ge=1)
    status: EvaluationStatus = EvaluationStatus.COMPLETED
    model_name: str | None = None
    prompt_version: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    question_grades: list[QuestionGrade] = Field(default_factory=list)
    total_marks_awarded: float = 0.0
    total_marks_max: float = 0.0
    objective_summaries: list[ObjectiveScoreSummary] = Field(default_factory=list)
    bloom_summaries: list[BloomScoreSummary] = Field(default_factory=list)
    overall_feedback: str = ""
    override_history: list[OverrideRecord] = Field(default_factory=list)
    api_error: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def migrate_failed_status(cls, value: Any) -> Any:
        """Load old saved records that used the removed 'failed' status."""
        return EvaluationStatus.NEEDS_REVIEW if value == "failed" else value

    @model_validator(mode="after")
    def validate_totals(self) -> "EvaluationReport":
        if self.question_grades:
            awarded = sum(g.marks_awarded for g in self.question_grades)
            maximum = sum(g.marks_max for g in self.question_grades)
            if not math.isclose(awarded, self.total_marks_awarded, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("total_marks_awarded does not match question grades.")
            if not math.isclose(maximum, self.total_marks_max, rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("total_marks_max does not match question grades.")
        return self


class GeminiCriterionResult(BaseModel):
    """Structured Gemini output for one rubric criterion."""

    criterion_id: str
    marks_awarded: float = Field(..., ge=0)
    rationale: str = ""
    needs_review: bool = False


class GeminiQuestionResult(BaseModel):
    """Structured Gemini output for one written question."""

    question_id: str
    criterion_scores: list[GeminiCriterionResult] = Field(default_factory=list)
    what_was_right: str = ""
    what_was_missing_or_wrong: str = ""
    needs_review: bool = False


class GeminiBatchGradingPayload(BaseModel):
    """Batched structured output for all written answers of one student."""

    question_results: list[GeminiQuestionResult] = Field(default_factory=list)


def question_to_saved(question: Question) -> SavedExamQuestion:
    """Convert an enriched generation Question into a persistable SavedExamQuestion."""
    enriched = enrich_question_for_evaluation(question)
    if not enriched.objective_id:
        raise ValueError(f"Question '{enriched.question_id}' is missing objective_id.")
    if enriched.bloom_level is None or not enriched.rubric:
        raise ValueError(f"Question '{enriched.question_id}' is missing bloom_level or rubric.")
    if not any(ref.chunk_text for ref in enriched.source_references):
        raise ValueError(f"Question '{enriched.question_id}' is missing cited chunk text.")
    return SavedExamQuestion.model_validate(enriched.model_dump())


def build_saved_exam(
    *,
    exam_result: Any,
    title: str,
    source_filename: str,
    objectives: list[LearningObjective],
    exam_id: str | None = None,
) -> SavedExam:
    """Build a SavedExam from an ExamResult after syllabus mapping."""
    if not isinstance(exam_result, ExamResult):
        raise TypeError("exam_result must be an ExamResult instance.")
    return SavedExam(
        exam_id=exam_id or new_exam_id(),
        title=title,
        source_filename=source_filename,
        request=exam_result.request,
        objectives=objectives,
        questions=[question_to_saved(q) for q in exam_result.questions],
        total_marks=exam_result.total_marks,
        model_name=exam_result.model_name,
        insufficient_context=exam_result.insufficient_context,
        message=exam_result.message,
    )
