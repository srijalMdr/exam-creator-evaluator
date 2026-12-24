"""Pydantic schemas for student answer submissions and evaluation reports."""

from enum import Enum
import math

from pydantic import BaseModel, Field, field_validator, model_validator

from src.generation.schemas import QuestionType, SourceReference


_FLOAT_TOLERANCE = 1e-6


class EvaluationStatus(str, Enum):
    """Grading status for a single submitted exam question."""

    CORRECT = "Correct"
    PARTIAL = "Partial"
    INCORRECT = "Incorrect"
    UNANSWERED = "Unanswered"
    EVALUATION_FAILED = "Evaluation Failed"


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


def _validate_finite_number(value: float, label: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    return float(value)


class StudentAnswer(BaseModel):
    """A single student response keyed by question_id."""

    question_id: str = Field(..., min_length=1)
    answer: str | None = Field(default=None)

    @field_validator("question_id")
    @classmethod
    def validate_question_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question_id cannot be empty or whitespace only.")
        return cleaned

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, value: str | None) -> str | None:
        return _clean_optional_text(value)


class StudentSubmission(BaseModel):
    """Collection of student answers keyed uniquely by question_id."""

    answers: list[StudentAnswer] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_unique_question_ids(self) -> "StudentSubmission":
        seen: set[str] = set()
        for item in self.answers:
            if item.question_id in seen:
                raise ValueError(
                    f"Duplicate answer provided for question_id '{item.question_id}'."
                )
            seen.add(item.question_id)
        return self

    def to_answer_map(self) -> dict[str, str | None]:
        """Return a mapping of question_id -> cleaned student answer (or None)."""
        return {item.question_id: item.answer for item in self.answers}


class GeminiMarkingPointScore(BaseModel):
    """Structured per-criterion score returned by Gemini for a short answer."""

    point: str = Field(..., min_length=1)
    awarded_marks: float = Field(..., ge=0)
    met: bool
    feedback: str = Field(..., min_length=1)

    @field_validator("point", "feedback")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("awarded_marks")
    @classmethod
    def validate_awarded_marks(cls, value: float) -> float:
        return _validate_finite_number(value, "awarded_marks")


class GeminiShortAnswerGrade(BaseModel):
    """Structured semantic grade returned by Gemini for one short-answer question."""

    question_id: str = Field(..., min_length=1)
    marking_point_scores: list[GeminiMarkingPointScore] = Field(..., min_length=1)
    awarded_marks: float = Field(..., ge=0)
    feedback: str = Field(..., min_length=1)
    deduction_explanation: str | None = Field(default=None)

    @field_validator("question_id", "feedback")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("deduction_explanation")
    @classmethod
    def validate_deduction(cls, value: str | None) -> str | None:
        return _clean_optional_text(value)

    @field_validator("awarded_marks")
    @classmethod
    def validate_awarded_marks(cls, value: float) -> float:
        return _validate_finite_number(value, "awarded_marks")


class GeminiBatchEvaluationPayload(BaseModel):
    """Structured batch response returned by Gemini for all answered short answers."""

    evaluations: list[GeminiShortAnswerGrade] = Field(default_factory=list)


class MarkingPointEvaluation(BaseModel):
    """Validated grading result for a single short-answer marking criterion."""

    point: str = Field(..., min_length=1)
    max_marks: float = Field(..., gt=0)
    awarded_marks: float = Field(..., ge=0)
    met: bool
    feedback: str = Field(..., min_length=1)

    @field_validator("point", "feedback")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("max_marks", "awarded_marks")
    @classmethod
    def validate_finite_marks(cls, value: float) -> float:
        return _validate_finite_number(value, "marks")

    @model_validator(mode="after")
    def validate_bounds(self) -> "MarkingPointEvaluation":
        if self.awarded_marks > self.max_marks + _FLOAT_TOLERANCE:
            raise ValueError(
                f"Marking point awarded_marks ({self.awarded_marks}) cannot exceed "
                f"max_marks ({self.max_marks})."
            )
        return self


class QuestionEvaluation(BaseModel):
    """Validated evaluation outcome for a single exam question."""

    question_id: str = Field(..., min_length=1)
    question_type: QuestionType
    question_text: str = Field(..., min_length=1)
    student_answer: str | None = Field(default=None)
    correct_answer: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    source_references: list[SourceReference] = Field(default_factory=list)
    max_marks: float = Field(..., gt=0)
    awarded_marks: float | None = Field(default=None, ge=0)
    status: EvaluationStatus
    feedback: str = Field(..., min_length=1)
    deduction_explanation: str | None = Field(default=None)
    marking_point_evaluations: list[MarkingPointEvaluation] | None = Field(default=None)
    error_message: str | None = Field(default=None)

    @field_validator("question_id", "question_text", "correct_answer", "explanation", "feedback")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("student_answer", "deduction_explanation", "error_message")
    @classmethod
    def validate_optional_text(cls, value: str | None) -> str | None:
        return _clean_optional_text(value)

    @field_validator("max_marks")
    @classmethod
    def validate_max_marks(cls, value: float) -> float:
        return _validate_finite_number(value, "max_marks")

    @field_validator("awarded_marks")
    @classmethod
    def validate_awarded_marks(cls, value: float | None) -> float | None:
        if value is None:
            return None
        return _validate_finite_number(value, "awarded_marks")

    @model_validator(mode="after")
    def validate_evaluation_consistency(self) -> "QuestionEvaluation":
        if self.status == EvaluationStatus.EVALUATION_FAILED:
            if self.awarded_marks is not None:
                raise ValueError(
                    "awarded_marks must be None when status is EVALUATION_FAILED."
                )
        else:
            if self.awarded_marks is None:
                raise ValueError(
                    f"awarded_marks is required when status is '{self.status.value}'."
                )
            if self.awarded_marks > self.max_marks + _FLOAT_TOLERANCE:
                raise ValueError(
                    f"awarded_marks ({self.awarded_marks}) cannot exceed "
                    f"max_marks ({self.max_marks})."
                )
            if self.status == EvaluationStatus.UNANSWERED and not math.isclose(
                self.awarded_marks, 0.0, abs_tol=_FLOAT_TOLERANCE
            ):
                raise ValueError("Unanswered questions must receive 0 marks.")

        if self.marking_point_evaluations:
            points_max_total = sum(mp.max_marks for mp in self.marking_point_evaluations)
            if not math.isclose(
                points_max_total, self.max_marks, rel_tol=1e-6, abs_tol=_FLOAT_TOLERANCE
            ):
                raise ValueError(
                    f"Marking point max_marks total ({points_max_total}) must equal "
                    f"question max_marks ({self.max_marks})."
                )

            if self.awarded_marks is not None:
                points_awarded_total = sum(
                    mp.awarded_marks for mp in self.marking_point_evaluations
                )
                if not math.isclose(
                    points_awarded_total,
                    self.awarded_marks,
                    rel_tol=1e-6,
                    abs_tol=_FLOAT_TOLERANCE,
                ):
                    raise ValueError(
                        f"Marking point awarded_marks total ({points_awarded_total}) must "
                        f"equal question awarded_marks ({self.awarded_marks})."
                    )

        return self


class QuestionTypeSummary(BaseModel):
    """Score breakdown for a single question type."""

    question_type: QuestionType
    question_count: int = Field(..., ge=0)
    evaluated_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    unanswered_count: int = Field(..., ge=0)
    awarded_marks: float = Field(..., ge=0)
    possible_marks: float = Field(..., ge=0)
    max_marks: float = Field(..., ge=0)


class EvaluationReport(BaseModel):
    """Aggregated exam evaluation report for display in the Streamlit UI."""

    question_evaluations: list[QuestionEvaluation] = Field(default_factory=list)
    total_max_marks: float = Field(..., ge=0)
    evaluated_max_marks: float = Field(..., ge=0)
    total_awarded_marks: float = Field(..., ge=0)
    percentage: float | None = Field(default=None, ge=0, le=100)
    unanswered_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    is_complete: bool = True
    gemini_called: bool = False
    type_summaries: list[QuestionTypeSummary] = Field(default_factory=list)
    overall_feedback: str = Field(..., min_length=1)
    error_message: str | None = Field(default=None)
    model_name: str | None = Field(default=None)

    @model_validator(mode="after")
    def validate_report_integrity(self) -> "EvaluationReport":
        seen_ids: set[str] = set()
        for item in self.question_evaluations:
            if item.question_id in seen_ids:
                raise ValueError(
                    f"Duplicate question_id in evaluation report: '{item.question_id}'."
                )
            seen_ids.add(item.question_id)

        computed_total_max = sum(item.max_marks for item in self.question_evaluations)
        if not math.isclose(
            computed_total_max, self.total_max_marks, rel_tol=1e-6, abs_tol=_FLOAT_TOLERANCE
        ):
            raise ValueError(
                f"total_max_marks ({self.total_max_marks}) does not match "
                f"sum of question max_marks ({computed_total_max})."
            )

        evaluated_items = [
            item
            for item in self.question_evaluations
            if item.status != EvaluationStatus.EVALUATION_FAILED
        ]
        computed_evaluated_max = sum(item.max_marks for item in evaluated_items)
        if not math.isclose(
            computed_evaluated_max,
            self.evaluated_max_marks,
            rel_tol=1e-6,
            abs_tol=_FLOAT_TOLERANCE,
        ):
            raise ValueError(
                f"evaluated_max_marks ({self.evaluated_max_marks}) does not match "
                f"sum of evaluated question max_marks ({computed_evaluated_max})."
            )

        computed_awarded = sum(
            item.awarded_marks for item in evaluated_items if item.awarded_marks is not None
        )
        if not math.isclose(
            computed_awarded,
            self.total_awarded_marks,
            rel_tol=1e-6,
            abs_tol=_FLOAT_TOLERANCE,
        ):
            raise ValueError(
                f"total_awarded_marks ({self.total_awarded_marks}) does not match "
                f"sum of evaluated awarded_marks ({computed_awarded})."
            )

        if self.total_awarded_marks > self.evaluated_max_marks + _FLOAT_TOLERANCE:
            raise ValueError(
                "total_awarded_marks cannot exceed evaluated_max_marks."
            )

        actual_unanswered = sum(
            1 for item in self.question_evaluations if item.status == EvaluationStatus.UNANSWERED
        )
        if self.unanswered_count != actual_unanswered:
            raise ValueError(
                f"unanswered_count ({self.unanswered_count}) does not match actual "
                f"unanswered questions ({actual_unanswered})."
            )

        actual_failed = sum(
            1
            for item in self.question_evaluations
            if item.status == EvaluationStatus.EVALUATION_FAILED
        )
        if self.failed_count != actual_failed:
            raise ValueError(
                f"failed_count ({self.failed_count}) does not match actual "
                f"failed questions ({actual_failed})."
            )

        if self.is_complete != (self.failed_count == 0):
            raise ValueError("is_complete must reflect whether failed_count is 0.")

        if not self.is_complete and self.percentage is not None:
            raise ValueError("percentage must be None when evaluation is incomplete.")

        return self
