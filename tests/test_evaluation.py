"""Unit tests for deterministic objective grading and batched short-answer evaluation."""

from unittest.mock import patch

from pydantic import ValidationError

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
    StudentAnswer,
    StudentSubmission,
)
from src.generation.schemas import (
    Difficulty,
    ExamGenerationRequest,
    ExamResult,
    MCQOption,
    MarkingPoint,
    Question,
    QuestionType,
    SourceReference,
)


class FakeStructuredRunnable:
    """Minimal runnable mimicking client.with_structured_output(schema)."""

    def __init__(self, response, captured_prompts: list[str], error: Exception | None = None):
        self.response = response
        self.captured_prompts = captured_prompts
        self.error = error

    def invoke(self, prompt: str):
        self.captured_prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


class FakeGeminiClient:
    """Minimal fake Gemini client that tracks structured invocations."""

    def __init__(self, response=None, error: Exception | None = None, model: str = "fake-gemini"):
        self.response = response
        self.error = error
        self.model = model
        self.captured_prompts: list[str] = []
        self.call_count = 0

    def with_structured_output(self, schema):
        self.call_count += 1
        return FakeStructuredRunnable(
            response=self.response,
            captured_prompts=self.captured_prompts,
            error=self.error,
        )


def _build_sample_exam(include_short_answers: bool = True) -> ExamResult:
    questions = [
        Question(
            question_id="Q1",
            question_type=QuestionType.MCQ,
            difficulty=Difficulty.MEDIUM,
            question_text="Which organelle produces ATP?",
            marks=1.0,
            correct_answer="A",
            explanation="Mitochondria generate ATP via cellular respiration.",
            options=[
                MCQOption(label="A", text="Mitochondria"),
                MCQOption(label="B", text="Ribosome"),
                MCQOption(label="C", text="Lysosome"),
                MCQOption(label="D", text="Golgi apparatus"),
            ],
            source_references=[SourceReference(source="bio.pdf", page=2, chunk_id="C1")],
        ),
        Question(
            question_id="Q2",
            question_type=QuestionType.TRUE_FALSE,
            difficulty=Difficulty.MEDIUM,
            question_text="Chloroplasts carry out photosynthesis.",
            marks=1.0,
            correct_answer="True",
            explanation="Chloroplasts convert light energy into chemical energy.",
            source_references=[SourceReference(source="bio.pdf", page=3, chunk_id="C2")],
        ),
    ]
    q_types = [QuestionType.MCQ, QuestionType.TRUE_FALSE]

    if include_short_answers:
        questions.extend(
            [
                Question(
                    question_id="Q3",
                    question_type=QuestionType.SHORT_ANSWER,
                    difficulty=Difficulty.MEDIUM,
                    question_text="Explain the role of mitochondria.",
                    marks=2.0,
                    correct_answer="Mitochondria produce ATP energy for cellular processes.",
                    expected_answer="Mitochondria produce ATP energy for cellular processes.",
                    explanation="They are the primary ATP generators during aerobic respiration.",
                    marking_points=[
                        MarkingPoint(point="Mentions ATP production", marks=1.0),
                        MarkingPoint(point="Mentions providing energy for the cell", marks=1.0),
                    ],
                    source_references=[SourceReference(source="bio.pdf", page=2, chunk_id="C1")],
                ),
                Question(
                    question_id="Q4",
                    question_type=QuestionType.SHORT_ANSWER,
                    difficulty=Difficulty.MEDIUM,
                    question_text="Why is chlorophyll important in plants?",
                    marks=2.0,
                    correct_answer="Chlorophyll absorbs sunlight to drive photosynthesis.",
                    expected_answer="Chlorophyll absorbs sunlight to drive photosynthesis.",
                    explanation="It captures light energy required to synthesize glucose.",
                    marking_points=[
                        MarkingPoint(point="Absorbs sunlight", marks=1.0),
                        MarkingPoint(point="Supports photosynthesis", marks=1.0),
                    ],
                    source_references=[SourceReference(source="notes.txt", page=None, chunk_id="C3")],
                ),
            ]
        )
        q_types.append(QuestionType.SHORT_ANSWER)

    total = sum(q.marks for q in questions)
    return ExamResult(
        request=ExamGenerationRequest(
            topic_query="cell biology",
            difficulty=Difficulty.MEDIUM,
            question_types=q_types,
            num_questions=len(questions),
            top_k=4,
        ),
        questions=questions,
        total_marks=total,
        insufficient_context=False,
        retrieved_sources=[SourceReference(source="bio.pdf", page=2)],
        model_name="fake-gemini",
    )


def test_objective_grading_mcq_and_true_false():
    exam = _build_sample_exam(include_short_answers=False)
    mcq, tf = exam.questions

    # Correct MCQ (case-insensitive)
    res_mcq_ok = grade_objective_question(mcq, "a")
    assert res_mcq_ok.status == EvaluationStatus.CORRECT
    assert res_mcq_ok.awarded_marks == 1.0
    assert res_mcq_ok.deduction_explanation is None

    # Incorrect MCQ
    res_mcq_bad = grade_objective_question(mcq, "B")
    assert res_mcq_bad.status == EvaluationStatus.INCORRECT
    assert res_mcq_bad.awarded_marks == 0.0
    assert res_mcq_bad.deduction_explanation is not None
    assert "A. Mitochondria" in res_mcq_bad.deduction_explanation

    # Unanswered MCQ (None and whitespace)
    res_mcq_blank = grade_objective_question(mcq, "   ")
    assert res_mcq_blank.status == EvaluationStatus.UNANSWERED
    assert res_mcq_blank.awarded_marks == 0.0
    assert res_mcq_blank.student_answer is None

    # Correct True/False (case-insensitive)
    res_tf_ok = grade_objective_question(tf, "true")
    assert res_tf_ok.status == EvaluationStatus.CORRECT
    assert res_tf_ok.awarded_marks == 1.0

    # Incorrect True/False
    res_tf_bad = grade_objective_question(tf, "False")
    assert res_tf_bad.status == EvaluationStatus.INCORRECT
    assert res_tf_bad.awarded_marks == 0.0

    # Unanswered True/False
    res_tf_blank = grade_objective_question(tf, None)
    assert res_tf_blank.status == EvaluationStatus.UNANSWERED
    assert res_tf_blank.awarded_marks == 0.0


def test_skips_gemini_when_no_short_answers():
    exam = _build_sample_exam(include_short_answers=False)
    # Reverse order intentionally to verify matching by question_id, not list position.
    submission = StudentSubmission(
        answers=[
            StudentAnswer(question_id="Q2", answer="True"),
            StudentAnswer(question_id="Q1", answer="A"),
        ]
    )

    with patch("src.evaluation.evaluator.get_gemini_client") as mock_get_client:
        report = evaluate_exam_submission(exam, submission)

    mock_get_client.assert_not_called()
    assert report.gemini_called is False
    assert report.is_complete is True
    assert report.total_awarded_marks == 2.0
    assert report.total_max_marks == 2.0
    assert report.percentage == 100.0
    assert [e.question_id for e in report.question_evaluations] == ["Q1", "Q2"]


def test_skips_gemini_when_all_short_answers_blank():
    exam = _build_sample_exam(include_short_answers=True)
    submission = {"Q1": "A", "Q2": "", "Q3": "   ", "Q4": None}

    with patch("src.evaluation.evaluator.get_gemini_client") as mock_get_client:
        report = evaluate_exam_submission(exam, submission)

    mock_get_client.assert_not_called()
    assert report.gemini_called is False
    assert report.is_complete is True
    assert report.unanswered_count == 3
    assert report.total_awarded_marks == 1.0
    assert report.total_max_marks == 6.0
    assert report.percentage == round((1.0 / 6.0) * 100.0, 2)


def test_batched_short_answer_evaluation_and_partial_marks():
    exam = _build_sample_exam(include_short_answers=True)
    fake_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q4",  # Deliberately out of order
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Absorbs sunlight",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Correctly states light absorption.",
                    ),
                    GeminiMarkingPointScore(
                        point="Supports photosynthesis",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Mentions photosynthesis.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Complete and accurate answer.",
                deduction_explanation=None,
            ),
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Mentions ATP production",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Correctly mentions ATP.",
                    ),
                    GeminiMarkingPointScore(
                        point="Mentions providing energy for the cell",
                        awarded_marks=0.5,
                        met=False,
                        feedback="Implied energy role but did not state it clearly.",
                    ),
                ],
                awarded_marks=1.5,
                feedback="Mostly correct with partial detail missing.",
                deduction_explanation="Deducted 0.5 marks for not explicitly mentioning energy supply.",
            ),
        ]
    )
    fake_client = FakeGeminiClient(response=fake_payload)

    # Deliberately supply answers out of order to verify ID matching.
    submission = StudentSubmission(
        answers=[
            StudentAnswer(question_id="Q4", answer="It absorbs sunlight for photosynthesis."),
            StudentAnswer(question_id="Q2", answer="False"),
            StudentAnswer(question_id="Q3", answer="They make ATP."),
            StudentAnswer(question_id="Q1", answer="A"),
        ]
    )

    report = evaluate_exam_submission(exam, submission, client=fake_client)

    # Only ONE Gemini call for both short answers combined!
    assert fake_client.call_count == 1
    assert report.gemini_called is True
    assert report.is_complete is True
    assert report.failed_count == 0
    assert report.unanswered_count == 0

    # Prompt contains only short answers, not MCQ/TF questions.
    prompt = fake_client.captured_prompts[0]
    assert "Q3" in prompt and "Q4" in prompt
    assert "Which organelle produces ATP?" not in prompt
    assert "Chloroplasts carry out photosynthesis." not in prompt

    # Scores: Q1=1, Q2=0, Q3=1.5, Q4=2 => 4.5 / 6.0 (75.0%)
    assert report.total_awarded_marks == 4.5
    assert report.total_max_marks == 6.0
    assert report.percentage == 75.0

    by_id = {e.question_id: e for e in report.question_evaluations}
    assert by_id["Q1"].status == EvaluationStatus.CORRECT
    assert by_id["Q2"].status == EvaluationStatus.INCORRECT
    assert by_id["Q3"].status == EvaluationStatus.PARTIAL
    assert by_id["Q3"].awarded_marks == 1.5
    assert by_id["Q3"].deduction_explanation is not None
    assert by_id["Q4"].status == EvaluationStatus.CORRECT
    assert by_id["Q4"].awarded_marks == 2.0


def test_only_answered_short_answers_sent_to_gemini():
    exam = _build_sample_exam(include_short_answers=True)
    fake_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Mentions ATP production",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Good.",
                    ),
                    GeminiMarkingPointScore(
                        point="Mentions providing energy for the cell",
                        awarded_marks=0.0,
                        met=False,
                        feedback="Missing energy explanation.",
                    ),
                ],
                awarded_marks=1.0,
                feedback="Partially correct.",
            ),
        ]
    )
    fake_client = FakeGeminiClient(response=fake_payload)
    submission = {"Q1": "A", "Q2": "True", "Q3": "Makes ATP.", "Q4": "   "}

    report = evaluate_exam_submission(exam, submission, client=fake_client)

    assert fake_client.call_count == 1
    assert "Q4" not in fake_client.captured_prompts[0]
    assert report.unanswered_count == 1
    by_id = {e.question_id: e for e in report.question_evaluations}
    assert by_id["Q4"].status == EvaluationStatus.UNANSWERED
    assert by_id["Q4"].awarded_marks == 0.0
    assert by_id["Q3"].status == EvaluationStatus.PARTIAL
    assert by_id["Q3"].deduction_explanation is not None
    assert report.total_awarded_marks == 3.0


def test_invalid_scores_and_marking_point_mismatch_fail_safely():
    exam = _build_sample_exam(include_short_answers=True)
    q3, q4 = exam.questions[2], exam.questions[3]

    # Q3 sum mismatch (marking points sum to 1.0, awarded_marks says 2.0)
    # Q4 exceeds marking point max (1.5 > 1.0)
    bad_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Mentions ATP production",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Good.",
                    ),
                    GeminiMarkingPointScore(
                        point="Mentions providing energy for the cell",
                        awarded_marks=0.0,
                        met=False,
                        feedback="Missing.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Inconsistent sum.",
            ),
            GeminiShortAnswerGrade(
                question_id="Q4",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Absorbs sunlight",
                        awarded_marks=1.5,
                        met=True,
                        feedback="Too high.",
                    ),
                    GeminiMarkingPointScore(
                        point="Supports photosynthesis",
                        awarded_marks=0.5,
                        met=False,
                        feedback="Partial.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Invalid point score.",
            ),
        ]
    )
    fake_client = FakeGeminiClient(response=bad_payload)
    results, error_msg, _ = evaluate_short_answers_batch(
        items=[(q3, "Makes ATP"), (q4, "Absorbs light")],
        client=fake_client,
    )

    assert error_msg is not None
    assert results["Q3"].status == EvaluationStatus.EVALUATION_FAILED
    assert results["Q3"].awarded_marks is None
    assert results["Q4"].status == EvaluationStatus.EVALUATION_FAILED
    assert results["Q4"].awarded_marks is None


def test_gemini_failure_marks_incomplete_without_full_marks():
    exam = _build_sample_exam(include_short_answers=True)
    fake_client = FakeGeminiClient(error=RuntimeError("429 RESOURCE_EXHAUSTED quota"))
    submission = {
        "Q1": "A",
        "Q2": "True",
        "Q3": "Makes ATP energy.",
        "Q4": "Absorbs sunlight for photosynthesis.",
    }

    report = evaluate_exam_submission(exam, submission, client=fake_client)

    assert report.gemini_called is True
    assert report.is_complete is False
    assert report.failed_count == 2
    assert report.percentage is None
    assert report.error_message is not None
    assert "rate limit" in report.error_message.lower()

    # Objective questions remain deterministically graded; short answers are NOT given marks.
    assert report.evaluated_max_marks == 2.0
    assert report.total_awarded_marks == 2.0
    assert report.total_max_marks == 6.0

    by_id = {e.question_id: e for e in report.question_evaluations}
    assert by_id["Q1"].status == EvaluationStatus.CORRECT
    assert by_id["Q2"].status == EvaluationStatus.CORRECT
    assert by_id["Q3"].status == EvaluationStatus.EVALUATION_FAILED
    assert by_id["Q3"].awarded_marks is None
    assert by_id["Q4"].status == EvaluationStatus.EVALUATION_FAILED
    assert by_id["Q4"].awarded_marks is None


def test_missing_and_duplicate_ids_handled_safely():
    exam = _build_sample_exam(include_short_answers=True)
    fake_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Mentions ATP production",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Good.",
                    ),
                    GeminiMarkingPointScore(
                        point="Mentions providing energy for the cell",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Good.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="First Q3.",
            ),
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Mentions ATP production",
                        awarded_marks=0.0,
                        met=False,
                        feedback="Bad.",
                    ),
                    GeminiMarkingPointScore(
                        point="Mentions providing energy for the cell",
                        awarded_marks=0.0,
                        met=False,
                        feedback="Bad.",
                    ),
                ],
                awarded_marks=0.0,
                feedback="Duplicate Q3.",
            ),
        ]
    )
    fake_client = FakeGeminiClient(response=fake_payload)
    report = evaluate_exam_submission(
        exam,
        {"Q1": "A", "Q2": "True", "Q3": "ATP energy", "Q4": "Light"},
        client=fake_client,
    )

    assert report.is_complete is False
    assert report.failed_count == 2
    by_id = {e.question_id: e for e in report.question_evaluations}
    assert by_id["Q3"].status == EvaluationStatus.EVALUATION_FAILED
    assert by_id["Q4"].status == EvaluationStatus.EVALUATION_FAILED


def test_unknown_question_id_and_duplicate_submission_rejected():
    exam = _build_sample_exam(include_short_answers=False)

    try:
        evaluate_exam_submission(exam, {"Q99": "A"})
        assert False, "Expected ValueError for unknown question_id."
    except ValueError as exc:
        assert "Q99" in str(exc)

    try:
        StudentSubmission(
            answers=[
                StudentAnswer(question_id="Q1", answer="A"),
                StudentAnswer(question_id="Q1", answer="B"),
            ]
        )
        assert False, "Expected ValidationError for duplicate question_id."
    except ValidationError:
        pass


def test_schema_validation_enforces_score_integrity():
    # MarkingPointEvaluation rejects awarded > max
    try:
        MarkingPointEvaluation(
            point="Concept A",
            max_marks=1.0,
            awarded_marks=1.5,
            met=True,
            feedback="Invalid.",
        )
        assert False, "Expected ValidationError when awarded_marks > max_marks."
    except ValidationError:
        pass

    # QuestionEvaluation rejects EVALUATION_FAILED with non-None marks
    try:
        QuestionEvaluation(
            question_id="Q1",
            question_type=QuestionType.SHORT_ANSWER,
            question_text="Q?",
            correct_answer="Ans",
            explanation="Exp",
            max_marks=2.0,
            awarded_marks=2.0,
            status=EvaluationStatus.EVALUATION_FAILED,
            feedback="Failed.",
        )
        assert False, "Expected ValidationError for failed evaluation with awarded marks."
    except ValidationError:
        pass

    # EvaluationReport rejects incomplete report with percentage set
    failed_eval = QuestionEvaluation(
        question_id="Q1",
        question_type=QuestionType.SHORT_ANSWER,
        question_text="Q?",
        correct_answer="Ans",
        explanation="Exp",
        max_marks=2.0,
        awarded_marks=None,
        status=EvaluationStatus.EVALUATION_FAILED,
        feedback="Failed.",
    )
    try:
        EvaluationReport(
            question_evaluations=[failed_eval],
            total_max_marks=2.0,
            evaluated_max_marks=0.0,
            total_awarded_marks=0.0,
            percentage=0.0,
            unanswered_count=0,
            failed_count=1,
            is_complete=False,
            overall_feedback="Incomplete.",
        )
        assert False, "Expected ValidationError when incomplete report sets percentage."
    except ValidationError:
        pass


def test_all_unanswered_submission():
    exam = _build_sample_exam(include_short_answers=True)
    with patch("src.evaluation.evaluator.get_gemini_client") as mock_get_client:
        report = evaluate_exam_submission(exam, {})

    mock_get_client.assert_not_called()
    assert report.is_complete is True
    assert report.gemini_called is False
    assert report.unanswered_count == 4
    assert report.total_awarded_marks == 0.0
    assert report.percentage == 0.0


def _build_short_answer_only_exam() -> ExamResult:
    questions = [
        Question(
            question_id="SA1",
            question_type=QuestionType.SHORT_ANSWER,
            difficulty=Difficulty.MEDIUM,
            question_text="Explain what ATP provides to cells.",
            marks=2.0,
            correct_answer="ATP supplies usable chemical energy for cellular work.",
            expected_answer="ATP supplies usable chemical energy for cellular work.",
            explanation="ATP acts as the primary energy currency of the cell.",
            marking_points=[
                MarkingPoint(point="States ATP provides energy", marks=1.0),
                MarkingPoint(point="Links energy to cellular activities", marks=1.0),
            ],
            source_references=[SourceReference(source="bio.pdf", page=4, chunk_id="C1")],
        ),
        Question(
            question_id="SA2",
            question_type=QuestionType.SHORT_ANSWER,
            difficulty=Difficulty.MEDIUM,
            question_text="State the main role of chloroplasts.",
            marks=2.0,
            correct_answer="Chloroplasts carry out photosynthesis using sunlight.",
            expected_answer="Chloroplasts carry out photosynthesis using sunlight.",
            explanation="They convert light energy into chemical energy stored in glucose.",
            marking_points=[
                MarkingPoint(point="Mentions photosynthesis", marks=1.0),
                MarkingPoint(point="Mentions sunlight or light energy", marks=1.0),
            ],
            source_references=[SourceReference(source="bio.pdf", page=5, chunk_id="C2")],
        ),
    ]
    return ExamResult(
        request=ExamGenerationRequest(
            topic_query="cellular energy",
            difficulty=Difficulty.MEDIUM,
            question_types=[QuestionType.SHORT_ANSWER],
            num_questions=2,
            top_k=4,
        ),
        questions=questions,
        total_marks=4.0,
        insufficient_context=False,
        retrieved_sources=[SourceReference(source="bio.pdf", page=4)],
        model_name="fake-gemini",
    )


def test_short_answer_only_exam_single_batch():
    exam = _build_short_answer_only_exam()
    fake_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="SA1",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="States ATP provides energy",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Mentions energy.",
                    ),
                    GeminiMarkingPointScore(
                        point="Links energy to cellular activities",
                        awarded_marks=0.5,
                        met=False,
                        feedback="Partially linked to cell functions.",
                    ),
                ],
                awarded_marks=1.5,
                feedback="Good answer with minor omission.",
                deduction_explanation="Did not clearly explain cellular work.",
            ),
            GeminiShortAnswerGrade(
                question_id="SA2",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Mentions photosynthesis",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Correct.",
                    ),
                    GeminiMarkingPointScore(
                        point="Mentions sunlight or light energy",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Correct.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Complete and accurate.",
                deduction_explanation=None,
            ),
        ]
    )
    fake_client = FakeGeminiClient(response=fake_payload)
    submission = {
        "SA1": "ATP gives energy.",
        "SA2": "Chloroplasts perform photosynthesis using sunlight.",
    }

    report = evaluate_exam_submission(exam, submission, client=fake_client)

    assert fake_client.call_count == 1
    assert report.gemini_called is True
    assert report.is_complete is True
    assert report.total_max_marks == 4.0
    assert report.evaluated_max_marks == 4.0
    assert report.total_awarded_marks == 3.5
    assert report.percentage == 87.5
    assert len(report.type_summaries) == 1
    assert report.type_summaries[0].question_type == QuestionType.SHORT_ANSWER


def test_short_answer_only_all_blank_skips_gemini():
    exam = _build_short_answer_only_exam()
    with patch("src.evaluation.evaluator.get_gemini_client") as mock_get_client:
        report = evaluate_exam_submission(exam, {"SA1": "", "SA2": "   "})

    mock_get_client.assert_not_called()
    assert report.gemini_called is False
    assert report.is_complete is True
    assert report.unanswered_count == 2
    assert report.total_awarded_marks == 0.0
    assert report.total_max_marks == 4.0
    assert report.percentage == 0.0


def test_short_answer_only_gemini_failure_zero_evaluated_marks():
    exam = _build_short_answer_only_exam()
    fake_client = FakeGeminiClient(error=RuntimeError("503 Service unavailable"))

    report = evaluate_exam_submission(
        exam,
        {"SA1": "ATP gives energy.", "SA2": "Chloroplasts use light."},
        client=fake_client,
    )

    assert fake_client.call_count == 1
    assert report.gemini_called is True
    assert report.is_complete is False
    assert report.failed_count == 2
    assert report.evaluated_max_marks == 0.0
    assert report.total_awarded_marks == 0.0
    assert report.total_max_marks == 4.0
    assert report.percentage is None
    assert "incomplete" in report.overall_feedback.lower()
    for item in report.question_evaluations:
        assert item.status == EvaluationStatus.EVALUATION_FAILED
        assert item.awarded_marks is None


def _build_router_exam() -> ExamResult:
    question = Question(
        question_id="R1",
        question_type=QuestionType.SHORT_ANSWER,
        difficulty=Difficulty.EASY,
        question_text="What is the primary role of a router in a computer network?",
        marks=2.0,
        correct_answer="A router connects different networks and forwards data between them.",
        expected_answer="A router connects different networks and forwards data between them.",
        explanation=(
            "Unlike switches that connect devices within a single LAN, routers interconnect "
            "separate networks and forward packets between them."
        ),
        marking_points=[
            MarkingPoint(point="Connects different networks", marks=1.0),
            MarkingPoint(point="Forwards data between networks", marks=1.0),
        ],
        source_references=[SourceReference(source="networking.pdf", page=7, chunk_id="C1")],
    )
    return ExamResult(
        request=ExamGenerationRequest(
            topic_query="computer networks",
            difficulty=Difficulty.EASY,
            question_types=[QuestionType.SHORT_ANSWER],
            num_questions=1,
            top_k=4,
        ),
        questions=[question],
        total_marks=2.0,
        insufficient_context=False,
        retrieved_sources=[SourceReference(source="networking.pdf", page=7)],
        model_name="fake-gemini",
    )


def test_short_answer_prompt_includes_strict_conceptual_grading_rules():
    exam = _build_router_exam()
    fake_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="R1",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="Connects different networks",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Explicitly states connecting different networks.",
                    ),
                    GeminiMarkingPointScore(
                        point="Forwards data between networks",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Explicitly states forwarding data between them.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Complete answer.",
                deduction_explanation=None,
            )
        ]
    )
    fake_client = FakeGeminiClient(response=fake_payload)
    evaluate_exam_submission(
        exam,
        {"R1": "A router connects different networks and forwards data between them."},
        client=fake_client,
    )

    assert fake_client.call_count == 1
    prompt = fake_client.captured_prompts[0].lower()
    assert "keyword overlap" in prompt
    assert "do not infer" in prompt
    assert "connecting different networks" in prompt
    assert "connecting individual devices/computers within a single network" in prompt
    assert "ignore irrelevant" in prompt
    assert "partial marks only" in prompt
    assert "paraphrases" in prompt


def test_router_short_answer_regression_cases():
    exam = _build_router_exam()

    cases = [
        (
            "A router connects different networks and forwards data between them.",
            1.0,
            True,
            1.0,
            True,
            2.0,
            EvaluationStatus.CORRECT,
            None,
        ),
        (
            "A router connects different networks.",
            1.0,
            True,
            0.0,
            False,
            1.0,
            EvaluationStatus.PARTIAL,
            "Missing explanation of forwarding data between networks.",
        ),
        (
            "A router makes the sky blue and connects computers.",
            0.0,
            False,
            0.0,
            False,
            0.0,
            EvaluationStatus.INCORRECT,
            "Connecting computers is not the same as connecting different networks, and data forwarding is missing.",
        ),
        (
            "A router makes the sky blue.",
            0.0,
            False,
            0.0,
            False,
            0.0,
            EvaluationStatus.INCORRECT,
            "The response is irrelevant and demonstrates neither required concept.",
        ),
    ]

    for (
        student_answer,
        mp1_score,
        mp1_met,
        mp2_score,
        mp2_met,
        expected_total,
        expected_status,
        deduction,
    ) in cases:
        payload = GeminiBatchEvaluationPayload(
            evaluations=[
                GeminiShortAnswerGrade(
                    question_id="R1",
                    marking_point_scores=[
                        GeminiMarkingPointScore(
                            point="Connects different networks",
                            awarded_marks=mp1_score,
                            met=mp1_met,
                            feedback="Evaluated strictly against connecting different networks.",
                        ),
                        GeminiMarkingPointScore(
                            point="Forwards data between networks",
                            awarded_marks=mp2_score,
                            met=mp2_met,
                            feedback="Evaluated strictly against forwarding data between networks.",
                        ),
                    ],
                    awarded_marks=expected_total,
                    feedback="Mocked strict semantic grading.",
                    deduction_explanation=deduction,
                )
            ]
        )
        fake_client = FakeGeminiClient(response=payload)
        report = evaluate_exam_submission(exam, {"R1": student_answer}, client=fake_client)

        assert fake_client.call_count == 1
        assert report.is_complete is True
        assert report.total_awarded_marks == expected_total
        assert report.total_max_marks == 2.0

        item = report.question_evaluations[0]
        assert item.status == expected_status
        assert item.awarded_marks == expected_total
        assert item.marking_point_evaluations is not None
        if student_answer == "A router makes the sky blue and connects computers.":
            first_mp = item.marking_point_evaluations[0]
            assert first_mp.point == "Connects different networks"
            assert first_mp.awarded_marks < first_mp.max_marks
            assert first_mp.met is False
        if expected_total < 2.0:
            assert item.deduction_explanation is not None


if __name__ == "__main__":
    test_objective_grading_mcq_and_true_false()
    test_skips_gemini_when_no_short_answers()
    test_skips_gemini_when_all_short_answers_blank()
    test_batched_short_answer_evaluation_and_partial_marks()
    test_only_answered_short_answers_sent_to_gemini()
    test_invalid_scores_and_marking_point_mismatch_fail_safely()
    test_gemini_failure_marks_incomplete_without_full_marks()
    test_missing_and_duplicate_ids_handled_safely()
    test_unknown_question_id_and_duplicate_submission_rejected()
    test_schema_validation_enforces_score_integrity()
    test_all_unanswered_submission()
    test_short_answer_only_exam_single_batch()
    test_short_answer_only_all_blank_skips_gemini()
    test_short_answer_only_gemini_failure_zero_evaluated_marks()
    test_short_answer_prompt_includes_strict_conceptual_grading_rules()
    test_router_short_answer_regression_cases()
    print("All evaluation tests passed!")
