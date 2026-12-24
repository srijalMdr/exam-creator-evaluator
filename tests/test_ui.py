"""UI and integration tests for the Streamlit AI Exam Creator interface."""

from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from src.evaluation.schemas import (
    GeminiBatchEvaluationPayload,
    GeminiMarkingPointScore,
    GeminiShortAnswerGrade,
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
from src.ui.exam_ui import (
    DEFAULT_TOPIC_QUERY,
    build_config_signature,
    format_marks,
    format_source_references,
    format_user_error,
    run_exam_generation_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(PROJECT_ROOT / "app.py")


def _sample_exam_result() -> ExamResult:
    request = ExamGenerationRequest(
        topic_query="cell energy and photosynthesis",
        difficulty=Difficulty.MEDIUM,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=3,
        top_k=6,
    )
    questions = [
        Question(
            question_id="Q1",
            question_type=QuestionType.MCQ,
            difficulty=Difficulty.MEDIUM,
            question_text="Which organelle generates most ATP in the cell?",
            marks=1,
            correct_answer="A",
            explanation="Mitochondria explanation SECRET_MARKER_MCQ.",
            options=[
                MCQOption(label="A", text="Mitochondria"),
                MCQOption(label="B", text="Ribosome"),
                MCQOption(label="C", text="Lysosome"),
                MCQOption(label="D", text="Vacuole"),
            ],
            source_references=[
                SourceReference(source="biology_ch1.pdf", page=3, chunk_id="C1")
            ],
        ),
        Question(
            question_id="Q2",
            question_type=QuestionType.TRUE_FALSE,
            difficulty=Difficulty.MEDIUM,
            question_text="Photosynthesis produces glucose using sunlight.",
            marks=1,
            correct_answer="True",
            explanation="Photosynthesis explanation SECRET_MARKER_TF.",
            source_references=[
                SourceReference(source="notes.txt", page=None, chunk_id="C2")
            ],
        ),
        Question(
            question_id="Q3",
            question_type=QuestionType.SHORT_ANSWER,
            difficulty=Difficulty.MEDIUM,
            question_text="Summarize the role of mitochondria.",
            marks=2,
            correct_answer="They generate ATP for cellular chemical energy.",
            expected_answer="EXPECTED_MARKER_SA: Mitochondria make ATP energy.",
            explanation="Short answer explanation SECRET_MARKER_SA.",
            marking_points=[
                MarkingPoint(point="MARKING_MARKER_ATP: Mentions ATP", marks=1),
                MarkingPoint(point="MARKING_MARKER_ENERGY: Mentions energy", marks=1),
            ],
            source_references=[
                SourceReference(source="biology_ch1.pdf", page=3, chunk_id="C1")
            ],
        ),
    ]
    return ExamResult(
        request=request,
        questions=questions,
        total_marks=4.0,
        insufficient_context=False,
        retrieved_sources=[
            SourceReference(source="biology_ch1.pdf", page=3),
            SourceReference(source="notes.txt", page=None),
        ],
        model_name="gemini-3.5-flash-lite",
    )


def _collect_rendered_text(tab_node) -> str:
    """Collect visible text strings rendered by a Streamlit app or tab."""
    chunks: list[str] = []
    for attr in ("markdown", "caption", "warning", "info", "success", "error", "subheader"):
        for element in getattr(tab_node, attr, []):
            value = getattr(element, "value", "")
            if value:
                chunks.append(str(value))
    for metric in getattr(tab_node, "metric", []):
        chunks.append(f"{metric.label}: {metric.value}")
    return "\n".join(chunks)


def test_app_imports_and_starts_cleanly():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    assert not at.exception, f"App raised unexpected exception: {at.exception}"
    assert any("AI Exam Creator" in title.value for title in at.title)
    assert len(at.button) == 1
    assert at.button[0].label == "Generate Exam"
    print("App startup test passed!")


def test_generate_without_file_shows_error():
    at = AppTest.from_file(APP_PATH).run(timeout=15)
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert len(at.error) == 1
    assert "upload a pdf or txt" in at.error[0].value.lower()
    print("No-file validation error test passed!")


def test_pipeline_integrates_existing_backend():
    sample_docs = [
        Document(
            page_content="Mitochondria produce ATP.",
            metadata={"source": "biology_ch1.pdf", "page": 3, "file_type": "pdf"},
        )
    ]
    sample_chunks = sample_docs
    fake_store = object()
    expected_result = _sample_exam_result()

    with (
        patch("src.ui.exam_ui.load_document", return_value=sample_docs) as mock_load,
        patch("src.ui.exam_ui.split_documents", return_value=sample_chunks) as mock_chunk,
        patch("src.ui.exam_ui.build_vector_store", return_value=fake_store) as mock_store,
        patch("src.ui.exam_ui.generate_exam", return_value=expected_result) as mock_gen,
    ):
        result = run_exam_generation_pipeline(
            file_bytes=b"sample bytes",
            filename="biology_ch1.pdf",
            difficulty=Difficulty.MEDIUM,
            question_types=[
                QuestionType.MCQ,
                QuestionType.TRUE_FALSE,
                QuestionType.SHORT_ANSWER,
            ],
            num_questions=3,
            topic_query=DEFAULT_TOPIC_QUERY,
            top_k=6,
        )

    assert result is expected_result
    mock_load.assert_called_once_with(b"sample bytes", "biology_ch1.pdf")
    mock_chunk.assert_called_once_with(sample_docs)
    mock_store.assert_called_once_with(sample_chunks)

    call_kwargs = mock_gen.call_args.kwargs
    assert call_kwargs["vector_store"] is fake_store
    req = call_kwargs["request"]
    assert isinstance(req, ExamGenerationRequest)
    assert req.difficulty == Difficulty.MEDIUM
    assert req.num_questions == 3
    assert req.top_k == 6
    print("Backend pipeline integration test passed!")


def test_student_preview_before_submission_has_no_tabs_or_answers():
    result = _sample_exam_result()
    at = AppTest.from_file(APP_PATH)
    at.session_state["exam_result"] = result
    at.session_state["exam_filename"] = "biology_ch1.pdf"
    at.session_state["exam_config_signature"] = build_config_signature(
        filename=None,
        file_size=None,
        topic_query=DEFAULT_TOPIC_QUERY,
        difficulty=Difficulty.MEDIUM,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=5,
        top_k=6,
    )
    at.run(timeout=15)

    assert not at.exception
    assert len(at.tabs) == 0

    preview_text = _collect_rendered_text(at)

    # Student preview contains questions, options, marks, and source references.
    assert "Biology Ch1 — Medium Exam" in preview_text
    assert "Which organelle generates most ATP in the cell?" in preview_text
    assert "Mitochondria" in preview_text
    assert "biology_ch1.pdf (Page 3)" in preview_text
    assert "notes.txt" in preview_text

    # Student preview MUST NOT leak answers, marking points, or explanations.
    assert "SECRET_MARKER_MCQ" not in preview_text
    assert "SECRET_MARKER_TF" not in preview_text
    assert "SECRET_MARKER_SA" not in preview_text
    assert "EXPECTED_MARKER_SA" not in preview_text
    assert "MARKING_MARKER_ATP" not in preview_text
    assert "MARKING_MARKER_ENERGY" not in preview_text
    assert "Correct option:" not in preview_text
    assert "Correct answer:" not in preview_text
    assert "Expected answer:" not in preview_text

    assert "Instructor Answer Key" not in preview_text

    # Changing a sidebar control keeps the old exam visible with a clear stale notice.
    at.selectbox(key="difficulty_select").set_value(Difficulty.HARD).run(timeout=15)
    assert not at.exception
    assert at.session_state["exam_result"] is not None
    assert any("previously generated exam" in info.value.lower() for info in at.info)

    print("Student preview before submission test passed!")


def test_formatting_and_error_handling():
    assert format_marks(1.0) == "1 mark"
    assert format_marks(2.0) == "2 marks"
    assert format_marks(1.5) == "1.5 marks"

    refs = [
        SourceReference(source="chapter.pdf", page=4),
        SourceReference(source="notes.txt", page=None),
    ]
    assert format_source_references(refs) == "chapter.pdf (Page 4), notes.txt"

    assert "api key" in format_user_error(ValueError("GEMINI_API_KEY is not configured.")).lower()
    assert "rate limit" in format_user_error(RuntimeError("429 RESOURCE_EXHAUSTED quota")).lower()
    assert "reach the gemini api" in format_user_error(RuntimeError("503 Service unavailable")).lower()
    assert "scanned document" in format_user_error(
        ValueError("No readable text found in the PDF. It may be a scanned document requiring OCR.")
    ).lower()

    # Ensure secrets inside unexpected errors are never exposed.
    fake_secret = "AIzaFAKE_SECRET_123456789"
    safe_msg = format_user_error(RuntimeError(f"boom {fake_secret} traceback"))
    assert fake_secret not in safe_msg
    assert "unexpected error" in safe_msg.lower()

    # Pydantic validation errors produce a safe message.
    try:
        SourceReference(source="   ")
    except ValidationError as exc:
        assert "invalid" in format_user_error(exc).lower()

    print("Formatting and error handling test passed!")


def test_student_submission_and_evaluation_report_ui():
    result = _sample_exam_result()
    fake_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="MARKING_MARKER_ATP: Mentions ATP",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Covered ATP production.",
                    ),
                    GeminiMarkingPointScore(
                        point="MARKING_MARKER_ENERGY: Mentions energy",
                        awarded_marks=0.5,
                        met=False,
                        feedback="Mentioned energy implicitly.",
                    ),
                ],
                awarded_marks=1.5,
                feedback="Good partial answer.",
                deduction_explanation="Missing clear energy phrasing.",
            )
        ]
    )

    at = AppTest.from_file(APP_PATH)
    at.session_state["exam_result"] = result
    at.session_state["exam_filename"] = "biology_ch1.pdf"
    at.session_state["exam_config_signature"] = build_config_signature(
        filename=None,
        file_size=None,
        topic_query=DEFAULT_TOPIC_QUERY,
        difficulty=Difficulty.MEDIUM,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=5,
        top_k=6,
    )
    at.run(timeout=15)
    assert not at.exception
    assert len(at.tabs) == 0

    # Answer Q1 (correct), leave Q2 unanswered, answer Q3 (short answer).
    at.radio(key="student_answer_0_Q1").set_value("A")
    at.text_area(key="student_answer_0_Q3").set_value("Mitochondria make ATP.")

    submit_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    assert len(submit_buttons) == 1

    with patch(
        "src.evaluation.evaluator.invoke_structured", return_value=fake_payload
    ) as mock_invoke, patch(
        "src.evaluation.evaluator.get_gemini_client"
    ) as mock_client:
        mock_client.return_value.model = "mock-gemini"
        submit_buttons[0].click().run(timeout=15)

    assert not at.exception
    mock_invoke.assert_called_once()

    # Submission displays exactly the student preview and evaluation report tabs.
    assert len(at.tabs) == 2
    assert [tab.label for tab in at.tabs] == [
        "Student Exam Preview",
        "Evaluation Report",
    ]
    preview_text = _collect_rendered_text(at.tabs[0])
    report_text = _collect_rendered_text(at.tabs[1])

    # Student preview tab remains completely free of answers/criteria before and after submit.
    assert "SECRET_MARKER_MCQ" not in preview_text
    assert "EXPECTED_MARKER_SA" not in preview_text
    assert "MARKING_MARKER_ATP" not in preview_text
    assert "MARKING_MARKER_ENERGY" not in preview_text
    assert "Correct option:" not in preview_text
    assert "Correct answer:" not in preview_text
    assert "Expected answer:" not in preview_text

    # Report shows total score, unanswered indicator, correct/expected answers, partial marks, and explanations.
    assert "Evaluation Report" in report_text
    assert "2.5 / 4 marks" in report_text
    assert "62.5%" in report_text
    assert "Unanswered" in report_text
    assert "No answer submitted" in report_text
    assert "Correct option:" in report_text
    assert "A. Mitochondria" in report_text
    assert "Correct answer:" in report_text
    assert "True" in report_text
    assert "EXPECTED_MARKER_SA" in report_text
    assert "1.5 / 2 marks" in report_text
    assert "Good partial answer." in report_text
    assert "Missing clear energy phrasing." in report_text
    assert "MARKING_MARKER_ATP" in report_text
    assert "SECRET_MARKER_SA" in report_text

    print("Student submission and evaluation report UI test passed!")


def test_student_submission_incomplete_on_gemini_failure():
    result = _sample_exam_result()
    at = AppTest.from_file(APP_PATH)
    at.session_state["exam_result"] = result
    at.session_state["exam_filename"] = "biology_ch1.pdf"
    at.session_state["exam_config_signature"] = build_config_signature(
        filename=None,
        file_size=None,
        topic_query=DEFAULT_TOPIC_QUERY,
        difficulty=Difficulty.MEDIUM,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=5,
        top_k=6,
    )
    at.run(timeout=15)

    at.radio(key="student_answer_0_Q1").set_value("A")
    at.text_area(key="student_answer_0_Q3").set_value("ATP production.")

    submit_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    with patch(
        "src.evaluation.evaluator.invoke_structured",
        side_effect=RuntimeError("503 Service unavailable"),
    ), patch("src.evaluation.evaluator.get_gemini_client") as mock_client:
        mock_client.return_value.model = "mock-gemini"
        submit_buttons[0].click().run(timeout=15)

    assert not at.exception
    assert len(at.tabs) == 2
    report_text = _collect_rendered_text(at.tabs[1])
    assert "incomplete evaluation" in report_text.lower()
    assert "no marks were awarded for failed questions" in report_text.lower()
    assert "Evaluation Failed" in report_text
    assert "Percentage: Incomplete" in report_text
    print("Incomplete evaluation failure UI test passed!")


def _sample_second_exam_result() -> ExamResult:
    request = ExamGenerationRequest(
        topic_query="neural networks",
        difficulty=Difficulty.EASY,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=3,
        top_k=6,
    )
    questions = [
        Question(
            question_id="N1",
            question_type=QuestionType.MCQ,
            difficulty=Difficulty.EASY,
            question_text="What does a neuron compute before activation?",
            marks=1,
            correct_answer="B",
            explanation="Weighted sum plus bias.",
            options=[
                MCQOption(label="A", text="Matrix inverse"),
                MCQOption(label="B", text="Weighted sum"),
                MCQOption(label="C", text="Sort order"),
                MCQOption(label="D", text="File hash"),
            ],
            source_references=[SourceReference(source="ml_ch2.txt", page=None, chunk_id="C1")],
        ),
        Question(
            question_id="N2",
            question_type=QuestionType.TRUE_FALSE,
            difficulty=Difficulty.EASY,
            question_text="ReLU outputs zero for negative inputs.",
            marks=1,
            correct_answer="True",
            explanation="ReLU(x) = max(0, x).",
            source_references=[SourceReference(source="ml_ch2.txt", page=None, chunk_id="C1")],
        ),
        Question(
            question_id="N3",
            question_type=QuestionType.SHORT_ANSWER,
            difficulty=Difficulty.EASY,
            question_text="Define an epoch in training.",
            marks=2,
            correct_answer="One full pass through the training dataset.",
            expected_answer="One full pass through the training dataset.",
            explanation="An epoch processes every training sample once.",
            marking_points=[
                MarkingPoint(point="States full pass", marks=1),
                MarkingPoint(point="References training dataset", marks=1),
            ],
            source_references=[SourceReference(source="ml_ch2.txt", page=None, chunk_id="C2")],
        ),
    ]
    return ExamResult(
        request=request,
        questions=questions,
        total_marks=4.0,
        insufficient_context=False,
        retrieved_sources=[SourceReference(source="ml_ch2.txt", page=None)],
        model_name="mock-gemini",
    )


def _sample_short_answer_only_exam_result() -> ExamResult:
    request = ExamGenerationRequest(
        topic_query="photosynthesis",
        difficulty=Difficulty.MEDIUM,
        question_types=[QuestionType.SHORT_ANSWER],
        num_questions=2,
        top_k=4,
    )
    questions = [
        Question(
            question_id="S1",
            question_type=QuestionType.SHORT_ANSWER,
            difficulty=Difficulty.MEDIUM,
            question_text="What gas is absorbed during photosynthesis?",
            marks=2,
            correct_answer="Carbon dioxide is absorbed during photosynthesis.",
            expected_answer="Carbon dioxide is absorbed during photosynthesis.",
            explanation="Plants take in CO2 through stomata.",
            marking_points=[
                MarkingPoint(point="Identifies carbon dioxide", marks=1),
                MarkingPoint(point="Links it to photosynthesis", marks=1),
            ],
            source_references=[SourceReference(source="bio.txt", page=None, chunk_id="C1")],
        ),
        Question(
            question_id="S2",
            question_type=QuestionType.SHORT_ANSWER,
            difficulty=Difficulty.MEDIUM,
            question_text="What gas is released as a byproduct?",
            marks=2,
            correct_answer="Oxygen is released as a byproduct.",
            expected_answer="Oxygen is released as a byproduct.",
            explanation="Light reactions split water and release O2.",
            marking_points=[
                MarkingPoint(point="Identifies oxygen", marks=1),
                MarkingPoint(point="Calls it a byproduct", marks=1),
            ],
            source_references=[SourceReference(source="bio.txt", page=None, chunk_id="C2")],
        ),
    ]
    return ExamResult(
        request=request,
        questions=questions,
        total_marks=4.0,
        insufficient_context=False,
        retrieved_sources=[SourceReference(source="bio.txt", page=None)],
        model_name="mock-gemini",
    )


def test_retry_after_gemini_failure_preserves_answers():
    result = _sample_exam_result()
    success_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="MARKING_MARKER_ATP: Mentions ATP",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Covered ATP.",
                    ),
                    GeminiMarkingPointScore(
                        point="MARKING_MARKER_ENERGY: Mentions energy",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Covered energy.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Full marks on retry.",
                deduction_explanation=None,
            )
        ]
    )

    at = AppTest.from_file(APP_PATH)
    at.session_state["exam_result"] = result
    at.session_state["exam_filename"] = "biology_ch1.pdf"
    at.session_state["exam_config_signature"] = build_config_signature(
        filename=None,
        file_size=None,
        topic_query=DEFAULT_TOPIC_QUERY,
        difficulty=Difficulty.MEDIUM,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=5,
        top_k=6,
    )
    at.run(timeout=15)

    at.radio(key="student_answer_0_Q1").set_value("A")
    at.radio(key="student_answer_0_Q2").set_value("True")
    at.text_area(key="student_answer_0_Q3").set_value("Mitochondria make ATP energy.")

    # First submission fails in Gemini.
    submit_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    with patch(
        "src.evaluation.evaluator.invoke_structured",
        side_effect=RuntimeError("503 Service unavailable"),
    ), patch("src.evaluation.evaluator.get_gemini_client") as mock_client:
        mock_client.return_value.model = "mock-gemini"
        submit_buttons[0].click().run(timeout=15)

    assert not at.exception
    assert len(at.tabs) == 2
    failed_report_text = _collect_rendered_text(at.tabs[1])
    assert "incomplete evaluation" in failed_report_text.lower()
    assert "Percentage: Incomplete" in failed_report_text
    assert at.session_state["evaluation_report"].is_complete is False
    assert at.session_state["evaluation_report"].percentage is None

    # Verify previously entered MCQ, True/False, and Short Answer values remain populated.
    assert at.radio(key="student_answer_0_Q1").value == "A"
    assert at.radio(key="student_answer_0_Q2").value == "True"
    assert at.text_area(key="student_answer_0_Q3").value == "Mitochondria make ATP energy."

    # Second submission succeeds with the preserved answers.
    retry_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    with patch(
        "src.evaluation.evaluator.invoke_structured",
        return_value=success_payload,
    ) as mock_invoke, patch("src.evaluation.evaluator.get_gemini_client") as mock_client:
        mock_client.return_value.model = "mock-gemini"
        retry_buttons[0].click().run(timeout=15)

    assert not at.exception
    mock_invoke.assert_called_once()
    assert len(at.tabs) == 2
    retry_report = at.session_state["evaluation_report"]
    assert retry_report.is_complete is True
    assert retry_report.total_awarded_marks == 4.0
    assert retry_report.percentage == 100.0

    retry_report_text = _collect_rendered_text(at.tabs[1])
    assert "Evaluation complete!" in retry_report_text
    assert "4 / 4 marks" in retry_report_text
    assert "100.0%" in retry_report_text
    assert "Full marks on retry." in retry_report_text
    print("Retry after Gemini failure UI test passed!")


def test_new_exam_generation_resets_answers_and_report():
    first_exam = _sample_exam_result()
    second_exam = _sample_second_exam_result()
    first_eval_payload = GeminiBatchEvaluationPayload(
        evaluations=[
            GeminiShortAnswerGrade(
                question_id="Q3",
                marking_point_scores=[
                    GeminiMarkingPointScore(
                        point="MARKING_MARKER_ATP: Mentions ATP",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Covered ATP.",
                    ),
                    GeminiMarkingPointScore(
                        point="MARKING_MARKER_ENERGY: Mentions energy",
                        awarded_marks=1.0,
                        met=True,
                        feedback="Covered energy.",
                    ),
                ],
                awarded_marks=2.0,
                feedback="Great.",
            )
        ]
    )

    at = AppTest.from_file(APP_PATH).run(timeout=15)
    at.file_uploader(key="chapter_uploader").set_value(
        ("biology_ch1.txt", b"Mitochondria produce ATP.", "text/plain")
    )

    # First exam generation.
    with patch(
        "src.ui.exam_ui.run_exam_generation_pipeline", return_value=first_exam
    ) as mock_gen_1:
        at.button(key="generate_exam_button").click().run(timeout=15)

    assert not at.exception
    mock_gen_1.assert_called_once()
    assert at.session_state["exam_version"] == 1
    assert len(at.tabs) == 0

    # Submit answers for the first exam.
    at.radio(key="student_answer_1_Q1").set_value("A")
    at.radio(key="student_answer_1_Q2").set_value("True")
    at.text_area(key="student_answer_1_Q3").set_value("ATP energy.")

    submit_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    with patch(
        "src.evaluation.evaluator.invoke_structured", return_value=first_eval_payload
    ), patch("src.evaluation.evaluator.get_gemini_client") as mock_client:
        mock_client.return_value.model = "mock-gemini"
        submit_buttons[0].click().run(timeout=15)

    assert not at.exception
    assert len(at.tabs) == 2
    assert at.session_state["evaluation_report"] is not None
    assert at.session_state["student_answers"]["Q1"] == "A"

    # Second exam generation replaces the exam and resets submission state.
    at.file_uploader(key="chapter_uploader").set_value(
        ("ml_ch2.txt", b"Neural networks use weighted sums.", "text/plain")
    )
    with patch(
        "src.ui.exam_ui.run_exam_generation_pipeline", return_value=second_exam
    ) as mock_gen_2:
        at.button(key="generate_exam_button").click().run(timeout=15)

    assert not at.exception
    mock_gen_2.assert_called_once()
    assert at.session_state["exam_version"] == 2
    assert at.session_state["evaluation_report"] is None
    assert at.session_state["student_answers"] == {}
    assert "student_answer_1_Q1" not in at.session_state
    assert "student_answer_1_Q2" not in at.session_state
    assert "student_answer_1_Q3" not in at.session_state

    # Old Evaluation Report tab is gone.
    assert len(at.tabs) == 0

    # New exam has fresh, empty input state.
    assert at.radio(key="student_answer_2_N1").value is None
    assert at.radio(key="student_answer_2_N2").value is None
    assert at.text_area(key="student_answer_2_N3").value == ""
    print("New exam generation reset UI test passed!")


def test_short_answer_only_zero_evaluated_marks_ui():
    sa_exam = _sample_short_answer_only_exam_result()
    at = AppTest.from_file(APP_PATH)
    at.session_state["exam_result"] = sa_exam
    at.session_state["exam_filename"] = "bio.txt"
    at.session_state["exam_config_signature"] = build_config_signature(
        filename=None,
        file_size=None,
        topic_query=DEFAULT_TOPIC_QUERY,
        difficulty=Difficulty.MEDIUM,
        question_types=[QuestionType.SHORT_ANSWER],
        num_questions=2,
        top_k=4,
    )
    at.run(timeout=15)

    at.text_area(key="student_answer_0_S1").set_value("Carbon dioxide.")
    at.text_area(key="student_answer_0_S2").set_value("Oxygen.")

    submit_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    with patch(
        "src.evaluation.evaluator.invoke_structured",
        side_effect=RuntimeError("503 Service unavailable"),
    ), patch("src.evaluation.evaluator.get_gemini_client") as mock_client:
        mock_client.return_value.model = "mock-gemini"
        submit_buttons[0].click().run(timeout=15)

    assert not at.exception
    assert len(at.tabs) == 2
    report = at.session_state["evaluation_report"]
    assert report.is_complete is False
    assert report.evaluated_max_marks == 0.0
    assert report.total_awarded_marks == 0.0
    assert report.percentage is None

    report_text = _collect_rendered_text(at.tabs[1])
    assert "Graded Score: 0 / 0 marks" in report_text
    assert "Percentage: Incomplete" in report_text
    assert "incomplete evaluation" in report_text.lower()
    print("Short Answer-only zero evaluated marks UI test passed!")


def test_submission_validation_error_does_not_create_report():
    result = _sample_exam_result()
    at = AppTest.from_file(APP_PATH)
    at.session_state["exam_result"] = result
    at.session_state["exam_filename"] = "biology_ch1.pdf"
    at.session_state["exam_config_signature"] = build_config_signature(
        filename=None,
        file_size=None,
        topic_query=DEFAULT_TOPIC_QUERY,
        difficulty=Difficulty.MEDIUM,
        question_types=[
            QuestionType.MCQ,
            QuestionType.TRUE_FALSE,
            QuestionType.SHORT_ANSWER,
        ],
        num_questions=5,
        top_k=6,
    )
    at.run(timeout=15)

    submit_buttons = [b for b in at.button if "Submit & Evaluate" in b.label]
    with patch(
        "src.evaluation.evaluator.evaluate_exam_submission",
        side_effect=ValueError("Submission contains unknown question_id(s): Q99."),
    ) as mock_eval:
        submit_buttons[0].click().run(timeout=15)

    assert not at.exception
    mock_eval.assert_called_once()
    assert at.session_state["evaluation_report"] is None
    assert len(at.tabs) == 0
    assert any("unknown question_id" in err.value.lower() for err in at.error)
    print("Submission validation error handling UI test passed!")


if __name__ == "__main__":
    test_app_imports_and_starts_cleanly()
    test_generate_without_file_shows_error()
    test_pipeline_integrates_existing_backend()
    test_student_preview_before_submission_has_no_tabs_or_answers()
    test_formatting_and_error_handling()
    test_student_submission_and_evaluation_report_ui()
    test_student_submission_incomplete_on_gemini_failure()
    test_retry_after_gemini_failure_preserves_answers()
    test_new_exam_generation_resets_answers_and_report()
    test_short_answer_only_zero_evaluated_marks_ui()
    test_submission_validation_error_does_not_create_report()
    print("All UI tests passed!")
