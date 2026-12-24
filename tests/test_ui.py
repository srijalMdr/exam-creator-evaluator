"""UI and integration tests for the Streamlit AI Exam Creator interface."""

from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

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


def _collect_tab_text(tab_node) -> str:
    """Collect visible text strings rendered inside a Streamlit tab."""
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


def test_session_state_and_answer_key_separation():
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
    assert len(at.tabs) == 3
    assert [tab.label for tab in at.tabs] == [
        "Student Exam Preview",
        "Instructor Answer Key",
        "Syllabus & Save",
    ]

    preview_text = _collect_tab_text(at.tabs[0])
    answer_key_text = _collect_tab_text(at.tabs[1])
    syllabus_text = _collect_tab_text(at.tabs[2])

    # Student preview contains questions, options, marks, and source references.
    assert "Biology Ch1 — Medium Exam" in preview_text
    assert "Which organelle generates most ATP in the cell?" in preview_text
    assert "Mitochondria" in preview_text
    assert "biology_ch1.pdf · Page 3" in preview_text
    assert "notes.txt" in preview_text

    # Student preview MUST NOT leak answers, marking points, or explanations.
    assert "SECRET_MARKER_MCQ" not in preview_text
    assert "SECRET_MARKER_TF" not in preview_text
    assert "SECRET_MARKER_SA" not in preview_text
    assert "EXPECTED_MARKER_SA" not in preview_text
    assert "MARKING_MARKER_ATP" not in preview_text
    assert "Correct option:" not in preview_text
    assert "Correct answer:" not in preview_text

    # Separate Instructor Answer Key tab contains all answers, criteria, and sources.
    assert "Instructor Answer Key" in answer_key_text
    assert "SECRET_MARKER_MCQ" in answer_key_text
    assert "SECRET_MARKER_TF" in answer_key_text
    assert "SECRET_MARKER_SA" in answer_key_text
    assert "EXPECTED_MARKER_SA" in answer_key_text
    assert "MARKING_MARKER_ATP" in answer_key_text
    assert "MARKING_MARKER_ENERGY" in answer_key_text
    assert "A. Mitochondria" in answer_key_text
    assert "biology_ch1.pdf · Page 3" in answer_key_text

    # Syllabus & Save tab prompts for objectives before save.
    assert "Syllabus objectives & save exam" in syllabus_text
    assert "Extract syllabus objectives before saving the exam." in syllabus_text

    # Changing a sidebar control keeps the old exam visible with a clear stale notice.
    at.selectbox(key="difficulty_select").set_value(Difficulty.HARD).run(timeout=15)
    assert not at.exception
    assert at.session_state["exam_result"] is not None
    assert any("previously generated exam" in info.value.lower() for info in at.info)

    print("Session state and answer key separation test passed!")


def test_formatting_and_error_handling():
    assert format_marks(1.0) == "1 mark"
    assert format_marks(2.0) == "2 marks"
    assert format_marks(1.5) == "1.5 marks"

    refs = [
        SourceReference(source="chapter.pdf", page=4),
        SourceReference(source="notes.txt", page=None),
    ]
    assert format_source_references(refs) == "chapter.pdf · Page 4, notes.txt"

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


if __name__ == "__main__":
    test_app_imports_and_starts_cleanly()
    test_generate_without_file_shows_error()
    test_pipeline_integrates_existing_backend()
    test_session_state_and_answer_key_separation()
    test_formatting_and_error_handling()
    print("All UI tests passed!")
