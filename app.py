"""Streamlit web interface for the AI Exam Creator & Answer Evaluator."""

from pydantic import ValidationError
import streamlit as st

from src.evaluation.evaluator import evaluate_exam_submission
from src.evaluation.schemas import StudentAnswer, StudentSubmission
from src.generation.schemas import Difficulty, QuestionType
from src.ui.exam_ui import (
    DEFAULT_TOPIC_QUERY,
    build_config_signature,
    format_user_error,
    render_evaluation_report,
    render_student_exam_form,
    run_exam_generation_pipeline,
)


def _init_session_state() -> None:
    """Initialize non-sensitive Streamlit session state keys."""
    if "exam_result" not in st.session_state:
        st.session_state.exam_result = None
    if "exam_filename" not in st.session_state:
        st.session_state.exam_filename = None
    if "exam_config_signature" not in st.session_state:
        st.session_state.exam_config_signature = None
    if "exam_version" not in st.session_state:
        st.session_state.exam_version = 0
    if "student_answers" not in st.session_state:
        st.session_state.student_answers = {}
    if "evaluation_report" not in st.session_state:
        st.session_state.evaluation_report = None


def _reset_submission_state() -> None:
    """Clear stale student answers and evaluation results for a newly generated exam."""
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("student_answer_"):
            del st.session_state[key]
    st.session_state.student_answers = {}
    st.session_state.evaluation_report = None
    st.session_state.exam_version += 1


def main() -> None:
    st.set_page_config(
        page_title="AI Exam Creator",
        page_icon="📝",
        layout="wide",
    )
    _init_session_state()

    st.title("AI Exam Creator")
    st.write(
        "Upload a single chapter (PDF or TXT), configure your exam, and generate "
        "chapter-grounded questions with a separate instructor answer key."
    )

    with st.sidebar:
        st.header("Exam Configuration")

        difficulty = st.selectbox(
            "Difficulty level",
            options=[Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD],
            format_func=lambda item: item.value,
            index=1,
            key="difficulty_select",
        )

        question_types = st.multiselect(
            "Question types",
            options=[
                QuestionType.MCQ,
                QuestionType.TRUE_FALSE,
                QuestionType.SHORT_ANSWER,
            ],
            default=[
                QuestionType.MCQ,
                QuestionType.TRUE_FALSE,
                QuestionType.SHORT_ANSWER,
            ],
            format_func=lambda item: item.value,
            key="question_types_select",
        )

        num_questions = st.number_input(
            "Number of questions",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="num_questions_input",
        )

        topic_query = st.text_input(
            "Focus topic (for chapter retrieval)",
            value=DEFAULT_TOPIC_QUERY,
            help="Guides which chunks are retrieved from FAISS before generating questions.",
            key="topic_query_input",
        )

        top_k = st.slider(
            "Context chunks to retrieve",
            min_value=2,
            max_value=12,
            value=6,
            help="Number of relevant chapter chunks sent to Gemini.",
            key="top_k_slider",
        )

    st.header("Step 1: Upload Chapter")
    uploaded_file = st.file_uploader(
        "Upload one chapter (PDF or TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=False,
        help="Only one PDF or TXT file per examination is supported.",
        key="chapter_uploader",
    )

    if uploaded_file is not None:
        st.caption(
            f"Uploaded file: **{uploaded_file.name}** ({uploaded_file.size:,} bytes)"
        )

    current_signature = build_config_signature(
        filename=uploaded_file.name if uploaded_file is not None else None,
        file_size=uploaded_file.size if uploaded_file is not None else None,
        topic_query=topic_query,
        difficulty=difficulty,
        question_types=question_types,
        num_questions=int(num_questions),
        top_k=int(top_k),
    )

    generate_clicked = st.button(
        "Generate Exam",
        type="primary",
        key="generate_exam_button",
    )

    if generate_clicked:
        if uploaded_file is None:
            st.error("Please upload a PDF or TXT chapter before generating an exam.")
        elif not question_types:
            st.error("Please select at least one question type.")
        elif not topic_query.strip():
            st.error("Please enter a focus topic to guide chapter retrieval.")
        else:
            file_bytes = uploaded_file.getvalue()
            if not file_bytes:
                st.error("The uploaded file is empty. Please upload a readable PDF or TXT chapter.")
            else:
                try:
                    with st.spinner(
                        "Processing chapter, indexing with FAISS, and generating exam..."
                    ):
                        result = run_exam_generation_pipeline(
                            file_bytes=file_bytes,
                            filename=uploaded_file.name,
                            difficulty=difficulty,
                            question_types=question_types,
                            num_questions=int(num_questions),
                            topic_query=topic_query,
                            top_k=int(top_k),
                        )
                except Exception as exc:
                    st.error(format_user_error(exc))
                else:
                    # Replace the previous exam and clear stale answers/reports only after success.
                    st.session_state.exam_result = result
                    st.session_state.exam_filename = uploaded_file.name
                    st.session_state.exam_config_signature = current_signature
                    _reset_submission_state()
                    if result.insufficient_context:
                        st.warning(
                            "Exam generated with fewer questions due to limited chapter context."
                        )
                    else:
                        st.success(
                            f"Exam generated successfully with {len(result.questions)} questions."
                        )

    stored_result = st.session_state.exam_result
    stored_filename = st.session_state.exam_filename
    stored_signature = st.session_state.exam_config_signature
    stored_report = st.session_state.evaluation_report

    if stored_result is not None and stored_filename is not None:
        st.divider()
        if stored_signature != current_signature:
            st.info(
                f"Showing the previously generated exam for **{stored_filename}** "
                f"({stored_result.request.difficulty.value}, "
                f"{len(stored_result.questions)} questions). "
                "Click **Generate Exam** to create a new exam with your updated settings."
            )

        if stored_report is not None:
            preview_container, report_tab = st.tabs(
                ["Student Exam Preview", "Evaluation Report"]
            )
        else:
            preview_container = st.container()
            report_tab = None

        with preview_container:
            submitted, answers_by_qid = render_student_exam_form(
                stored_result,
                stored_filename,
                exam_version=st.session_state.exam_version,
            )
            if submitted:
                try:
                    submission = StudentSubmission(
                        answers=[
                            StudentAnswer(question_id=qid, answer=ans)
                            for qid, ans in answers_by_qid.items()
                        ]
                    )
                    with st.spinner("Evaluating your answers..."):
                        report = evaluate_exam_submission(stored_result, submission)
                except (ValueError, ValidationError) as exc:
                    st.error(format_user_error(exc))
                else:
                    st.session_state.student_answers = answers_by_qid
                    st.session_state.evaluation_report = report
                    st.rerun()

        if report_tab is not None and stored_report is not None:
            with report_tab:
                render_evaluation_report(stored_report, stored_result)


if __name__ == "__main__":
    main()
