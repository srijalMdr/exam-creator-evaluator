"""Streamlit web interface for the AI Exam Creator (Day 1)."""

import streamlit as st

from src.generation.schemas import Difficulty, QuestionType
from src.ui.exam_ui import (
    DEFAULT_TOPIC_QUERY,
    build_config_signature,
    format_user_error,
    render_answer_key,
    render_exam_preview,
    render_syllabus_and_save_panel,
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
    if "syllabus_objectives" not in st.session_state:
        st.session_state.syllabus_objectives = None
    if "objective_mapping" not in st.session_state:
        st.session_state.objective_mapping = None
    if "pending_exam_id" not in st.session_state:
        st.session_state.pending_exam_id = None
    if "saved_exam" not in st.session_state:
        st.session_state.saved_exam = None


def _save_exam_to_mongo(saved_exam) -> None:
    """Persist a finalized exam paper; surfaces configuration errors clearly."""
    from src.evaluation.database import get_evaluation_database

    db = get_evaluation_database()
    db.save_exam(saved_exam)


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
                    # Replace the previous exam only after generation succeeds.
                    st.session_state.exam_result = result
                    st.session_state.exam_filename = uploaded_file.name
                    st.session_state.exam_config_signature = current_signature
                    st.session_state.syllabus_objectives = None
                    st.session_state.objective_mapping = None
                    st.session_state.pending_exam_id = None
                    st.session_state.saved_exam = None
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

    if stored_result is not None and stored_filename is not None:
        st.divider()
        if stored_signature != current_signature:
            st.info(
                f"Showing the previously generated exam for **{stored_filename}** "
                f"({stored_result.request.difficulty.value}, "
                f"{len(stored_result.questions)} questions). "
                "Click **Generate Exam** to create a new exam with your updated settings."
            )

        preview_tab, answer_key_tab, save_tab = st.tabs(
            ["Student Exam Preview", "Instructor Answer Key", "Syllabus & Save"]
        )
        with preview_tab:
            render_exam_preview(stored_result, stored_filename)
        with answer_key_tab:
            render_answer_key(stored_result)
        with save_tab:
            if stored_result.questions:
                render_syllabus_and_save_panel(
                    stored_result,
                    stored_filename,
                    save_callback=_save_exam_to_mongo,
                )
            else:
                st.info("Generate grounded questions before syllabus mapping and save.")


if __name__ == "__main__":
    main()
