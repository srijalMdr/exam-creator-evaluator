"""Reusable UI helpers and backend orchestration for the Streamlit app."""

from pathlib import Path

from pydantic import ValidationError
import streamlit as st

from src.document.chunker import split_documents
from src.document.loader import load_document
from src.evaluation.loader import exam_to_paper_json
from src.evaluation.schemas import SavedExam, build_saved_exam, new_exam_id
from src.evaluation.syllabus import (
    apply_objective_mapping,
    extract_objectives,
    map_questions_to_objectives,
)
from src.formatting import format_marks, format_source_references
from src.generation.question_generator import generate_exam
from src.generation.schemas import (
    Difficulty,
    ExamGenerationRequest,
    ExamResult,
    LearningObjective,
    Question,
    QuestionType,
)
from src.retrieval.vector_store import build_vector_store


DEFAULT_TOPIC_QUERY = "Key concepts, definitions, relationships, and main ideas"


def prepare_exam_for_save(
    result: ExamResult,
    *,
    filename: str,
    objectives: list[LearningObjective],
    objective_mapping: dict[str, str],
    exam_id: str | None = None,
) -> SavedExam:
    """Attach objective mapping, ensure rubrics/Bloom, and build a SavedExam paper."""
    mapped_questions = apply_objective_mapping(result.questions, objective_mapping)
    enriched_result = result.model_copy(
        update={
            "questions": mapped_questions,
            "objectives": objectives,
            "source_filename": filename,
            "exam_id": exam_id or new_exam_id(),
        }
    )
    return build_saved_exam(
        exam_result=enriched_result,
        title=build_exam_title(filename, result.request.difficulty),
        source_filename=filename,
        objectives=objectives,
        exam_id=enriched_result.exam_id,
    )


def build_exam_title(filename: str, difficulty: Difficulty) -> str:
    """Create a readable exam title from the uploaded chapter filename."""
    stem = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    chapter_name = stem.title() if stem else "Uploaded Chapter"
    return f"{chapter_name} — {difficulty.value} Exam"


def build_config_signature(
    filename: str | None,
    file_size: int | None,
    topic_query: str,
    difficulty: Difficulty,
    question_types: list[QuestionType],
    num_questions: int,
    top_k: int,
) -> tuple:
    """Create a comparable snapshot of the upload and exam settings."""
    sorted_types = tuple(sorted(q_type.value for q_type in question_types))
    return (
        filename or "",
        file_size or 0,
        topic_query.strip(),
        difficulty.value,
        sorted_types,
        num_questions,
        top_k,
    )


def format_user_error(exc: Exception) -> str:
    """Convert backend exceptions into safe, user-friendly UI error messages."""
    raw = str(exc)
    lowered = raw.lower()

    if isinstance(exc, ValidationError):
        return (
            "The generated exam data or configuration was invalid. "
            "Please review your settings and try generating again."
        )

    if "gemini_api_key" in lowered or "google_api_key" in lowered or "api key" in lowered:
        return (
            "Gemini API key is missing or invalid. Please configure GEMINI_API_KEY "
            "in your local .env file and restart the app."
        )

    if any(token in lowered for token in ("429", "quota", "rate limit", "resource_exhausted")):
        return (
            "Gemini API rate limit or quota was reached. Please wait a moment and try again."
        )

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
        return (
            "Unable to reach the Gemini API right now. Please check your internet "
            "connection and try again."
        )

    if isinstance(exc, ValueError):
        # Backend ValueErrors from loader/chunker/generator are already written
        # for users, except if they mention unexpected secrets or huge traces.
        if "malformed structured output" in lowered or "duplicate questions" in lowered:
            return (
                "The AI returned invalid or duplicate questions. "
                "Please try generating the exam again."
            )
        if "unknown chunk_id" in lowered or "not present in the retrieved context" in lowered:
            return (
                "Some generated questions could not be verified against the uploaded "
                "chapter. Please try again or adjust the focus topic."
            )
        if len(raw) <= 220 and "aiza" not in lowered and "secret" not in lowered:
            return raw
        return (
            "Could not process the uploaded document or exam configuration. "
            "Please verify your file and try again."
        )

    return (
        "An unexpected error occurred while generating the exam. "
        "Please try again or check your local setup."
    )


def run_exam_generation_pipeline(
    file_bytes: bytes,
    filename: str,
    difficulty: Difficulty,
    question_types: list[QuestionType],
    num_questions: int,
    topic_query: str = DEFAULT_TOPIC_QUERY,
    top_k: int = 6,
) -> ExamResult:
    """Execute the Day 1 backend pipeline using the existing project modules."""
    documents = load_document(file_bytes, filename)
    chunks = split_documents(documents)
    vector_store = build_vector_store(chunks)

    request = ExamGenerationRequest(
        topic_query=topic_query.strip(),
        difficulty=difficulty,
        question_types=question_types,
        num_questions=num_questions,
        top_k=top_k,
    )
    return generate_exam(vector_store=vector_store, request=request)


def _format_mcq_correct_option(question: Question) -> str:
    """Return the winning MCQ option label together with its text."""
    if not question.options:
        return question.correct_answer
    for option in question.options:
        if option.label == question.correct_answer:
            return f"{option.label}. {option.text}"
    return question.correct_answer


def render_exam_preview(result: ExamResult, filename: str) -> None:
    """Render the student-facing exam view without answers or explanations."""
    title = build_exam_title(filename, result.request.difficulty)
    st.subheader(title)

    col_diff, col_count, col_marks = st.columns(3)
    col_diff.metric("Difficulty", result.request.difficulty.value)
    col_count.metric("Questions", len(result.questions))
    col_marks.metric("Total Marks", format_marks(result.total_marks))

    if result.insufficient_context and result.message:
        st.warning(f"Limited chapter context: {result.message}")

    if not result.questions:
        st.info(
            "No grounded questions could be generated from the retrieved chapter content. "
            "Try broadening the focus topic or uploading a richer chapter."
        )
        return

    st.divider()

    for idx, question in enumerate(result.questions, start=1):
        with st.container(border=True):
            header_col, marks_col = st.columns([4, 1])
            header_col.markdown(
                f"**Question {idx}** · `{question.question_type.value}`"
            )
            marks_col.markdown(f"**{format_marks(question.marks)}**")

            st.write(question.question_text)

            meta_bits = []
            if question.bloom_level:
                meta_bits.append(f"Bloom: {question.bloom_level.value}")
            if question.objective_id:
                meta_bits.append(f"Objective: {question.objective_id}")
            if meta_bits:
                st.caption(" · ".join(meta_bits))

            if question.question_type == QuestionType.MCQ and question.options:
                for option in question.options:
                    st.markdown(f"- **{option.label}.** {option.text}")
            elif question.question_type == QuestionType.TRUE_FALSE:
                st.caption("Select one: True / False")
            elif question.question_type == QuestionType.SHORT_ANSWER:
                st.caption("Expected response length: approximately 1–2 lines.")

            st.caption(f"Source: {format_source_references(question.source_references)}")
            for ref in question.source_references:
                if ref.chunk_text:
                    with st.expander(f"Supporting passage ({ref.chunk_id or 'chunk'})", expanded=False):
                        st.write(ref.chunk_text)


def render_answer_key(result: ExamResult) -> None:
    """Render the separate instructor answer key with explanations and criteria."""
    st.subheader("Instructor Answer Key")
    st.warning(
        "Instructor view only — keep this tab closed while students are viewing the exam."
    )

    if not result.questions:
        st.info("No answers available because no questions were generated.")
        return

    for idx, question in enumerate(result.questions, start=1):
        with st.container(border=True):
            st.markdown(
                f"**Answer {idx} ({question.question_id})** · "
                f"`{question.question_type.value}` · {format_marks(question.marks)}"
            )

            if question.question_type == QuestionType.MCQ:
                st.markdown(
                    f"**Correct option:** {_format_mcq_correct_option(question)}"
                )
            elif question.question_type == QuestionType.TRUE_FALSE:
                st.markdown(f"**Correct answer:** {question.correct_answer}")
            elif question.question_type == QuestionType.SHORT_ANSWER:
                st.markdown(
                    f"**Expected answer:** {question.expected_answer or question.correct_answer}"
                )
                if question.marking_points:
                    st.markdown("**Marking points:**")
                    for point in question.marking_points:
                        st.markdown(
                            f"- {point.point} ({format_marks(point.marks)})"
                        )

            if question.bloom_level:
                st.caption(f"Bloom level: {question.bloom_level.value}")
            if question.objective_id:
                st.caption(f"Objective: {question.objective_id}")
            if question.rubric:
                st.markdown("**Rubric:**")
                for item in question.rubric:
                    st.markdown(
                        f"- `{item.criterion_id}` {item.description} "
                        f"({format_marks(item.marks)})"
                    )

            st.markdown(f"**Explanation:** {question.explanation}")
            st.caption(f"Source: {format_source_references(question.source_references)}")
            for ref in question.source_references:
                if ref.chunk_text:
                    with st.expander(f"Cited chunk ({ref.chunk_id or 'chunk'})", expanded=False):
                        st.write(ref.chunk_text)


def render_syllabus_and_save_panel(
    result: ExamResult,
    filename: str,
    *,
    save_callback=None,
) -> SavedExam | None:
    """Syllabus upload/paste, objective mapping review, paper.json + MongoDB save."""
    st.subheader("Step 2: Syllabus objectives & save exam")
    st.write(
        "Paste or upload syllabus text, extract objectives, review the question mapping, "
        "then download `paper.json` and optionally save to MongoDB."
    )

    syllabus_upload = st.file_uploader(
        "Upload syllabus (TXT)",
        type=["txt"],
        key="syllabus_uploader",
    )
    syllabus_text = st.text_area(
        "Or paste syllabus text",
        height=160,
        key="syllabus_text_area",
    )
    if syllabus_upload is not None:
        try:
            syllabus_text = syllabus_upload.getvalue().decode("utf-8-sig")
        except UnicodeDecodeError:
            st.error("Syllabus file must be UTF-8 text.")
            return None

    if st.button("Extract objectives & map questions", key="extract_objectives_button"):
        try:
            objectives = extract_objectives(syllabus_text)
            mapping = map_questions_to_objectives(result.questions, objectives)
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state.syllabus_objectives = objectives
            st.session_state.objective_mapping = mapping
            st.success(f"Extracted {len(objectives)} objective(s). Review the mapping below.")

    objectives: list[LearningObjective] = st.session_state.get("syllabus_objectives") or []
    mapping: dict[str, str] = dict(st.session_state.get("objective_mapping") or {})

    if not objectives:
        st.info("Extract syllabus objectives before saving the exam.")
        return None

    st.markdown("**Learning objectives**")
    for obj in objectives:
        st.markdown(f"- `{obj.objective_id}` **{obj.topic}** — {obj.description}")

    st.markdown("**Question → objective mapping (editable)**")
    objective_ids = [obj.objective_id for obj in objectives]
    revised_mapping: dict[str, str] = {}
    for question in result.questions:
        default_idx = 0
        current = mapping.get(question.question_id, objective_ids[0])
        if current in objective_ids:
            default_idx = objective_ids.index(current)
        chosen = st.selectbox(
            f"{question.question_id}: {question.question_text[:80]}",
            options=objective_ids,
            index=default_idx,
            key=f"obj_map_{question.question_id}",
            format_func=lambda oid: next(
                (f"{o.objective_id} — {o.topic}" for o in objectives if o.objective_id == oid),
                oid,
            ),
        )
        revised_mapping[question.question_id] = chosen

    st.session_state.objective_mapping = revised_mapping

    try:
        saved = prepare_exam_for_save(
            result,
            filename=filename,
            objectives=objectives,
            objective_mapping=revised_mapping,
            exam_id=st.session_state.get("pending_exam_id"),
        )
    except Exception as exc:
        st.error(str(exc))
        return None

    st.session_state.pending_exam_id = saved.exam_id
    st.caption(f"Exam id: `{saved.exam_id}`")

    paper_json = exam_to_paper_json(saved)
    st.download_button(
        "Download paper.json",
        data=paper_json,
        file_name=f"{saved.exam_id}_paper.json",
        mime="application/json",
        key="download_paper_json",
    )

    if st.button("Save exam to MongoDB", type="primary", key="save_exam_mongo"):
        if save_callback is None:
            st.error("MongoDB save is not configured.")
            return saved
        try:
            save_callback(saved)
        except Exception as exc:
            st.error(str(exc))
        else:
            st.success(f"Saved exam `{saved.exam_id}` to MongoDB.")
            st.session_state.saved_exam = saved
    return saved

