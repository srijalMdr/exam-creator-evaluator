"""Reusable UI helpers and backend orchestration for the Streamlit app."""

from pathlib import Path

from pydantic import ValidationError
import streamlit as st

from src.document.chunker import split_documents
from src.document.loader import load_document
from src.evaluation.schemas import EvaluationReport, EvaluationStatus
from src.generation.question_generator import generate_exam
from src.generation.schemas import (
    Difficulty,
    ExamGenerationRequest,
    ExamResult,
    Question,
    QuestionType,
    SourceReference,
)
from src.retrieval.vector_store import build_vector_store


DEFAULT_TOPIC_QUERY = "Key concepts, definitions, relationships, and main ideas"


def format_marks(value: float) -> str:
    """Format a mark value cleanly (e.g., 1 mark, 2 marks, 1.5 marks)."""
    display = int(value) if float(value).is_integer() else round(value, 2)
    unit = "mark" if value == 1 else "marks"
    return f"{display} {unit}"


def format_source_references(references: list[SourceReference]) -> str:
    """Format verified source references without inventing missing page numbers."""
    parts: list[str] = []
    for ref in references:
        if ref.page is not None:
            parts.append(f"{ref.source} (Page {ref.page})")
        else:
            parts.append(ref.source)
    return ", ".join(parts) if parts else "Not available"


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
    return _format_mcq_option_by_label(question, question.correct_answer)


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

            if question.question_type == QuestionType.MCQ and question.options:
                for option in question.options:
                    st.markdown(f"- **{option.label}.** {option.text}")
            elif question.question_type == QuestionType.TRUE_FALSE:
                st.caption("Select one: True / False")
            elif question.question_type == QuestionType.SHORT_ANSWER:
                st.caption("Expected response length: approximately 1–2 lines.")

            st.caption(f"Source: {format_source_references(question.source_references)}")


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

            st.markdown(f"**Explanation:** {question.explanation}")
            st.caption(f"Source: {format_source_references(question.source_references)}")


def _format_score_pair(awarded: float | None, max_marks: float) -> str:
    """Format an awarded/max mark pair cleanly."""
    max_display = int(max_marks) if float(max_marks).is_integer() else round(max_marks, 2)
    unit = "mark" if max_marks == 1 else "marks"
    if awarded is None:
        return f"Not graded / {max_display} {unit}"
    awarded_display = int(awarded) if float(awarded).is_integer() else round(awarded, 2)
    return f"{awarded_display} / {max_display} {unit}"


def render_student_exam_form(
    result: ExamResult,
    filename: str,
    exam_version: int = 0,
) -> tuple[bool, dict[str, str | None]]:
    """Render the interactive student exam form without revealing answers or criteria."""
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
        return False, {}

    st.caption(
        "Answer as many questions as you can and click **Submit & Evaluate**. "
        "Unanswered questions are allowed and receive 0 marks."
    )
    st.divider()

    answers_by_qid: dict[str, str | None] = {}
    with st.form(key=f"student_exam_form_{exam_version}"):
        for idx, question in enumerate(result.questions, start=1):
            with st.container(border=True):
                header_col, marks_col = st.columns([4, 1])
                header_col.markdown(
                    f"**Question {idx}** · `{question.question_type.value}`"
                )
                marks_col.markdown(f"**{format_marks(question.marks)}**")

                st.write(question.question_text)
                widget_key = f"student_answer_{exam_version}_{question.question_id}"

                if question.question_type == QuestionType.MCQ and question.options:
                    for option in question.options:
                        st.markdown(f"- **{option.label}.** {option.text}")
                    option_labels = [opt.label for opt in question.options]
                    option_map = {opt.label: opt.text for opt in question.options}
                    selection = st.radio(
                        "Select your answer",
                        options=option_labels,
                        index=None,
                        format_func=lambda lbl, m=option_map: f"{lbl}. {m[lbl]}",
                        key=widget_key,
                    )
                    answers_by_qid[question.question_id] = selection

                elif question.question_type == QuestionType.TRUE_FALSE:
                    st.caption("Select one: True / False")
                    selection = st.radio(
                        "Select your answer",
                        options=["True", "False"],
                        index=None,
                        horizontal=True,
                        key=widget_key,
                    )
                    answers_by_qid[question.question_id] = selection

                elif question.question_type == QuestionType.SHORT_ANSWER:
                    st.caption("Expected response length: approximately 1–2 lines.")
                    response_text = st.text_area(
                        "Your answer",
                        value="",
                        height=90,
                        placeholder="Write your concise answer here...",
                        key=widget_key,
                    )
                    cleaned = response_text.strip()
                    answers_by_qid[question.question_id] = cleaned or None

                st.caption(f"Source: {format_source_references(question.source_references)}")

        submitted = st.form_submit_button("Submit & Evaluate", type="primary")

    return submitted, answers_by_qid


def render_evaluation_report(report: EvaluationReport, exam_result: ExamResult) -> None:
    """Render the complete evaluation report after student submission."""
    st.subheader("Evaluation Report")

    if not report.is_complete:
        detail = report.error_message or "One or more short-answer questions could not be graded."
        st.error(
            f"Incomplete evaluation: {report.failed_count} short-answer question(s) "
            f"failed to evaluate ({detail}). No marks were awarded for failed questions."
        )
    elif report.unanswered_count > 0:
        st.warning(
            f"Evaluation complete. {report.unanswered_count} question(s) were left "
            "unanswered and scored 0 marks."
        )
    else:
        st.success("Evaluation complete!")

    score_col, pct_col, unans_col, fail_col = st.columns(4)
    if report.is_complete:
        score_col.metric(
            "Total Score",
            _format_score_pair(report.total_awarded_marks, report.total_max_marks),
        )
        pct_display = f"{report.percentage:.1f}%" if report.percentage is not None else "N/A"
        pct_col.metric("Percentage", pct_display)
    else:
        score_col.metric(
            "Graded Score",
            _format_score_pair(report.total_awarded_marks, report.evaluated_max_marks),
        )
        pct_col.metric("Percentage", "Incomplete")

    unans_col.metric("Unanswered", str(report.unanswered_count))
    fail_col.metric("Failed", str(report.failed_count))

    st.info(report.overall_feedback)

    if report.type_summaries:
        st.markdown("#### Breakdown by Question Type")
        for summary in report.type_summaries:
            extra_parts: list[str] = []
            if summary.unanswered_count > 0:
                extra_parts.append(f"{summary.unanswered_count} unanswered")
            if summary.failed_count > 0:
                extra_parts.append(f"{summary.failed_count} failed")
            extra = f" ({', '.join(extra_parts)})" if extra_parts else ""
            denom = summary.possible_marks if summary.failed_count > 0 else summary.max_marks
            st.markdown(
                f"- **{summary.question_type.value}:** "
                f"{_format_score_pair(summary.awarded_marks, denom)}{extra}"
            )

    st.divider()
    st.markdown("#### Question-by-Question Review")

    question_by_id = {q.question_id: q for q in exam_result.questions}

    for idx, item in enumerate(report.question_evaluations, start=1):
        question = question_by_id.get(item.question_id)
        with st.container(border=True):
            header_col, marks_col = st.columns([4, 1])
            header_col.markdown(
                f"**Question {idx} ({item.question_id})** · "
                f"`{item.question_type.value}` · **{item.status.value}**"
            )
            marks_col.markdown(
                f"**{_format_score_pair(item.awarded_marks, item.max_marks)}**"
            )

            st.write(item.question_text)

            if item.status == EvaluationStatus.UNANSWERED:
                st.markdown("**Your answer:** *No answer submitted*")
            elif item.question_type == QuestionType.MCQ and question is not None:
                st.markdown(
                    f"**Your answer:** {_format_mcq_option_by_label(question, item.student_answer or '')}"
                )
            else:
                st.markdown(f"**Your answer:** {item.student_answer}")

            if item.status == EvaluationStatus.EVALUATION_FAILED:
                st.error(
                    f"Evaluation failed: {item.error_message or 'Unable to grade response.'}"
                )

            st.markdown(f"**Feedback:** {item.feedback}")

            if item.deduction_explanation:
                st.markdown(f"**Why marks were deducted:** {item.deduction_explanation}")

            if item.marking_point_evaluations:
                st.markdown("**Marking criteria breakdown:**")
                for mp_eval in item.marking_point_evaluations:
                    status_label = "Met" if mp_eval.met else "Not fully met"
                    st.markdown(
                        f"- {mp_eval.point} — "
                        f"{_format_score_pair(mp_eval.awarded_marks, mp_eval.max_marks)} "
                        f"({status_label}): {mp_eval.feedback}"
                    )

            if item.question_type == QuestionType.MCQ and question is not None:
                st.markdown(
                    f"**Correct option:** {_format_mcq_correct_option(question)}"
                )
            elif item.question_type == QuestionType.SHORT_ANSWER:
                st.markdown(f"**Expected answer:** {item.correct_answer}")
            else:
                st.markdown(f"**Correct answer:** {item.correct_answer}")

            st.markdown(f"**Explanation:** {item.explanation}")
            st.caption(f"Source: {format_source_references(item.source_references)}")


def _format_mcq_option_by_label(question: Question, label: str) -> str:
    """Return an MCQ option label with text when the label matches an option."""
    if not question.options:
        return label
    for option in question.options:
        if option.label == label:
            return f"{option.label}. {option.text}"
    return label
