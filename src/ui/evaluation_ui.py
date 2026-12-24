"""Streamlit UI helpers for student registration and answer evaluation."""

from __future__ import annotations

import streamlit as st

from src.evaluation.database import EvaluationDatabase, InMemoryEvaluationDatabase
from src.evaluation.grader import apply_mark_override, evaluate_submission
from src.evaluation.loader import (
    build_submission,
    load_answers_from_json_text,
    load_exam_from_json_text,
)
from src.evaluation.report import (
    exam_results_to_csv,
    format_score_caption,
    report_basename,
    report_to_json,
    report_to_markdown,
)
from src.evaluation.schemas import (
    EvaluationReport,
    SavedExam,
    StudentAnswer,
    StudentRecord,
)
from src.evaluation.students import (
    StudentCSVImportError,
    bulk_register_students_from_csv,
    register_student,
    search_students,
)
from src.generation.gemini_client import get_gemini_client
from src.generation.schemas import QuestionType
from src.formatting import format_marks, format_question_marks, format_source_references
from src.ui.exam_ui import format_user_error


ANSWER_STATE_KEY = "eval_answers"
REPORT_STATE_KEY = "eval_report"
SELECTED_STUDENT_KEY = "eval_selected_student_id"
SELECTED_EXAM_KEY = "eval_selected_exam_id"
ATTEMPT_KEY = "eval_attempt"


def clear_answer_and_report_state() -> None:
    """Clear answer form and report when student or exam changes."""
    st.session_state[ANSWER_STATE_KEY] = {}
    st.session_state[REPORT_STATE_KEY] = None


def _ensure_state() -> None:
    defaults = {
        ANSWER_STATE_KEY: {},
        REPORT_STATE_KEY: None,
        SELECTED_STUDENT_KEY: None,
        SELECTED_EXAM_KEY: None,
        ATTEMPT_KEY: 1,
        "eval_db": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_ui_database() -> EvaluationDatabase:
    """Return MongoDB db when configured; otherwise an in-memory store for the session."""
    _ensure_state()
    if st.session_state["eval_db"] is not None:
        return st.session_state["eval_db"]
    try:
        from src.evaluation.database import get_evaluation_database

        db = get_evaluation_database()
        st.session_state["eval_db"] = db
        return db
    except Exception as exc:
        st.warning(
            f"MongoDB unavailable ({exc}). Using an in-memory store for this session only."
        )
        db = InMemoryEvaluationDatabase()
        db.ensure_indexes()
        st.session_state["eval_db"] = db
        return db


def render_student_registration(db: EvaluationDatabase) -> StudentRecord | None:
    """Student-first gate: register, search/select, or bulk CSV import."""
    st.header("1. Select or register a student")
    tab_select, tab_add, tab_bulk = st.tabs(
        ["Search & select", "Add student", "Bulk CSV"]
    )

    with tab_add:
        with st.form("add_student_form"):
            new_id = st.text_input("Student ID")
            new_name = st.text_input("Name")
            new_section = st.text_input("Class / section")
            submitted = st.form_submit_button("Register student", type="primary")
        if submitted:
            try:
                student = register_student(
                    db,
                    student_id=new_id,
                    name=new_name,
                    class_section=new_section,
                )
            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state[SELECTED_STUDENT_KEY] = student.student_id
                clear_answer_and_report_state()
                st.success(f"Registered {student.name} ({student.student_id}).")

    with tab_bulk:
        csv_upload = st.file_uploader("Upload students CSV", type=["csv"], key="students_csv")
        st.caption("Headers required: student_id, name, class_section")
        if csv_upload is not None and st.button("Import CSV", key="import_students_csv"):
            text = csv_upload.getvalue().decode("utf-8-sig")
            try:
                registered, errors = bulk_register_students_from_csv(db, text)
            except StudentCSVImportError as exc:
                st.error("CSV import failed:")
                for err in exc.errors:
                    st.write(f"- {err}")
            else:
                st.success(f"Imported {len(registered)} student(s).")
                for err in errors:
                    st.warning(err)

    with tab_select:
        query = st.text_input("Search by id, name, or class/section", key="student_search")
        matches = search_students(db, query)
        if not matches:
            st.info("No students found. Add one first.")
            selected = None
        else:
            labels = {
                s.student_id: f"{s.student_id} — {s.name} ({s.class_section})"
                for s in matches
            }
            selected = st.selectbox(
                "Student",
                options=list(labels.keys()),
                format_func=lambda sid: labels[sid],
                key="student_selectbox",
            )

        previous = st.session_state.get(SELECTED_STUDENT_KEY)
        if selected and selected != previous:
            st.session_state[SELECTED_STUDENT_KEY] = selected
            clear_answer_and_report_state()
        elif selected:
            st.session_state[SELECTED_STUDENT_KEY] = selected

    selected_id = st.session_state.get(SELECTED_STUDENT_KEY)
    if not selected_id:
        st.warning("Select a student before entering answers.")
        return None

    student = db.get_student(selected_id)
    if student is None:
        st.error("Selected student no longer exists.")
        return None

    st.info(
        f"Entering answers for **{student.name}** "
        f"(`{student.student_id}`, {student.class_section})."
    )
    return student


def render_exam_picker(db: EvaluationDatabase) -> SavedExam | None:
    st.header("2. Select exam")
    upload = st.file_uploader("Or upload paper.json", type=["json"], key="exam_json_upload")
    if upload is not None and st.button("Load uploaded paper.json", key="load_paper_json"):
        try:
            exam = load_exam_from_json_text(upload.getvalue().decode("utf-8"))
            db.save_exam(exam)
            st.session_state[SELECTED_EXAM_KEY] = exam.exam_id
            clear_answer_and_report_state()
            st.success(f"Loaded exam `{exam.exam_id}`.")
        except Exception as exc:
            st.error(str(exc))

    exams = db.list_exams()
    if not exams:
        st.info("No saved exams yet. Create one in the Exam Creator, or upload paper.json.")
        return None

    labels = {exam.exam_id: f"{exam.exam_id} — {exam.title}" for exam in exams}
    selected = st.selectbox(
        "Saved exams",
        options=list(labels.keys()),
        format_func=lambda eid: labels[eid],
        key="exam_selectbox",
    )
    previous = st.session_state.get(SELECTED_EXAM_KEY)
    if selected != previous:
        st.session_state[SELECTED_EXAM_KEY] = selected
        clear_answer_and_report_state()
    else:
        st.session_state[SELECTED_EXAM_KEY] = selected

    return db.get_exam(selected)


def render_answer_entry(
    exam: SavedExam,
    student: StudentRecord,
    db: EvaluationDatabase,
) -> None:
    st.header("3. Enter answers")
    st.caption(
        f"Answers for **{student.name}** (`{student.student_id}`) on exam `{exam.exam_id}`."
    )
    next_attempt = db.next_attempt(exam.exam_id, student.student_id)
    st.session_state[ATTEMPT_KEY] = next_attempt
    st.write(f"This submission will be stored as **attempt {next_attempt}** (retakes never overwrite).")

    answers_state: dict[str, str] = dict(st.session_state.get(ANSWER_STATE_KEY) or {})

    json_upload = st.file_uploader(
        "Optional: upload answers JSON",
        type=["json"],
        key="answers_json_upload",
    )
    if json_upload is not None and st.button("Load answers JSON", key="load_answers_json"):
        try:
            loaded = load_answers_from_json_text(
                json_upload.getvalue().decode("utf-8"),
                expected_exam_id=exam.exam_id,
            )
            answers_state = {item.question_id: item.answer_text for item in loaded}
            st.session_state[ANSWER_STATE_KEY] = answers_state
            st.success(f"Loaded {len(loaded)} answer(s).")
        except Exception as exc:
            st.error(str(exc))

    with st.form("answer_form"):
        for question in exam.questions:
            st.markdown(
                f"**{question.question_id}** · `{question.question_type.value}` · "
                f"{format_marks(question.marks)} · Bloom {question.bloom_level.value}"
            )
            st.write(question.question_text)
            st.caption(
                f"Source: {format_source_references(question.source_references)} · "
                f"Objective: {question.objective_id}"
            )
            key = f"answer_input_{exam.exam_id}_{student.student_id}_{question.question_id}"
            default = answers_state.get(question.question_id, "")
            if question.question_type == QuestionType.MCQ and question.options:
                option_labels = ["—"] + [
                    f"{opt.label}. {opt.text}" for opt in question.options
                ]
                current = default
                index = 0
                for idx, opt in enumerate(question.options, start=1):
                    if current.upper().strip() == opt.label:
                        index = idx
                        break
                choice = st.selectbox(
                    f"Answer {question.question_id}",
                    options=option_labels,
                    index=index,
                    key=key,
                )
                answers_state[question.question_id] = (
                    "" if choice == "—" else choice.split(".", 1)[0].strip()
                )
            elif question.question_type == QuestionType.TRUE_FALSE:
                options = ["—", "True", "False"]
                index = options.index(default) if default in options else 0
                choice = st.selectbox(
                    f"Answer {question.question_id}",
                    options=options,
                    index=index,
                    key=key,
                )
                answers_state[question.question_id] = "" if choice == "—" else choice
            else:
                answers_state[question.question_id] = st.text_area(
                    f"Answer {question.question_id}",
                    value=default,
                    key=key,
                    height=100,
                )
            st.divider()

        evaluate_clicked = st.form_submit_button("Evaluate answers", type="primary")

    st.session_state[ANSWER_STATE_KEY] = answers_state

    if evaluate_clicked:
        answers = [
            StudentAnswer(question_id=qid, answer_text=text)
            for qid, text in answers_state.items()
        ]
        attempt = int(st.session_state[ATTEMPT_KEY])
        submission = build_submission(
            exam_id=exam.exam_id,
            student_id=student.student_id,
            attempt=attempt,
            answers=answers,
        )
        try:
            db.save_submission(submission)
        except Exception as exc:
            st.error(str(exc))
            return

        try:
            client = get_gemini_client()
        except Exception:
            client = None
            st.warning(
                "Gemini client unavailable; written answers will be marked needs_review."
            )

        try:
            with st.spinner("Grading this student..."):
                report = evaluate_submission(exam, submission, client=client)
            db.save_evaluation(report)
            st.session_state[REPORT_STATE_KEY] = report
            st.success(
                f"Evaluation complete for {student.student_id} "
                f"(attempt {attempt}): {format_score_caption(report)}"
            )
        except Exception as exc:
            st.error(format_user_error(exc))
            st.error(str(exc))


def render_report_panel(
    report: EvaluationReport,
    exam: SavedExam,
    student: StudentRecord,
    db: EvaluationDatabase,
) -> None:
    st.header("4. Evaluation report")
    st.write(format_score_caption(report))
    if report.overall_feedback:
        st.info(report.overall_feedback)
    if report.api_error:
        st.warning(
            "Some written answers need review because grading validation/API failed. "
            "They were not auto-scored as zero."
        )

    for grade in report.question_grades:
        with st.container(border=True):
            st.markdown(
                f"**{grade.question_id}** · "
                f"{format_question_marks(grade.marks_awarded, grade.marks_max, grade.needs_review)} · "
                f"{grade.bloom_level.value} · objective `{grade.objective_id}`"
            )
            if grade.what_was_right:
                st.write(f"Right: {grade.what_was_right}")
            if grade.what_was_missing_or_wrong:
                st.write(f"Missing/wrong: {grade.what_was_missing_or_wrong}")
            for item in grade.criterion_scores:
                criterion_marks = (
                    "Pending review"
                    if item.needs_review
                    else f"{item.marks_awarded}/{item.marks_max}"
                )
                st.caption(
                    f"{item.criterion_id}: {criterion_marks} — {item.rationale}"
                )
            st.caption(f"Sources: {format_source_references(grade.source_references)}")
            for ref in grade.source_references:
                if ref.chunk_text:
                    with st.expander("Supporting passage"):
                        st.write(ref.chunk_text)

    st.subheader("Override marks")
    qids = [g.question_id for g in report.question_grades]
    override_qid = st.selectbox("Question", options=qids, key="override_qid")
    selected_grade = next(g for g in report.question_grades if g.question_id == override_qid)
    new_marks = st.number_input(
        "New marks",
        min_value=0.0,
        max_value=float(selected_grade.marks_max),
        value=float(selected_grade.marks_awarded),
        step=0.5,
        key="override_marks",
    )
    reason = st.text_input("Override reason", key="override_reason")
    if st.button("Apply override", key="apply_override"):
        try:
            updated = apply_mark_override(
                report,
                exam=exam,
                question_id=override_qid,
                new_marks=float(new_marks),
                reason=reason,
            )
            db.save_evaluation(updated)
            st.session_state[REPORT_STATE_KEY] = updated
            st.success(
                f"Override saved. New total: {updated.total_marks_awarded}/"
                f"{updated.total_marks_max}"
            )
            st.rerun()
        except Exception as exc:
            st.error(str(exc))

    base = report_basename(report.student_id, report.exam_id, report.attempt)
    md = report_to_markdown(report, exam=exam, student=student)
    js = report_to_json(report)
    st.download_button("Download Markdown report", md, file_name=f"{base}.md", mime="text/markdown")
    st.download_button("Download JSON report", js, file_name=f"{base}.json", mime="application/json")


def render_student_history(db: EvaluationDatabase, student: StudentRecord) -> None:
    st.header("Student history")
    reports = db.list_evaluations_for_student(student.student_id)
    if not reports:
        st.info("No evaluations yet for this student.")
        return
    for report in reports:
        exam = db.get_exam(report.exam_id)
        label = exam.title if exam else report.exam_id
        with st.expander(
            f"{label} · attempt {report.attempt} · {format_score_caption(report)}"
        ):
            st.write(report.overall_feedback)
            if st.button(
                "Open this report",
                key=f"open_report_{report.exam_id}_{report.attempt}",
            ):
                st.session_state[SELECTED_EXAM_KEY] = report.exam_id
                st.session_state[REPORT_STATE_KEY] = report
                st.rerun()
            base = report_basename(report.student_id, report.exam_id, report.attempt)
            st.download_button(
                "Markdown",
                report_to_markdown(report, exam=exam, student=student),
                file_name=f"{base}.md",
                mime="text/markdown",
                key=f"hist_md_{report.evaluation_id}",
            )
            st.download_button(
                "JSON",
                report_to_json(report),
                file_name=f"{base}.json",
                mime="application/json",
                key=f"hist_json_{report.evaluation_id}",
            )


def render_exam_results_table(db: EvaluationDatabase, exam: SavedExam) -> None:
    st.header("Exam results")
    reports = db.list_evaluations_for_exam(exam.exam_id)
    if not reports:
        st.info("No student evaluations for this exam yet.")
        return

    students = {s.student_id: s for s in db.list_students()}
    rows = []
    for report in reports:
        student = students.get(report.student_id)
        rows.append(
            {
                "student_id": report.student_id,
                "name": student.name if student else "",
                "attempt": report.attempt,
                "status": report.status.value,
                "marks": f"{report.total_marks_awarded}/{report.total_marks_max}",
            }
        )
    st.dataframe(rows, use_container_width=True)
    csv_text = exam_results_to_csv(reports, students)
    st.download_button(
        "Download exam results CSV",
        csv_text,
        file_name=f"{exam.exam_id}_results.csv",
        mime="text/csv",
        key="exam_results_csv",
    )


def render_evaluation_app() -> None:
    """Full evaluation page body (student-first)."""
    _ensure_state()
    db = get_ui_database()

    student = render_student_registration(db)
    if student is None:
        return

    view = st.radio(
        "View",
        options=["Grade attempt", "Student history", "Exam results"],
        horizontal=True,
        key="eval_view_mode",
    )

    if view == "Student history":
        render_student_history(db, student)
        return

    exam = render_exam_picker(db)
    if exam is None:
        return

    if view == "Exam results":
        render_exam_results_table(db, exam)
        return

    render_answer_entry(exam, student, db)
    report = st.session_state.get(REPORT_STATE_KEY)
    if isinstance(report, EvaluationReport) and report.exam_id == exam.exam_id and report.student_id == student.student_id:
        render_report_panel(report, exam, student, db)
