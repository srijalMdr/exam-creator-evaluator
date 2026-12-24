"""Streamlit AppTest coverage for pages/evaluate.py using a fake database."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.evaluation.database import InMemoryEvaluationDatabase
from src.evaluation.grader import evaluate_submission
from src.evaluation.loader import load_exam_from_path
from src.evaluation.schemas import AnswerSubmission, StudentAnswer
from src.evaluation.students import register_student

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATE_PAGE = str(PROJECT_ROOT / "pages" / "evaluate.py")
SAMPLES = PROJECT_ROOT / "samples"


def _build_fake_db(*, with_students: bool = True, with_second_exam: bool = False):
    db = InMemoryEvaluationDatabase()
    db.ensure_indexes()
    exam = load_exam_from_path(SAMPLES / "sample_paper.json")
    db.save_exam(exam)
    if with_second_exam:
        second = exam.model_copy(
            update={"exam_id": "exam_second", "title": "Second Sample Exam"}
        )
        db.save_exam(second)
    if with_students:
        register_student(db, student_id="S001", name="Ada Lovelace", class_section="10-A")
        register_student(db, student_id="S002", name="Alan Turing", class_section="10-A")
    return db, exam


def _run_evaluate_page(db: InMemoryEvaluationDatabase) -> AppTest:
    at = AppTest.from_file(EVALUATE_PAGE)
    at.session_state["eval_db"] = db
    at.run(timeout=15)
    return at


def test_no_answers_before_student_selected():
    db, _ = _build_fake_db(with_students=False)
    at = _run_evaluate_page(db)

    assert not at.exception
    headers = [header.value for header in at.header]
    assert headers == ["1. Select or register a student"]
    assert "3. Enter answers" not in headers
    assert any(
        "select a student before entering answers" in warning.value.lower()
        for warning in at.warning
    )
    # No answer widgets and no evaluation button are shown before a student is selected.
    assert not [s for s in at.selectbox if s.key and s.key.startswith("answer_input_")]
    assert not [t for t in at.text_area if t.key and t.key.startswith("answer_input_")]
    assert not any("evaluate answers" in button.label.lower() for button in at.button)


def test_provisional_report_shows_pending_review_and_provisional_total():
    db, exam = _build_fake_db()
    submission = AnswerSubmission(
        exam_id=exam.exam_id,
        student_id="S001",
        attempt=1,
        answers=[
            StudentAnswer(question_id="Q1", answer_text="A"),
            StudentAnswer(question_id="Q2", answer_text="True"),
            StudentAnswer(question_id="Q3", answer_text="sunlight water CO2 glucose"),
        ],
    )
    report = evaluate_submission(exam, submission, client=None)
    at = _run_evaluate_page(db)
    at.session_state["eval_selected_student_id"] = "S001"
    at.session_state["eval_selected_exam_id"] = exam.exam_id
    at.session_state["eval_report"] = report
    at.run(timeout=15)

    assert not at.exception
    text_parts = [item.value for item in at.markdown]
    text_parts += [item.value for item in at.caption]
    joined = "\n".join(text_parts)
    assert "Pending review" in joined
    assert "provisional" in joined.lower()


def test_answers_and_report_clear_when_student_changes():
    db, _ = _build_fake_db()
    at = _run_evaluate_page(db)
    assert not at.exception
    assert at.session_state["eval_selected_student_id"] == "S001"

    at.session_state["eval_answers"] = {
        "Q1": "A",
        "Q2": "True",
        "Q3": "answer for the first student",
    }
    at.session_state["eval_report"] = "stale-report"

    at.selectbox(key="student_selectbox").set_value("S002").run(timeout=15)

    assert not at.exception
    assert at.session_state["eval_selected_student_id"] == "S002"
    assert at.session_state["eval_report"] is None
    assert all(value == "" for value in at.session_state["eval_answers"].values())
    assert all(
        area.value == ""
        for area in at.text_area
        if area.key and area.key.startswith("answer_input_")
    )
    assert "4. Evaluation report" not in [header.value for header in at.header]


def test_answers_and_report_clear_when_exam_changes():
    db, _ = _build_fake_db(with_second_exam=True)
    at = _run_evaluate_page(db)
    assert not at.exception
    assert at.session_state["eval_selected_exam_id"] == "exam_sample001"

    at.session_state["eval_answers"] = {
        "Q1": "B",
        "Q2": "False",
        "Q3": "answer for the first exam",
    }
    at.session_state["eval_report"] = "stale-report"

    at.selectbox(key="exam_selectbox").set_value("exam_second").run(timeout=15)

    assert not at.exception
    assert at.session_state["eval_selected_exam_id"] == "exam_second"
    assert at.session_state["eval_report"] is None
    assert all(value == "" for value in at.session_state["eval_answers"].values())
    assert all(
        area.value == ""
        for area in at.text_area
        if area.key and area.key.startswith("answer_input_")
    )
    assert all(
        s.key and "exam_second" in s.key
        for s in at.selectbox
        if s.key and s.key.startswith("answer_input_")
    )
    assert "4. Evaluation report" not in [header.value for header in at.header]
