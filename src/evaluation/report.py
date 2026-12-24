"""Evaluation report rendering and export helpers."""

from __future__ import annotations

import csv
import json
from io import StringIO

from src.evaluation.schemas import EvaluationReport, SavedExam, StudentRecord
from src.formatting import format_marks, format_question_marks, format_source_references


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def report_basename(student_id: str, exam_id: str, attempt: int) -> str:
    """Build a filesystem-safe report basename including student, exam, and attempt."""
    return f"{_safe_name(student_id)}_{_safe_name(exam_id)}_attempt{attempt}"


def is_total_provisional(report: EvaluationReport) -> bool:
    """A total is provisional while any answer still needs review."""
    return any(grade.needs_review for grade in report.question_grades)


def report_to_json(report: EvaluationReport) -> str:
    payload = report.model_dump(mode="json")
    payload["total_provisional"] = is_total_provisional(report)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def report_to_markdown(
    report: EvaluationReport,
    *,
    exam: SavedExam | None = None,
    student: StudentRecord | None = None,
) -> str:
    """Render a human-readable Markdown evaluation report."""
    title = exam.title if exam else report.exam_id
    student_label = (
        f"{student.name} ({student.student_id}, {student.class_section})"
        if student
        else report.student_id
    )
    score = (
        f"{report.total_marks_awarded} / {report.total_marks_max}"
        + (" (provisional — pending review)" if is_total_provisional(report) else "")
    )
    lines = [
        f"# Evaluation Report — {title}",
        "",
        f"- **Student:** {student_label}",
        f"- **Exam ID:** {report.exam_id}",
        f"- **Attempt:** {report.attempt}",
        f"- **Status:** {report.status.value}",
        f"- **Score:** {score}",
        f"- **Model:** {report.model_name or 'n/a'}",
        f"- **Prompt version:** {report.prompt_version or 'n/a'}",
        "",
        "## Overall feedback",
        report.overall_feedback or "_No overall feedback._",
        "",
        "## Per-question results",
    ]

    for grade in report.question_grades:
        objective = grade.objective_id + (
            f" — revise **{grade.revision_topic}**" if grade.revision_topic else ""
        )
        lines.extend(
            [
                "",
                f"### {grade.question_id} ({grade.question_type.value})",
                f"- Marks: {format_question_marks(grade.marks_awarded, grade.marks_max, grade.needs_review)}",
                f"- Bloom: {grade.bloom_level.value}",
                f"- Objective: {objective}",
                f"- Needs review: {'yes' if grade.needs_review else 'no'}",
            ]
        )
        if grade.what_was_right:
            lines.append(f"- What was right: {grade.what_was_right}")
        if grade.what_was_missing_or_wrong:
            lines.append(f"- Missing/wrong: {grade.what_was_missing_or_wrong}")
        if grade.criterion_scores:
            lines.append("- Criterion scores:")
            for item in grade.criterion_scores:
                marks = (
                    "Pending review (needs review)"
                    if item.needs_review
                    else f"{item.marks_awarded}/{item.marks_max}"
                )
                lines.append(
                    f"  - `{item.criterion_id}`: {marks} — {item.rationale}"
                )
        if grade.source_references:
            lines.append(f"- References: {format_source_references(grade.source_references)}")
            for ref in grade.source_references:
                if ref.chunk_text:
                    chapter = f", chapter {ref.chapter}" if ref.chapter else ""
                    page = f"p.{ref.page}" if ref.page is not None else "page n/a"
                    lines.append(
                        f"  - Supporting passage ({ref.source}, {page}{chapter}): "
                        f"{ref.chunk_text}"
                    )
        if grade.teacher_override:
            lines.append(f"- Teacher override: {grade.override_reason}")

    lines.extend(["", "## Marks by syllabus objective"])
    lines.extend(
        f"- `{s.objective_id}` {s.topic}: {s.marks_awarded}/{s.marks_max}"
        for s in report.objective_summaries
    )
    lines.extend(["", "## Marks by Bloom level"])
    lines.extend(
        f"- {s.bloom_level.value}: {s.marks_awarded}/{s.marks_max}"
        for s in report.bloom_summaries
    )
    if report.override_history:
        lines.extend(["", "## Override history"])
        lines.extend(
            f"- {item.question_id}: {item.previous_marks} → {item.new_marks} ({item.reason})"
            for item in report.override_history
        )
    if report.api_error:
        lines.extend(["", "## Grading notes", f"- API/validation issue: {report.api_error}"])
    return "\n".join(lines) + "\n"


def exam_results_to_csv(
    reports: list[EvaluationReport],
    students_by_id: dict[str, StudentRecord] | None = None,
) -> str:
    """Export one exam's student results as CSV."""
    buffer = StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "student_id", "name", "class_section", "exam_id", "attempt", "status",
            "marks_awarded", "marks_max", "needs_review", "total_provisional",
        ]
    )
    for report in reports:
        student = (students_by_id or {}).get(report.student_id)
        provisional = is_total_provisional(report)
        writer.writerow(
            [
                report.student_id,
                student.name if student else "",
                student.class_section if student else "",
                report.exam_id,
                report.attempt,
                report.status.value,
                report.total_marks_awarded,
                report.total_marks_max,
                provisional,
                provisional,
            ]
        )
    return buffer.getvalue()


def format_score_caption(report: EvaluationReport) -> str:
    caption = (
        f"{format_marks(report.total_marks_awarded)} / "
        f"{format_marks(report.total_marks_max)} · {report.status.value}"
    )
    return caption + (" · provisional" if is_total_provisional(report) else "")
