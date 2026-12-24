"""Student registration, search, and bulk CSV import."""

from __future__ import annotations

import csv
from io import StringIO

from src.evaluation.database import EvaluationDatabase
from src.evaluation.schemas import StudentRecord


class StudentCSVImportError(ValueError):
    """Raised when bulk student CSV rows are invalid."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def register_student(
    db: EvaluationDatabase,
    *,
    student_id: str,
    name: str,
    class_section: str,
) -> StudentRecord:
    """Add a new student. Duplicate student_id raises ValueError."""
    student = StudentRecord(
        student_id=student_id,
        name=name,
        class_section=class_section,
    )
    db.upsert_student(student)
    return student


def search_students(db: EvaluationDatabase, query: str = "") -> list[StudentRecord]:
    """Search students by id, name, or class/section."""
    return db.search_students(query)


def _parse_student_rows(csv_text: str) -> tuple[list[tuple[int, StudentRecord]], list[str]]:
    """Parse student CSV rows, keeping each row's number for error messages."""
    if not (csv_text or "").strip():
        return [], ["CSV is empty."]

    reader = csv.DictReader(StringIO(csv_text.strip()))
    if reader.fieldnames is None:
        return [], ["CSV is missing a header row."]
    headers = {
        (name or "").strip().lower().replace(" ", "_"): name
        for name in reader.fieldnames
    }
    id_key, name_key = headers.get("student_id"), headers.get("name")
    section_key = next(
        (headers[key] for key in ("class_section", "class/section", "class", "section") if key in headers),
        None,
    )
    if not id_key or not name_key or not section_key:
        return [], [
            "CSV must include headers: student_id, name, class_section "
            "(or class/section)."
        ]

    students: list[tuple[int, StudentRecord]] = []
    errors: list[str] = []
    seen_ids: dict[str, int] = {}

    for row_number, row in enumerate(reader, start=2):
        student_id = (row.get(id_key) or "").strip()
        name = (row.get(name_key) or "").strip()
        section = (row.get(section_key) or "").strip()
        if not student_id:
            errors.append(f"Row {row_number}: blank student_id.")
        elif not name:
            errors.append(f"Row {row_number}: blank name for student_id '{student_id}'.")
        elif not section:
            errors.append(
                f"Row {row_number}: blank class/section for student_id '{student_id}'."
            )
        elif student_id in seen_ids:
            errors.append(
                f"Row {row_number}: duplicate student_id '{student_id}' "
                f"(also on row {seen_ids[student_id]})."
            )
        else:
            seen_ids[student_id] = row_number
            students.append(
                (
                    row_number,
                    StudentRecord(
                        student_id=student_id,
                        name=name,
                        class_section=section,
                    ),
                )
            )

    return students, errors


def parse_students_csv(csv_text: str) -> tuple[list[StudentRecord], list[str]]:
    """Parse student CSV rows and return valid students plus row-numbered errors.

    Expected headers (case-insensitive): student_id, name, class_section
    (class/section and class are also accepted for the third column).
    """
    rows, errors = _parse_student_rows(csv_text)
    return [student for _, student in rows], errors


def bulk_register_students_from_csv(
    db: EvaluationDatabase,
    csv_text: str,
) -> tuple[list[StudentRecord], list[str]]:
    """Register students from CSV, rejecting blank/duplicate or existing IDs."""
    rows, errors = _parse_student_rows(csv_text)
    if errors and not rows:
        raise StudentCSVImportError(errors)

    registered: list[StudentRecord] = []
    for row_number, student in rows:
        if db.get_student(student.student_id) is not None:
            errors.append(
                f"Row {row_number}: student_id '{student.student_id}' already exists."
            )
            continue
        try:
            db.upsert_student(student)
            registered.append(student)
        except ValueError as exc:
            errors.append(f"Row {row_number}: {exc}")

    if not registered and errors:
        raise StudentCSVImportError(errors)

    return registered, errors
