"""MongoDB persistence for exams, students, submissions, and evaluations."""

from __future__ import annotations

from typing import Any, Protocol

from pymongo import ASCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from config.settings import get_mongodb_database_name, get_mongodb_uri
from src.evaluation.schemas import (
    AnswerSubmission,
    EvaluationReport,
    SavedExam,
    StudentRecord,
    utc_now,
)


class EvaluationDatabase(Protocol):
    """Protocol implemented by MongoDB and in-memory stores."""

    def ensure_indexes(self) -> None: ...
    def save_exam(self, exam: SavedExam) -> None: ...
    def get_exam(self, exam_id: str) -> SavedExam | None: ...
    def list_exams(self) -> list[SavedExam]: ...
    def exam_has_submissions(self, exam_id: str) -> bool: ...
    def upsert_student(self, student: StudentRecord) -> None: ...
    def get_student(self, student_id: str) -> StudentRecord | None: ...
    def search_students(self, query: str) -> list[StudentRecord]: ...
    def list_students(self) -> list[StudentRecord]: ...
    def save_submission(self, submission: AnswerSubmission) -> None: ...
    def next_attempt(self, exam_id: str, student_id: str) -> int: ...
    def save_evaluation(self, report: EvaluationReport) -> None: ...
    def get_evaluation(
        self, exam_id: str, student_id: str, attempt: int
    ) -> EvaluationReport | None: ...
    def list_evaluations_for_student(self, student_id: str) -> list[EvaluationReport]: ...
    def list_evaluations_for_exam(self, exam_id: str) -> list[EvaluationReport]: ...


def _to_doc(model: Any) -> dict[str, Any]:
    return model.model_dump(mode="json")


class MongoEvaluationDatabase:
    """pymongo-backed store. Never logs MONGODB_URI."""

    def __init__(
        self,
        uri: str | None = None,
        database_name: str | None = None,
        client: MongoClient | None = None,
    ) -> None:
        self._client = (
            client
            if client is not None
            else MongoClient(uri or get_mongodb_uri(), serverSelectionTimeoutMS=8000)
        )
        self._db: Database = self._client[database_name or get_mongodb_database_name()]
        self.exams: Collection = self._db["exams"]
        self.students: Collection = self._db["students"]
        self.submissions: Collection = self._db["submissions"]
        self.evaluations: Collection = self._db["evaluations"]

    def ensure_indexes(self) -> None:
        self.exams.create_index([("exam_id", ASCENDING)], unique=True)
        self.students.create_index([("student_id", ASCENDING)], unique=True)
        self.submissions.create_index(
            [("exam_id", ASCENDING), ("student_id", ASCENDING), ("attempt", ASCENDING)],
            unique=True,
        )
        self.evaluations.create_index(
            [("exam_id", ASCENDING), ("student_id", ASCENDING), ("attempt", ASCENDING)],
            unique=True,
        )
        self.evaluations.create_index([("evaluation_id", ASCENDING)], unique=True)

    def save_exam(self, exam: SavedExam) -> None:
        doc = _to_doc(exam)
        if self.exams.find_one({"exam_id": exam.exam_id}) is not None:
            if self.exam_has_submissions(exam.exam_id):
                raise ValueError(
                    f"Cannot overwrite exam '{exam.exam_id}' because submissions already exist."
                )
            self.exams.replace_one({"exam_id": exam.exam_id}, doc)
            return
        try:
            self.exams.insert_one(doc)
        except DuplicateKeyError as exc:
            raise ValueError(f"Exam id '{exam.exam_id}' already exists.") from exc

    def get_exam(self, exam_id: str) -> SavedExam | None:
        doc = self.exams.find_one({"exam_id": exam_id}, {"_id": 0})
        return SavedExam.model_validate(doc) if doc else None

    def list_exams(self) -> list[SavedExam]:
        docs = self.exams.find({}, {"_id": 0}).sort("created_at", -1)
        return [SavedExam.model_validate(doc) for doc in docs]

    def exam_has_submissions(self, exam_id: str) -> bool:
        return self.submissions.find_one({"exam_id": exam_id}, {"_id": 1}) is not None

    def upsert_student(self, student: StudentRecord) -> None:
        if self.students.find_one({"student_id": student.student_id}) is not None:
            raise ValueError(f"Student id '{student.student_id}' already exists.")
        try:
            self.students.insert_one(_to_doc(student))
        except DuplicateKeyError as exc:
            raise ValueError(f"Student id '{student.student_id}' already exists.") from exc

    def get_student(self, student_id: str) -> StudentRecord | None:
        doc = self.students.find_one({"student_id": student_id}, {"_id": 0})
        return StudentRecord.model_validate(doc) if doc else None

    def search_students(self, query: str) -> list[StudentRecord]:
        cleaned = query.strip()
        if not cleaned:
            return self.list_students()
        regex = {"$regex": cleaned, "$options": "i"}
        docs = self.students.find(
            {"$or": [{"student_id": regex}, {"name": regex}, {"class_section": regex}]},
            {"_id": 0},
        ).sort("student_id", 1)
        return [StudentRecord.model_validate(doc) for doc in docs]

    def list_students(self) -> list[StudentRecord]:
        docs = self.students.find({}, {"_id": 0}).sort("student_id", 1)
        return [StudentRecord.model_validate(doc) for doc in docs]

    def save_submission(self, submission: AnswerSubmission) -> None:
        try:
            self.submissions.insert_one(_to_doc(submission))
        except DuplicateKeyError as exc:
            raise ValueError(
                f"Submission already exists for exam={submission.exam_id}, "
                f"student={submission.student_id}, attempt={submission.attempt}."
            ) from exc

    def next_attempt(self, exam_id: str, student_id: str) -> int:
        doc = self.submissions.find_one(
            {"exam_id": exam_id, "student_id": student_id},
            {"attempt": 1, "_id": 0},
            sort=[("attempt", -1)],
        )
        return int(doc["attempt"]) + 1 if doc else 1

    def save_evaluation(self, report: EvaluationReport) -> None:
        payload = _to_doc(report)
        payload["updated_at"] = utc_now().isoformat()
        key = {
            "exam_id": report.exam_id,
            "student_id": report.student_id,
            "attempt": report.attempt,
        }
        if self.evaluations.find_one(key) is None:
            try:
                self.evaluations.insert_one(payload)
            except DuplicateKeyError as exc:
                raise ValueError(
                    f"Evaluation already exists for exam={report.exam_id}, "
                    f"student={report.student_id}, attempt={report.attempt}."
                ) from exc
            return
        self.evaluations.replace_one(key, payload)

    def get_evaluation(
        self, exam_id: str, student_id: str, attempt: int
    ) -> EvaluationReport | None:
        doc = self.evaluations.find_one(
            {"exam_id": exam_id, "student_id": student_id, "attempt": attempt},
            {"_id": 0},
        )
        return EvaluationReport.model_validate(doc) if doc else None

    def list_evaluations_for_student(self, student_id: str) -> list[EvaluationReport]:
        docs = self.evaluations.find({"student_id": student_id}, {"_id": 0}).sort(
            [("exam_id", 1), ("attempt", 1)]
        )
        return [EvaluationReport.model_validate(doc) for doc in docs]

    def list_evaluations_for_exam(self, exam_id: str) -> list[EvaluationReport]:
        docs = self.evaluations.find({"exam_id": exam_id}, {"_id": 0}).sort(
            [("student_id", 1), ("attempt", 1)]
        )
        return [EvaluationReport.model_validate(doc) for doc in docs]


class InMemoryEvaluationDatabase:
    """Fake database for unit tests (no network)."""

    def __init__(self) -> None:
        self.exams: dict[str, SavedExam] = {}
        self.students: dict[str, StudentRecord] = {}
        self.submissions: dict[tuple[str, str, int], AnswerSubmission] = {}
        self.evaluations: dict[tuple[str, str, int], EvaluationReport] = {}

    def ensure_indexes(self) -> None:
        return None

    def save_exam(self, exam: SavedExam) -> None:
        if exam.exam_id in self.exams and self.exam_has_submissions(exam.exam_id):
            raise ValueError(
                f"Cannot overwrite exam '{exam.exam_id}' because submissions already exist."
            )
        self.exams[exam.exam_id] = exam

    def get_exam(self, exam_id: str) -> SavedExam | None:
        return self.exams.get(exam_id)

    def list_exams(self) -> list[SavedExam]:
        return sorted(self.exams.values(), key=lambda item: item.created_at, reverse=True)

    def exam_has_submissions(self, exam_id: str) -> bool:
        return any(key[0] == exam_id for key in self.submissions)

    def upsert_student(self, student: StudentRecord) -> None:
        if student.student_id in self.students:
            raise ValueError(f"Student id '{student.student_id}' already exists.")
        self.students[student.student_id] = student

    def get_student(self, student_id: str) -> StudentRecord | None:
        return self.students.get(student_id)

    def search_students(self, query: str) -> list[StudentRecord]:
        cleaned = query.strip().lower()
        return [
            student
            for student in self.list_students()
            if not cleaned
            or any(
                cleaned in value.lower()
                for value in (student.student_id, student.name, student.class_section)
            )
        ]

    def list_students(self) -> list[StudentRecord]:
        return sorted(self.students.values(), key=lambda item: item.student_id)

    def save_submission(self, submission: AnswerSubmission) -> None:
        key = (submission.exam_id, submission.student_id, submission.attempt)
        if key in self.submissions:
            raise ValueError(
                f"Submission already exists for exam={submission.exam_id}, "
                f"student={submission.student_id}, attempt={submission.attempt}."
            )
        self.submissions[key] = submission

    def next_attempt(self, exam_id: str, student_id: str) -> int:
        return (
            max(
                (
                    item.attempt
                    for item in self.submissions.values()
                    if item.exam_id == exam_id and item.student_id == student_id
                ),
                default=0,
            )
            + 1
        )

    def save_evaluation(self, report: EvaluationReport) -> None:
        self.evaluations[(report.exam_id, report.student_id, report.attempt)] = (
            report.model_copy(update={"updated_at": utc_now()})
        )

    def get_evaluation(
        self, exam_id: str, student_id: str, attempt: int
    ) -> EvaluationReport | None:
        return self.evaluations.get((exam_id, student_id, attempt))

    def list_evaluations_for_student(self, student_id: str) -> list[EvaluationReport]:
        return sorted(
            [item for item in self.evaluations.values() if item.student_id == student_id],
            key=lambda item: (item.exam_id, item.attempt),
        )

    def list_evaluations_for_exam(self, exam_id: str) -> list[EvaluationReport]:
        return sorted(
            [item for item in self.evaluations.values() if item.exam_id == exam_id],
            key=lambda item: (item.student_id, item.attempt),
        )


_db_singleton: MongoEvaluationDatabase | None = None


def get_evaluation_database() -> MongoEvaluationDatabase:
    """Return a process-wide MongoDB evaluation database with indexes ensured."""
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = MongoEvaluationDatabase()
        _db_singleton.ensure_indexes()
    return _db_singleton
