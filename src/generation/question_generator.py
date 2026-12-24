"""Chapter-grounded exam question generation using FAISS retrieval and Gemini."""

import re

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI

from config.settings import get_gemini_model
from src.generation.gemini_client import get_gemini_client, invoke_structured
from src.generation.schemas import (
    BloomLevel,
    Difficulty,
    ExamGenerationRequest,
    ExamResult,
    GeneratedExamPayload,
    Question,
    QuestionType,
    SourceReference,
    enrich_question_for_evaluation,
    find_duplicate_questions,
)
from src.retrieval.vector_store import retrieve_relevant_chunks


def _infer_chapter_label(source_name: str, metadata: dict) -> str | None:
    """Best-effort chapter label from metadata or filename; never invent page numbers."""
    raw = metadata.get("chapter")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()

    stem = source_name.rsplit(".", 1)[0]
    lowered = stem.lower().replace("_", " ").replace("-", " ")
    match = re.search(r"chapter\s*(\d+[a-z]?)", lowered, flags=re.IGNORECASE)
    if match:
        return f"Chapter {match.group(1)}"
    return None


DIFFICULTY_GUIDELINES = {
    Difficulty.EASY: (
        "Easy: Focus on definitions, stated facts, direct understanding, and basic recall "
        "explicitly mentioned in the context."
    ),
    Difficulty.MEDIUM: (
        "Medium: Focus on conceptual understanding, interpretation, comparisons, and "
        "relationships between ideas explicitly supported by the context."
    ),
    Difficulty.HARD: (
        "Hard: Focus on application of knowledge, reasoning, deeper conceptual understanding, "
        "and connecting multiple ideas found inside the context."
    ),
}

QUESTION_TYPE_GUIDELINES = {
    QuestionType.MCQ: (
        "MCQ: Provide exactly 4 options labeled A, B, C, and D with distinct text. "
        "Exactly one option must be correct. Set correct_answer to the single letter "
        "(A, B, C, or D), include a clear explanation, and leave expected_answer and "
        "marking_points null. Set rubric to a single criterion whose marks equal the "
        "question marks (criterion_id like R1)."
    ),
    QuestionType.TRUE_FALSE: (
        "True/False: Write a clear factual statement grounded in the context. "
        "Set correct_answer to 'True' or 'False', include a clear explanation, and leave "
        "options, expected_answer, and marking_points null. Set rubric to a single criterion "
        "whose marks equal the question marks (criterion_id like R1)."
    ),
    QuestionType.SHORT_ANSWER: (
        "Short Answer: Ask a concise question requiring roughly 1-2 lines of response. "
        "Set expected_answer and correct_answer to the concise model answer, provide "
        "marking_points whose individual marks add up exactly to the question's marks, "
        "mirror those points in rubric with criterion_id values R1, R2, ..., "
        "include an explanation, and leave options null."
    ),
}

BLOOM_LEVELS_CSV = ", ".join(level.value for level in BloomLevel)


def _build_chunk_registry(
    documents: list[Document],
) -> tuple[dict[str, SourceReference], list[SourceReference], str]:
    """Assign stable chunk IDs (C1, C2, ...) and format retrieved chunks for Gemini."""
    registry: dict[str, SourceReference] = {}
    unique_sources: list[SourceReference] = []
    seen_source_keys: set[tuple[str, int | None]] = set()
    formatted_blocks: list[str] = []

    for idx, doc in enumerate(documents, start=1):
        chunk_id = f"C{idx}"
        metadata = doc.metadata or {}
        source_name = str(metadata.get("source") or "unknown_source").strip()
        raw_page = metadata.get("page")
        page_num = raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 1 else None
        chapter = _infer_chapter_label(source_name, metadata)
        chunk_text = (doc.page_content or "").strip()

        source_ref = SourceReference(
            source=source_name,
            page=page_num,
            chunk_id=chunk_id,
            chapter=chapter,
            chunk_text=chunk_text or None,
        )
        registry[chunk_id] = source_ref

        source_key = (source_name, page_num)
        if source_key not in seen_source_keys:
            seen_source_keys.add(source_key)
            unique_sources.append(
                SourceReference(
                    source=source_name,
                    page=page_num,
                    chunk_id=None,
                    chapter=chapter,
                )
            )

        page_label = f"Page {page_num}" if page_num is not None else "Page: Not available"
        chapter_label = f" | Chapter: {chapter}" if chapter else ""
        formatted_blocks.append(
            f"[{chunk_id}] Source: {source_name} | {page_label}{chapter_label}\n{chunk_text}"
        )

    return registry, unique_sources, "\n\n---\n\n".join(formatted_blocks)


def _build_generation_prompt(
    request: ExamGenerationRequest,
    formatted_context: str,
) -> str:
    """Build a strict RAG-grounded prompt for structured exam generation."""
    allowed_types = ", ".join(q_type.value for q_type in request.question_types)
    type_rules = "\n".join(
        f"- {QUESTION_TYPE_GUIDELINES[q_type]}" for q_type in request.question_types
    )
    difficulty_rule = DIFFICULTY_GUIDELINES[request.difficulty]

    return f"""You are an AI Exam Creator generating a strictly chapter-grounded examination.

## Examination Configuration
- Requested number of questions: {request.num_questions}
- Difficulty: {request.difficulty.value}
- Allowed question types: {allowed_types}
- Focus topic: {request.topic_query}

## Difficulty Guidance
- {difficulty_rule}

## Question Type Rules
{type_rules}

## Strict Grounding & Quality Rules
1. Use ONLY the supplied chapter context below. Do NOT use outside general knowledge.
2. Never invent facts, definitions, or answers that cannot be established directly from the context.
3. Do NOT generate long-answer questions or case studies.
4. Assign unique sequential question_id values (Q1, Q2, Q3, ...).
5. Use positive marks for every question (suggested: MCQ=1, True/False=1, Short Answer=2).
6. For EVERY question, include at least one entry in `source_references` citing the exact `chunk_id` (e.g., C1), `source` filename, and `page` number from the context.
   - If a chunk says `Page: Not available`, set `page` to `null`. Never invent page numbers.
   - Leave `chunk_text` null; the application attaches the authoritative passage.
7. Set `bloom_level` for every question to one of: {BLOOM_LEVELS_CSV}.
8. Provide a `rubric` for every question. Rubric criterion marks must sum exactly to the question marks.
   - MCQ and True/False: exactly one criterion.
   - Short Answer: one criterion per marking point.
9. Leave `objective_id` null (syllabus mapping happens after generation).
10. Do NOT repeat the same question or ask the same fact in different wording.
11. If the supplied context does NOT contain enough supported information to create {request.num_questions} unique, grounded questions:
   - Set `insufficient_context` to `true`.
   - Return only the questions genuinely supported by the context (possibly fewer than requested or empty).
   - Explain clearly in `context_message` why the full count could not be created.
12. Otherwise, set `insufficient_context` to `false` and return exactly {request.num_questions} valid questions.

## Retrieved Chapter Context
{formatted_context}
"""


def _ground_and_validate_questions(
    questions: list[Question],
    request: ExamGenerationRequest,
    chunk_registry: dict[str, SourceReference],
) -> list[Question]:
    """Attach authoritative metadata from retrieved chunks and verify exam rules."""
    grounded_questions: list[Question] = []
    allowed_types = set(request.question_types)
    seen_ids: set[str] = set()

    for question in questions:
        if question.question_id in seen_ids:
            raise ValueError(f"Duplicate question_id returned by Gemini: '{question.question_id}'.")
        seen_ids.add(question.question_id)

        if question.question_type not in allowed_types:
            raise ValueError(
                f"Question '{question.question_id}' has disallowed type "
                f"'{question.question_type.value}'."
            )

        if question.difficulty != request.difficulty:
            raise ValueError(
                f"Question '{question.question_id}' has difficulty "
                f"'{question.difficulty.value}', expected '{request.difficulty.value}'."
            )

        verified_refs: list[SourceReference] = []
        seen_ref_keys: set[tuple[str, int | None, str | None]] = set()

        for ref in question.source_references:
            if ref.chunk_id and ref.chunk_id in chunk_registry:
                # Always copy authoritative filename and page (None for TXT) from FAISS metadata.
                authoritative = chunk_registry[ref.chunk_id]
            elif ref.chunk_id:
                raise ValueError(
                    f"Question '{question.question_id}' references unknown chunk_id "
                    f"'{ref.chunk_id}'."
                )
            else:
                # If chunk_id was omitted, only accept exact source+page matches from context.
                matches = [
                    stored
                    for stored in chunk_registry.values()
                    if stored.source == ref.source and stored.page == ref.page
                ]
                if not matches:
                    raise ValueError(
                        f"Question '{question.question_id}' cites a source not present "
                        f"in the retrieved context: source='{ref.source}', page={ref.page}."
                    )
                authoritative = matches[0]

            ref_key = (authoritative.source, authoritative.page, authoritative.chunk_id)
            if ref_key not in seen_ref_keys:
                seen_ref_keys.add(ref_key)
                verified_refs.append(authoritative.model_copy())

        if not verified_refs:
            raise ValueError(
                f"Question '{question.question_id}' is missing valid source references."
            )

        enriched = enrich_question_for_evaluation(
            question.model_copy(update={"source_references": verified_refs})
        )
        grounded_questions.append(enriched)

    duplicates = find_duplicate_questions(grounded_questions)
    if duplicates:
        pairs = ", ".join(f"{a} & {b}" for a, b in duplicates)
        raise ValueError(f"Duplicate questions detected: {pairs}.")

    return grounded_questions


def _resolve_model_name(client: ChatGoogleGenerativeAI | None) -> str:
    """Return a display/tracking model name without leaking credentials."""
    if client is not None and getattr(client, "model", None):
        return str(client.model)
    return get_gemini_model()


def generate_exam(
    vector_store: FAISS,
    request: ExamGenerationRequest,
    client: ChatGoogleGenerativeAI | None = None,
) -> ExamResult:
    """Generate a chapter-grounded exam from retrieved FAISS chunks using Gemini.

    Args:
        vector_store: Populated FAISS vector store containing chapter chunks.
        request: Validated ExamGenerationRequest specifying topic, difficulty,
            question types, question count, and top_k retrieval count.
        client: Optional reusable ChatGoogleGenerativeAI client (or mock in tests).

    Returns:
        A fully validated ExamResult containing questions, answer keys,
        marking criteria, and verified source references.
    """
    retrieved_docs = retrieve_relevant_chunks(
        vector_store=vector_store,
        query=request.topic_query,
        top_k=request.top_k,
    )

    if not retrieved_docs:
        return ExamResult(
            request=request,
            questions=[],
            total_marks=0.0,
            insufficient_context=True,
            message="No relevant chapter chunks were retrieved for the requested topic.",
            retrieved_sources=[],
            model_name=_resolve_model_name(client),
        )

    chunk_registry, unique_sources, formatted_context = _build_chunk_registry(retrieved_docs)
    prompt = _build_generation_prompt(request, formatted_context)

    active_client = client if client is not None else get_gemini_client()
    payload = invoke_structured(
        prompt=prompt,
        schema=GeneratedExamPayload,
        client=active_client,
    )

    grounded_questions = _ground_and_validate_questions(
        questions=payload.questions,
        request=request,
        chunk_registry=chunk_registry,
    )

    if payload.insufficient_context:
        message = (
            payload.context_message.strip()
            if payload.context_message and payload.context_message.strip()
            else (
                f"Retrieved context was insufficient to generate all "
                f"{request.num_questions} requested questions. Returned "
                f"{len(grounded_questions)} grounded question(s)."
            )
        )
    elif len(grounded_questions) != request.num_questions:
        raise ValueError(
            f"Gemini returned {len(grounded_questions)} questions, "
            f"but {request.num_questions} were requested and insufficient_context was False."
        )
    else:
        message = None

    return ExamResult(
        request=request,
        questions=grounded_questions,
        total_marks=sum(q.marks for q in grounded_questions),
        insufficient_context=payload.insufficient_context,
        message=message,
        retrieved_sources=unique_sources,
        model_name=_resolve_model_name(active_client),
    )
