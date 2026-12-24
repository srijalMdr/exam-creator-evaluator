# AI Exam Creator & Answer Evaluator — Architecture

## Scope

The application accepts one PDF or TXT chapter, retrieves relevant text, generates a structured exam, collects student responses, and produces an evaluation report. Objective question types (MCQ and True/False) are graded in Python. Answered short-answer questions are sent to Gemini for semantic grading against their generated expected answer and marking points.

The Streamlit app is not divided into authenticated instructor and student roles. Before submission it renders the exam directly; after submission it provides **Student Exam Preview** and **Evaluation Report** tabs. Correct answers and explanations are displayed in the report after submission. `render_answer_key()` remains a helper in `src/ui/exam_ui.py` but is not called by `app.py`.

## System architecture

```mermaid
flowchart TD
    Browser --> App[app.py<br/>Streamlit UI and session state]
    App --> UI[src/ui/exam_ui.py<br/>pipeline orchestration and rendering]
    UI --> Loader[src/document/loader.py<br/>PDF/TXT extraction]
    Loader --> Chunker[src/document/chunker.py<br/>overlapping chunks]
    Chunker --> Store[src/retrieval/vector_store.py<br/>in-memory FAISS]
    Embedder[src/embeddings/embedder.py<br/>local BGE model] --> Store
    Store --> Generator[src/generation/question_generator.py<br/>retrieve + prompt + validation]
    Generator --> GeminiClient[src/generation/gemini_client.py]
    GeminiClient <--> Gemini[Google Gemini API]
    Generator --> GenSchemas[src/generation/schemas.py]
    GenSchemas --> App
    App --> Eval[src/evaluation/evaluator.py]
    Eval --> EvalSchemas[src/evaluation/schemas.py]
    Eval --> GeminiClient
    EvalSchemas --> UI
```

## Module responsibilities

| Module | Responsibility |
| --- | --- |
| `app.py` | Configures the Streamlit page and widgets, validates submission input, invokes generation/evaluation, and maintains exam, answer, report, and exam-version state. A successful new exam clears prior submission state; a failed generation does not replace the prior exam. |
| `config/settings.py` | Loads `.env` without overriding shell environment values; resolves the Gemini key/model and embedding model defaults. |
| `src/ui/exam_ui.py` | Orchestrates document loading, chunking, vector-store construction, request construction, and generation. Contains display helpers for the exam form, answer key, and evaluation report. |
| `src/document/loader.py` | Extracts text from supported PDF/TXT uploads and attaches source/page/file-type metadata to LangChain `Document` objects. |
| `src/document/chunker.py` | Splits documents with `RecursiveCharacterTextSplitter`, preserving source metadata. Defaults: 800 characters per chunk, 150-character overlap. |
| `src/embeddings/embedder.py` | Loads and caches the Hugging Face embedding model; normalizes and validates 768-dimensional BGE vectors. Uses Apple MPS when available, otherwise CPU. |
| `src/retrieval/vector_store.py` | Builds the LangChain FAISS store, performs similarity search, and exposes local save/load helpers. The active UI pipeline builds an in-memory index and does not call the persistence helpers. |
| `src/generation/question_generator.py` | Retrieves relevant chunks, builds the chapter-grounded question prompt, requests structured Gemini output, and validates questions and source references. |
| `src/generation/gemini_client.py` | Creates/caches Gemini clients and invokes structured responses validated against Pydantic models. |
| `src/generation/schemas.py` | Defines exam requests, questions, sources, generated payloads, and exam results; validates type-specific fields and integrity rules. |
| `src/evaluation/evaluator.py` | Grades objective responses, batches and validates Gemini short-answer grades, and builds the aggregate report. |
| `src/evaluation/schemas.py` | Defines submissions, per-question statuses, marking-point results, summaries, and report integrity validators. |

## Exam-generation and RAG flow

```mermaid
sequenceDiagram
    actor User
    participant App as Streamlit app
    participant Pipeline as exam_ui pipeline
    participant Loader as Document loader
    participant Chunker as Chunker
    participant Embedder as Local BGE
    participant FAISS
    participant Generator as Question generator
    participant Gemini

    User->>App: Upload PDF/TXT and configure exam
    App->>Pipeline: File bytes + settings
    Pipeline->>Loader: Load document
    Loader-->>Pipeline: Documents with source/page metadata
    Pipeline->>Chunker: Split documents
    Chunker-->>Pipeline: Overlapping chunks
    Pipeline->>FAISS: Build index using BGE vectors
    Pipeline->>Generator: ExamGenerationRequest + FAISS
    Generator->>FAISS: Similarity search(topic, top_k)
    FAISS-->>Generator: Retrieved chunks
    Generator->>Gemini: Prompt with retrieved context and exam rules
    Gemini-->>Generator: Structured generated questions
    Generator->>Generator: Validate fields, types, count, duplicates, citations
    Generator-->>App: ExamResult
    App-->>User: Student exam form
```

1. **Upload and extraction:** `app.py` accepts one `.pdf` or `.txt` file. `load_document()` selects the loader by extension. `pypdf.PdfReader` extracts non-empty text page by page; TXT is decoded as UTF-8 (with UTF-8 BOM support). Each document stores source filename, page (or `None` for TXT), and file type. Scanned PDFs are not OCR-processed.
2. **Chunking:** `split_documents()` uses LangChain's recursive splitter with defaults of 800 characters and 150 characters of overlap. It prefers paragraph, line, sentence, word, and then character boundaries. Metadata is copied to each chunk.
3. **Embedding:** `get_embedding_model()` defaults to `BAAI/bge-base-en-v1.5`. The Hugging Face model runs locally after model weights are available on the machine. Document embeddings are normalized; query embeddings receive the BGE retrieval instruction and are also normalized.
4. **Vector storage and retrieval:** `build_vector_store()` uses `FAISS.from_documents()`. The UI pipeline creates this index in memory for each generation request. `save_vector_store()` and `load_vector_store()` can persist/load `.faiss` and `.pkl` files under `data/vector_store/`, but the active UI does not call them. The generator searches using the focus-topic query and configured `top_k`.
5. **Grounded generation:** Retrieved chunks are labeled (for example `C1`) and sent with requested count, difficulty, allowed question types, and type-specific rules. Gemini receives retrieved chunks, not the entire original uploaded document. Easy/Medium/Hard are prompt guidance, not a separate difficulty-scoring algorithm.
6. **Validation and citations:** Pydantic schemas validate required content, question-type-specific fields, positive finite marks, four distinct MCQ options, and short-answer marking-point totals. The generator validates requested question types/difficulty/count, unique IDs and normalized duplicate question text. Citations must refer to retrieved chunks (or exact source/page matches); returned source/page values are replaced with metadata from those chunks. A validated insufficient-context result may contain fewer questions than requested.
7. **Session state:** On successful generation, `app.py` stores the result, filename, and settings signature in `st.session_state`. Changing configuration leaves the prior exam visible with a notice. Successful regeneration clears answer widgets, answers, and report state and advances the exam version.

## Student submission and grading

```mermaid
flowchart TD
    Form[Student form] --> Validate[Validate submission by question ID]
    Validate --> Objective{Question type}
    Objective -->|MCQ / True-False| Local[Deterministic exact answer comparison]
    Objective -->|Short Answer blank| Blank[Unanswered: 0 marks]
    Objective -->|Short Answer answered| Batch[Batch answered short answers]
    Batch --> Gemini[Gemini structured grading]
    Gemini --> Rubric[Validate IDs, marking points, score limits and totals]
    Local --> Combine[Order results by exam question]
    Blank --> Combine
    Rubric --> Combine
    Combine --> Summary[Totals, percentage, type summaries, feedback]
    Summary --> Report[Evaluation Report UI]
```

### Objective answer grading

`grade_objective_question()` grades MCQ labels and True/False values by case-normalized comparison with the stored correct answer. Correct objective answers receive the question's full marks; incorrect answers receive zero. Blank responses are marked unanswered and receive zero. This logic does not call Gemini.

### Gemini short-answer evaluation

`evaluate_exam_submission()` submits only nonblank short-answer responses for Gemini evaluation, in one batch. The prompt includes each question, model answer, explanation, maximum marks, marking points, and student response. Gemini returns structured grades with scores and feedback for each marking point.

The evaluator checks that response IDs match the submitted questions; every expected marking point is present; no point/question exceeds its mark limit; and per-question marks equal the sum of criterion marks. Validated scores are classified as correct, partial, or incorrect. If the Gemini request or response validation fails, affected items are marked **Evaluation Failed** with no marks awarded; the report becomes incomplete and has no percentage. Unanswered questions are not sent to Gemini.

### Evaluation report generation

The evaluator restores exam question order and calculates total/graded maximum marks, total awarded marks, unanswered/failed counts, percentage when complete, and summaries by question type. It also builds overall feedback. The UI displays the score, completion state, summaries, student response, status, feedback, deductions, marking-point breakdown, correct/expected answer, explanation, and source reference for each question. Correct answers therefore become visible in the report after submission.

## Configuration

`config/settings.py` loads the project's `.env` via `python-dotenv` with `override=False`.

| Variable | Purpose | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | API key for Gemini generation and answered short-answer evaluation. `GOOGLE_API_KEY` is accepted as a fallback. | None; API operations require a configured key. |
| `GEMINI_MODEL` | Gemini model name. | `gemini-3.5-flash` |
| `EMBEDDING_MODEL` | Hugging Face model identifier for local embeddings. | `BAAI/bge-base-en-v1.5` |

Use `.env.example` as a safe template; keep real credentials in the ignored local `.env` file or environment.

## Boundaries and limitations

- The application has no authentication or role separation. The post-submission report includes correct answers and explanations.
- The main app copy still refers to a separate answer key although `app.py` currently provides no answer-key tab; `render_answer_key()` remains available but unused by the app.
- There is no OCR for image-only/scanned PDF pages.
- The FAISS index is not persisted by the active UI; it is rebuilt when generating an exam. The local embedding model may need to be downloaded initially.
- Retrieval and generated quality depend on input text, chunk boundaries, focus topic, retrieval count, and model output. Validation checks structure, rules, and citation membership, not truth or educational quality.
- Gemini calls require network access and may fail due to service availability, credentials, or quota.
- The settings signature uses filename and file size along with exam settings, not a content hash.
