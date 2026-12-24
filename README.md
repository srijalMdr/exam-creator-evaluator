# AI Exam Creator & Answer Evaluator

## Overview

AI Exam Creator & Answer Evaluator is a Streamlit application that creates chapter-grounded exams from one PDF or TXT upload and evaluates submitted answers. It uses locally generated BGE embeddings and FAISS retrieval to provide chapter passages to Google Gemini, which returns structured exam questions. Multiple-choice and True/False answers are graded deterministically in Python; answered short-answer responses are evaluated by Gemini against their marking points.

## Objectives

- Demonstrate a retrieval-augmented generation (RAG) workflow over uploaded course material.
- Generate validated, source-referenced questions at a selected difficulty and question type.
- Separate objective answer grading from semantic short-answer grading.
- Present marks, feedback, explanations, correct answers, and evaluation status in a Streamlit report.
- Keep document embeddings local to the application; send retrieved context to Gemini for generation and answered short answers to Gemini for grading.

## Main features

- Accept one PDF or TXT chapter at a time.
- Extract PDF text per page or decode UTF-8 TXT, preserving source and page metadata.
- Configure difficulty, question types, question count, focus topic, and number of retrieved chunks.
- Split text into overlapping chunks and retrieve focus-topic matches with FAISS.
- Generate MCQ, True/False, and short-answer questions with explanations and source references.
- Validate question structure, answer fields, marking-point totals, question uniqueness, and citations to retrieved chunks.
- Collect student answers in a form. Unanswered questions are allowed and receive zero marks.
- Grade MCQ and True/False responses locally. Batch answered short-answer questions into a structured Gemini evaluation request and validate returned scores against the exam rubric.
- Display a question-by-question evaluation report with scores, status, feedback, correct/expected answers, explanations, source references, and a type breakdown.
- Keep the generated exam and submission/report state in Streamlit session state; clear answer/report state after a new exam is generated successfully.

Before submission, the student exam is displayed directly. After submission, the interface displays **Student Exam Preview** and **Evaluation Report** tabs. Correct answers appear in the report after submission; the current UI does not provide a separate instructor-only answer-key view or role-based access.

## Technologies

| Area | Libraries / service |
| --- | --- |
| UI and app runtime | Python, Streamlit |
| Data validation and schemas | Pydantic |
| PDF extraction | pypdf |
| Text chunking and document types | LangChain Core, LangChain Text Splitters |
| Local embeddings | Hugging Face `BAAI/bge-base-en-v1.5`, sentence-transformers, PyTorch, LangChain Hugging Face |
| Vector index | FAISS CPU, LangChain Community |
| Structured LLM requests | Google Gemini through `langchain-google-genai` |
| Local settings | python-dotenv |
| Automated tests | Python test modules, Streamlit `AppTest`, standard-library mocks |

## Project structure

```text
.
├── app.py                       # Streamlit UI, session state, submit/evaluate flow
├── config/
│   └── settings.py              # Environment variables and model defaults
├── src/
│   ├── document/                # PDF/TXT loading and chunking
│   ├── embeddings/              # Local BGE model and vector helpers
│   ├── evaluation/              # Submission/report schemas and answer grading
│   ├── generation/              # Gemini client, exam prompt, schemas, generation
│   ├── retrieval/               # FAISS construction, search, optional save/load
│   └── ui/                      # UI renderers and generation pipeline orchestration
├── tests/                       # Focused document, retrieval, generation, UI, and grading tests
├── data/                        # Runtime data paths; uploads/index contents are ignored by Git
├── .env.example                 # Safe local configuration template
├── .gitignore
├── architecture.md              # Module responsibilities and data flows
├── requirements.txt
├── README.md
└── TESTING.md
```

The local `venv/`, `.env`, Python bytecode/cache directories, and generated data are not project source and are excluded by `.gitignore`.

## Architecture and RAG workflow

1. **Upload and extraction:** `app.py` accepts one `.pdf` or `.txt` file. `src/document/loader.py` extracts PDF text page by page with `pypdf` or decodes UTF-8 text. Source filename and page number are attached as LangChain document metadata. Image-only/scanned PDF pages are not OCR-processed.
2. **Chunking:** `src/document/chunker.py` splits loaded documents using `RecursiveCharacterTextSplitter`; defaults are 800 characters per chunk and 150 characters of overlap. Source metadata is preserved.
3. **Local BGE embeddings:** `src/embeddings/embedder.py` loads and caches the configured Hugging Face embedding model, defaulting to `BAAI/bge-base-en-v1.5`. It normalizes vectors, uses an instruction prefix for search queries, and selects Apple MPS when available or CPU otherwise.
4. **FAISS storage and retrieval:** `src/retrieval/vector_store.py` embeds chunks and creates an in-memory FAISS index. The active UI rebuilds the index per generation request; helper functions for saving/loading under `data/vector_store/` exist but are not used in that UI pipeline. The selected focus-topic query retrieves `top_k` chunks.
5. **Gemini exam generation:** `src/generation/question_generator.py` builds a prompt from exam settings and retrieved passages. The Gemini client requests structured Pydantic output. The generator validates types/counts and question rules, rejects duplicate questions, and replaces citations with verified chunk metadata.
6. **Student submission:** The Streamlit form collects responses by question ID. `src/evaluation/evaluator.py` grades MCQ and True/False responses deterministically. Blank answers receive zero without a Gemini call.
7. **Short-answer evaluation and report:** Answered short-answer items are submitted together in a structured Gemini request. Returned scores are checked against the configured marking points and mark limits. The evaluator combines all question results into an `EvaluationReport`; `src/ui/exam_ui.py` renders the score summary and per-question details.

See [architecture.md](architecture.md) for diagrams and module-level detail.

## Installation on macOS

The existing project environment uses Python 3.12. For a reproducible setup, use Python 3.12 from the project root:

```bash
python3 --version
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` locally and set `GEMINI_API_KEY` to your own key. Do not commit `.env` or paste a real key into project files. The app also accepts `GOOGLE_API_KEY` as a compatibility alias when `GEMINI_API_KEY` is not set.

Configuration variables in `config/settings.py`:

| Variable | Required? | Default / behavior |
| --- | --- | --- |
| `GEMINI_API_KEY` | Required for Gemini requests | `GOOGLE_API_KEY` is accepted as a fallback. |
| `GEMINI_MODEL` | No | `gemini-3.5-flash` |
| `EMBEDDING_MODEL` | No | `BAAI/bge-base-en-v1.5` |

The BGE model is downloaded from Hugging Face on first use and then loaded locally. A working internet connection is needed for that initial download and for Gemini API calls.

## Run the application

With the virtual environment activated and `.env` configured:

```bash
streamlit run app.py
```

## Example workflow

1. Upload one chapter PDF or TXT file.
2. Choose difficulty, allowed question types, number of questions, focus topic, and retrieval `top_k`.
3. Select **Generate Exam** and review the generated student exam.
4. Answer any questions and select **Submit & Evaluate**.
5. Review the evaluation report, including correct answers, marks, feedback, marking criteria where applicable, and source references.
6. Generate another exam to replace the current exam and clear the previous submission/report state.

## Limitations

- The application supports text-based PDF extraction only; there is no OCR for scanned or image-only PDFs.
- Only one chapter file is accepted per exam generation.
- The FAISS index is in memory for the active generation request and is rebuilt on a new request. The save/load helpers are not wired into the UI.
- Generation and answered short-answer evaluation require the Gemini API and may be affected by quota, network, or service availability. Objective grading itself does not require Gemini.
- There is no user authentication or instructor/student role separation. Correct answers are included in the Evaluation Report after submission.
- Retrieval and generated content depend on document quality, chunking, query choice, and model output. Schema and citation checks enforce structure and retrieved-source membership; they do not prove factual correctness.
- The application's introductory copy still refers to a separate instructor answer key, but the current UI does not expose a separate answer-key tab.

## Tests

Automated test modules and commands are documented in [TESTING.md](TESTING.md). The tests use mocks for most Gemini-dependent behavior. The generation suite's optional live Gemini test is disabled unless explicitly enabled; model integration tests may download/use the local BGE model.
