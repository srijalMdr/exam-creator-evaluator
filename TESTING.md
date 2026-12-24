# Automated testing

The project uses standalone Python test modules under `tests/`. Each module can be run with `python -m`; the tests use assertions and standard-library mocks, and the UI tests use Streamlit `AppTest`. No `pytest` dependency is required by these test modules.

Activate the virtual environment before running tests:

```bash
source venv/bin/activate
```

## Test modules

With `RUN_REAL_GEMINI_TESTS` unset, run the deterministic test modules from the project root:

```bash
python -m tests.test_document
python -m tests.test_chunker
python -m tests.test_evaluation
python -m tests.test_ui
python -m tests.test_generation
```

- `test_document` covers TXT loading and source/file-type/page metadata.
- `test_chunker` covers splitting, overlap, metadata preservation, and invalid inputs.
- `test_evaluation` covers objective grading, unanswered responses, batched short-answer grading, score/schema validation, and Gemini-failure handling using mocked API responses.
- `test_ui` covers app startup, the student-facing form and tabs, report rendering, retries, and new-exam state reset. External generation/evaluation calls are mocked.
- `test_generation` covers schemas, mocked structured generation, metadata/citation validation, duplicate detection, and insufficient-context handling. Its optional live Gemini test is skipped unless explicitly enabled as described below.

The embedding and vector-store suites each include a real local BGE model integration check. They may download/use model weights and require additional time and disk space:

```bash
python -m tests.test_embedder
python -m tests.test_vector_store
```

`test_embedder` also checks vector dimensions, finiteness, normalization, query formatting, and model caching. `test_vector_store` checks building, similarity retrieval, metadata, validation, and save/load helpers.

## Gemini API tests

Do not set `RUN_REAL_GEMINI_TESTS` for routine testing. The live generation integration test in `tests.test_generation` runs only when `RUN_REAL_GEMINI_TESTS=1` is explicitly set. Enabling it requires a valid Gemini API key, sends a live request, needs network access, and may consume API quota. The `tests.test_evaluation` and `tests.test_ui` suites use mocked Gemini behavior and do not require live Gemini calls.

## Results

This document describes test coverage and available commands; it does not assert a test run result. Run the desired commands in the current environment to obtain up-to-date results.
