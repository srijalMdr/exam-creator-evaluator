"""Shared formatting helpers for UI and report output (no Streamlit dependency)."""

from src.generation.schemas import SourceReference


def format_marks(value: float) -> str:
    """Format a mark value cleanly (e.g., 1 mark, 2 marks, 1.5 marks)."""
    display = int(value) if float(value).is_integer() else round(value, 2)
    unit = "mark" if value == 1 else "marks"
    return f"{display} {unit}"


def format_question_marks(
    marks_awarded: float,
    marks_max: float,
    needs_review: bool,
) -> str:
    """Show pending review instead of zero for ungraded answers."""
    if needs_review:
        return f"Pending review / {marks_max}"
    return f"{marks_awarded} / {marks_max}"


def format_source_references(references: list[SourceReference]) -> str:
    """Format verified source references without inventing missing page numbers."""
    parts: list[str] = []
    for ref in references:
        bits = [ref.source]
        if ref.page is not None:
            bits.append(f"Page {ref.page}")
        if ref.chapter:
            bits.append(ref.chapter)
        parts.append(" · ".join(bits) if len(bits) > 1 else bits[0])
    return ", ".join(parts) if parts else "Not available"
