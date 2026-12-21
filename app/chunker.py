"""Heading-aware chunker for Markdown and plain-text documents."""

from dataclasses import dataclass
import re


HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")


@dataclass(frozen=True)
class ChunkDraft:
    chunk_index: int
    heading: str
    content: str


def chunk_markdown(
    text: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[ChunkDraft]:
    """Split text into overlapping chunks while preserving the active Markdown heading."""
    if chunk_size < 50:
        raise ValueError("chunk_size must be at least 50 characters")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for raw_line in text.splitlines():
        match = HEADING_RE.match(raw_line)
        if match:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = match.group(2).strip()
            buffer = []
        else:
            buffer.append(raw_line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append((current_heading, tail))

    if not sections and text.strip():
        sections.append(("Overview", text.strip()))

    chunks: list[ChunkDraft] = []
    step = chunk_size - chunk_overlap

    for heading, body in sections:
        normalized = re.sub(r"\n{3,}", "\n\n", body).strip()
        if len(normalized) <= chunk_size:
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    heading=heading,
                    content=normalized,
                )
            )
            continue

        start = 0
        while start < len(normalized):
            end = min(start + chunk_size, len(normalized))
            slice_text = normalized[start:end].strip()
            if slice_text:
                chunks.append(
                    ChunkDraft(
                        chunk_index=len(chunks),
                        heading=heading,
                        content=slice_text,
                    )
                )
            if end == len(normalized):
                break
            start += step

    return chunks
