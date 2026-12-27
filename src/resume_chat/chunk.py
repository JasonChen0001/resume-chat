from pydantic import BaseModel

from resume_chat.ingest import Page

DEFAULT_CHUNK_SIZE = 1250
DEFAULT_OVERLAP = 200
DEFAULT_MIN_TAIL_SIZE = 200
DEFAULT_SECTION_HEADINGS: tuple[str, ...] = (
    "學歷",
    "工作經驗",
    "求職條件",
    "語文能力",
    "專長",
    "資格認證",
    "興趣",
    "自傳",
    "專案成就",
    "FEATURED PROJECT",
    "EXPERIENCE",
)


class Chunk(BaseModel):
    source: str
    page_number: int
    chunk_index: int
    text: str
    section: str = ""


def _is_heading(line: str, headings: tuple[str, ...]) -> bool:
    return any(line == h or line.startswith((f"{h} ", f"{h}：")) for h in headings)


def _is_tag_footer(line: str) -> bool:
    return line.startswith("#") and line.count("#") >= 2


def _split_sections(text: str, headings: tuple[str, ...]) -> list[str]:
    sections: list[list[str]] = []
    current: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_heading(line, headings) and current:
            sections.append(current)
            current = [line]
        else:
            current.append(line)
            if _is_tag_footer(line):
                sections.append(current)
                current = []
    if current:
        sections.append(current)
    return ["\n".join(sec) for sec in sections]


def chunk_pages(
    pages: list[Page],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    min_tail_size: int = DEFAULT_MIN_TAIL_SIZE,
    section_headings: tuple[str, ...] = DEFAULT_SECTION_HEADINGS,
) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size or min_tail_size < 0:
        raise ValueError("invalid chunk settings")

    chunks: list[Chunk] = []

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        for sec in _split_sections(text, section_headings):
            if len(sec) <= chunk_size:
                chunks.append(
                    Chunk(
                        source=page.source,
                        page_number=page.page_number,
                        chunk_index=len(chunks),
                        text=sec,
                    )
                )
                continue

            first_line = sec.splitlines()[0]
            prefix = (
                f"{first_line}\n" if _is_heading(first_line, section_headings) else ""
            )
            start = 0
            while start < len(sec):
                end = start + chunk_size
                if end < len(sec) and (len(sec) - end) < min_tail_size:
                    end = len(sec)
                elif end < len(sec):
                    newline_pos = sec.rfind("\n", start + chunk_size // 2, end)
                    if newline_pos != -1:
                        end = newline_pos

                piece = sec[start:end].strip()
                if start > 0 and prefix and not piece.startswith(prefix):
                    piece = prefix + piece
                if piece:
                    chunks.append(
                        Chunk(
                            source=page.source,
                            page_number=page.page_number,
                            chunk_index=len(chunks),
                            text=piece,
                        )
                    )

                if end >= len(sec):
                    break
                next_start = max(start + 1, end - overlap)
                newline_back = sec.rfind("\n", start, next_start)
                if newline_back != -1 and (end - newline_back) <= chunk_size // 2:
                    next_start = newline_back + 1
                start = next_start

    result: list[Chunk] = []
    current_heading = ""
    previous_source = ""
    for chunk in chunks:
        if chunk.source != previous_source:
            current_heading = ""
            previous_source = chunk.source
        lines = chunk.text.splitlines()
        headings = [line for line in lines if _is_heading(line, section_headings)]
        if headings:
            current_heading = headings[0]
        text = chunk.text
        if current_heading and not any(current_heading in line for line in lines):
            text = f"{current_heading}\n{text}"
        result.append(
            chunk.model_copy(update={"section": current_heading, "text": text})
        )

    return result
