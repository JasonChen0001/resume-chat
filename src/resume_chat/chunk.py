from pydantic import BaseModel

from resume_chat.ingest import Page, load_pdf


class Chunk(BaseModel):
    source: str
    page_number: int
    chunk_index: int
    text: str


def chunk_pages(
    pages: list[Page],
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("invalid chunk settings")

    chunks: list[Chunk] = []
    step = chunk_size - overlap

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size]
            chunks.append(
                Chunk(
                    source=page.source,
                    page_number=page.page_number,
                    chunk_index=len(chunks),
                    text=piece,
                )
            )
            if start + chunk_size >= len(text):
                break
            start += step

    return chunks


if __name__ == "__main__":
    pages = load_pdf("data/resume.pdf")
    chunks = chunk_pages(pages)
    print(f"總共切出 {len(chunks)} 段")
    for chunk in chunks[:2]:
        print(f"--- 第 {chunk.page_number} 頁 / 段落 {chunk.chunk_index} ---")
        print(chunk.text)
