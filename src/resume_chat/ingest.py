from pydantic import BaseModel
from pypdf import PdfReader


class Page(BaseModel):
    source: str
    page_number: int
    text: str


def load_pdf(path: str) -> list[Page]:
    reader = PdfReader(path)
    pages: list[Page] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(
            Page(
                source=path,
                page_number=page_number,
                text=text,
            )
        )

    return pages


if __name__ == "__main__":
    pages = load_pdf("data/resume.pdf")
    print(f"總頁數：{len(pages)}")
    print(pages[0].text[:100])
