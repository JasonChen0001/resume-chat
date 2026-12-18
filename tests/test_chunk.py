import pytest

from resume_chat.chunk import chunk_pages
from resume_chat.ingest import Page


def test_short_page_is_one_chunk() -> None:
    pages = [Page(source="resume.pdf", page_number=1, text="Jason 的經歷")]
    chunks = chunk_pages(pages)

    assert len(chunks) == 1
    assert chunks[0].text == "Jason 的經歷"
    assert chunks[0].source == "resume.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0


def test_overlap_and_chunk_index_across_pages() -> None:
    pages = [
        Page(source="resume.pdf", page_number=1, text="1234567890xyz"),
        Page(source="resume.pdf", page_number=2, text="abc"),
    ]
    chunks = chunk_pages(pages, chunk_size=6, overlap=2)

    assert [c.chunk_index for c in chunks] == [0, 1, 2, 3]
    assert [c.page_number for c in chunks] == [1, 1, 1, 2]
    assert chunks[0].text == "123456"
    assert chunks[1].text == "567890"
    assert chunks[2].text == "90xyz"
    assert chunks[0].text[-2:] == chunks[1].text[:2]
    assert chunks[1].text[-2:] == chunks[2].text[:2]
    assert chunks[3].text == "abc"
    assert chunks[3].source == "resume.pdf"


def test_blank_pages_are_skipped() -> None:
    pages = [
        Page(source="resume.pdf", page_number=1, text="  \n\t "),
        Page(source="resume.pdf", page_number=4, text="有內容"),
    ]
    chunks = chunk_pages(pages, chunk_size=10, overlap=0)

    assert len(chunks) == 1
    assert chunks[0].text == "有內容"
    assert chunks[0].page_number == 4
    assert chunks[0].chunk_index == 0


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_parameters_raise_value_error(chunk_size: int, overlap: int) -> None:
    pages = [Page(source="resume.pdf", page_number=1, text="hello")]
    with pytest.raises(ValueError, match="invalid chunk settings"):
        chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
