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
    chunks = chunk_pages(pages, chunk_size=6, overlap=2, min_tail_size=0)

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


def test_section_headings_and_tag_footer_split_cleanly() -> None:
    text = "工作A\n內容A\n#Python #Git\n工作B\n內容B\n專長\n擅長工具\nPython、Java"
    pages = [Page(source="resume.pdf", page_number=1, text=text)]
    chunks = chunk_pages(pages, chunk_size=500, overlap=100, min_tail_size=50)

    assert len(chunks) == 3
    assert "工作A" in chunks[0].text and "工作B" not in chunks[0].text
    assert chunks[1].text.startswith("工作B")
    assert chunks[2].text.startswith("專長")


def test_short_tail_is_merged_and_long_section_keeps_heading_prefix() -> None:
    body = "自傳\n" + "\n".join(f"第{i}行內容文字" for i in range(1, 20))
    pages = [Page(source="resume.pdf", page_number=1, text=body)]
    chunks = chunk_pages(pages, chunk_size=60, overlap=15, min_tail_size=30)

    assert len(chunks) >= 2
    assert all(c.text.startswith("自傳\n") for c in chunks)


def test_section_heading_carries_across_pages() -> None:
    pages = [
        Page(source="resume.pdf", page_number=1, text="工作經驗\n第一個專案"),
        Page(source="resume.pdf", page_number=2, text="第二個專案\n專長\nPython"),
        Page(source="other.pdf", page_number=1, text="另一份文件"),
    ]
    chunks = chunk_pages(pages)

    assert [c.text for c in chunks] == [
        "工作經驗\n第一個專案",
        "工作經驗\n第二個專案",
        "專長\nPython",
        "另一份文件",
    ]
    assert [c.page_number for c in chunks] == [1, 2, 2, 1]
    assert [c.section for c in chunks] == ["工作經驗", "工作經驗", "專長", ""]
