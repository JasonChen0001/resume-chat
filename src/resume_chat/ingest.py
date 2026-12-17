from pypdf import PdfReader

def load_pdf(path: str) -> None:
    reader = PdfReader(path)

    for page_number, page in enumerate(reader.pages, start=1):
        print(f"--- 第 {page_number} 頁 ---")
        print(page.extract_text())
    print(reader.metadata)

if __name__ == "__main__":
        load_pdf("data/resume.pdf")