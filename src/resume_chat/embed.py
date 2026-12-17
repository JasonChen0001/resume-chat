from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from resume_chat.chunk import chunk_pages
from resume_chat.ingest import load_pdf

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=2)
def _get_model(model_name: str) -> TextEmbedding:
    return TextEmbedding(model_name=model_name)


def embed_texts(texts: list[str], model_name: str = MODEL_NAME) -> np.ndarray:
    if not texts:
        raise ValueError("texts cannot be empty")

    model = _get_model(model_name)
    return np.array(list(model.embed(texts)), dtype=np.float32)


if __name__ == "__main__":
    pages = load_pdf("data/resume.pdf")
    chunks = chunk_pages(pages)
    vectors = embed_texts([c.text for c in chunks])
    print(f"總共切出 {len(chunks)} 段，向量形狀：{vectors.shape}")
    print(f"第 1 段前 5 個數字：{vectors[0][:5]}")

