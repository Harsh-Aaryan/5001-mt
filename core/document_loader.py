from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader


def load_documents(input_paths: List[str], max_chunks_per_file: int = 40) -> List[Dict[str, str]]:
    docs: List[Dict[str, str]] = []
    for path_str in input_paths:
        path = Path(path_str)
        if not path.exists() or path.is_dir():
            continue

        suffix = path.suffix.lower()
        if suffix in {".txt", ".md", ".json"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            chunks = chunk_text(text=text, source=str(path))
        elif suffix == ".pdf":
            text = read_pdf(path)
            chunks = chunk_text(text=text, source=str(path))
        else:
            continue

        docs.extend(chunks[:max_chunks_per_file])

    return docs


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [p.extract_text() or "" for p in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, source: str, chunk_size: int = 1200, overlap: int = 150) -> List[Dict[str, str]]:
    clean = " ".join(text.split())
    if not clean:
        return []

    chunks: List[Dict[str, str]] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + chunk_size)
        chunks.append({"source": source, "text": clean[start:end]})
        if end == len(clean):
            break
        start = end - overlap

    return chunks
