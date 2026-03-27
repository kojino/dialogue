"""Chunk source materials and build ChromaDB vector index."""

import hashlib
import logging
import re
from pathlib import Path

import chromadb

from src.config import CHROMA_DIR, CHUNK_SIZE, HIRAI_DIR, TANIGUCHI_DIR
from src.knowledge.build_profiles import (
    extract_text_from_md,
    extract_text_from_pdf,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks by paragraph boundaries.

    chunk_size is approximate (in characters, ~4 chars/token).
    """
    char_target = chunk_size * 4
    char_overlap = overlap * 4

    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        if len(current_chunk) + len(para) > char_target and current_chunk:
            chunks.append(current_chunk.strip())
            # Keep overlap from end of previous chunk
            if len(current_chunk) > char_overlap:
                current_chunk = current_chunk[-char_overlap:] + "\n\n" + para
            else:
                current_chunk = para
        else:
            current_chunk += ("\n\n" if current_chunk else "") + para

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def extract_section_title(text: str) -> str:
    """Try to extract the first heading or section title from a chunk."""
    for line in text.split("\n")[:5]:
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
        if re.match(r"^\d+\.?\s+\w", line):
            return line[:80]
    return ""


def load_and_chunk_materials(researcher_dir: Path, researcher: str) -> list[dict]:
    """Load all materials from a directory, chunk them, and return with metadata."""
    all_chunks = []
    md_stems = {f.stem for f in researcher_dir.iterdir() if f.suffix == ".md"}

    for f in sorted(researcher_dir.iterdir()):
        if f.name.startswith("."):
            continue

        text = ""
        if f.suffix == ".md":
            text = extract_text_from_md(f)
        elif f.suffix == ".pdf":
            if f.stem in md_stems:
                continue
            text = extract_text_from_pdf(f)
        elif f.suffix == ".txt":
            text = f.read_text(encoding="utf-8", errors="replace")
        else:
            continue

        if not text.strip():
            continue

        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            chunk_id = hashlib.md5(f"{f.name}:{i}".encode()).hexdigest()[:12]
            section = extract_section_title(chunk)
            all_chunks.append({
                "id": f"{researcher}_{chunk_id}",
                "text": chunk,
                "metadata": {
                    "researcher": researcher,
                    "source_file": f.name,
                    "section": section,
                    "chunk_index": i,
                },
            })

        logger.info(f"Chunked {f.name}: {len(chunks)} chunks")

    return all_chunks


def build_index():
    """Build ChromaDB index from all source materials."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete existing collection if it exists
    try:
        client.delete_collection("researcher_materials")
    except Exception:
        pass

    collection = client.create_collection(
        name="researcher_materials",
        metadata={"hnsw:space": "cosine"},
    )

    # Load and chunk both researchers
    all_chunks = []
    logger.info("=== Loading Taniguchi materials ===")
    all_chunks.extend(load_and_chunk_materials(TANIGUCHI_DIR, "taniguchi"))
    logger.info("=== Loading Hirai materials ===")
    all_chunks.extend(load_and_chunk_materials(HIRAI_DIR, "hirai"))

    # Check for shared papers (in both dirs)
    hirai_taniguchi_shared = [
        c for c in all_chunks
        if c["metadata"]["researcher"] == "hirai"
        and "taniguchi" in c["metadata"]["source_file"].lower()
    ]
    for c in hirai_taniguchi_shared:
        c["metadata"]["researcher"] = "shared"

    logger.info(f"Total chunks: {len(all_chunks)}")

    # Add to ChromaDB in batches
    batch_size = 100
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i : i + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )
        logger.info(f"Indexed batch {i // batch_size + 1} ({len(batch)} chunks)")

    logger.info(f"Index built: {collection.count()} total chunks in ChromaDB")


def main():
    build_index()


if __name__ == "__main__":
    main()
