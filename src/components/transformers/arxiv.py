import json
from pathlib import Path
from typing import Any


def chunk_text(text: str, chunk_size: int, overlap: int, min_size: int) -> list[str]:
    """Split text into overlapping chunks, filtering out chunks shorter than min_size."""
    start = 0
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    while start < len(text):
        chunk = text[start : start + chunk_size]
        if len(chunk) >= min_size:
            chunks.append(chunk)
        start += step
    return chunks


def build_docling_converter() -> Any:
    """Build a Docling DocumentConverter configured for fast PDF text extraction."""
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_opts = PdfPipelineOptions()
    pipeline_opts.do_ocr = False
    pipeline_opts.do_table_structure = False
    return DocumentConverter(
        format_options={"application/pdf": PdfFormatOption(pipeline_options=pipeline_opts)}
    )


def build_es_bulk_lines(
    papers: list[dict[str, Any]],
    converter: Any,
    embeddings: Any,
    es_index: str,
    chunk_size: int,
    overlap: int,
    min_size: int,
) -> list[str]:
    """Convert paper PDFs to markdown, chunk, embed, and format as ES bulk NDJSON lines."""
    bulk_records: list[str] = []
    for paper in papers:
        pdf_url = paper.get("pdf_url")
        if not pdf_url:
            continue

        doc = converter.convert(pdf_url).document
        full_text = doc.export_to_markdown()
        chunks = chunk_text(full_text, chunk_size=chunk_size, overlap=overlap, min_size=min_size)

        for chunk in chunks:
            vec = embeddings.transform(chunk)
            doc_payload = {
                "title": paper["title"],
                "abstract": paper["summary"],
                "text": chunk,
                "vector": vec.tolist() if hasattr(vec, "tolist") else list(vec),
            }
            bulk_records.append(json.dumps({"index": {"_index": es_index}}))
            bulk_records.append(json.dumps(doc_payload))

    return bulk_records


def run_kestra_transform_and_embed(
    embedding_model: str,
    es_index: str,
    chunk_size: int,
    overlap_size: int,
    min_chunk_size: int,
    input_path: str = "papers.json",
    output_path: str = "bulk_es.ndjson",
) -> None:
    """Kestra entrypoint: parse PDFs with Docling, embed with txtai, and write bulk_es.ndjson."""
    from txtai.embeddings import Embeddings

    papers = json.loads(Path(input_path).read_text(encoding="utf-8"))
    embeddings = Embeddings(path=embedding_model, content=True)
    converter = build_docling_converter()

    bulk_records = build_es_bulk_lines(
        papers=papers,
        converter=converter,
        embeddings=embeddings,
        es_index=es_index,
        chunk_size=chunk_size,
        overlap=overlap_size,
        min_size=min_chunk_size,
    )
    Path(output_path).write_text("\n".join(bulk_records) + "\n", encoding="utf-8")
    print(f"Wrote {len(bulk_records) // 2} ES bulk document(s) to {output_path}")

