import base64
import json
import os
from pathlib import Path
from typing import Any


def build_gmail_service(client_id: str, client_secret: str, refresh_token: str) -> Any:
    """Build an authenticated Gmail API service client."""
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=["https://www.googleapis.com/auth/gmail.readonly"],
    )
    return build("gmail", "v1", credentials=creds)


def extract_message_body(msg: dict[str, Any]) -> str:
    """Extract plain-text body from a Gmail message payload, falling back to snippet."""
    body = ""
    payload = msg.get("payload", {})
    if "parts" in payload:
        for part in payload["parts"]:
            if part.get("mimeType") == "text/plain" and "data" in part.get("body", {}):
                body = base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", errors="replace")
                break
    elif "body" in payload and "data" in payload["body"]:
        body = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    if not body and "snippet" in msg:
        body = msg["snippet"]
    return body


def fetch_gmail_messages(service: Any, query: str, batch_size: int) -> list[dict[str, Any]]:
    """Fetch Gmail messages matching query and return normalized records."""
    results = service.users().messages().list(
        userId="me",
        q=query,
        maxResults=batch_size,
    ).execute()

    raw_records: list[dict[str, Any]] = []
    for msg_meta in results.get("messages", []):
        msg = service.users().messages().get(
            userId="me",
            id=msg_meta["id"],
            format="full",
        ).execute()
        headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
        raw_records.append({
            "id": msg["id"],
            "from": headers.get("from", "unknown"),
            "subject": headers.get("subject", ""),
            "date": headers.get("date", ""),
            "body": extract_message_body(msg),
        })
    return raw_records


def segment_messages(
    raw_records: list[dict[str, Any]],
    min_length: int,
    max_length: int,
) -> list[dict[str, Any]]:
    """Segment message bodies into bounded-length paragraph chunks."""
    chunks: list[dict[str, Any]] = []
    for rec in raw_records:
        paragraphs = [p.strip() for p in rec["body"].split("\n") if p.strip()]
        for p in paragraphs:
            if len(p) < min_length:
                continue
            for i in range(0, len(p), max_length):
                chunk_text = p[i : i + max_length]
                if len(chunk_text) >= min_length:
                    chunks.append({
                        "id": rec["id"],
                        "source_id": rec["from"],
                        "source": "gmail",
                        "text": chunk_text,
                        "metadata": {
                            "subject": rec["subject"],
                            "date": rec["date"],
                        },
                    })
    return chunks


def build_es_bulk_lines(
    chunks: list[dict[str, Any]],
    embeddings: Any,
    es_index: str,
) -> list[str]:
    """Embed chunks and format them as Elasticsearch bulk NDJSON lines."""
    bulk_records: list[str] = []
    for chunk in chunks:
        vector = embeddings.transform(chunk["text"])
        doc = {
            "id": chunk["id"],
            "source_id": chunk["source_id"],
            "source": chunk["source"],
            "text": chunk["text"],
            "embedding": vector.tolist() if hasattr(vector, "tolist") else list(vector),
            "metadata": chunk["metadata"],
        }
        bulk_records.append(json.dumps({"index": {"_index": es_index}}))
        bulk_records.append(json.dumps(doc))
    return bulk_records


def run_kestra_gmail_pipeline(
    query: str,
    batch_size: int,
    min_length: int,
    max_length: int,
    embedding_model: str,
    es_index: str,
    output_path: str = "bulk_gmail.ndjson",
) -> None:
    """Kestra entrypoint: extract Gmail messages, segment, embed, and write bulk_gmail.ndjson."""
    from txtai.embeddings import Embeddings

    service = build_gmail_service(
        client_id=os.environ["GMAIL_CLIENT_ID"],
        client_secret=os.environ["GMAIL_CLIENT_SECRET"],
        refresh_token=os.environ["GMAIL_REFRESH_TOKEN"],
    )
    raw_records = fetch_gmail_messages(service, query=query, batch_size=batch_size)
    chunks = segment_messages(raw_records, min_length=min_length, max_length=max_length)

    embeddings = Embeddings(path=embedding_model, content=True)
    bulk_records = build_es_bulk_lines(chunks, embeddings=embeddings, es_index=es_index)

    content = "\n".join(bulk_records) + "\n" if bulk_records else ""
    Path(output_path).write_text(content, encoding="utf-8")
    print(f"Processed {len(raw_records)} message(s) into {len(chunks)} chunk(s)")

