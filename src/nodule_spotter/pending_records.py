import json
from pathlib import Path
from typing import Any


def filter_pending_records(raw_json: str) -> dict[str, Any]:
    """Parse pending records JSON and return normalized valid records."""
    content = raw_json.strip()
    try:
        data = json.loads(content) if content else {}
    except Exception:
        data = {}

    records = data.get("data", []) if isinstance(data, dict) else []
    valid_records = []
    for r in records:
        staging_id = r.get("staging_record_id") or r.get("id")
        file_id = r.get("file_id")
        filename = r.get("attachment_title") or r.get("filename") or str(file_id or "unknown")
        content_type = (r.get("attachment_content_type") or r.get("content_type") or "").lower()

        if staging_id and file_id:
            valid_records.append({
                "staging_record_id": str(staging_id),
                "file_id": str(file_id),
                "filename": filename,
                "content_type": content_type,
                "patient_id": str(r.get("patient_id") or ""),
                "encounter_id": str(r.get("encounter_id") or ""),
                "service_request_id": str(r.get("service_request_id") or ""),
            })

    return {
        "records": valid_records,
        "has_records": len(valid_records) > 0,
        "total_count": len(records),
    }


def run_kestra_filter(input_path: str = "pending_response.json") -> None:
    """Read pending records from a file, filter them, and emit Kestra outputs."""
    from kestra import Kestra

    raw_json = Path(input_path).read_text(encoding="utf-8")
    result = filter_pending_records(raw_json)
    print(f"Total pending: {result['total_count']}, Valid pending: {len(result['records'])}")
    Kestra.outputs({
        "records": result["records"],
        "has_records": result["has_records"],
    })

