"""Kestra task entrypoints for the endoscopy triage pipeline."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure `kestra/src/endoscopy` is on sys.path so the preserved
# newrefactoragentv2 imports (`config`, `tools`, `sandbox`, `customagents`) resolve.
_PKG_ROOT = Path(__file__).resolve().parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _kestra_outputs(data: dict[str, Any]) -> None:
    try:
        from kestra import Kestra

        Kestra.outputs(data)
    except ImportError:
        print(json.dumps(data, default=str))


def _normalize_gpu(gpu: str | None) -> str | None:
    if gpu is None or str(gpu).strip().lower() in {"", "none", "null"}:
        return None
    return str(gpu).strip()


def _load_json(path_or_json: str | None) -> dict[str, Any]:
    if not path_or_json:
        return {}
    p = Path(path_or_json)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(path_or_json)


def run_kestra_filter(pending_response_path: str) -> None:
    """Filter pending fhir-staging records for endoscopy image files."""
    raw = json.loads(Path(pending_response_path).read_text(encoding="utf-8"))
    records = (
        raw.get("data")
        or raw.get("items")
        or raw.get("records")
        or (raw if isinstance(raw, list) else [])
    )

    filtered: list[str] = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        filename = str(rec.get("filename") or rec.get("attachment_title") or "").lower()
        content_type = str(rec.get("content_type") or rec.get("attachment_content_type") or "").lower()
        if any(filename.endswith(ext) for ext in IMAGE_EXTENSIONS) or content_type.startswith("image/"):
            normalized = dict(rec)
            if "staging_record_id" not in normalized and "id" in normalized:
                normalized["staging_record_id"] = normalized["id"]
            filtered.append(json.dumps(normalized))

    _kestra_outputs({"records": filtered, "count": len(filtered)})


def run_kestra_detect(image_path: str, gpu: str | None = "T4") -> None:
    """Run EndoDetectTool and emit detection_json."""
    from config.config import Config
    from customagents.endoscopy.endo_triage_workflow import _call
    from tools.builtin.endo_detect_tool import EndoDetectTool

    cfg = Config()
    res = asyncio.run(_call(EndoDetectTool(cfg), Path(cfg.cwd), image_path=image_path, gpu=_normalize_gpu(gpu)))
    if res.success:
        out = {
            "success": True,
            "metadata": res.metadata or {},
            "detections": (res.metadata or {}).get("detections") or [],
            "status": {"status": "ok"},
        }
    else:
        out = {
            "success": False,
            "metadata": res.metadata or {},
            "detections": [],
            "status": {"status": (res.metadata or {}).get("inference_status", "failed"), "error": res.error},
        }
    _kestra_outputs({"detection_json": json.dumps(out)})


def run_kestra_classify(image_path: str, detection_path: str, gpu: str | None = "T4") -> None:
    """Run EndoClassifyTool using best bbox from detection."""
    from config.config import Config
    from customagents.endoscopy.endo_triage_workflow import _best_bbox, _call
    from tools.builtin.endo_classify_tool import EndoClassifyTool

    cfg = Config()
    det = _load_json(detection_path)
    bbox = _best_bbox(det.get("detections") or [])
    res = asyncio.run(
        _call(EndoClassifyTool(cfg), Path(cfg.cwd), image_path=image_path, bbox=bbox, gpu=_normalize_gpu(gpu))
    )
    meta = res.metadata or {}
    if res.success:
        out = {
            "success": True,
            "metadata": meta,
            "bbox": bbox,
            "predicted_label": meta.get("predicted_label"),
            "requires_specialist_review": bool(meta.get("requires_specialist_review")),
            "status": {},
        }
    else:
        out = {
            "success": False,
            "metadata": meta,
            "bbox": bbox,
            "predicted_label": None,
            "requires_specialist_review": True,
            "status": {"status": meta.get("inference_status", "failed"), "error": res.error},
        }
    _kestra_outputs({"classification_json": json.dumps(out)})


def run_kestra_segment(
    image_path: str, detection_path: str, classification_path: str, gpu: str | None = "T4"
) -> None:
    """Run EndoSegmentTool if detections, bbox, or successful classification exist."""
    from config.config import Config
    from customagents.endoscopy.endo_triage_workflow import _best_bbox, _call
    from tools.builtin.endo_segment_tool import EndoSegmentTool

    det = _load_json(detection_path)
    cls = _load_json(classification_path)
    detections = det.get("detections") or []
    bbox = cls.get("bbox") or _best_bbox(detections)

    if not (detections or bbox or cls.get("success")):
        _kestra_outputs(
            {"segmentation_json": json.dumps({"success": False, "skipped": True, "metadata": {}, "status": {}})}
        )
        return

    cfg = Config()
    res = asyncio.run(
        _call(EndoSegmentTool(cfg), Path(cfg.cwd), image_path=image_path, bbox=bbox, gpu=_normalize_gpu(gpu))
    )
    if res.success:
        out = {"success": True, "skipped": False, "metadata": res.metadata or {}, "status": {"status": "ok"}}
    else:
        status = (res.metadata or {}).get("inference_status", "failed")
        out = {
            "success": False,
            "skipped": False,
            "metadata": {},
            "status": {"status": status, "error": res.error},
            "note": f"Segmentation unavailable ({status}): {res.error}",
        }
    _kestra_outputs({"segmentation_json": json.dumps(out)})


def run_kestra_vqa(
    image_path: str,
    detection_path: str,
    classification_path: str,
    segmentation_path: str,
    question: str = "Describe any visible lesion, its colour and surface appearance.",
    gpu: str | None = "T4",
) -> None:
    """Run EndoVQATool if detections, bbox, or successful classification exist."""
    from config.config import Config
    from customagents.endoscopy.endo_triage_workflow import _best_bbox, _call
    from tools.builtin.endo_vqa_tool import EndoVQATool

    det = _load_json(detection_path)
    cls = _load_json(classification_path)
    seg = _load_json(segmentation_path)
    detections = det.get("detections") or []
    bbox = cls.get("bbox") or _best_bbox(detections)

    if not (detections or bbox or cls.get("success")):
        _kestra_outputs(
            {
                "vqa_json": json.dumps(
                    {
                        "success": False,
                        "skipped": True,
                        "metadata": None,
                        "notes": ["No lesion detected; segmentation and VQA were skipped."],
                    }
                )
            }
        )
        return

    cfg = Config()
    evidence = {
        "detection": det.get("metadata") or {},
        "classification": cls.get("metadata") or {},
        **({"segmentation": seg["metadata"]} if seg.get("success") and seg.get("metadata") else {}),
    }
    res = asyncio.run(
        _call(
            EndoVQATool(cfg),
            Path(cfg.cwd),
            image_path=image_path,
            question=question,
            bbox=bbox,
            gpu=_normalize_gpu(gpu),
            evidence=evidence,
        )
    )
    notes: list[str] = []
    if seg.get("note"):
        notes.append(seg["note"])
    if res.success:
        notes.extend((res.metadata or {}).get("notes") or [])
    else:
        notes.append(f"Visual question answering unavailable: {res.error}")

    _kestra_outputs(
        {
            "vqa_json": json.dumps(
                {"success": res.success, "skipped": False, "metadata": res.metadata, "notes": notes}
            )
        }
    )


def run_kestra_enhance(image_path: str, gpu: str | None = "T4") -> None:
    """Run optional EndoEnhanceTool."""
    from config.config import Config
    from customagents.endoscopy.endo_triage_workflow import _call
    from tools.builtin.endo_enhance_tool import EndoEnhanceTool

    cfg = Config()
    res = asyncio.run(_call(EndoEnhanceTool(cfg), Path(cfg.cwd), image_path=image_path, gpu=_normalize_gpu(gpu)))
    _kestra_outputs({"enhance_json": json.dumps({"success": res.success, "metadata": res.metadata or {}})})


def run_kestra_report(
    case_id: str,
    image_path: str,
    detection_path: str,
    classification_path: str,
    segmentation_path: str,
    vqa_path: str,
    gpu: str | None = "T4",
) -> None:
    """Assemble evidence, detect contradictions, and run EndoReportTool."""
    from config.config import Config
    from customagents.endoscopy.endo_triage_workflow import (
        HIGH_PRIORITY_LABELS,
        _call,
        _is_degraded,
    )
    from customagents.endoscopy.evidence import (
        EvidenceBuilder,
        detect_contradictions,
        render_summary,
    )
    from tools.builtin.endo_report_tool import EndoReportTool

    det = _load_json(detection_path)
    cls = _load_json(classification_path)
    seg = _load_json(segmentation_path)
    vqa = _load_json(vqa_path)
    image = Path(image_path)

    builder = EvidenceBuilder(case_id=case_id, image_id=image.stem, image_path=str(image))
    builder.add("detection", det.get("metadata"))
    builder.add("classification", cls.get("metadata"))
    if seg.get("success"):
        builder.add("segmentation", seg.get("metadata"))
    elif seg.get("status"):
        builder.add("segmentation", {"inference_status": seg["status"].get("status")})
    else:
        builder.add("segmentation", None, skipped=True)
    builder.add("vqa", vqa.get("metadata"))

    bundle = builder.build()
    bundle.contradictions = detect_contradictions(bundle)

    cfg = Config()
    report = asyncio.run(
        _call(
            EndoReportTool(cfg),
            Path(cfg.cwd),
            case_id=case_id,
            classification=cls.get("metadata") or {},
            classification_status=cls.get("status") or {},
            detection_status=det.get("status") or {},
            contradictions=[asdict(item) for item in bundle.contradictions],
            degraded=_is_degraded(bundle, True),
            detections=det.get("detections") or [],
            segmentation=seg.get("metadata") or {},
            segmentation_status=seg.get("status") or {},
            vqa_notes=vqa.get("notes") or [],
            gpu=_normalize_gpu(gpu),
        )
    )

    label = cls.get("predicted_label")
    needs_review = bool(cls.get("requires_specialist_review", True))
    if report.success:
        meta = report.metadata or {}
        priority = meta.get("priority")
        requires_review = meta.get("requires_specialist_review", needs_review or label in HIGH_PRIORITY_LABELS)
        report_markdown = meta.get("report_markdown", "")
        report_status = {"status": "ok"}
    else:
        priority = None
        requires_review = needs_review
        report_markdown = ""
        report_status = {"status": "failed", "error": report.error}

    degraded = _is_degraded(bundle, report_status.get("status") == "ok")
    bundle.degraded = degraded

    _kestra_outputs(
        {
            "case_id": case_id,
            "priority": priority or "ROUTINE",
            "requires_specialist_review": requires_review,
            "report_markdown": report_markdown,
            "degraded": degraded,
            "evidence_summary": render_summary(bundle),
            "report_status": json.dumps(report_status),
        }
    )

