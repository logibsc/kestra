import asyncio
import json
import os
import pickle
from pathlib import Path
from typing import Any


def run_kestra_load_slice(input_path: str = "slice.npy", output_path: str = "slice_image.npy") -> None:
    """Load a 2D slice and save it as slice_image.npy."""
    import numpy as np
    from nodule_spotter.main import load_slice

    result = load_slice(Path(input_path))
    print("Slice loaded:", result.shape)
    np.save(output_path, result)


def run_kestra_moe(
    config_path: str,
    input_path: str = "slice_image.npy",
    output_path: str = "candidates.pkl",
) -> None:
    """Run MixtureOfExperts on a slice and emit Kestra outputs."""
    import numpy as np
    from kestra import Kestra
    from nodule_spotter.detectors import build_detector
    from nodule_spotter.moe import MixtureOfExperts
    from nodule_spotter.settings import SpotterSettings

    slice_image = np.load(input_path)
    settings = SpotterSettings.load(config_path)

    detectors = [build_detector(spec) for spec in settings.detectors]
    moe = MixtureOfExperts(
        detectors,
        max_concurrency=settings.max_concurrency,
        fail_fast=settings.fail_fast,
    )

    candidates = asyncio.run(moe.run_slice(slice_image, slice_idx=0))
    print(f"MoE produced {len(candidates)} raw mask candidate(s)")

    with open(output_path, "wb") as f:
        pickle.dump(candidates, f)

    Kestra.outputs({
        "num_candidates": len(candidates),
        "candidate_sources": [c.source for c in candidates],
    })


def run_kestra_clusterer(
    config_path: str,
    input_path: str = "candidates.pkl",
    output_path: str = "clusters.pkl",
) -> None:
    """Cluster raw mask candidates and emit Kestra outputs."""
    from kestra import Kestra
    from nodule_spotter.clustering import MaskClusterer
    from nodule_spotter.settings import SpotterSettings

    with open(input_path, "rb") as f:
        candidates = pickle.load(f)

    settings = SpotterSettings.load(config_path)
    clusterer = MaskClusterer(
        eps=settings.clustering.eps,
        min_samples=settings.clustering.min_samples,
        min_unique_experts=settings.clustering.min_unique_experts,
        binarize_threshold=settings.clustering.binarize_threshold,
    )

    clusters = clusterer.cluster(candidates)
    print(f"Clusterer generated {len(clusters)} cluster(s)")

    with open(output_path, "wb") as f:
        pickle.dump(clusters, f)

    summary = [
        {
            "cluster_id": c.cluster_id,
            "is_noise": c.is_noise,
            "sources": c.sources(),
            "member_count": len(c.members),
        }
        for c in clusters
    ]

    Kestra.outputs({
        "num_clusters": len(clusters),
        "clusters_summary": summary,
    })


def run_kestra_judging_panel(
    config_path: str,
    slice_path: str = "slice_image.npy",
    clusters_path: str = "clusters.pkl",
    output_path: str = "judged.pkl",
) -> None:
    """Evaluate clusters with VLM judges (or accept non-noise if no judges configured)."""
    import numpy as np
    from kestra import Kestra
    from nodule_spotter.judging_panel import JudgingPanel, VLMJudge
    from nodule_spotter.settings import SpotterSettings
    from nodule_spotter.types import JudgedMask

    slice_image = np.load(slice_path)
    with open(clusters_path, "rb") as f:
        clusters = pickle.load(f)

    settings = SpotterSettings.load(config_path)
    judges = [
        VLMJudge(
            name=j.name,
            model=j.spec.litellm_model(temperature=j.temperature),
            input_mode=settings.panel.input_mode,
        )
        for j in settings.panel.judges
    ]

    if judges:
        panel = JudgingPanel(judges=judges, accept_threshold=settings.panel.accept_threshold)
        judged = asyncio.run(panel.evaluate_all(slice_image, clusters))
    else:
        judged = [
            JudgedMask(
                cluster=c,
                votes=[],
                score=0.0 if c.is_noise else 1.0,
                accepted=not c.is_noise,
            )
            for c in clusters
        ]

    with open(output_path, "wb") as f:
        pickle.dump(judged, f)

    accepted_count = sum(1 for j in judged if j.accepted)
    print(f"Judging finished: {accepted_count}/{len(judged)} cluster(s) accepted")

    Kestra.outputs({
        "total_judged": len(judged),
        "accepted_count": accepted_count,
        "vlm_enabled": bool(judges),
    })


def run_kestra_select_and_output(
    config_path: str,
    candidates_path: str = "candidates.pkl",
    judged_path: str = "judged.pkl",
    trace_path: str = "trace_summary.json",
) -> None:
    """Select top masks, save mask PNGs and trace summary, and emit Kestra outputs."""
    from kestra import Kestra
    from nodule_spotter.main import save_mask, trace
    from nodule_spotter.pipeline import select_top_masks
    from nodule_spotter.settings import SpotterSettings
    from nodule_spotter.types import SpotterOutput

    with open(candidates_path, "rb") as f:
        candidates = pickle.load(f)
    with open(judged_path, "rb") as f:
        judged = pickle.load(f)

    settings = SpotterSettings.load(config_path)
    final_masks = select_top_masks(judged, max_masks=settings.max_masks)

    output = SpotterOutput(
        slice_idx=0,
        final_masks=final_masks,
        judged=judged,
        raw_candidates=candidates,
    )

    summary_data = trace(output)
    Path(trace_path).write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

    saved_mask_files = []
    for k, mask in enumerate(final_masks):
        filename = f"slice_mask_{k}.png"
        save_mask(mask, Path(filename))
        saved_mask_files.append(filename)

    print(f"Final Output: {len(final_masks)} mask(s) saved: {saved_mask_files}")

    Kestra.outputs({
        "num_final_masks": len(final_masks),
        "mask_files": saved_mask_files,
        "trace": summary_data,
    })


def resolve_pixel_spacing(dicom_spacing: str, fallback_spacing: str) -> float:
    """Resolve pixel spacing in cm from DICOM metadata or fallback."""
    cleaned = dicom_spacing.strip()
    if cleaned and cleaned != "None":
        return float(cleaned)
    return float(fallback_spacing.strip())


def run_kestra_sizer() -> None:
    """Measure detected nodule masks and emit Kestra outputs."""
    import numpy as np
    from PIL import Image
    from kestra import Kestra
    from nodule_sizer.measure import measure_nodule

    mask_files = json.loads(os.getenv("MASK_FILES_JSON", "[]"))
    spacing = resolve_pixel_spacing(
        os.getenv("DICOM_PIXEL_SPACING_CM", ""),
        os.getenv("FALLBACK_PIXEL_SPACING_CM", "0.02806"),
    )

    measurements = []
    for fname in mask_files:
        p = Path(fname)
        if not p.exists():
            continue
        result = measure_nodule(p, pixel_spacing_cm=spacing)
        if result is None:
            continue

        mask_arr = np.array(Image.open(p).convert("L")) > 127
        ys, xs = np.where(mask_arr)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) > 0 else None
        center = [round(float(xs.mean()), 2), round(float(ys.mean()), 2)] if len(xs) > 0 else None

        measurements.append({
            "mask_file": fname,
            "long_cm": round(result.best_long_cm, 2) if result.best_long_cm else None,
            "short_cm": round(result.best_short_cm, 2) if result.best_short_cm else None,
            "long_px": round(result.best_long_px, 2),
            "short_px": round(result.best_short_px, 2),
            "area_px": result.area_px,
            "bounding_box": bbox,
            "center": center,
        })

    Kestra.outputs({
        "has_masks": len(measurements) > 0,
        "pixel_spacing_cm": spacing,
        "measurements": measurements,
        "long_cm": measurements[0]["long_cm"] if measurements else None,
        "short_cm": measurements[0]["short_cm"] if measurements else None,
        "region": measurements[0]["bounding_box"] if measurements else None,
    })


def build_vlm_prompt(measurements: list[dict[str, Any]]) -> str:
    """Build a concise radiology report prompt from nodule measurements."""
    size_lines = "\n".join(
        f"- {m['mask_file']}: long={m['long_cm']} cm, short={m['short_cm']} cm, "
        f"bbox={m['bounding_box']}, area={m['area_px']} px"
        for m in measurements
    )
    return (
        f"Lung nodule measurements:\n{size_lines}\n\n"
        "Write a concise radiology report describing the nodule(s), their size, "
        "and any relevant clinical impression."
    )


def run_kestra_vlm(model_name: str = "gemini-3.5-flash-lite") -> None:
    """Generate a radiology report via Gemini and emit Kestra outputs."""
    import google.generativeai as genai
    from kestra import Kestra

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not provided via KV store")
    genai.configure(api_key=api_key, transport="rest")

    measurements = json.loads(os.getenv("MEASUREMENTS_JSON", "[]"))
    prompt = build_vlm_prompt(measurements)

    model = genai.GenerativeModel(model_name)
    response = model.generate_content(prompt, request_options={"timeout": 60})
    text = response.text
    print(text)
    Kestra.outputs({"vlm_report": text})


def build_final_slice_payload(
    slice_name: str,
    file_id: str,
    dicom_metadata: dict[str, Any],
    mask_files: list[str],
    measurements: list[dict[str, Any]],
    summary_text: str,
    trace_data: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the final structured payload for a single processed slice."""
    accepted_scores = [
        j.get("score") for j in trace_data.get("judged", []) if j.get("accepted")
    ]
    nodules = []
    for idx, m in enumerate(measurements):
        nodules.append({
            "size_cm": m.get("long_cm"),
            "short_cm": m.get("short_cm"),
            "long_px": m.get("long_px"),
            "short_px": m.get("short_px"),
            "area_px": m.get("area_px"),
            "bounding_box": m.get("bounding_box"),
            "center": m.get("center"),
            "mask_file": m.get("mask_file"),
            "confidence": accepted_scores[idx] if idx < len(accepted_scores) else None,
        })

    imaging_slice = {
        "file_id": file_id,
        "summary": summary_text or None,
        "nodule": nodules if nodules else None,
    }

    return {
        "slice": slice_name,
        "dicom_metadata": dicom_metadata,
        "mask_files": mask_files,
        "measurements": measurements,
        "summary": summary_text,
        "imaging_slice": imaging_slice,
        "trace": trace_data,
    }


def run_kestra_final_output() -> None:
    """Assemble and emit the final per-slice Kestra output."""
    from kestra import Kestra

    final_payload = build_final_slice_payload(
        slice_name=os.getenv("SLICE_NAME", ""),
        file_id=os.getenv("FILE_ID", ""),
        dicom_metadata=json.loads(os.getenv("DICOM_METADATA_JSON", "{}")),
        mask_files=json.loads(os.getenv("MASK_FILES_JSON", "[]")),
        measurements=json.loads(os.getenv("MEASUREMENTS_JSON", "[]")),
        summary_text=os.getenv("VLM_REPORT", ""),
        trace_data=json.loads(os.getenv("TRACE_JSON", "{}")),
    )
    print(json.dumps(final_payload, indent=2))
    Kestra.outputs(final_payload)

