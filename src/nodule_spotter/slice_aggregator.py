import json
from pathlib import Path
from typing import Any


def aggregate_slice_outputs(all_slices: list[Any]) -> dict[str, Any]:
    """Aggregate per-slice outputs into imaging_slices and overall_summary."""
    imaging_slices = []
    summaries = []
    for item in all_slices:
        if not isinstance(item, dict):
            continue
        img_slice = item.get("imaging_slice")
        if img_slice:
            imaging_slices.append(img_slice)
        s = (item.get("summary") or "").strip()
        sname = item.get("slice", "")
        if s:
            summaries.append(f"[{sname}] {s}")

    overall_summary = "\n\n".join(summaries) if summaries else "No nodules detected."
    return {
        "imaging_slices": imaging_slices,
        "overall_summary": overall_summary,
        "summaries_count": len(summaries),
    }


def run_kestra_aggregate_slices(input_path: str = "all_slices.json") -> None:
    """Kestra entrypoint: aggregate all slice outputs and emit Kestra outputs."""
    from kestra import Kestra

    all_slices = json.loads(Path(input_path).read_text(encoding="utf-8"))
    result = aggregate_slice_outputs(all_slices)
    print(
        f"Aggregated {len(result['imaging_slices'])} slice(s), "
        f"{result['summaries_count']} with findings."
    )
    Kestra.outputs({
        "imaging_slices": result["imaging_slices"],
        "overall_summary": result["overall_summary"],
    })

