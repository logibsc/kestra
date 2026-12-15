import json
import os
from pathlib import Path


def render_marked_slice(
    slice_png_path: Path,
    mask_files: list[str],
    output_path: Path = Path("slice_marked.png"),
) -> bytes:
    """Draw bounding boxes for detected nodule masks onto slice_png_path and return PNG bytes."""
    import numpy as np
    from PIL import Image, ImageDraw

    base_img = Image.open(slice_png_path).convert("RGB")
    arr = np.array(base_img, dtype=np.float32)

    boxes = []
    for idx, fname in enumerate(mask_files):
        p = Path(fname)
        if not p.exists():
            continue
        mask_arr = np.array(Image.open(p).convert("L")) > 127
        if not np.any(mask_arr):
            continue
        ys, xs = np.where(mask_arr)
        boxes.append((idx, int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))

    marked_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(marked_img)
    for idx, x0, y0, x1, y1 in boxes:
        draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=2)
        draw.text((x0 + 2, max(0, y0 - 12)), f"#{idx}", fill=(255, 0, 0))

    marked_img.save(output_path, format="PNG")
    return output_path.read_bytes()


def upload_to_filenest(
    raw_bytes: bytes,
    filename: str,
    api_url: str,
    api_key: str,
    project_id: str,
    content_type: str = "image/png",
) -> str:
    """Upload bytes to FileNest (init, PUT, confirm) and return the file_id."""
    import httpx

    base_url = api_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}

    with httpx.Client(timeout=60.0) as client:
        init_resp = client.post(
            f"{base_url}/v1/projects/{project_id}/files/upload",
            headers=headers,
            json={
                "filename": filename,
                "content_type": content_type,
                "size_bytes": len(raw_bytes),
            },
        )
        init_resp.raise_for_status()
        init_data = init_resp.json()
        file_id = init_data["file_id"]
        upload_url = init_data["upload_url"]

        put_resp = client.put(
            upload_url,
            content=raw_bytes,
            headers={"Content-Type": content_type},
        )
        put_resp.raise_for_status()

        confirm_resp = client.post(
            f"{base_url}/v1/projects/{project_id}/files/{file_id}/confirm",
            headers=headers,
        )
        confirm_resp.raise_for_status()

    return str(file_id)


def run_kestra_filenest_upload(slice_png_path: str = "slice.png") -> None:
    """Kestra entrypoint: render marked slice, upload to FileNest, and emit slice_file_id."""
    from kestra import Kestra

    slice_name = os.getenv("SLICE_NAME", "slice_0000.npy")
    png_name = slice_name.replace(".npy", ".png")
    mask_files = json.loads(os.getenv("MASK_FILES_JSON", "[]"))

    raw = render_marked_slice(Path(slice_png_path), mask_files)
    file_id = upload_to_filenest(
        raw_bytes=raw,
        filename=png_name,
        api_url=os.getenv("FILENEST_API_URL", ""),
        api_key=os.getenv("FILENEST_API_KEY", ""),
        project_id=os.getenv("FILENEST_PROJECT_ID", ""),
    )
    print(f"Uploaded {png_name} to FileNest -> file_id={file_id}")
    Kestra.outputs({"slice_file_id": file_id})

