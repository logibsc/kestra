from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class SplitResult:
    """Result of splitting a medical image or DICOM file into 2D slices."""

    is_dicom: bool
    slice_files: list[str] = field(default_factory=list)
    slice_png_files: list[str] = field(default_factory=list)
    dicom_metadata: dict[str, Any] = field(default_factory=dict)


class SliceExtractor(Protocol):
    """Strategy interface for extracting 2D float32 slices and metadata from a file."""

    def extract(self, path: Path) -> tuple[list[Any], dict[str, Any]]:
        ...


def is_dicom_file(path: Path, filename: str, content_type: str) -> bool:
    """Return True if the file is a DICOM file by name, content type, or DICM magic bytes."""
    name = filename.lower()
    ctype = content_type.lower()
    if name.endswith(".dcm") or "dicom" in ctype:
        return True
    with open(path, "rb") as f:
        header = f.read(132)
    return len(header) >= 132 and header[128:132] == b"DICM"


def is_image_file(filename: str, content_type: str) -> bool:
    """Return True if the file is a supported 2D image (PNG/JPEG)."""
    name = filename.lower()
    ctype = content_type.lower()
    return (
        name.endswith((".png", ".jpg", ".jpeg"))
        or "image/png" in ctype
        or "image/jpeg" in ctype
    )


class DicomSliceExtractor:
    """Extracts 2D Hounsfield-rescaled slices and metadata from a DICOM file."""

    def extract(self, path: Path) -> tuple[list[Any], dict[str, Any]]:
        import numpy as np
        import pydicom

        ds = pydicom.dcmread(str(path))
        arr = ds.pixel_array.astype(np.float32)

        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept

        if arr.ndim == 2:
            slices = [arr]
        elif arr.ndim == 3:
            slices = [arr[i] for i in range(arr.shape[0])]
        else:
            raise ValueError(f"Unsupported DICOM pixel_array shape: {arr.shape}")

        ps = getattr(ds, "PixelSpacing", None)
        pixel_spacing_cm = float(ps[0]) / 10.0 if ps and len(ps) >= 1 else None
        dicom_metadata = {
            "pixel_spacing_cm": pixel_spacing_cm,
            "slice_thickness": float(getattr(ds, "SliceThickness", 0)) if hasattr(ds, "SliceThickness") else None,
            "modality": str(getattr(ds, "Modality", "")),
            "study_instance_uid": str(getattr(ds, "StudyInstanceUID", "")),
            "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")),
        }
        return slices, dicom_metadata


class ImageSliceExtractor:
    """Extracts a single grayscale 2D slice from a PNG/JPEG image."""

    def extract(self, path: Path) -> tuple[list[Any], dict[str, Any]]:
        import numpy as np
        from PIL import Image

        img = Image.open(path).convert("L")
        arr = np.array(img, dtype=np.float32)
        return [arr], {}


def save_slices(slices: list[Any], output_dir: Path = Path(".")) -> tuple[list[str], list[str]]:
    """Save 2D slices as .npy and normalized uint8 .png files in output_dir."""
    import numpy as np
    from PIL import Image

    slice_files: list[str] = []
    slice_png_files: list[str] = []

    for idx, sl in enumerate(slices):
        npy_name = f"slice_{idx:04d}.npy"
        np.save(output_dir / npy_name, sl)
        slice_files.append(npy_name)

        sl_min, sl_max = float(sl.min()), float(sl.max())
        if sl_max > sl_min:
            sl_u8 = ((sl - sl_min) / (sl_max - sl_min) * 255.0).astype(np.uint8)
        else:
            sl_u8 = np.zeros_like(sl, dtype=np.uint8)

        png_name = f"slice_{idx:04d}.png"
        Image.fromarray(sl_u8).save(output_dir / png_name)
        slice_png_files.append(png_name)

    return slice_files, slice_png_files


def split_medical_file(
    file_path: Path,
    filename: str,
    content_type: str,
    output_dir: Path = Path("."),
) -> SplitResult:
    """Detect file type, extract 2D slices, and persist .npy/.png artifacts."""
    extractor: SliceExtractor | None = None
    if is_dicom_file(file_path, filename, content_type):
        extractor = DicomSliceExtractor()
    elif is_image_file(filename, content_type):
        extractor = ImageSliceExtractor()

    if extractor is None:
        return SplitResult(is_dicom=False)

    slices, dicom_metadata = extractor.extract(file_path)
    slice_files, slice_png_files = save_slices(slices, output_dir=output_dir)
    return SplitResult(
        is_dicom=True,
        slice_files=slice_files,
        slice_png_files=slice_png_files,
        dicom_metadata=dicom_metadata,
    )


def run_kestra_split(file_path: str = "downloaded_file") -> None:
    """Kestra entrypoint: read env/file, split slices, and emit Kestra outputs."""
    from kestra import Kestra

    filename = os.getenv("ITEM_FILENAME", "").lower()
    content_type = os.getenv("ITEM_CONTENT_TYPE", "").lower()
    result = split_medical_file(Path(file_path), filename=filename, content_type=content_type)

    if result.is_dicom:
        print(f"Split '{filename}' into {len(result.slice_files)} slice(s)")
        Kestra.outputs({
            "is_dicom": True,
            "slice_files": result.slice_files,
            "slice_png_files": result.slice_png_files,
            "dicom_metadata": result.dicom_metadata,
        })
    else:
        print(f"File '{filename}' is not DICOM/image; redirecting to dev.filenestdev.")
        Kestra.outputs({
            "is_dicom": False,
            "slice_files": [],
            "slice_png_files": [],
        })

