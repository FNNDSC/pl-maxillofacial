import copy
from pathlib import Path
from shutil import rmtree

import numpy as np
import pydicom
from pydicom.uid import generate_uid


def load_axial():
    paths = sorted(Path("axial").glob("*.dcm"))
    datasets = [pydicom.dcmread(p) for p in paths]
    try:
        datasets = sorted(datasets, key=lambda d: int(d.InstanceNumber))
    except Exception:
        pass
    return datasets


def reslice():
    ds_list = load_axial()
    if not ds_list:
        return

    first = ds_list[0]
    spacing_y, spacing_x = [float(x) for x in first.PixelSpacing]
    spacing_z = float(getattr(first, "SpacingBetweenSlices", getattr(first, "SliceThickness", 1.0)))
    # spacing_z = 2

    stack = np.stack([ds.pixel_array for ds in ds_list], axis=0)  # (z, y, x)

    coronal = np.transpose(stack, (1, 0, 2))   # (y, z, x) -> rows=z, cols=x, step=y
    sagittal = np.transpose(stack, (2, 0, 1))  # (x, z, y) -> rows=z, cols=y, step=x

    # Delete coronal and sagittal folders if they exist
    if Path("coronal").exists():
        rmtree("coronal")
    if Path("sagittal").exists():
        rmtree("sagittal")
    # Create coronal and sagittal folders
    Path("coronal").mkdir()
    Path("sagittal").mkdir()

    save_stack(
        coronal,
        first,
        Path("coronal"),
        pixel_spacing=(spacing_z, spacing_x),
        slice_spacing=spacing_y,
        orientation=(0, 0, 1, 1, 0, 0),
    )
    save_stack(
        sagittal,
        first,
        Path("sagittal"),
        pixel_spacing=(spacing_z, spacing_y),
        slice_spacing=spacing_x,
        orientation=(0, 0, 1, 0, 1, 0),
    )


def save_stack(stack, template, out_dir, pixel_spacing, slice_spacing, orientation):
    series_uid = generate_uid()
    origin = np.array(getattr(template, "ImagePositionPatient", [0.0, 0.0, 0.0]), dtype=float)
    row = np.array(orientation[0:3], dtype=float)
    col = np.array(orientation[3:6], dtype=float)
    normal = np.cross(row, col)

    for idx, slice_data in enumerate(stack, start=1):
        ds = copy.deepcopy(template)
        ds.Rows, ds.Columns = slice_data.shape
        ds.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]
        ds.SpacingBetweenSlices = float(slice_spacing)
        ds.InstanceNumber = idx
        ds.SeriesInstanceUID = series_uid
        ds.SOPInstanceUID = generate_uid()
        if hasattr(ds, "file_meta"):
            ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.ImageOrientationPatient = list(orientation)
        ds.ImagePositionPatient = list(origin + normal * float((idx - 1) * slice_spacing))
        ds.PixelData = np.asarray(slice_data, dtype=template.pixel_array.dtype).tobytes()
        ds.save_as(out_dir / f"{out_dir.name}_{idx:04d}.dcm", write_like_original=False)


if __name__ == "__main__":
    reslice()


# -------------------------------------------------- CODE TESTING -----------------------------------------------------

# path = '/Users/arman/Desktop/pl-maxillofacial/axial/IM-0001-0001.dcm'
# ds = pydicom.dcmread(path)

# pixel_keywords = [
#     "Rows", "Columns", "NumberOfFrames",
#     "PixelSpacing", "SliceThickness", "SpacingBetweenSlices",
#     "ImagePositionPatient", "ImageOrientationPatient",
#     "SamplesPerPixel", "PhotometricInterpretation",
#     "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
#     "RescaleSlope", "RescaleIntercept",
#     "WindowCenter", "WindowWidth",
# ]

# for kw in pixel_keywords:
#     if kw in ds:
#         print(f"{kw}: {getattr(ds, kw)}")
