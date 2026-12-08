import cv2
from pathlib import Path
from src.direct_detection import compare_components

folder = Path("outputs/case2_rois")

real_files = sorted(folder.glob("*_real.png"))

print("Total real images:", len(real_files))

real_path = real_files[0]

stencil = real_path.stem.split("_")[0]

cad_path = folder / f"{stencil}_cad.png"

print("Real path:", real_path)
print("CAD path:", cad_path)
print("CAD exists:", cad_path.exists())

real_roi = cv2.imread(str(real_path))
cad_roi = cv2.imread(str(cad_path))

if real_roi is None:
    raise ValueError("Real image loading failed")

if cad_roi is None:
    raise ValueError("CAD image loading failed")

print("Real shape:", real_roi.shape)
print("CAD shape:", cad_roi.shape)

print("Starting comparison...")

result = compare_components(real_roi, cad_roi)

print("Comparison completed")
print("Result:", result)