import cv2 
from pathlib import Path

from src.direct_detection import compare_components

folder=Path("outputs/case2_rois")
print("Folder path:", folder.resolve())
print("Folder exists:", folder.exists())

real_files = list(folder.glob("*_real.png"))

print("Real ROI images found:", len(real_files))

if not real_files:
    raise FileNotFoundError("No ROI images found")

print("\n--- DIRECT DETECTION RESULTS ---\n")

for real_path in sorted(folder.glob("*_real.png")):
    stencil=real_path.stem.split("_")[0]

    cad_path=folder/f"{stencil}_cad.png"

    real_roi=cv2.imread(str(real_path))
    cad_roi=cv2.imread(str(cad_path))

    if real_roi is None or cad_roi is None:
        continue
    result=compare_components(
        real_roi,
        cad_roi
    )
    print(
        f"ID: {stencil} | "
        f"HOG: {result['hog_score']} | "
        f"Edge: {result['edge_score']} | "
        f"Final: {result['score']}"
    )