import cv2
import numpy as np

from pathlib import Path
from collections import Counter

from src.preprocessing import load_dataset
from src.mask_extraction import extract_parts

from src.direct_detection import (
    detect_direct_components
)

from src.direct_visualization import (
    visualize_direct
)


real, cad, mask, parts = load_dataset(
    "dataset/TestCase2"
)

components = extract_parts(mask, parts)

results = detect_direct_components(
    real, cad, components
)

real_output = visualize_direct(
    real, components, results
)

cad_output = visualize_direct(
    cad, components, results,
    is_cad=True
)

summary = Counter(
    result["status"] for result in results
)

Path("outputs").mkdir(exist_ok=True)

cv2.imwrite(
    "outputs/case2_real_result.png",
    real_output
)

cv2.imwrite(
    "outputs/case2_cad_result.png",
    cad_output
)

real_preview = cv2.resize(
    real_output, (720, 540)
)

cad_preview = cv2.resize(
    cad_output, (720, 540)
)

combined = cv2.hconcat([
    real_preview,
    cad_preview
])

header = np.zeros(
    (120, combined.shape[1], 3),
    dtype=np.uint8
)

cv2.putText(
    header,
    "CADInspect-AI | TestCase2 Inspection",
    (25, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (255, 255, 255),
    2
)

summary_text = (
    f"Present: {summary['Present']} | "
    f"Likely Missing: {summary['Likely missing']} | "
    f"Uncertain: {summary['Uncertain']} | "
    f"Not Observable: {summary['Not observable']}"
)

cv2.putText(
    header,
    summary_text,
    (25, 70),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 255),
    2
)

cv2.putText(
    header,
    "REAL IMAGE",
    (25, 105),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 255),
    2
)

cv2.putText(
    header,
    "CAD IMAGE",
    (745, 105),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (255, 255, 255),
    2
)

final_output = cv2.vconcat([
    header,
    combined
])

cv2.imwrite(
    "outputs/case2_final_result.png",
    final_output
)

print("\n--- INSPECTION SUMMARY ---")

for status, count in summary.items():
    print(f"{status}: {count}")

print("\nOutput images saved successfully!")

cv2.imshow(
    "CADInspect-AI - TestCase2",
    final_output
)

cv2.waitKey(0)
cv2.destroyAllWindows()