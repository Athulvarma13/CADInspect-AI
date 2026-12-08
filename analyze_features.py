import cv2
import numpy as np

from src.preprocessing import load_dataset
from src.mask_extraction import extract_parts


real, cad, mask, parts = load_dataset(
    "dataset/TestCase2"
)

components = extract_parts(mask, parts)

gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)

print("\n--- COMPONENT APPEARANCE ANALYSIS ---\n")

for component in components:

    if not component["visible"]:
        continue

    if component["area"] < 100:
        continue

    name = component["name"]
    stencil = component["stencil"]

    binary_mask = component["mask"]

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        continue

    largest = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(largest)

    roi = gray[y:y+h, x:x+w]
    roi_mask = binary_mask[y:y+h, x:x+w]

    kernel = np.ones((3, 3), np.uint8)

    inner_mask = cv2.erode(
        roi_mask, kernel, iterations=2
    )

    valid = inner_mask > 0

    if np.count_nonzero(valid) < 20:
        continue

    pixels = roi[valid]

    mean_brightness = np.mean(pixels)

    texture_std = np.std(pixels)

    edges = cv2.Canny(roi, 30, 100)

    edge_density = np.mean(
        edges[valid] > 0
    )

    laplacian = cv2.Laplacian(
        roi, cv2.CV_64F
    )

    texture_variance = np.var(
        laplacian[valid]
    )

    print(
        f"ID: {stencil} | "
        f"Name: {name} | "
        f"Center: ({x+w//2}, {y+h//2}) | "
        f"Brightness: {mean_brightness:.2f} | "
        f"STD: {texture_std:.2f} | "
        f"Edge density: {edge_density:.4f} | "
        f"Texture: {texture_variance:.2f}"
    )