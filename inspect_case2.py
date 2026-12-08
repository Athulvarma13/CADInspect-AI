import cv2
from pathlib import Path

from src.preprocessing import load_dataset
from src.mask_extraction import extract_parts


real, cad, mask, parts = load_dataset(
    "dataset/TestCase2"
)

components = extract_parts(mask, parts)

Path("outputs/case2_rois").mkdir(
    parents=True,
    exist_ok=True
)

print("\n--- TESTCASE 2 COMPONENTS ---\n")

for component in components:

    name = component["name"]
    stencil = component["stencil"]
    area = component["area"]

    print(
        f"ID: {stencil} | "
        f"Name: {name} | "
        f"Area: {area}"
    )

    if not component["visible"]:
        continue

    # Find the largest component contour
    contours, _ = cv2.findContours(
        component["mask"],
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        continue

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    x, y, w, h = cv2.boundingRect(
        largest_contour
    )

    # Add padding around component
    padding = 15

    x1 = max(0, x - padding)
    y1 = max(0, y - padding)

    x2 = min(real.shape[1], x + w + padding)
    y2 = min(real.shape[0], y + h + padding)

    # Extract corresponding regions
    real_roi = real[y1:y2, x1:x2]
    cad_roi = cad[y1:y2, x1:x2]

    # Save component crops
    cv2.imwrite(
        f"outputs/case2_rois/{stencil}_real.png",
        real_roi
    )

    cv2.imwrite(
        f"outputs/case2_rois/{stencil}_cad.png",
        cad_roi
    )


print("\nTotal components:", len(components))
print("Component crops saved successfully!")