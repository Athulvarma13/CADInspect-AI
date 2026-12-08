import cv2
from pathlib import Path

from src.preprocessing import load_dataset
from src.mask_extraction import extract_parts

real, cad, mask, parts = load_dataset(
    "dataset/TestCase2"
)

components = extract_parts(mask, parts)

output = cad.copy()

for component in components:

    if not component["visible"]:
        continue

    stencil = component["stencil"]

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

    cv2.rectangle(
        output,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        3
    )

    cv2.putText(
        output,
        f"ID {stencil}",
        (x, max(30, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    print(
        f"ID: {stencil} | "
        f"Name: {component['name']} | "
        f"Area: {component['area']}"
    )

Path("outputs").mkdir(exist_ok=True)

cv2.imwrite(
    "outputs/case2_labeled.png",
    output
)

combined = cv2.hconcat([real, output])

preview = cv2.resize(
    combined,
    None,
    fx=0.25,
    fy=0.25
)

cv2.imshow("Real vs Labeled CAD", preview)

cv2.waitKey(0)
cv2.destroyAllWindows()