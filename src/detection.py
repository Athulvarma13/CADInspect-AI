import cv2
import numpy as np
from skimage.metrics import structural_similarity


def calculate_similarity_map(reference_gray, test_gray):

    height, width = reference_gray.shape

    tile_size = 512
    padding = 3

    similarity_map = np.zeros(
        (height, width), dtype=np.float32
    )

    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):

            y_end = min(y + tile_size, height)
            x_end = min(x + tile_size, width)

            # Include neighboring pixels for SSIM
            y1 = max(0, y - padding)
            x1 = max(0, x - padding)

            y2 = min(height, y_end + padding)
            x2 = min(width, x_end + padding)

            reference_tile = reference_gray[
                y1:y2, x1:x2
            ].astype(np.float32)

            test_tile = test_gray[
                y1:y2, x1:x2
            ].astype(np.float32)

            _, tile_map = structural_similarity(
                reference_tile,
                test_tile,
                data_range=255,
                win_size=7,
                full=True
            )

            similarity_map[y:y_end, x:x_end] = tile_map[
                y-y1:y_end-y1,
                x-x1:x_end-x1
            ]

    return similarity_map


def detect_components(
    reference_image,
    test_image,
    components
):

    reference_gray = cv2.cvtColor(
        reference_image,
        cv2.COLOR_BGR2GRAY
    )

    test_gray = cv2.cvtColor(
        test_image,
        cv2.COLOR_BGR2GRAY
    )

    if reference_gray.shape != test_gray.shape:
        raise ValueError("Image dimensions do not match")

    print("Calculating SSIM using tiled processing...")

    similarity_map = calculate_similarity_map(
        reference_gray,
        test_gray
    )

    results = []

    for component in components:

        name = component["name"]
        stencil = component["stencil"]
        area = component["area"]
        mask = component["mask"]
        bounding_box = component["bounding_box"]

        if not component["visible"] or area < 100:

            score = None
            status = "Not observable"

        else:

            score = float(
                cv2.mean(similarity_map, mask=mask)[0]
            )

            if score >= 0.85:
                status = "Present"

            elif score >= 0.65:
                status = "Uncertain"

            else:
                status = "Likely missing or altered"

        results.append({
            "name": name,
            "stencil": stencil,
            "score": score,
            "bounding_box": bounding_box,
            "status": status
        })

    return results