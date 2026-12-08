import cv2
import numpy as np


def visualize_direct(image, components, results,
                     is_cad=False):

    output = image.copy()
    overlay = image.copy()

    colors = {
        "Present": (0, 255, 0),
        "Likely missing": (0, 0, 255),
        "Uncertain": (0, 255, 255),
        "Not observable": (128, 128, 128)
    }

    result_map = {
        result["stencil"]: result
        for result in results
    }

    for component in components:

        stencil = component["stencil"]
        result = result_map[stencil]

        status = result["status"]

        if status == "Not observable":
            continue

        if is_cad and status != "Present":
            continue

        color = colors[status]

        if component["name"].lower() != "box":
            overlay[component["mask"] > 0] = color

    output = cv2.addWeighted(
        output, 0.65,
        overlay, 0.35,
        0
    )

    for result in results:

        status = result["status"]

        if status not in [
            "Likely missing", "Uncertain"
        ]:
            continue

        if is_cad:
            continue

        x, y, w, h = result["bounding_box"]

        color = colors[status]

        cv2.rectangle(
            output,
            (x, y),
            (x+w, y+h),
            color,
            5
        )

        label = (
            f"ID {result['stencil']} "
            f"{status}"
        )

        cv2.putText(
            output,
            label,
            (x, max(35, y-15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            color,
            3
        )

    return output