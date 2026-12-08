import cv2
import numpy as np

def visualize_components(cad_image,components):
    output=cad_image.copy()
    rng = np.random.default_rng(42)

    for component in components:

        if not component["visible"]:
            continue

        mask = component["mask"]

        x, y, w, h = component["bounding_box"]

        color = tuple(
            int(c) for c in rng.integers(50, 256, size=3)
        )

        # Highlight component region
        output[mask > 0] = color

        # Draw bounding box
        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            color,
            3
        )

        # Display component stencil ID
        cv2.putText(
            output,
            str(component["stencil"]),
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    result = cv2.addWeighted(
        cad_image, 0.5,
        output, 0.5,
        0
    )

    return result
def visualize_inspection(image, components, results):

    overlay = image.copy()

    colors = {
        "Present": (0, 255, 0),
        "Likely missing or altered": (0, 0, 255),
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

        color = colors[status]

        mask = component["mask"]

        if component["name"]!="box":
             overlay[mask > 0] = color
        

    output = cv2.addWeighted(
        image, 0.65,
        overlay, 0.35,
        0
    )

    for component in components:

        result = result_map[component["stencil"]]

        if result["status"] == "Present":
            continue

        if result["status"] == "Not observable":
            continue

        if component["bounding_box"] is None:
            continue

        contours,_=cv2.findContours(
            component["mask"],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        largest_contour=max(
            contours,
            key=cv2.contourArea
        )
        x,y,w,h=cv2.boundingRect(
            largest_contour
        )

        color = colors[result["status"]]

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            color,
            5
        )

        label = (
            f"ID {component['stencil']} "
            f"SSIM: {result['score']:.2f}"
        )

        cv2.putText(
            output,
            label,
            (x, max(y - 15, 35)),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            color,
            5
        )

    return output