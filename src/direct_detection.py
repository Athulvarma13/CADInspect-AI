import cv2
import numpy as np

from skimage.feature import hog

def preprocess_roi(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray = cv2.resize(gray, (64, 64))

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)

    gray = cv2.GaussianBlur(
        gray, (3, 3), 0
    )

    return gray
def extract_hog_features(image):

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    return features
def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )
def edge_similarity(real_gray, cad_gray):

    real_edges = cv2.Canny(real_gray, 50, 150)
    cad_edges = cv2.Canny(cad_gray, 50, 150)

    kernel = np.ones((5, 5), np.uint8)

    real_dilated = cv2.dilate(
        real_edges, kernel, iterations=1
    )

    cad_dilated = cv2.dilate(
        cad_edges, kernel, iterations=1
    )

    real_binary = real_edges > 0
    cad_binary = cad_edges > 0

    real_count = np.sum(real_binary)
    cad_count = np.sum(cad_binary)

    if real_count == 0 or cad_count == 0:
        return 0.0

    precision = np.sum(
        real_binary & (cad_dilated > 0)
    ) / real_count

    recall = np.sum(
        cad_binary & (real_dilated > 0)
    ) / cad_count

    if precision + recall == 0:
        return 0.0

    score = (
        2 * precision * recall
    ) / (precision + recall)

    return float(score)
def compare_components(real_roi, cad_roi):

    real_gray = preprocess_roi(real_roi)
    cad_gray = preprocess_roi(cad_roi)

    real_features = extract_hog_features(
        real_gray
    )

    cad_features = extract_hog_features(
        cad_gray
    )

    hog_score = cosine_similarity(
        real_features,
        cad_features
    )

    edge_score = edge_similarity(
        real_gray,
        cad_gray
    )

    final_score = (
        0.7 * hog_score +
        0.3 * edge_score
    )

    return {
        "hog_score": round(hog_score, 4),
        "edge_score": round(edge_score, 4),
        "score": round(final_score, 4)
    }
def extract_appearance_features(real_roi, roi_mask):

    gray = cv2.cvtColor(
        real_roi, cv2.COLOR_BGR2GRAY
    )

    kernel = np.ones((3, 3), np.uint8)

    inner_mask = cv2.erode(
        roi_mask, kernel, iterations=2
    )

    valid = inner_mask > 0

    if np.count_nonzero(valid) < 20:
        return None

    pixels = gray[valid]

    edges = cv2.Canny(gray, 30, 100)

    laplacian = cv2.Laplacian(
        gray, cv2.CV_64F
    )

    return {
        "brightness": float(np.mean(pixels)),
        "std": float(np.std(pixels)),
        "edge_density": float(
            np.mean(edges[valid] > 0)
        ),
        "texture": float(
            np.var(laplacian[valid])
        )
    }
def classify_component(name, area, score, features):

    if area < 100 or features is None:
        return "Not observable"

    if "bolt" in name.lower():

        texture = features["texture"]
        std = features["std"]
        edge_density = features["edge_density"]

        present_votes = sum([
            texture >= 150,
            std >= 20,
            edge_density >= 0.065
        ])

        missing_votes = sum([
            texture <= 100,
            std <= 16,
            edge_density <= 0.065
        ])

        if present_votes == 3:
            return "Present"

        if missing_votes == 3:
            return "Likely missing"

        return "Uncertain"

    else:

        if score >= 0.75:
            return "Present"

        return "Uncertain"
def detect_direct_components(
    real_image, cad_image, components
):

    results = []

    for component in components:

        name = component["name"]
        stencil = component["stencil"]
        area = component["area"]

        result = {
            "name": name,
            "stencil": stencil,
            "area": area,
            "score": None,
            "features": None,
            "status": "Not observable",
            "bounding_box": component["bounding_box"]
        }

        if not component["visible"] or area < 100:
            results.append(result)
            continue

        contours, _ = cv2.findContours(
            component["mask"],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            results.append(result)
            continue

        largest = max(
            contours, key=cv2.contourArea
        )

        x, y, w, h = cv2.boundingRect(largest)

        real_roi = real_image[y:y+h, x:x+w]

        roi_mask = component["mask"][
            y:y+h, x:x+w
        ]

        features = extract_appearance_features(
            real_roi, roi_mask
        )

        padding = 15

        x1 = max(0, x-padding)
        y1 = max(0, y-padding)

        x2 = min(
            real_image.shape[1], x+w+padding
        )

        y2 = min(
            real_image.shape[0], y+h+padding
        )

        real_crop = real_image[y1:y2, x1:x2]
        cad_crop = cad_image[y1:y2, x1:x2]

        similarity = compare_components(
            real_crop, cad_crop
        )

        score = similarity["score"]

        status = classify_component(
            name,
            area,
            score,
            features
        )

        result.update({
            "score": score,
            "features": features,
            "status": status,
            "bounding_box": (x, y, w, h)
        })

        results.append(result)

    return results    