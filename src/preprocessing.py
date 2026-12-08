import cv2
import json
from pathlib import Path


def load_dataset(dataset_path="dataset"):

    path = Path(dataset_path)

    real_image = cv2.imread(
        str(path / "BG_00.png")
    )

    cad_image = cv2.imread(
        str(path / "FG_00.png")
    )

    mask_image = cv2.imread(
        str(path / "Mask_00_00.bmp")
    )

    with open(path / "0000.json", "r") as file:
        data = json.load(file)

    if any(img is None for img in
           [real_image, cad_image, mask_image]):

        raise ValueError(
            f"Unable to load images from {path}"
        )

    # Dynamically extract JSON mapping key
    if len(data) != 1:
        raise ValueError("Expected exactly one mask mapping")

    mask_key = next(iter(data))

    parts = data[mask_key]

    print("JSON mapping key:", mask_key)

    return real_image, cad_image, mask_image, parts


def get_test_images(dataset_path="dataset"):

    path = Path(dataset_path)

    test_images = sorted(
        path.glob("BG_00_TestImage*.png")
    )

    return test_images