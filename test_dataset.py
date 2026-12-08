import cv2

from src.dataset_manager import discover_datasets
from src.preprocessing import load_dataset
from src.preprocessing import get_test_images
from src.mask_extraction import extract_parts
from src.visualization import visualize_components


datasets = discover_datasets()

print("Available datasets:", list(datasets.keys()))


for name, path in datasets.items():

    print(f"\n--- {name} ---")

    real, cad, mask, parts = load_dataset(path)

    components = extract_parts(mask, parts)

    test_images = get_test_images(path)

    print("Dataset path:", path)
    print("Real image shape:", real.shape)
    print("CAD image shape:", cad.shape)
    print("Mask image shape:", mask.shape)

    print("Total components:", len(components))

    visible_count = sum(
        c["visible"] for c in components
    )

    print("Visible components:", visible_count)

    print("Test images:", len(test_images))

    for image in test_images:
        print(image.name)

    result = visualize_components(
        cad, components
    )

    real_display = cv2.resize(real, (700, 525))

    cad_display = cv2.resize(result, (700, 525))

    comparison = cv2.hconcat([
        real_display,
        cad_display
    ])

    cv2.imshow(name, comparison)

    cv2.waitKey(0)
    cv2.destroyAllWindows()