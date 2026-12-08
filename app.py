import cv2
import pandas as pd

from pathlib import Path

from src.preprocessing import load_dataset
from src.mask_extraction import extract_parts
from src.detection import detect_components
from src.visualization import visualize_inspection


real, cad, mask, parts = load_dataset()

components = extract_parts(mask, parts)

Path("outputs").mkdir(exist_ok=True)


test_files = [
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png"
]


for filename in test_files:

    test_image = cv2.imread(
        f"dataset/{filename}"
    )

    if test_image is None:
        print(f"Unable to load {filename}")
        continue

    print(f"\n--- INSPECTING {filename} ---")

    results = detect_components(
        real,
        test_image,
        components
    )

    # Convert results into a dataframe
    df = pd.DataFrame(results)

    print(
        df[["stencil", "name", "score", "status"]]
        .to_string(index=False)
    )

    print("\n--- SUMMARY ---")
    print(df["status"].value_counts())

    # Highlight components on real image
    real_output = visualize_inspection(
        test_image,
        components,
        results
    )

    # Highlight components on CAD image
    cad_output = visualize_inspection(
        cad,
        components,
        results
    )

    test_name = Path(filename).stem

    # Save output images
    cv2.imwrite(
        f"outputs/{test_name}_real.png",
        real_output
    )

    cv2.imwrite(
        f"outputs/{test_name}_cad.png",
        cad_output
    )

    # Save inspection report
    df.to_csv(
        f"outputs/{test_name}_report.csv",
        index=False
    )

    # Resize images for display
    real_display = cv2.resize(
        real_output, (700, 525)
    )

    cad_display = cv2.resize(
        cad_output, (700, 525)
    )

    # Combine images side by side
    comparison = cv2.hconcat([
        real_display,
        cad_display
    ])

    cv2.imshow(
        f"Inspection - {filename}",
        comparison
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


print("\nAll inspections completed!")