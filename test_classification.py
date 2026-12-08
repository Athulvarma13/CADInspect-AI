from collections import Counter

from src.preprocessing import load_dataset
from src.mask_extraction import extract_parts
from src.direct_detection import detect_direct_components

real, cad, mask, parts = load_dataset(
    "dataset/TestCase2"
)

components = extract_parts(mask, parts)

results = detect_direct_components(
    real, cad, components
)

print("\n--- COMPONENT CLASSIFICATION ---\n")

for result in results:

    print(
        f"ID: {result['stencil']} | "
        f"Name: {result['name']} | "
        f"Score: {result['score']} | "
        f"Status: {result['status']}"
    )

summary = Counter(
    result["status"] for result in results
)

print("\n--- INSPECTION SUMMARY ---\n")

for status, count in summary.items():
    print(f"{status}: {count}")

print("\nTotal components:", len(results))