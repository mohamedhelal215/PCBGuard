import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset path
DATASET_PATH = Path("Dataset/raw/PCBData")

# Defect classes
CLASSES = {
    1: "Open",
    2: "Short",
    3: "Mouse Bite",
    4: "Spur",
    5: "Copper",
    6: "Pin Hole"
}

# Find test images
test_images = sorted(DATASET_PATH.rglob("*_test.jpg"))

# Select first valid pair
for test_path in test_images:

    sample_id = test_path.stem.replace("_test", "")

    template_path = test_path.with_name(
        sample_id + "_temp.jpg"
    )

    annotation_path = None

    for file in DATASET_PATH.rglob(sample_id + ".txt"):
        annotation_path = file
        break

    if template_path.exists() and annotation_path:
        break

else:
    raise FileNotFoundError("No complete image pair found!")

# Read images
template = cv2.imread(str(template_path))
test = cv2.imread(str(test_path))

if template is None or test is None:
    raise ValueError("Cannot read images!")

# Read annotation
result = test.copy()

with open(annotation_path, "r") as file:

    for line in file:

        values = line.replace(",", " ").split()

        if len(values) != 5:
            continue

        x1, y1, x2, y2, class_id = map(int, values)

        label = CLASSES.get(class_id, "Unknown")

        # Draw bounding box
        cv2.rectangle(
            result,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2
        )

        # Draw defect name
        cv2.putText(
            result,
            label,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

# Convert BGR to RGB
template = cv2.cvtColor(template, cv2.COLOR_BGR2RGB)
test = cv2.cvtColor(test, cv2.COLOR_BGR2RGB)
result = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

# Display images
plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(template)
plt.title("Template Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(test)
plt.title("Test Image")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(result)
plt.title("Defect Annotations")
plt.axis("off")

plt.tight_layout()
plt.show()

print("Sample:", sample_id)
print("Template:", template_path)
print("Test:", test_path)
print("Annotation:", annotation_path)

print("\nVisualization completed successfully!")