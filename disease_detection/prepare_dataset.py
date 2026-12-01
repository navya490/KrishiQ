from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent

SOURCE = PROJECT_DIR / "dataset" / "tomato"
DESTINATION = PROJECT_DIR / "dataset" / "tomato_split"

classes = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight"
]

if DESTINATION.exists():
    print("Dataset split already exists.")
    print("Delete the tomato_split folder before recreating it.")
    raise SystemExit

for class_name in classes:
    images = list((SOURCE / class_name).rglob("*"))
    images = [
        image for image in images
        if image.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    train_images, val_images = train_test_split(
        images,
        test_size=0.2,
        random_state=42
    )

    for split, files in [
        ("train", train_images),
        ("validation", val_images)
    ]:

        target = DESTINATION / split / class_name
        target.mkdir(parents=True, exist_ok=True)

        for image in files:
            shutil.copy2(image, target / image.name)

    print(
        f"{class_name}: "
        f"{len(train_images)} training, "
        f"{len(val_images)} validation"
    )

print("\nDataset preparation completed!")