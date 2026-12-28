import os
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter

np.random.seed(42)

IMG_SIZE = 224
CLASSES = ["NORMAL", "PNEUMONIA", "COVID"]
TOTAL_IMAGES = 100

SPLITS = {
    "train": 0.7,
    "val": 0.15,
    "test": 0.15
}

OUT_ROOT = "data/raw/chest_xray"


def make_base_chest(size=IMG_SIZE):
    """Create a synthetic chest X-ray background."""

    img = np.random.normal(25, 4, (size, size)).clip(0, 255)

    yy, xx = np.mgrid[0:size, 0:size]

    cx = size / 2
    cy = size / 2 + 10

    left_lung = (
        ((xx - (cx - size * 0.22)) ** 2) / (size * 0.16) ** 2 +
        ((yy - cy) ** 2) / (size * 0.32) ** 2
    ) < 1

    right_lung = (
        ((xx - (cx + size * 0.22)) ** 2) / (size * 0.16) ** 2 +
        ((yy - cy) ** 2) / (size * 0.32) ** 2
    ) < 1

    img[left_lung] += np.random.normal(70, 6, img[left_lung].shape)
    img[right_lung] += np.random.normal(70, 6, img[right_lung].shape)

    # Draw faint ribs
    for i in range(6):
        rib_y = int(size * 0.25 + i * size * 0.08)
        img[rib_y:rib_y + 2, :] -= 8

    return img.clip(0, 255), (left_lung, right_lung)


def add_pneumonia_pattern(img, lungs):
    """Add localized pneumonia opacity."""

    left_lung, right_lung = lungs

    lung_mask = left_lung if np.random.rand() < 0.5 else right_lung

    ys, xs = np.where(lung_mask)

    idx = np.random.choice(len(ys))

    cy, cx = ys[idx], xs[idx]

    radius = np.random.randint(18, 35)

    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]

    blob = ((xx - cx) ** 2 + (yy - cy) ** 2) < radius ** 2

    blob &= lung_mask

    img[blob] += np.random.normal(60, 10, img[blob].shape)

    return img.clip(0, 255)


def add_covid_pattern(img, lungs):
    """Add diffuse COVID-like haze."""

    left_lung, right_lung = lungs

    both = left_lung | right_lung

    noise = np.random.normal(
        35,
        12,
        img.shape
    ).astype(np.float32)

    noise = gaussian_filter(noise, sigma=4)

    img[both] += noise[both] * 0.8

    return img.clip(0, 255)


def generate_image(label):

    base, lungs = make_base_chest()

    if label == "PNEUMONIA":
        base = add_pneumonia_pattern(base, lungs)

    elif label == "COVID":
        base = add_covid_pattern(base, lungs)

    img = Image.fromarray(base.astype(np.uint8), mode="L")

    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    return img.convert("RGB")


def main():

    per_class = TOTAL_IMAGES // len(CLASSES)

    counts = {c: per_class for c in CLASSES}

    counts[CLASSES[-1]] += TOTAL_IMAGES - per_class * len(CLASSES)

    for split in SPLITS:
        for cls in CLASSES:
            os.makedirs(
                os.path.join(OUT_ROOT, split, cls),
                exist_ok=True
            )

    total_written = 0

    for cls, n in counts.items():

        n_train = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["val"])
        n_test = n - n_train - n_val

        split_counts = {
            "train": n_train,
            "val": n_val,
            "test": n_test
        }

        img_id = 0

        for split, n_split in split_counts.items():

            for _ in range(n_split):

                img = generate_image(cls)

                filename = f"{cls.lower()}_{img_id:03d}.png"

                img.save(
                    os.path.join(
                        OUT_ROOT,
                        split,
                        cls,
                        filename
                    )
                )

                img_id += 1
                total_written += 1

        print(
            f"{cls}: total={n}, "
            f"train={n_train}, "
            f"val={n_val}, "
            f"test={n_test}"
        )

    print(f"\nTotal synthetic images written: {total_written}")
    print(f"Saved under: {OUT_ROOT}")


if __name__ == "__main__":
    main()