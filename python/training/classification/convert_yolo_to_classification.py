    #!/usr/bin/env python3
"""
Converts a YOLO-format object detection dataset (images/ + labels/ per split)
into a classification-style ImageFolder dataset (one folder per class),
by cropping out each bounding box into its own image file.

Source layout expected:
    data/fish/train/images/*.jpg
    data/fish/train/labels/*.txt   (class_id x_center y_center width height, normalized)
    data/fish/valid/images, valid/labels
    data/fish/test/images,  test/labels

Output layout produced:
    data/fish_cls/train/<ClassName>/*.jpg
    data/fish_cls/val/<ClassName>/*.jpg     (valid -> val rename)
    data/fish_cls/test/<ClassName>/*.jpg
    data/fish_cls/labels.txt                (alphabetized class names)

Usage:
    pip3 install pillow
    python3 convert_yolo_to_classification.py
"""

import os
import glob
from PIL import Image

SRC_ROOT = "data/fish"
DST_ROOT = "data/fish_cls"

# split name mapping: source dir name -> destination dir name
SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test",
}

CLASS_NAMES = [
    "AngelFish", "BlueTang", "ButterflyFish", "ClownFish", "GoldFish",
    "Gourami", "MorishIdol", "PlatyFish", "RibbonedSweetlips",
    "ThreeStripedDamselfish", "YellowCichlid", "YellowTang", "ZebraFish",
]

# optional padding around each crop, as a fraction of box size (helps give
# the classifier a bit of context instead of a razor-tight crop)
PAD_FRACTION = 0.10

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def find_image_for_label(images_dir, stem):
    for ext in IMG_EXTS:
        candidate = os.path.join(images_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None


def main():
    os.makedirs(DST_ROOT, exist_ok=True)

    total_crops = 0
    skipped_missing_image = 0
    skipped_bad_class = 0

    for src_split, dst_split in SPLIT_MAP.items():
        images_dir = os.path.join(SRC_ROOT, src_split, "images")
        labels_dir = os.path.join(SRC_ROOT, src_split, "labels")

        if not os.path.isdir(images_dir) or not os.path.isdir(labels_dir):
            print(f"[!] Skipping missing split: {src_split}")
            continue

        # pre-create class folders for this split
        for name in CLASS_NAMES:
            os.makedirs(os.path.join(DST_ROOT, dst_split, name), exist_ok=True)

        label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
        print(f"[{src_split} -> {dst_split}] {len(label_files)} label files")

        for label_path in label_files:
            if os.path.basename(label_path) == "labels.cache":
                continue

            stem = os.path.splitext(os.path.basename(label_path))[0]
            image_path = find_image_for_label(images_dir, stem)
            if image_path is None:
                skipped_missing_image += 1
                continue

            with open(label_path) as f:
                lines = [l.strip() for l in f if l.strip()]
            if not lines:
                continue

            try:
                img = Image.open(image_path).convert("RGB")
            except Exception as e:
                print(f"    [!] couldn't open {image_path}: {e}")
                continue

            img_w, img_h = img.size

            for i, line in enumerate(lines):
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                if class_id < 0 or class_id >= len(CLASS_NAMES):
                    skipped_bad_class += 1
                    continue
                class_name = CLASS_NAMES[class_id]

                xc, yc, bw, bh = map(float, parts[1:5])

                # normalized -> pixel box
                box_w = bw * img_w
                box_h = bh * img_h
                cx = xc * img_w
                cy = yc * img_h

                # add padding
                box_w *= (1 + PAD_FRACTION)
                box_h *= (1 + PAD_FRACTION)

                left = max(0, int(cx - box_w / 2))
                top = max(0, int(cy - box_h / 2))
                right = min(img_w, int(cx + box_w / 2))
                bottom = min(img_h, int(cy + box_h / 2))

                if right <= left or bottom <= top:
                    continue

                crop = img.crop((left, top, right, bottom))

                out_name = f"{stem}_{i}.jpg"
                out_path = os.path.join(DST_ROOT, dst_split, class_name, out_name)
                crop.save(out_path, "JPEG", quality=95)
                total_crops += 1

    # write labels.txt, alphabetized (matches how ImageFolder assigns indices)
    labels_path = os.path.join(DST_ROOT, "labels.txt")
    with open(labels_path, "w") as f:
        for name in sorted(CLASS_NAMES):
            f.write(name + "\n")

    print(f"\nDone. Wrote {total_crops} crops to {DST_ROOT}/")
    print(f"labels.txt written to {labels_path}")
    if skipped_missing_image:
        print(f"[!] {skipped_missing_image} label files had no matching image (skipped)")
    if skipped_bad_class:
        print(f"[!] {skipped_bad_class} boxes had out-of-range class IDs (skipped)")

    print("\nPer-class crop counts:")
    for dst_split in set(SPLIT_MAP.values()):
        print(f"  [{dst_split}]")
        for name in sorted(CLASS_NAMES):
            folder = os.path.join(DST_ROOT, dst_split, name)
            if os.path.isdir(folder):
                count = len(os.listdir(folder))
                print(f"    {name}: {count}")


if __name__ == "__main__":
    main()