import os
from PIL import Image

INPUT_DIR = "ExDarkYOLO"
OUTPUT_DIR = "ExDarkYOLO_resized"
TARGET_SIZE = (640, 640)

splits = ["train", "val", "test"]

for split in splits:
    input_img_dir = os.path.join(INPUT_DIR, "images", split)
    input_lbl_dir = os.path.join(INPUT_DIR, "labels", split)

    output_img_dir = os.path.join(OUTPUT_DIR, "images", split)
    output_lbl_dir = os.path.join(OUTPUT_DIR, "labels", split)

    os.makedirs(output_img_dir, exist_ok=True)
    os.makedirs(output_lbl_dir, exist_ok=True)

    print(f"\nResizing {split} images...")

    for img_name in os.listdir(input_img_dir):
        if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        input_img_path = os.path.join(input_img_dir, img_name)
        output_img_path = os.path.join(output_img_dir, img_name)

        # resize
        img = Image.open(input_img_path).convert("RGB")
        img = img.resize(TARGET_SIZE, Image.BILINEAR)
        img.save(output_img_path)

    # Copy labels 1:1 (labels do not need changes)
    for lbl_name in os.listdir(input_lbl_dir):
        src = os.path.join(input_lbl_dir, lbl_name)
        dst = os.path.join(output_lbl_dir, lbl_name)
        with open(src, "r") as f_src:
            with open(dst, "w") as f_dst:
                f_dst.write(f_src.read())

print("\nDONE! Resized dataset saved to:", OUTPUT_DIR)
