# zero_dce_batch.py
# Batch enhance dataset folders (train/val/test) using ZeroDCE model.

import os
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
from zero_dce_model import ZeroDCE, load_weights
from tqdm import tqdm

# Adjustable parameters
WORKSPACE = Path.home() / "Object_detection"   # change if your workspace is different
INPUT_ROOT = WORKSPACE / "ExDarkYOLO"          # original YOLO dataset images/labels structure
OUTPUT_ROOT = WORKSPACE / "ExDarkYOLO_DCE"     # enhanced dataset output
WEIGHTS_PATH = WORKSPACE / "zero_dce.pth"      # put downloaded weights here
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1   # process one image at a time (memory-safe)
IMG_MAX_SIDE = 1280   # optional: max resize - keeping original size is preferred

to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()

def enhance_image_pil(img_pil, model, device):
    # img_pil: PIL.Image RGB
    img_t = to_tensor(img_pil).unsqueeze(0).to(device)  # [1,3,H,W], range 0..1
    with torch.no_grad():
        out = model(img_t)
    out = out.squeeze(0).cpu().clamp(0,1)
    return to_pil(out)

def enhance_folder(in_folder: Path, out_folder: Path, model, device):
    out_folder.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in in_folder.iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")])
    for p in tqdm(files, desc=f"Enhancing {in_folder.name}", unit="img"):
        try:
            im = Image.open(p).convert("RGB")
        except Exception as e:
            print("skip file:", p, "err:", e)
            continue
        enhanced = enhance_image_pil(im, model, device)
        enhanced.save(out_folder / p.name, quality=95)

def enhance_dataset(input_root: Path, output_root: Path, model, device):
    # expected input_root/images/{train,val,test}
    for split in ("train","val","test"):
        in_dir = input_root / "images" / split
        out_dir = output_root / "images" / split
        if not in_dir.exists():
            print(f"Warning: {in_dir} does not exist, skipping")
            continue
        # keep labels unchanged: copy labels directory
        out_label_dir = output_root / "labels" / split
        out_label_dir.mkdir(parents=True, exist_ok=True)
        # copy label files
        label_src = input_root / "labels" / split
        if label_src.exists():
            for lbl in label_src.iterdir():
                if lbl.suffix == ".txt":
                    target = out_label_dir / lbl.name
                    if not target.exists():
                        target.write_bytes(lbl.read_bytes())
        # process images
        out_dir.mkdir(parents=True, exist_ok=True)
        enhance_folder(in_dir, out_dir, model, device)

if __name__ == "__main__":
    print("Device:", DEVICE)
    # init model
    model = ZeroDCE().to(DEVICE)
    if WEIGHTS_PATH.exists():
        print("Loading weights from", WEIGHTS_PATH)
        load_weights(model, str(WEIGHTS_PATH), device=DEVICE)
    else:
        print("Warning: weights not found at", WEIGHTS_PATH, "- model is uninitialized (will run random weights).")
    model.eval()
    enhance_dataset(INPUT_ROOT, OUTPUT_ROOT, model, DEVICE)
    print("Done. Enhanced dataset saved to:", OUTPUT_ROOT)
