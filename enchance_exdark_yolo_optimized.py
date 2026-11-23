#!/usr/bin/env python3
"""Optimized Zero-DCE batch enhancer (memory-safe, resumable, class-filtered)
- Processes images one-by-one (low peak RAM)
- Uses official Zero-DCE model from Zero-DCE_code
- Copies labels alongside enhanced images
- Skips files already processed (resume support)
- Includes basic progress prints and simple ETA estimate

Usage (from /home/yoka/Object_detection):
    source yolo-env/bin/activate
    python3 enhance_exdark_yolo_optimized.py --input ExDarkYOLO --output ExDarkYOLO_Enhanced \
        --checkpoint Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth --classes Bicycle Bus Car Motorbike People

By default, it processes train/val/test and only the provided classes.
"""
import os
import sys
import time
import argparse
import shutil
import gc
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms

# Add Zero-DCE code folder to path (folder name contains dash)
sys.path.append("Zero-DCE/Zero-DCE_code")
try:
    from model import enhance_net_nopool
except Exception as e:
    raise ImportError("Could not import Zero-DCE model. Ensure Zero-DCE/Zero-DCE_code is present.") from e

# -----------------------------
# Helpers
# -----------------------------
def load_model(checkpoint_path, device):
    model = enhance_net_nopool().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    # try common keys
    try:
        model.load_state_dict(ckpt)
    except RuntimeError:
        # some checkpoints may wrap state_dict
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            sd = ckpt['state_dict']
        else:
            sd = {k.replace('module.', ''): v for k, v in ckpt.items()}
        model.load_state_dict(sd, strict=False)
    model.eval()
    return model

def enhance_image_pil(model, pil_img, device):
    # single-image inference in memory-safe fashion
    to_tensor = transforms.ToTensor()
    to_pil = transforms.ToPILImage()
    t = to_tensor(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        _, out, _ = model(t)  # official model returns (enhance_image_1, enhance_image, r)
    out = out.squeeze(0).cpu().clamp(0,1)
    pil = to_pil(out)
    # cleanup
    del t, out
    gc.collect()
    return pil

def process_split(model, device, in_root, out_root, split, classes, resume=True):
    in_root = Path(in_root)
    out_root = Path(out_root)
    img_dir = in_root / "images" / split
    label_dir = in_root / "labels" / split
    out_img_dir = out_root / "images" / split
    out_lbl_dir = out_root / "labels" / split
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # collect list of (class, filepath) pairs to process
    tasks = []
    for cls in classes:
        candidate_dir = img_dir / cls
        if candidate_dir.exists():
            for p in sorted(candidate_dir.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    tasks.append((cls, p))
        else:
            # fallback: scan images folder and pick images whose label file exists and contains class name
            for p in sorted(img_dir.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    for cls_check in classes:
                        possible_label = Path(in_root) / "labels" / cls_check / (p.name + ".txt")
                        if possible_label.exists():
                            try:
                                with open(possible_label, "r") as f:
                                    lines = f.read().strip().splitlines()
                                if len(lines) > 1:
                                    first_bbox = lines[1].strip().split()
                                    if first_bbox and first_bbox[0] == cls_check:
                                        tasks.append((cls_check, p))
                                        break
                            except Exception:
                                continue
    if len(tasks) == 0:
        print(f"No images found for split={split} and classes={classes}. Skipping.")
        return 0

    total = len(tasks)
    start = time.time()
    processed = 0
    for idx, (cls, img_path) in enumerate(tasks, start=1):
        out_img_path = out_img_dir / img_path.name
        out_label_path = out_lbl_dir / (img_path.stem + ".txt")

        if out_img_path.exists() and resume:
            processed += 1
            if idx % 100 == 0 or idx == total:
                elapsed = time.time() - start
                print(f"[{split}] {idx}/{total} processed; elapsed {int(elapsed)}s; processed {processed}")
            continue

        try:
            pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Failed to open {img_path}: {e}")
            continue

        # enhance
        enhanced = enhance_image_pil(model, pil, device)
        enhanced.save(out_img_path, quality=95)

        # copy label: try different label locations
        label_src = Path(in_root) / "labels" / cls / (img_path.name + ".txt")
        if not label_src.exists():
            label_src = Path(in_root) / "labels" / cls / (img_path.stem + ".txt")
        if not label_src.exists():
            possible = Path(in_root) / "labels" / split / (img_path.stem + ".txt")
            if possible.exists():
                label_src = possible
        if label_src.exists():
            try:
                shutil.copy(label_src, out_label_path)
            except Exception:
                pass

        # free memory aggressively
        del pil, enhanced
        gc.collect()

        processed += 1
        if idx % 50 == 0 or idx == total:
            elapsed = time.time() - start
            avg = elapsed / processed if processed else 0.001
            eta = avg * (total - idx)
            print(f"[{split}] {idx}/{total} processed; elapsed {int(elapsed)}s; ETA {int(eta)}s")

    return processed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="ExDarkYOLO", help="Original YOLO dataset root (images/ labels/).")
    parser.add_argument("--output", default="ExDarkYOLO_Enhanced", help="Enhanced dataset root to create.")
    parser.add_argument("--checkpoint", default="Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth", help="Zero-DCE checkpoint path.")
    parser.add_argument("--device", default="cpu", help="Device: cpu or cuda (if available).")
    parser.add_argument("--classes", nargs="+", default=["Bicycle","Bus","Car","Motorbike","People"], help="List of classes to enhance.")
    parser.add_argument("--splits", nargs="+", default=["train","val","test"], help="Dataset splits to process.")
    parser.add_argument("--no-resume", action="store_true", help="Do not try to resume; overwrite output files.")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print("Device:", device)
    print("Checkpoint:", args.checkpoint)

    # load model
    model = load_model(args.checkpoint, device)
    print("Model loaded. Starting enhancement.")

    total_done = 0
    for split in args.splits:
        done = process_split(model, device, args.input, args.output, split, args.classes, resume=not args.no_resume)
        total_done += done

    print("All done. Enhanced images saved to:", args.output)
    print(f"Total processed images: {total_done}")

if __name__ == "__main__":
    main()

