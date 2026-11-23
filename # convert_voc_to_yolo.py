# convert_voc_to_yolo.py
import os, xml.etree.ElementTree as ET, random, shutil
from pathlib import Path

# keep only these six
EXDARK_CLASSES = ['People','Car','Motorbike','Bus','Truck','Bicycle']

def convert_annotation(xml_path, img_w, img_h):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    for obj in root.findall('object'):
        cls = obj.find('name').text
        if cls not in EXDARK_CLASSES:
            continue
        cls_id = EXDARK_CLASSES.index(cls)
        box = obj.find('bndbox')
        xmin = int(box.find('xmin').text)
        ymin = int(box.find('ymin').text)
        xmax = int(box.find('xmax').text)
        ymax = int(box.find('ymax').text)
        # convert to YOLO normalized xywh
        x_c = (xmin + xmax) / 2.0 / img_w
        y_c = (ymin + ymax) / 2.0 / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        boxes.append((cls_id, x_c, y_c, w, h))
    return boxes

def run(voc_ann_dir, img_dir, out_dir, seed=42):
    random.seed(seed)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.png'))]
    random.shuffle(images)
    n = len(images)
    n_train, n_val = int(n*0.8), int(n*0.1)
    splits = {'train': images[:n_train], 'val': images[n_train:n_train+n_val], 'test': images[n_train+n_val:]}
    for split, files in splits.items():
        (Path(out_dir)/split/'images').mkdir(parents=True, exist_ok=True)
        (Path(out_dir)/split/'labels').mkdir(parents=True, exist_ok=True)
        for fname in files:
            xml = Path(voc_ann_dir)/Path(fname).with_suffix('.xml')
            if not xml.exists():
                continue
            tree = ET.parse(xml); root = tree.getroot()
            w, h = int(root.find('size/width').text), int(root.find('size/height').text)
            boxes = convert_annotation(xml, w, h)
            if not boxes:
                continue
            shutil.copy(Path(img_dir)/fname, Path(out_dir)/split/'images'/fname)
            with open(Path(out_dir)/split/'labels'/Path(fname).stem+'.txt','w') as f:
                for b in boxes:
                    f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

    import yaml
    yaml.dump({
        'path': out_dir,
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': len(EXDARK_CLASSES),
        'names': EXDARK_CLASSES
    }, open(Path(out_dir)/'data.yaml','w'))

if __name__ == "__main__":
    run('./ExDark/Annotations', './ExDark/images', './exdark_yolo')
    print("✅ Dataset converted. Check ./exdark_yolo/data.yaml")
