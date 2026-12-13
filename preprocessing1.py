import os
import json
import shutil
from PIL import Image
from torch.utils.data import Dataset

base_dir = os.path.dirname(os.path.abspath(__file__))
split_dir = os.path.join(base_dir, "dataset_split")      
out_dir = os.path.join(base_dir, "dataset_resized")     
valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
SIZE = (224, 224)

# ----------------check that all images can be read -----------
def check_images():
    total = 0
    bad_files = []
    for split in ["train", "val", "test"]:
        split_path = os.path.join(split_dir, split)
        for cls in os.listdir(split_path):
            cls_path = os.path.join(split_path, cls)
            for f in os.listdir(cls_path):
                if not f.lower().endswith(valid_exts):
                    continue
                total += 1
                path = os.path.join(cls_path, f)
                try:
                    with Image.open(path) as img:
                        img.verify()
                except Exception:
                    bad_files.append(path)

    print("Total images:", total, "| Corrupted:", len(bad_files))
    for p in bad_files:
        print("  Corrupted:", p)


# --------------- RGB,Resize ----------------
def resize_images():
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    count = 0
    failed = []
    for split in ["train", "val", "test"]:
        for cls in os.listdir(os.path.join(split_dir, split)):
            src_folder = os.path.join(split_dir, split, cls)
            dst_folder = os.path.join(out_dir, split, cls)
            os.makedirs(dst_folder, exist_ok=True)

            for f in os.listdir(src_folder):
                if not f.lower().endswith(valid_exts):
                    continue
                try:
                    img = Image.open(os.path.join(src_folder, f)).convert("RGB")
                    img = img.resize(SIZE, Image.BILINEAR)
                    name = os.path.splitext(f)[0] + ".jpg"
                    img.save(os.path.join(dst_folder, name), quality=95)
                    count += 1
                    if count % 500 == 0:
                        print("Progress:", count)
                except Exception as e:
                    failed.append((os.path.join(src_folder, f), str(e)))

    print("Done. Images saved:", count)
    print("Failed:", len(failed))
    for p, e in failed:
        print(" ", p, e)


# -----------label encoding --------------
def make_label_mapping():
    train_dir = os.path.join(out_dir, "train")
    classes = sorted(os.listdir(train_dir))
    label_mapping = {name: i for i, name in enumerate(classes)}

    with open(os.path.join(base_dir, "label_mapping.json"), "w") as f:
        json.dump(label_mapping, f, indent=2)

    print("Number of classes:", len(classes))
    for name, i in label_mapping.items():
        print(i, "=", name)


# ----------class weights for train only ----------
def make_class_weights():
    train_dir = os.path.join(out_dir, "train")

    with open(os.path.join(base_dir, "label_mapping.json")) as f:
        label_mapping = json.load(f)

    train_counts = {}
    for cls in label_mapping:
        train_counts[cls] = len(os.listdir(os.path.join(train_dir, cls)))

    total = sum(train_counts.values())
    n_classes = len(label_mapping)

    weights = {}
    for cls, n in train_counts.items():
        weights[cls] = round(total / (n_classes * n), 4)

    with open(os.path.join(base_dir, "class_weights.json"), "w") as f:
        json.dump(weights, f, indent=2)

    print("Train total:", total)
    for cls in label_mapping:
        print(label_mapping[cls], cls, "| images:", train_counts[cls], "| weight:", weights[cls])


# ----------- Dataset ----------------
class SkinDataset(Dataset):
    def __init__(self, split, transform=None):
        self.transform = transform
        self.samples = []   # each item: (image path, label number)

        with open(os.path.join(base_dir, "label_mapping.json")) as f:
            self.label_mapping = json.load(f)

        split_path = os.path.join(base_dir, "dataset_resized", split)

        for cls_name, label in self.label_mapping.items():
            cls_dir = os.path.join(split_path, cls_name)
            for fname in sorted(os.listdir(cls_dir)):
                self.samples.append((os.path.join(cls_dir, fname), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


if __name__ == "__main__":
    RUN_CHECK = False
    RUN_RESIZE = False
    RUN_LABELS = True
    RUN_WEIGHTS = True
    RUN_TEST_DATASET = True

    if RUN_CHECK:
        check_images()
    if RUN_RESIZE:
        resize_images()
    if RUN_LABELS:
        make_label_mapping()
    if RUN_WEIGHTS:
        make_class_weights()

    if RUN_TEST_DATASET:
        for s in ["train", "val", "test"]:
            print(s, "->", len(SkinDataset(s)), "images")
        img, label = SkinDataset("train")[0]
        print("First train image size:", img.size, "| label:", label)