import os
import shutil
import pandas as pd
from PIL import Image
import imagehash

base_dir = r"D:\skin_project"
output_dir = os.path.join(base_dir, "final_dataset")
csv_output = os.path.join(base_dir, "final_dataset.csv")

archive_dir = os.path.join(base_dir, "archive")
skindisnet_dir = os.path.join(base_dir, "SkinDisNet_2")
fitz_dir = os.path.join(base_dir, "Fitzpatrick_Images")
fitz_csv = os.path.join(base_dir, "fitzpatrick_clean.csv")
normal_data_dir = os.path.join(base_dir, "archive (1)")

max_per_class = 1400
valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
skip_words = ('aug_', '-copy', 'copy_', '_aug')

if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir, exist_ok=True)

def check_image_name(filename):
    name = filename.lower()
    if not name.endswith(valid_exts):
        return False
    for word in skip_words:
        if word in name:
            return False
    return True

def get_phash(image_path):
    try:
        with Image.open(image_path) as img:
            return str(imagehash.phash(img.convert("RGB")))
    except Exception:
        return None

def get_files(folder_path, filter_words=None):
    files_list = []
    if not os.path.exists(folder_path):
        return files_list
    for root, _, files in os.walk(folder_path):
        for f in files:
            if not check_image_name(f):
                continue
            if filter_words:
                if not any(w in f.lower() for w in filter_words):
                    continue
            files_list.append(os.path.join(root, f))
    return files_list

data_sources = {
    "eczema": [],
    "fungal_infection": [],
    "normal_skin": [],
    "seborrheic_keratoses": [],
    "melanoma": [],
    "actinic_keratosis": [],
    "viral_infections": [],
    "nail_fungus": [],
    "psoriasis": [],
    "scabies": []
}

for split in ["train", "test"]:
    split_path = os.path.join(archive_dir, split)
    data_sources["eczema"] += get_files(os.path.join(split_path, "Eczema Photos"))
    data_sources["eczema"] += get_files(os.path.join(split_path, "Atopic Dermatitis Photos"))
    data_sources["fungal_infection"] += get_files(os.path.join(split_path, "Tinea Ringworm Candidiasis and other Fungal Infections"))
    data_sources["seborrheic_keratoses"] += get_files(os.path.join(split_path, "Seborrheic Keratoses and other Benign Tumors"))
    data_sources["melanoma"] += get_files(os.path.join(split_path, "Melanoma Skin Cancer Nevi and Moles"))
    data_sources["actinic_keratosis"] += get_files(os.path.join(split_path, "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions"))
    data_sources["viral_infections"] += get_files(os.path.join(split_path, "Warts Molluscum and other Viral Infections"))
    data_sources["nail_fungus"] += get_files(os.path.join(split_path, "Nail Fungus and other Nail Disease"))
    data_sources["psoriasis"] += get_files(
        os.path.join(split_path, "Psoriasis pictures Lichen Planus and related diseases"),
        filter_words=["psoriasis"]
    )
    data_sources["scabies"] += get_files(
        os.path.join(split_path, "Scabies Lyme Disease and other Infestations and Bites"),
        filter_words=["scabies"]
    )

sd_pre = os.path.join(skindisnet_dir, "Preprocessed")
data_sources["eczema"] += get_files(os.path.join(sd_pre, "Eczema (EC)"))
data_sources["eczema"] += get_files(os.path.join(sd_pre, "Atopic Dermatitis (AD)"))
data_sources["fungal_infection"] += get_files(os.path.join(sd_pre, "Tinea Corporis (TC)"))
data_sources["scabies"] += get_files(os.path.join(sd_pre, "Scabies (SC)"))

for root, dirs, _ in os.walk(normal_data_dir):
    for d in dirs:
        if d.lower() == "normal":
            data_sources["normal_skin"] += get_files(os.path.join(root, d))
        elif d.lower() == "melanoma":
            data_sources["melanoma"] += get_files(os.path.join(root, d))

if os.path.exists(fitz_csv) and os.path.exists(fitz_dir):
    df_fitz = pd.read_csv(fitz_csv)
    label_col = 'label' if 'label' in df_fitz.columns else df_fitz.columns[-1]
    id_col = df_fitz.columns[0]
    fitz_map = {os.path.splitext(f)[0]: os.path.join(fitz_dir, f) for f in os.listdir(fitz_dir)}
    
    for _, row in df_fitz.iterrows():
        lbl = str(row[label_col]).strip().lower()
        img_id = str(row[id_col]).strip()
        if lbl in data_sources and img_id in fitz_map:
            data_sources[lbl].append(fitz_map[img_id])

print("Cleaning and deduplicating images...")
hashes = set()
rows = []
dup_count = 0
bad_count = 0

for cls_name, paths in data_sources.items():
    cls_folder = os.path.join(output_dir, cls_name)
    os.makedirs(cls_folder, exist_ok=True)
    
    count = 0
    for src in paths:
        if count >= max_per_class:
            break
            
        h = get_phash(src)
        if h is None:
            bad_count += 1
            continue
            
        if h in hashes:
            dup_count += 1
            continue
            
        hashes.add(h)
        count += 1
        
        ext = os.path.splitext(src)[1].lower()
        new_name = f"{cls_name}_{count:04d}{ext}"
        dst = os.path.join(cls_folder, new_name)
        shutil.copy2(src, dst)
        
        rows.append({
            "image_id": new_name,
            "class_name": cls_name,
            "file_path": dst,
            "phash": h
        })
        
    print(f"{cls_name}: {count} images")

df_out = pd.DataFrame(rows)
df_out.to_csv(csv_output, index=False)

print(f"\nTotal saved: {len(df_out)}")
print(f"Duplicates removed: {dup_count}")
print(f"Corrupted skipped: {bad_count}")