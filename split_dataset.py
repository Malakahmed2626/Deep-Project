import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

base_dir = r"D:\skin_project"
input_csv = os.path.join(base_dir, "final_dataset.csv")
split_dir = os.path.join(base_dir, "dataset_split")
split_csv = os.path.join(base_dir, "final_dataset_split.csv")

df = pd.read_csv(input_csv)

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["class_name"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["class_name"],
    random_state=42
)

train_df = train_df.copy()
val_df = val_df.copy()
test_df = test_df.copy()

train_df["split"] = "train"
val_df["split"] = "val"
test_df["split"] = "test"

all_splits = pd.concat([train_df, val_df, test_df], ignore_index=True)

if os.path.exists(split_dir):
    shutil.rmtree(split_dir)

print("Splitting dataset into train, val, and test folders...")
updated_paths = []

for _, row in all_splits.iterrows():
    s = row["split"]
    c = row["class_name"]
    img_id = row["image_id"]
    src = row["file_path"]

    out_folder = os.path.join(split_dir, s, c)
    os.makedirs(out_folder, exist_ok=True)

    dst = os.path.join(out_folder, img_id)
    shutil.copy2(src, dst)
    updated_paths.append(dst)

all_splits["split_file_path"] = updated_paths
all_splits.to_csv(split_csv, index=False)

summary = pd.crosstab(all_splits["class_name"], all_splits["split"])[["train", "val", "test"]]
summary["total"] = summary.sum(axis=1)
print("\nSplit Summary:")
print(summary)
print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")


