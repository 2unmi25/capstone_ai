import os
import pandas as pd
import requests
from PIL import Image
from io import BytesIO

df = pd.read_csv("processed_file1.csv")
save_dir = "images"
os.makedirs(save_dir, exist_ok=True)

def download_image(url, idx):
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            img = Image.open(BytesIO(response.content)).convert("RGB")
            path = os.path.join(save_dir, f"img_{idx}.jpg")
            img.save(path)
            return path
    except:
        return None

df["local_path"] = df.apply(lambda row: download_image(row["image_url"], row.name), axis=1)
df = df.dropna(subset=["local_path"])  # remove failed downloads
df.to_csv("dataset_with_paths.csv", index=False)
