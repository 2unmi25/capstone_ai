from PIL import Image
import requests
from io import BytesIO
from typing import Optional

def download_image(url: str, timeout: int = 5) -> Optional[Image.Image]:
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content)).convert("RGB")
        return img
    except Exception as e:
        print(f"[download_image] Failed to fetch image from {url}: {e}")
        return None
