# 정상작동

import numpy as np
from PIL import Image
import requests
from transformers import AutoImageProcessor, Dinov2Model
import torch
from utils import download_image

# Load DINOv2 model
processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = Dinov2Model.from_pretrained("facebook/dinov2-base")
model.eval()

def extract_vector(pil_img: Image.Image) -> np.ndarray:
    inputs = processor(images=pil_img, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    vec = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()  # CLS token
    return vec

def extract_vectors_from_urls(urls):
    vectors = []
    for url in urls:
        img = download_image(url)
        if img:
            vec = extract_vector(img)
            vectors.append(vec)

    if not vectors:
        raise ValueError("No valid vectors extracted.")

    vectors = np.array(vectors)  # Shape: (N, D)

    # Compute pairwise cosine similarities (NxN)
    normed = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    sim_matrix = normed @ normed.T  # Shape: (N, N)

    # 평균 유사도를 attention weight로 사용
    attention_scores = np.mean(sim_matrix, axis=1)
    attention_weights = attention_scores / np.sum(attention_scores)  # Normalize

    # Weighted sum
    weighted_vector = np.sum(vectors * attention_weights[:, np.newaxis], axis=0)

    return vectors, weighted_vector

# 테스트용
if __name__ == "__main__":
    urls = ["https://image.artbox.co.kr/upload/C00001/goods/800_800/931/230802004173931.jpg?s=/goods/org/931/230802004173931.jpg"]
    print(extract_vectors_from_urls(urls))