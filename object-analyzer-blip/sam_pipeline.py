# sam_pipeline.py

import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from io import BytesIO
import requests
import time

# ========== 모델 로딩 ==========
device = "cuda" if torch.cuda.is_available() else "cpu"
sam_checkpoint = "segment-anything/sam_vit_l_0b3195.pth"
model_type = "vit_l"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint).to(device)
generator = SamAutomaticMaskGenerator(sam)

# ========== 유틸 함수 ==========
def get_center_of_mass(mask):
    y, x = np.where(mask)
    if len(y) == 0:
        return (0, 0)
    return (np.mean(x), np.mean(y))

def is_background_mask(mask, image_shape, area_threshold=0.7, edge_touch=True):
    h, w = image_shape[:2]
    total_area = h * w
    mask_area = np.sum(mask)

    if mask_area / total_area > area_threshold:
        return True

    if edge_touch:
        top = np.any(mask[0, :])
        bottom = np.any(mask[-1, :])
        left = np.any(mask[:, 0])
        right = np.any(mask[:, -1])
        if top or bottom or left or right:
            return True

    return False

def score_mask(mask, image_shape, area_weight=1.0, center_weight=1.0):
    h, w = image_shape[:2]
    image_center = (w / 2, h / 2)
    area = np.sum(mask)

    cx, cy = get_center_of_mass(mask)
    center_dist = np.sqrt((cx - image_center[0])**2 + (cy - image_center[1])**2)
    center_score = 1 / (center_dist + 1e-6)

    return area_weight * area + center_weight * center_score

def select_best_object_mask_from_auto(masks, image_shape):
    valid_masks = [m["segmentation"] for m in masks if not is_background_mask(m["segmentation"], image_shape)]
    if not valid_masks:
        print("유효한 마스크 없음")
        return None
    scores = [score_mask(m, image_shape) for m in valid_masks]
    best_idx = np.argmax(scores)
    return valid_masks[best_idx]

# ========== 파이프라인 실행 ==========
def run_pipeline_from_url(image_url: str, show_image: bool = True):
    print(f"[INFO] 이미지 불러오는 중: {image_url}")
    response = requests.get(image_url)
    pil_image = Image.open(BytesIO(response.content)).convert("RGB")
    np_image = np.array(pil_image)

    start_time = time.time()
    masks = generator.generate(np_image)
    print(f"[INFO] 전체 마스크 수: {len(masks)}")

    best_mask = select_best_object_mask_from_auto(masks, np_image.shape)
    elapsed = time.time() - start_time
    print(f"⏱️ 전체 파이프라인 소요 시간: {elapsed:.2f}초")

    if best_mask is not None:
        masked_image = np_image.copy()
        masked_image[~best_mask] = 0
        if show_image:
            plt.imshow(masked_image)
            plt.title("Best Mask of Object")
            plt.axis("off")
            plt.show()
        return masked_image
    else:
        print("⚠️ 유효한 마스크를 찾지 못했습니다.")
        return None


if __name__ == "__main__":
    url = "https://cafe24.poxo.com/ec01/theninemall/aTohBGrn9Loen/ATLMSSDa19TYtqDoJlxGpDd4ctnX+wHagy9XERpkORaxbV5kFTnSa4QE1GmsszIX6vsZ4Vhg==/_/web/product/big/202401/d568381e91ef389b823b6dbb1affd892.jpg"
    run_pipeline_from_url(url)
