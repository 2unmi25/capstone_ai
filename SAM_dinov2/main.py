import os
import pickle
import torch
import numpy as np
import requests
import uuid
from io import BytesIO
from PIL import Image
import cv2
import torch.nn.functional as F
from torchvision import transforms
from dinov2.models.vision_transformer import vit_large
from segment_anything import sam_model_registry, SamPredictor

# =============================
# 모델 및 장치 설정
# =============================
device = (
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

dino_model = vit_large()
dino_model.eval().to(device)

sam_checkpoint = "../segment-anything/sam_vit_l_0b3195.pth"
sam = sam_model_registry["vit_l"](checkpoint=sam_checkpoint).to(device)
predictor = SamPredictor(sam)

# =============================
# 유틸 함수들
# =============================
def load_image_from_url(url):
    response = requests.get(url)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("image/"):
        raise ValueError(f"❌ URL이 이미지가 아닙니다: {content_type}")
    return Image.open(BytesIO(response.content)).convert("RGB")

def load_or_initialize_pickle(pkl_path):
    if not os.path.exists(pkl_path) or os.path.getsize(pkl_path) == 0:
        return []
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except (EOFError, pickle.UnpicklingError):
        print("⚠️ 경고: pickle 파일이 비어 있거나 손상됨. 새로 시작합니다.")
        return []

def save_feature_incrementally(pkl_path, feature, category, img_url):
    entry = {
        "id": str(uuid.uuid4()),     # 고유 ID 추가
        "vector": feature,
        "image_url": img_url,
        "category": category
    }
    data = load_or_initialize_pickle(pkl_path)
    data.append(entry)
    with open(pkl_path, "wb") as f:
        pickle.dump(data, f)

def extract_feature_with_sam(img_url):
    image_pil = load_image_from_url(img_url)
    image_rgb = np.array(image_pil)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # DINOv2 전처리
    transform = transforms.Compose([
        transforms.Resize((336, 336)),
        transforms.ToTensor(),
    ])
    image_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = dino_model.forward_features(image_tensor)
        patch_tokens = feat["x_norm_patchtokens"]
        patch_map = patch_tokens[0].reshape(14, 14, -1)

    # SAM 예측
    predictor.set_image(image_rgb)
    h, w, _ = image_rgb.shape
    input_point = np.array([[w // 2, h // 2]])
    input_label = np.array([1])

    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True,
    )
    mask = masks[0]

    # 마스크 → 14x14로 다운샘플링
    mask_tensor = torch.tensor(mask).float().unsqueeze(0).unsqueeze(0).to(device)
    mask_down = F.interpolate(mask_tensor, size=(14, 14), mode="bilinear", align_corners=False).squeeze()

    selected = mask_down > 0.5
    selected_features = patch_map[selected]
    if selected_features.shape[0] == 0:
        print("❌ 마스크가 비어있습니다.")
        return None

    object_feature = selected_features.mean(dim=0)
    return object_feature.cpu().numpy()

# =============================
# 여러 이미지 처리
# =============================
def process_multiple_images(url_category_list, pkl_path="object_features.pkl"):
    for i, (url, category) in enumerate(url_category_list):
        print(f"\n[{i+1}/{len(url_category_list)}] {category} - {url}")
        try:
            feature = extract_feature_with_sam(url)
            if feature is not None:
                save_feature_incrementally(pkl_path, feature, category, url)
                print("✅ 저장 완료")
            else:
                print("⚠️ 특징 추출 실패 (마스크 없음)")
        except Exception as e:
            print(f"❌ 오류 발생: {e}")

# =============================
# 사용 예시
# =============================
if __name__ == "__main__":
    url_category_list = [
        ("https://plus.unsplash.com/premium_photo-1666277012916-1c1c7bc88122?w=1600&auto=format&fit=crop&q=60", "가방"),
        ("https://images.unsplash.com/photo-1591280063444-d3c514eb6e13?fm=jpg&q=60&w=3000", "자전거"),
        ("https://plus.unsplash.com/premium_photo-1726118797535-b62b658ed887?w=1600&auto=format&fit=crop&q=60", "사람"),
    ]

    process_multiple_images(url_category_list)
