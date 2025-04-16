from PIL import Image
import torch
from lavis.models import load_model_and_preprocess
from yolov8_pipeline import run_main_object_detection

# 장치 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 모델 및 전처리기 로드
model, vis_processors, _ = load_model_and_preprocess(
    name="blip2_opt", model_type="pretrain_opt2.7b", is_eval=True, device=device
)

# 영어 카테고리와 한글 대응 매핑
CATEGORIES_EN = [
    "Electronics", "Wallet", "Card", "Accessories", "Clothing",
    "Bag", "Book", "Tumbler", "Cosmetics", "Others"
]

CATEGORY_MAP = {
    "Electronics": "전자기기",
    "Wallet": "지갑",
    "Card": "카드",
    "Accessories": "악세서리",
    "Clothing": "의류",
    "Bag": "가방",
    "Book": "책",
    "Tumbler": "텀블러",
    "Cosmetics": "화장품",
    "Others": "기타"
}

def run_blip_pipeline(image: Image.Image) -> dict:
    """
    Use BLIP-2 to extract name, description, and category from a cropped object image.

    Args:
        image (PIL.Image.Image): Cropped object image

    Returns:
        dict: {"name": str, "description": str, "category": str}
    """
    # 이미지 전처리
    image_tensor = vis_processors["eval"](image).unsqueeze(0).to(device)

    # 물건 이름 생성
    name_prompt = "What is the name of this object?"
    name = model.generate({"image": image_tensor, "prompt": name_prompt})[0]

    # 설명 생성
    desc_prompt = "Briefly describe this object in a few words."
    description = model.generate({"image": image_tensor, "prompt": desc_prompt})[0]

    # 카테고리 분류
    category_prompt = (
        f"Which category does this object belong to? Choose one from the following: "
        f"{', '.join(CATEGORIES_EN)}."
    )
    category_pred = model.generate({"image": image_tensor, "prompt": category_prompt})[0]
    category = CATEGORY_MAP.get(category_pred, "기타")  # 예외 처리

    return {
        "name": name,
        "description": description,
        "category": category
    }


if __name__ == "__main__":
    url = "https://cafe24.poxo.com/ec01/theninemall/aTohBGrn9Loen/ATLMSSDa19TYtqDoJlxGpDd4ctnX+wHagy9XERpkORaxbV5kFTnSa4QE1GmsszIX6vsZ4Vhg==/_/web/product/big/202401/d568381e91ef389b823b6dbb1affd892.jpg"
    image=run_main_object_detection(url)
    run_blip_pipeline(image)
