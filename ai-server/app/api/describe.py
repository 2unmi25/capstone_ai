from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import requests
import io
from PIL import Image
import torch
from app.core.clip_model import load_model, load_word_dict, predict_top_n
from app.core.category_classifier import CATEGORY_TO_LABEL, LABEL_TO_CATEGORY

router = APIRouter()

model = preprocess = device = None
classifier_model = classifier_preprocess = classifier_device = None
word_dict = None

def set_model_context(models):
    global model, preprocess, device
    global classifier_model, classifier_preprocess, classifier_device
    global word_dict

    model = models["clip"]["model"]
    preprocess = models["clip"]["preprocess"]
    device = models["clip"]["device"]

    classifier_model = models["classifier"]["model"]
    classifier_preprocess = models["classifier"]["preprocess"]
    classifier_device = models["classifier"]["device"]

    word_dict = models["word_dict"]

class ImageRequest(BaseModel):
    image_urls: List[str]

class ImageDescription(BaseModel):
    name: str
    description: str
    category: str

from app.core.category_classifier import predict_category

@router.post("/describe-item", response_model=ImageDescription)
async def describe_image(request: ImageRequest):
    if not request.image_urls:
        raise HTTPException(status_code=400, detail="No image URLs provided")

    image_url = request.image_urls[0]

    try:
        response = requests.get(image_url)
        if response.status_code != 200:
            raise HTTPException(status_code=400, detail="Failed to download image")

        image_bytes = io.BytesIO(response.content)
        image = Image.open(image_bytes).convert("RGB")

        # 카테고리 예측 (전역에서 로드한 MLP 모델 사용)
        category, _ = predict_category(image, classifier_model, classifier_preprocess, classifier_device)

        if category not in word_dict:
            raise HTTPException(status_code=400, detail=f"Invalid category '{category}'")

        # 상품 이름 예측 (기존 CLIP 모델)
        word_list = word_dict[category]
        results = predict_top_n(image, word_list, model, preprocess, device, top_n=1)
        top_name, score = results[0]

        return {
            "name": top_name,
            "description": f"A product categorized as {category}, most likely: {top_name}.",
            "category": category
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))