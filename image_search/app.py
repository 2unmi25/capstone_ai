from flask import Flask, request, jsonify
from pymongo import MongoClient
import os
from dotenv import load_dotenv
from urllib.parse import quote_plus
import torch
from transformers import AutoImageProcessor, Dinov2Model
from dino_extractor import extract_vectors_from_urls
import numpy as np


"""
API: /save_vector [POST]

Description:
- 이미지 URL들로부터 벡터를 추출하고 MongoDB에 저장합니다.
- 분실물/습득물 간 유사한 항목을 벡터 검색을 통해 찾아 반환합니다.

Request JSON Body:
{
    "image_urls": ["https://example.com/image1.jpg", "https://example.com/image2.jpg"],
    "item_id": "item123",
    "category": "가방",          # 예: 전자기기, 가방, 의류 등
    "type": "분실물",            # "분실물" 또는 "습득물"
    "threshold": 0.9,            # [선택] 유사도 임계값 (기본값: 0.9)
    "top_k": 10                  # [선택] 최대 유사 항목 수 (기본값: 10)
}

Response JSON:
Success (200):
{
    "message": "Vector saved successfully",
    "item_id": "item123",
    "similar_items": [
        {
            "item_id": "item456",
            "similarity": 0.925
        },
        ...
    ]
}

Error (400 or 500):
{
    "error": "에러 메시지"
}
"""


# Flask 앱 초기화
app = Flask(__name__)

# 환경 변수 로드
load_dotenv()

# MongoDB 연결 설정
username = os.getenv("MONGO_USER")
password = quote_plus(os.getenv("MONGO_PASS"))
uri = f"mongodb+srv://{username}:{password}@imagevector.wonp5c6.mongodb.net/?retryWrites=true&w=majority"
client = MongoClient(uri)

# 사용할 데이터베이스와 컬렉션 선택
db = client["dino_db"]
collection = db["item_vectors"]

# DINOv2 모델 로드
processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = Dinov2Model.from_pretrained("facebook/dinov2-base")
model.eval()

def save_item_vector(collection, item_id: str, vector: list[float], category: str, item_type: str) -> None:
    """MongoDB에 item_id, vector, category, type 저장 (upsert)"""
    collection.update_one(
        {"item_id": item_id},
        {"$set": {
            "vector": vector,
            "category": category,
            "type": item_type
        }},
        upsert=True
    )

def find_similar_items(collection, query_vector: np.ndarray, category: str, item_type: str, threshold: float = 0.9, top_k: int = 10) -> list:
    """MongoDB Atlas Vector Search + category/type 필터링"""

    # type 매칭 규칙
    opposite_type = "습득물" if item_type == "분실물" else "분실물"

    pipeline = [
        {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "vector",
                "queryVector": query_vector.tolist(),
                "numCandidates": 100,
                "limit": top_k
            }
        },
        {
            "$match": {
                "category": category,
                "type": opposite_type
            }
        },
        {
            "$project": {
                "item_id": 1,
                "similarity": {"$meta": "vectorSearchScore"},
                "_id": 0
            }
        }
    ]

    results = list(collection.aggregate(pipeline))

    similar_items = []
    for doc in results:
        similarity = doc.get("similarity", 0.0)
        if similarity >= threshold:
            similar_items.append({
                "item_id": doc["item_id"],
                "similarity": similarity
            })

    return similar_items


@app.route("/save_vector", methods=["POST"])
def save_vector():
    try:
        data = request.get_json()
        image_urls = data.get("image_urls")
        item_id = data.get("item_id")
        category = data.get("category")
        item_type = data.get("type")
        threshold = data.get("threshold", 0.9)
        top_k = data.get("top_k", 10)

        if not image_urls or not item_id or not category or not item_type:
            return jsonify({"error": "Missing image_urls, item_id, category or type"}), 400

        vectors, item_vector = extract_vectors_from_urls(image_urls)

        # 벡터 + 추가정보 저장
        save_item_vector(collection, item_id, item_vector.tolist(), category, item_type)

        # 검색 (category/type 고려)
        similar_items = find_similar_items(collection, item_vector, category, item_type, threshold=threshold, top_k=top_k)

        similar_items = [item for item in similar_items if item["item_id"] != item_id]

        return jsonify({
            "message": "Vector saved successfully",
            "item_id": item_id,
            "similar_items": similar_items
        }), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8600, debug=True)
