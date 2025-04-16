from flask import Flask, request, jsonify
from pymongo import MongoClient
from pymongo.server_api import ServerApi
import numpy as np
import faiss
import pickle
import uuid
import os
from urllib.parse import quote_plus
from dotenv import load_dotenv

# 환경변수 로드
load_dotenv()

# ======================
# 초기 설정
# ======================
app = Flask(__name__)

# MongoDB 연결
username = os.getenv("MONGO_USER")
password = quote_plus(os.getenv("MONGO_PASS"))
uri = f"mongodb+srv://{username}:{password}@imagevector.wonp5c6.mongodb.net/?appName=ImageVector"
client = MongoClient(uri, server_api=ServerApi('1'))
db = client["lost_found"]
collection = db["items"]

# FAISS 인덱스 및 ID 매핑
VECTOR_DIM = 2304
faiss_index = faiss.IndexIDMap(faiss.IndexFlatL2(VECTOR_DIM))
item_id_map = {}

# 인덱스, 매핑 불러오기
try:
    faiss_index = faiss.read_index("faiss_index.idx")
    with open("id_map.pkl", "rb") as f:
        item_id_map = pickle.load(f)
except:
    print("[INFO] 새로운 인덱스로 시작합니다.")

# ======================
# 벡터 생성 (임시 더미 함수)
# ======================
def generate_vector(image_url: str) -> np.ndarray:
    np.random.seed(hash(image_url) % (2**32))
    return np.random.rand(VECTOR_DIM).astype('float32')

# ======================
# API: 분실물 등록
# ======================
@app.route("/add_item", methods=["POST"])
def add_item():
    data = request.json
    required_keys = {"item_id", "category", "image_url", "type"}
    if not data or not required_keys.issubset(data.keys()):
        return jsonify({"error": "Missing required fields"}), 400

    vector = generate_vector(data["image_url"]).reshape(1, -1)
    faiss_id = len(item_id_map)
    item_id_map[faiss_id] = data["item_id"]
    faiss_index.add_with_ids(vector, np.array([faiss_id]))
    collection.insert_one(data)

    faiss.write_index(faiss_index, "faiss_index.idx")
    with open("id_map.pkl", "wb") as f:
        pickle.dump(item_id_map, f)

    return jsonify({"status": "success", "faiss_id": faiss_id})

# ======================
# API: 유사 항목 검색
# ======================
@app.route("/search", methods=["GET"])
def search_similar():
    image_url = request.args.get("image_url")
    top_k = int(request.args.get("top_k", 5))

    if not image_url:
        return jsonify({"error": "Missing image_url parameter"}), 400

    query_vector = generate_vector(image_url).reshape(1, -1)
    D, I = faiss_index.search(query_vector, top_k)

    matched_ids = [item_id_map[i] for i in I[0] if i in item_id_map]
    results = list(collection.find({"item_id": {"$in": matched_ids}}, {"_id": 0}))

    return jsonify({"results": results})

# ======================
# 앱 실행
# ======================
if __name__ == "__main__":
    app.run(debug=True)
