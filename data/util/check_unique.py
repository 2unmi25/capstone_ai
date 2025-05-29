import pandas as pd
import json

# CSV 파일 로드
df = pd.read_csv("../dataset/final_dataset.csv")

# 중복 제거 후 category 별 product 리스트로 묶기
category_map = (
    df.groupby("new_category")["product_name_en"]
    .unique()  # 중복 제거
    .apply(list)  # numpy array → list로 변환
    .to_dict()
)

# JSON 파일로 저장
with open("../dataset/category_to_products.json", "w", encoding="utf-8") as f:
    json.dump(category_map, f, ensure_ascii=False, indent=4)

print("✅ 저장 완료: category_to_products.json")
