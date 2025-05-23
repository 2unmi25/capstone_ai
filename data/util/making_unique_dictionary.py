import csv
from collections import defaultdict

# CSV 파일 경로 지정
csv_file_path = "../dataset/dataset_with_english.csv"  # 실제 파일 경로로 바꾸세요

# 카테고리별 고유한 product_name_en 수집
category_dict = defaultdict(set)

# 파일 열기 및 읽기
with open(csv_file_path, mode="r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        category = row["new_category"]
        name_en = row["product_name_en"]
        category_dict[category].add(name_en)

# set을 list로 변환
category_name_en = {k: list(v) for k, v in category_dict.items()}

# 결과 출력
print(category_name_en)

import json

# JSON 파일로 저장
with open("../dataset/category_name_en.json", "w", encoding="utf-8") as json_file:
    json.dump(category_name_en, json_file, ensure_ascii=False, indent=2)
