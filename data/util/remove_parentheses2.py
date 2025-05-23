import pandas as pd
import re

# CSV 파일 불러오기
df = pd.read_csv("../dataset/dataset_with_english.csv")

# 대괄호와 그 안의 내용 제거: 예) 'Starbucks Card [Gift]' -> 'Starbucks Card'
df['product_name_en'] = df['product_name_en'].str.replace(r"\[.*?\]", "", regex=True).str.strip()

# 수정된 데이터 저장
df.to_csv("updated_file.csv", index=False)
