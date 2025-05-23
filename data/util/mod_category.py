import pandas as pd

# CSV 파일 열기
df = pd.read_csv("../dataset/dataset_with_english2_copy.csv")

# 소문자로 변환 후 조건에 따라 new_category 수정
def update_category(name):
    name = str(name).lower()
    if "umbrella" in name:
        return "우산"
    elif "tumbler" in name:
        return "텀블러"
    else:
        return None  # 기존 값 유지

# 기존 값은 유지하면서 조건에 맞는 항목만 변경
df["new_category"] = df.apply(
    lambda row: update_category(row["product_name_en"]) if update_category(row["product_name_en"]) else row["new_category"],
    axis=1
)

# 가공된 데이터 저장
df.to_csv("../dataset/final_dataset.csv", index=False)
