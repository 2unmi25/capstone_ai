import pandas as pd
import re

# CSV 파일 불러오기
df = pd.read_csv("processed_file.csv")  # 파일 경로에 맞게 수정

# category 컬럼 삭제
df.drop(columns=["category"], inplace=True)

# description 컬럼: 괄호 안 단어를 괄호 밖 끝에 띄워서 붙이기
def clean_description(text):
    if isinstance(text, str):
        match = re.search(r"(.*?)\((.*?)\)", text)
        if match:
            outside = match.group(1).strip()
            inside = match.group(2).strip()
            return f"{outside} {inside}"
        return text.strip()
    return text

df["description"] = df["description"].apply(clean_description)

# product_name에서 괄호와 안의 내용 제거
df["product_name"] = df["product_name"].apply(
    lambda x: re.sub(r"\([^)]*\)", "", x).strip() if isinstance(x, str) else x
)

# 결과 확인
print(df)

# 결과 저장 (옵션)
df.to_csv("processed_file1.csv", index=False)
