import pandas as pd
import re
import os

# CSV 로드
df = pd.read_csv("processed_file1.csv")

# 정제 함수 정의
def extract_and_flatten(text):
    if pd.isna(text):
        return []
    
    # 괄호 안 내용 추출
    paren_content = re.findall(r'\((.*?)\)', text)
    
    # 괄호 제거한 원문
    text_no_parens = re.sub(r'\(.*?\)', '', text)
    
    # 합치기
    combined_text = text_no_parens + ' ' + ' '.join(paren_content)
    
    # 토큰 분리 & 숫자 필터링
    tokens = [word.strip() for word in combined_text.split()]
    valid_tokens = [word for word in tokens if not word.isdigit()]
    
    return valid_tokens

# 전체 단어 추출
all_words = set()
for text in df["description"].dropna():
    all_words.update(extract_and_flatten(text))

# 중복 제거 & 정렬
desc_words_cleaned = sorted(all_words)

# 100개 단위로 나누기
chunk_size = 1000
chunks = [desc_words_cleaned[i:i + chunk_size] for i in range(0, len(desc_words_cleaned), chunk_size)]

# 저장 디렉토리 생성
output_dir = "description_chunks"
os.makedirs(output_dir, exist_ok=True)

# 파일로 저장
for i, chunk in enumerate(chunks):
    file_path = os.path.join(output_dir, f"description_chunk_{i+1}.txt")
    with open(file_path, "w", encoding="utf-8") as f:
        for word in chunk:
            f.write(word + "\n")

print(f"✅ {len(chunks)}개의 파일이 '{output_dir}/' 디렉토리에 저장되었습니다.")
