import pandas as pd
from googletrans import Translator
from tqdm import tqdm

# tqdm과 pandas 연동
tqdm.pandas()

# CSV 파일 경로
csv_path = "../dataset/dataset_with_new_category.csv"
output_path = "../dataset/dataset_with_english.csv"

# CSV 로드
df = pd.read_csv(csv_path)

# 결측값 제거 (product_name이 없는 경우 제거)
df = df.dropna(subset=["product_name"])
df = df.reset_index(drop=True)

# 번역기 초기화
translator = Translator()

# 번역 함수 정의
def translate_to_english(text):
    try:
        translated = translator.translate(str(text), src='ko', dest='en')
        return translated.text
    except Exception as e:
        print(f"⚠️ 번역 실패: {text} ({e})")
        return "unknown"

# 번역 수행
print("🔄 product_name 번역 중...")
df["product_name_en"] = df["product_name"].progress_apply(translate_to_english)

# 결과 저장
df.to_csv(output_path, index=False)
print(f"✅ 번역 완료! 저장 위치: {output_path}")
