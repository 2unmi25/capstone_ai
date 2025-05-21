import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import os
import xml.etree.ElementTree as ET
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "http://apis.data.go.kr/1320000/LosfundInfoInqireService/getLosfundInfoAccToClAreaPd"
SERVICE_KEY = os.getenv("SERVICE_KEY")

print("🔑 SERVICE_KEY:", SERVICE_KEY)

START_DATE = datetime(2024, 5, 1)
END_DATE = datetime(2024, 12, 31)

def fetch_data(start_date, end_date, page=1):
    params = {
        'serviceKey': SERVICE_KEY,
        'START_YMD': start_date.strftime('%Y%m%d'),
        'END_YMD': end_date.strftime('%Y%m%d'),
        'pageNo': page,
        'numOfRows': 100,
    }
    response = requests.get(BASE_URL, params=params)

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as e:
        print("[ERROR] XML 파싱 실패:", e)
        print("[DEBUG] 응답 내용:", response.text[:500])
        return []

    items = root.findall(".//item")
    results = []
    for item in items:
        get_text = lambda tag: item.findtext(tag, default='').strip()

        image_url = get_text('fdFilePathImg')
        if image_url == "https://www.lost112.go.kr/lostnfs/images/sub/img02_no_img.gif":
            continue  # 이미지 없는 항목은 건너뜀

        results.append({
            'image_url': image_url,
            'description': get_text('fdPrdtNm'),
            'product_name': get_text('fdPrdtNm'),
            'category': get_text('prdtClNm')
        })

    return results

# 전체 데이터 수집 루프
all_data = []
delta = timedelta(days=7)
current = START_DATE

while current < END_DATE:
    period_start = current
    period_end = min(current + delta - timedelta(days=1), END_DATE)
    print(f"📅 Fetching: {period_start.date()} ~ {period_end.date()}")

    page = 1
    while True:
        items = fetch_data(period_start, period_end, page)
        if not items:
            break

        all_data.extend(items)
        page += 1
        time.sleep(0.2)  # 페이지 간 요청 간격

    current += delta
    time.sleep(0.5)  # 구간 간 요청 간격


# CSV로 저장
df = pd.DataFrame(all_data)

csv_path = 'lost_items_dataset.csv'

# 기존 CSV가 있으면 불러와서 이어붙이기
if os.path.exists(csv_path):
    existing_df = pd.read_csv(csv_path)
    combined_df = pd.concat([existing_df, df], ignore_index=True)
else:
    combined_df = df

# 덮어쓰기 저장
combined_df.to_csv(csv_path, index=False)
print("✅ 저장 완료: lost_items_dataset.csv (이어쓰기 포함)")
