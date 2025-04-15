from analyzer.image_utils import fetch_and_resize_image_base64
from analyzer.category import get_category_list, get_category_guide_text
import os
from openai import OpenAI

# OpenAI Client 초기화
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def analyze_item(image_url: str, ocr_text: str):
    image_base64 = fetch_and_resize_image_base64(image_url)

    prompt = f"""
다음은 물건의 이미지와 해당 이미지에서 추출한 OCR 텍스트입니다. 
이미지와 OCR 텍스트를 모두 참고해서 이 물건의 이름, 설명, 추론해줘.
설명을 추론할 때는 -했음, 또는 명사로 끝나게 작성해줘.

카테고리는 다음 중 하나여야 해: {', '.join(get_category_list())}

카테고리 예시는 다음과 같아:
{get_category_guide_text()}

[OCR 텍스트]
{ocr_text}

결과는 아래 JSON 형식으로 정확하게 반환해줘:
{{
  "name": "...",
  "description": "...",
  "category": "..."
}}
"""

    # 최신 버전 GPT Vision API 호출
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_base64}}
                ]
            }
        ],
        max_tokens=500,
        temperature=0.2
    )

    result_text = response.choices[0].message.content
    return eval(result_text)
