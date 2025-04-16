import torch
import cv2
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt
from ultralytics import YOLO
import time  # ⏱️ 시간 측정용

# 모델 로딩
model = YOLO("yolov8n.pt")  # 처음 실행 시 모델 다운로드됨

# 이미지 URL 로드
def load_image_from_url(url):
    response = requests.get(url)
    image = Image.open(BytesIO(response.content)).convert("RGB")
    return np.array(image)

# 메인 객체 박스 추출
def get_main_object_box(results):
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    areas = (boxes.xyxy[:, 2] - boxes.xyxy[:, 0]) * (boxes.xyxy[:, 3] - boxes.xyxy[:, 1])
    main_idx = torch.argmax(areas)
    return boxes.xyxy[main_idx].int().tolist(), boxes.cls[main_idx].item()

# 전체 파이프라인 실행
def run_main_object_detection(image_url):
    print("[INFO] 이미지 로딩 중...")
    start_time = time.time()  # ⏱️ 시작

    image = load_image_from_url(image_url)
    results = model(image)

    main_box, class_id = get_main_object_box(results)
    if main_box is None:
        print("❌ 객체를 감지하지 못했습니다.")
        return

    x1, y1, x2, y2 = main_box
    label = model.names[int(class_id)]

    # 시각화
    image_with_box = image.copy()
    cv2.rectangle(image_with_box, (x1, y1), (x2, y2), (0, 255, 0), 2)
    plt.imshow(image_with_box)
    plt.title(f"Main Object: {label}")
    plt.axis("off")
    plt.show()

    # 잘라낸 객체 이미지
    cropped = image[y1:y2, x1:x2]
    plt.imshow(cropped)
    plt.title("Cropped Main Object")
    plt.axis("off")
    plt.show()

    elapsed = time.time() - start_time  # ⏱️ 경과 시간
    print(f"⏱️ 실행 시간: {elapsed:.2f}초")

    return cropped

# 테스트 실행
if __name__ == "__main__":
    url = "https://cafe24.poxo.com/ec01/theninemall/aTohBGrn9Loen/ATLMSSDa19TYtqDoJlxGpDd4ctnX+wHagy9XERpkORaxbV5kFTnSa4QE1GmsszIX6vsZ4Vhg==/_/web/product/big/202401/d568381e91ef389b823b6dbb1affd892.jpg"
    run_main_object_detection(url)
