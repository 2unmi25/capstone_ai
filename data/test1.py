import os
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import clip

# 디바이스 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

# CLIP 모델과 전처리기 로드
model, preprocess = clip.load("ViT-B/32", device=device, jit=False)

# CSV 데이터 로드
csv_path = "./dataset/dataset_with_english.csv"

df = pd.read_csv(csv_path)

# 결측값 처리 (텍스트 또는 경로 누락 방지)
df = df.dropna(subset=["product_name", "local_path"])
df = df.reset_index(drop=True)

# 커스텀 Dataset 정의
class CSVImageTextDataset(Dataset):
    def __init__(self, dataframe, image_root):
        self.df = dataframe
        self.image_root = image_root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = os.path.join(self.image_root, row["local_path"])

        # 이미지 로드 예외 처리
        try:
            image = preprocess(Image.open(image_path).convert("RGB"))
        except Exception as e:
            print(f"❌ 이미지 로딩 실패: {image_path} ({e})")
            image = torch.zeros(3, 224, 224)  # 더미 이미지로 대체

        # 텍스트 처리
        product_name = row["product_name_en"]
        if pd.isna(product_name):
            product_name = "unknown"

        text = clip.tokenize([str(product_name)[:40]])[0]  # 토크나이즈 후 첫 번째 텐서 반환
        return image, text

# 이미지 루트 디렉토리
image_root = "./dataset/"

# 데이터셋 및 데이터로더 정의
dataset = CSVImageTextDataset(df, image_root)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

# 손실 함수 및 옵티마이저 정의
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.2)

# FP32로 변환 함수
def convert_models_to_fp32(model):
    for p in model.parameters():
        p.data = p.data.float()
        if p.grad is not None:
            p.grad.data = p.grad.data.float()

# 학습 루프
model.train()
epochs = 10

for epoch in range(epochs):
    total_loss = 0
    pbar = tqdm(dataloader, total=len(dataloader))
    for images, texts in pbar:
        images, texts = images.to(device), texts.to(device)
        optimizer.zero_grad()

        logits_per_image, logits_per_text = model(images, texts)
        ground_truth = torch.arange(len(images), device=device)

        loss = (loss_fn(logits_per_image, ground_truth) + loss_fn(logits_per_text, ground_truth)) / 2
        loss.backward()

        if device != "cpu":
            convert_models_to_fp32(model)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_description(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")

    print(f"[Epoch {epoch+1}] Average Loss: {total_loss / len(dataloader):.4f}")

# FP16 변환 후 모델 저장
clip.model.convert_weights(model)
torch.save(model.state_dict(), "clip_finetuned.pth")
print("✅ 모델이 'clip_finetuned.pth'에 저장되었습니다.")

