import os
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

import open_clip


# 디바이스 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
tokenizer = open_clip.get_tokenizer('ViT-B-32')

# CSV 데이터 로드
csv_path = "./dataset/final_dataset.csv"
df = pd.read_csv(csv_path)

# 결측값 처리
df = df.dropna(subset=["product_name_en", "local_path"])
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

        try:
            image = preprocess(Image.open(image_path).convert("RGB"))
        except Exception as e:
            print(f"❌ 이미지 로딩 실패: {image_path} ({e})")
            image = torch.zeros(3, 224, 224)

        product_name = row["product_name_en"]
        if pd.isna(product_name):
            product_name = "unknown"

        text = clip.tokenize([str(product_name)[:40]])[0]
        return image, text

# 이미지 루트 디렉토리
image_root = "./dataset/"
dataset = CSVImageTextDataset(df, image_root)

# 훈련/검증 데이터 분할 (80/20)
val_ratio = 0.2
val_size = int(len(dataset) * val_ratio)
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# 손실 함수 및 옵티마이저 정의
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.2)

# FP32 변환 함수
def convert_models_to_fp32(model):
    for p in model.parameters():
        p.data = p.data.float()
        if p.grad is not None:
            p.grad.data = p.grad.data.float()

# 학습 루프 + validation + early stopping
model.train()
epochs = 5
patience = 2
best_val_loss = float('inf')
patience_counter = 0

for epoch in range(epochs):
    model.train()
    total_train_loss = 0
    pbar = tqdm(train_loader, desc=f"[Epoch {epoch+1}] Training")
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

        total_train_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    avg_train_loss = total_train_loss / len(train_loader)

    # ===== Validation =====
    model.eval()
    total_val_loss = 0
    with torch.no_grad():
        for images, texts in val_loader:
            images, texts = images.to(device), texts.to(device)
            logits_per_image, logits_per_text = model(images, texts)
            ground_truth = torch.arange(len(images), device=device)

            val_loss = (loss_fn(logits_per_image, ground_truth) + loss_fn(logits_per_text, ground_truth)) / 2
            total_val_loss += val_loss.item()

    avg_val_loss = total_val_loss / len(val_loader)
    print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # ===== Early Stopping =====
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "clip_finetuned_best.pth")
        print("✅ 모델이 'clip_finetuned_best.pth'에 저장되었습니다.")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"⛔ Early stopping triggered at epoch {epoch+1}.")
            break

# FP16 변환 후 저장 (선택사항)
clip.model.convert_weights(model)
torch.save(model.state_dict(), "clip_finetuned_last.pth")
print("📦 최종 모델이 'clip_finetuned_last.pth'에 저장되었습니다.")
