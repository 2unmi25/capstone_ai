import os
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
import clip
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Device 설정
device = "cuda" if torch.cuda.is_available() else "cpu"

# CLIP 모델 불러오기
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_image_encoder = clip_model.visual  # 이미지 인코더만 사용
clip_image_encoder = clip_image_encoder.float()
clip_image_encoder.eval()  # 기본값: 학습 X

# CSV 로드 및 라벨 인코딩
df = pd.read_csv("./dataset/dataset_with_new_category.csv")
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['new_category'])

# Train/Test Split
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)

# Custom Dataset
class CustomImageDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        CATEGORY_TO_LABEL = {
            "전자기기": 0,
            "지갑": 1,
            "카드": 2,
            "악세서리": 3,
            "의류": 4,
            "가방": 5,
            "책": 6,
            "텀블러": 7,
            "화장품": 8,
            "기타": 9
        }

        img_path = './dataset/' + self.df.iloc[idx]['local_path']
        category_name = self.df.iloc[idx]['new_category']  # 예: "전자기기"

        # 없는 카테고리는 자동으로 10번("기타")로 분류
        label = CATEGORY_TO_LABEL.get(category_name, 9)

        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


# 데이터셋 및 데이터로더 생성
train_dataset = CustomImageDataset(train_df, transform=preprocess)
test_dataset = CustomImageDataset(test_df, transform=preprocess)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

# 분류 클래스 수 확인 10갠데 8개로 나와서 수정 (화장품이랑 텀블러 데이터가 없음)
# num_classes = len(df['label'].unique())

# MLP 분류기 정의
class MLPClassifier(nn.Module):
    def __init__(self, input_dim=512, num_classes=10):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)

# 전체 모델 구성 (Encoder + Classifier)
class CLIPWithMLP(nn.Module):
    def __init__(self, encoder, classifier):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier

    def forward(self, image):
        with torch.no_grad():  # CLIP encoder는 freeze
            x = self.encoder(image)
        return self.classifier(x)

# 모델 준비
mlp_classifier = MLPClassifier().to(device)
model = CLIPWithMLP(clip_image_encoder, mlp_classifier).to(device)

model.load_state_dict(torch.load("clip_with_mlp.pth", map_location=device))
print("✅ 모델 가중치 로드 완료!")

# 손실함수와 옵티마이저
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

def train(model, dataloader, optimizer, criterion):
    model.train()
    total_loss = 0

    for batch in tqdm(dataloader):
        images, labels = batch
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader):
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total



# 학습 루프
EPOCHS = 10
for epoch in range(EPOCHS):
    loss = train(model, train_loader, optimizer, criterion)
    acc = evaluate(model, test_loader)
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss:.4f} | Test Accuracy: {acc:.2f}%")

torch.save(model.state_dict(), "clip_with_mlp.pth")
print("모델이 clip_with_mlp.pth로 저장되었습니다.")