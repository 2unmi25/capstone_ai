import os
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
import clip
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# CLIP 모델 불러오기
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# CSV 파일 로드
df = pd.read_csv("./dataset/dataset_with_paths.csv")  # 경로 수정 필요
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['product_name'])  # 또는 category1/2 등 다른 기준

# Custom Dataset 정의
class CustomImageDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = './dataset/' + self.df.iloc[idx]['local_path']
        label = self.df.iloc[idx]['label']
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

# 데이터셋 생성
dataset = CustomImageDataset(df, transform=preprocess)
dataloader = DataLoader(dataset, batch_size=16, shuffle=False)

# 특징 추출
def get_features(dataloader):
    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            images = images.to(device)
            features = model.encode_image(images)
            all_features.append(features.cpu())
            all_labels.append(labels)

    return torch.cat(all_features).numpy(), torch.cat(all_labels).numpy()

features, labels = get_features(dataloader)

# 로지스틱 회귀 학습
classifier = LogisticRegression(random_state=0, C=0.316, max_iter=1000, verbose=1)
classifier.fit(features, labels)

# 분류 정확도 확인
predictions = classifier.predict(features)
accuracy = np.mean((labels == predictions).astype(float)) * 100
print(f"Accuracy = {accuracy:.2f}%")

# 역변환 예시
print(label_encoder.inverse_transform(np.unique(predictions)))
