import torch
import torchvision.transforms as T
from PIL import Image
from timm.models import create_model
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# 1. DINOv2 모델 로드
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True)
model.eval().to(device)

# 2. 전처리: DINOv2가 요구하는 518x518 입력 크기 사용
transform = T.Compose([
    T.Resize(518),
    T.CenterCrop(518),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# 3. 이미지 임베딩 함수
def get_embedding(img_path):
    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model.forward_features(tensor)
        embedding = embedding.view(-1).cpu().numpy()  # 1D 벡터로 변환
    return embedding, img

# 4. 비교할 이미지 경로 지정
img1_path = "image1.jpg"  # 첫 번째 이미지 경로
img2_path = "image2.jpg"  # 두 번째 이미지 경로

# 5. 임베딩 추출 및 유사도 계산
emb1, pil_img1 = get_embedding(img1_path)
emb2, pil_img2 = get_embedding(img2_path)
similarity = cosine_similarity([emb1], [emb2])[0][0]

# 6. 결과 출력
print(f"Cosine Similarity: {similarity:.4f}")

# 7. 이미지 시각화
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.title("Image 1")
plt.imshow(pil_img1)
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Image 2")
plt.imshow(pil_img2)
plt.axis("off")

plt.suptitle(f"Cosine Similarity: {similarity:.4f}", fontsize=14)
plt.tight_layout()
plt.show()
