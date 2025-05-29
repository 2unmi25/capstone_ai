import torch
import clip
from PIL import Image
import json

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)

    # 2. Fine-tuned 가중치 불러오기
    checkpoint = torch.load("clip_finetuned.pth", map_location=device)
    model.load_state_dict(checkpoint, strict=False)  # strict=False는 일부 레이어만 로드해도 허용

    model.eval()
    return model, preprocess, device

def load_word_dict(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def get_words_from_category(word_dict, category):
    if category not in word_dict:
        raise ValueError(f"카테고리 '{category}'는 존재하지 않습니다. 가능한 카테고리: {list(word_dict.keys())}")
    return word_dict[category]

def predict_top_n(image_path, word_list, model, preprocess, device, top_n=3):
    text_inputs = clip.tokenize(word_list).to(device)
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text_inputs)

    # Normalize
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    similarities = (image_features @ text_features.T).squeeze(0)
    top_probs, top_labels = similarities.topk(top_n)

    results = [(word_list[idx], top_probs[i].item()) for i, idx in enumerate(top_labels)]
    return results

def main():
    model, preprocess, device = load_model()
    word_dict = load_word_dict("./dataset/category_to_products.json")

    # 사용자 입력
    category = input("카테고리를 입력하세요: ").strip()
    image_path = input("이미지 경로를 입력하세요: ").strip()
    top_n = int(input("상위 몇 개 결과를 출력할까요? ").strip())

    try:
        word_list = get_words_from_category(word_dict, category)
    except ValueError as e:
        print(e)
        return

    results = predict_top_n(image_path, word_list, model, preprocess, device, top_n)

    print("\n예측 결과:")
    for i, (word, score) in enumerate(results, 1):
        print(f"{i}: {word} (유사도: {score:.4f})")

if __name__ == "__main__":
    main()
