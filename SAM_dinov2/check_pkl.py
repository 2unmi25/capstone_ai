import pickle

def inspect_pkl_file(pkl_path):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print(f"🔍 총 {len(data)}개의 벡터가 저장되어 있습니다.\n")
    
    for i, entry in enumerate(data):
        print(f"--- [{i+1}] ---")
        print(f"ID       : {entry['id']}")
        print(f"Category : {entry['category']}")
        print(f"URL      : {entry['image_url']}")
        print(f"Vector shape : {entry['vector'].shape}")
        print(f"Vector[:5]   : {entry['vector'][:5]}")  # 앞 5개 값만 출력
        print()

# 사용 예시
if __name__ == "__main__":
    inspect_pkl_file("object_features.pkl")
