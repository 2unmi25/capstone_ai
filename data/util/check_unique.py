import pandas as pd

# CSV 파일 로드
df = pd.read_csv("../dataset/dataset_with_paths.csv")

# category1과 category2의 고유 항목 출력
print("Category1 Unique Values:")
print(df['category1'].unique())

print("\nCategory2 Unique Values:")
print(df['category2'].unique())

# 원한다면 분포도 확인 가능
print("\nCategory1 Value Counts:")
print(df['category1'].value_counts())

print("\nCategory2 Value Counts:")
print(df['category2'].value_counts())
