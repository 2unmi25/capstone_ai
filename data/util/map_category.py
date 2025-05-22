import pandas as pd

# 데이터 로드
df = pd.read_csv("../dataset/dataset_with_paths.csv")

# 매핑 함수 정의
def map_category2(cat2):
    if cat2 in ['무선이어폰', '삼성휴대폰', '아이폰', '스마트워치', '태블릿', 'LG휴대폰',
                '기타통신기기', '삼성노트북', 'LG노트북', '애플노트북', '전자기기', '카메라']:
        return '전자기기'
    elif cat2 in ['남성용 지갑', '여성용 지갑', '기타 지갑']:
        return '지갑'
    elif cat2 in ['신용(체크)카드', '일반카드', '교통카드', '기타카드', '신분증', '면허증', '기타카드','기타휴대폰']:
        return '카드'
    elif cat2 in ['귀걸이', '목걸이', '반지', '안경', '선글라스', '시계', '자동차열쇠', '충전기', '보조배터리']:
        return '악세서리'
    elif cat2 in ['남성의류', '여성의류', '아기의류', '기타의류', '모자', '목도리']:
        return '의류'
    elif cat2 in ['여성용가방', '남성용가방', '기타가방', '쇼핑백','기타가방']:
        return '가방'
    elif cat2 in ['소설', '학습서적', '기타서적', '만화책','기타서적']:
        return '책'
    elif cat2 == '텀블러':
        return '텀블러'
    elif cat2 in ['쿠션', '로션', '립밤']:
        return '화장품'
    else:
        return '기타'

# 분류 적용
df['new_category'] = df['category2'].apply(map_category2)

# 결과 확인
print(df['new_category'].value_counts())

# 새 파일로 저장
df.to_csv("../dataset/dataset_with_new_category.csv", index=False, encoding='utf-8-sig')