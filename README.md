# Capstone_AI


## 과정

물건 이름 작성 및 카테고리 분류: BLIP-2 사용 예정  
물건 검색: SAM(or yolo) + DINOv2  

사진 업로드 -> AI -> 자동완성  
자동완성 이후 물건 업로드 -> 사진 업로드 -> AI -> 다시 사진 특징 추출 

## 진행 필요
faiss, MongoDB 구조 생각  
이미지 특징 벡터 추출 api 구축  

## 진행중 
  

## 진행 완료
이미지 설명 제작 api 구축 - gpt 버전, blip-2 버전  

## 기능 명세서


### /api/predict/lost

blip-2 사용 버전  
yolo로 바운딩 박스 크롭하고 크롭된 사진으로 blip-2 처리  

요청  
```json
{
  "image_url": "링크",
}
```

응답    
```json
{
  "category": "지갑",
  "name": "검정색 지갑",
  "features": "검정색 가죽 지갑"
}
```

### /api/predict/found

gpt 사용 버전  

요청
```json
{
  "image_url": "링크",
}
```

응답
```json
{
  "category": "지갑",
  "name": "검정색 지갑",
  "features": "검정색 가죽 지갑"
}
```

**변수명 확인 필요**

### /api/extract

yolo(또는 다른 attention용 모델) + DINOv2

요청
```json
{

  "image_url": "링크",
  "item_id": "아이디",
  "category": "카테고리명",
  "type":"분실물"
}
```

응답
```json
{
  "current_id": "현재 물건 아이디",
  "similar_id" : ["유사한 물건 후보 아이디"]
}
```

이미지 url(3개)(image_url), 물건 아이디(item_id), 카테고리(category), ‘분실물입니다’ (type)(string) “분실물” “습득물”


## 물건 카테고리
- 전자기기(휴대폰, 에어팟, 헤드폰, 충전기, 보조배터리, 애플워치 등)
- 지갑
- 카드 (신용카드, 체크카드, 면허증, 민증)
- 악세서리(귀걸이, 목걸이, 차키, 안경, 시계 등)
- 의류(학잠, 모자, 목도리 등)
- 가방 (백팩, 쇼핑백, 핸드백)
- 책
- 텀블러
- 화장품 (쿠션, 로션, 립밤)
- 기타 (우산)

전자기기, 지갑, 카드, 악세서리, 의류, 가방, 책, 텀블러, 화장품, 기타 
