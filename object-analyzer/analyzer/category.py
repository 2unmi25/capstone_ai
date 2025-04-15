CATEGORY_GUIDE = {
    "전자기기": ["휴대폰", "에어팟", "헤드폰", "충전기", "보조배터리", "애플워치"],
    "지갑": [],
    "카드": ["신용카드", "체크카드", "면허증", "민증"],
    "악세서리": ["귀걸이", "목걸이", "차키", "안경", "시계"],
    "의류": ["아우터", "모자", "목도리"],
    "가방": ["백팩", "쇼핑백", "핸드백"],
    "책": [],
    "텀블러": [],
    "화장품": ["쿠션", "로션", "립밤"],
    "기타": ["우산"]
}

def get_category_list():
    return list(CATEGORY_GUIDE.keys())

def get_category_guide_text():
    lines = []
    for cat, examples in CATEGORY_GUIDE.items():
        if examples:
            lines.append(f"- {cat} ({', '.join(examples)})")
        else:
            lines.append(f"- {cat}")
    return "\n".join(lines)
