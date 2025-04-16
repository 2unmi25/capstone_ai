from flask import Flask, request, jsonify
from utils import load_image_from_url, apply_sam_mask, run_blip2_captioning, classify_category

app = Flask(__name__)

@app.route('/api/predict/found', methods=['POST'])
def predict_found_item():
    data = request.get_json()
    image_url = data.get('image_url')

    if not image_url:
        return jsonify({'error': 'image_url is required'}), 400

    try:
        # 1. 이미지 로드
        image = load_image_from_url(image_url)

        # 2. SAM으로 마스크 생성
        masked_image = apply_sam_mask(image)

        # 3. BLIP-2로 이름과 설명 생성
        item_name, description = run_blip2_captioning(masked_image)

        # 4. 카테고리 분류
        category = classify_category(description)

        return jsonify({
            'item_name': item_name,
            'description': description,
            'category': category
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8600)
