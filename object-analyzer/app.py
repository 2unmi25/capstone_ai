from flask import Flask, request, jsonify
from analyzer.ocr import extract_text_from_image
from analyzer.gpt import analyze_item

app = Flask(__name__)

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    image_url = data.get("image_url")

    if not image_url:
        return jsonify({"error": "image_url is required"}), 400

    try:
        # 1. OCR 수행
        ocr_text = extract_text_from_image(image_url)

        # 2. GPT 분석 (이미지 + OCR 텍스트)
        result = analyze_item(image_url, ocr_text)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
