import requests
from PIL import Image
from io import BytesIO
import pytesseract

def extract_text_from_image(image_url):
    response = requests.get(image_url)
    image = Image.open(BytesIO(response.content))
    text = pytesseract.image_to_string(image, lang='eng+kor')
    return text.strip()
