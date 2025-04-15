import requests
from PIL import Image
from io import BytesIO
import base64

def fetch_and_resize_image_base64(image_url, size=(518, 518)):
    response = requests.get(image_url)
    image = Image.open(BytesIO(response.content)).convert("RGB")
    resized_image = image.resize(size)

    buffered = BytesIO()
    resized_image.save(buffered, format="JPEG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{img_base64}"
