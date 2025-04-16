from pymongo import MongoClient
from pymongo.server_api import ServerApi

from urllib.parse import quote_plus
import os
from dotenv import load_dotenv

load_dotenv()  # .env 파일 로드

username = os.getenv("MONGO_USER")
password = quote_plus(os.getenv("MONGO_PASS"))  # 특수문자 인코딩
uri = f"mongodb+srv://{username}:{password}@imagevector.wonp5c6.mongodb.net/?appName=ImageVector"

client = MongoClient(uri, server_api=ServerApi('1'))

# Send a ping to confirm a successful connection
try:
    client.admin.command('ping')
    print("Pinged your deployment. You successfully connected to MongoDB!")
except Exception as e:
    print(e)