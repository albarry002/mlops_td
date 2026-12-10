from fastapi import FastAPI
from pymongo import MongoClient

app = FastAPI()

client = MongoClient("localhost", 27017)
db = client.test_database
collection = db.test_collection


@app.get("/")
def read_root():
    return {"message": "Hello World"}


@app.get("/add/{fruit}")
def add_fruit(fruit: str):
    collection.insert_one({"fruit": fruit})
    return list(collection.find({}, {"_id": False}))


@app.get("/list")
def list_fruits():
    return list(collection.find({}, {"_id": False}))