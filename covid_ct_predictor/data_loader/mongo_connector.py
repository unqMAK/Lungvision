from pymongo import MongoClient
import time
import logging

def connect_to_mongodb(db_name='lung_segmentation_db', collection_name='ct_cases', uri='mongodb://localhost:27017/', max_retries=3):
    for attempt in range(max_retries):
        try:
            client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            client.server_info()
            db = client[db_name]
            collection = db[collection_name]
            logging.info("Successfully connected to MongoDB")
            return collection
        except Exception as e:
            if attempt < max_retries - 1:
                logging.warning(f"MongoDB connection attempt {attempt+1} failed: {e}. Retrying...")
                time.sleep(2)
            else:
                logging.error(f"Failed to connect to MongoDB after {max_retries} attempts: {e}")
                return None 