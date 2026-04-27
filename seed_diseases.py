"""
Seed the MongoDB 'diseases' collection with prevention tips from disease_knowledge.json.
Run once:  python seed_diseases.py
"""
import json, asyncio, os
from motor.motor_asyncio import AsyncIOMotorClient
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DB_NAME = os.getenv("DB_NAME", "leafai")
JSON_PATH = os.path.join(os.path.dirname(__file__), "disease_knowledge.json")


async def seed():
    client = AsyncIOMotorClient(MONGODB_URI)
    db = client[DB_NAME]
    collection = db["diseases"]

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        diseases = json.load(f)

    # Upsert each disease (won't duplicate on re-run)
    for d in diseases:
        await collection.update_one(
            {"class_name": d["class_name"]},
            {"$set": d},
            upsert=True
        )
        print(f"  ✓ {d['display_name']}")

    print(f"\nDone — {len(diseases)} diseases seeded into '{DB_NAME}.diseases'")
    client.close()


if __name__ == "__main__":
    asyncio.run(seed())
