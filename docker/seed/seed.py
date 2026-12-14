"""
seed/seed.py
────────────
Populates the five mock MongoDB databases (db_tickets, db_model, db_knowledge,
db_external_rag, db_squid) from the data_*.py files.

Usage:
    # After docker compose up -d
    python seed/seed.py

    # Custom MongoDB URL
    MONGO_URL=mongodb://root:example@localhost:27017/ python seed/seed.py

Each run drops and recreates the collections: safe to run repeatedly.
Edit data_tickets.py, data_model.py, data_knowledge.py, data_external_rag.py or
data_squid.py, then re-run this script to apply your changes.
"""

import os
import sys

from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# Allow running from project root or from seed/ directory
sys.path.insert(0, os.path.dirname(__file__))

from data_external_rag import DOCUMENTS as EXTERNAL_RAG_DOCUMENTS
from data_knowledge import DOCUMENTS
from data_model import FALLBACK_PREDICTION, ROUTING_RULES
from data_squid import GROUPS, ROUTING_TABLE
from data_tickets import INCIDENTS, KB_ARTICLES

MONGO_URL = os.getenv("MONGO_URL")
if not MONGO_URL:
    raise EnvironmentError("MONGO_URL is not set. Run: docker compose up -d first.")


def _connect() -> MongoClient:
    client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        print(f"✅ Connected to MongoDB at {MONGO_URL}")
    except ConnectionFailure:
        print(f"❌ Cannot reach MongoDB at {MONGO_URL}")
        print("   Make sure docker compose is running: docker compose up -d")
        sys.exit(1)
    return client


def seed_tickets(client: MongoClient) -> None:
    """Replace db_tickets: incidents (data_tickets.INCIDENTS) and kb_articles (KB_ARTICLES), then
    unique indexes on number, incidentId, partnerIncidentId and sys_id. Read by
    docker/mock-tickets/app.py."""
    db = client["db_tickets"]
    print("\n── db_tickets ─────────────────────────────────────────")

    db["incidents"].drop()
    db["incidents"].insert_many(INCIDENTS)
    print(f"   incidents   : {len(INCIDENTS)} documents")

    db["kb_articles"].drop()
    db["kb_articles"].insert_many(KB_ARTICLES)
    print(f"   kb_articles : {len(KB_ARTICLES)} documents")

    # Indexes for common query patterns
    db["incidents"].create_index("number", unique=True)
    db["incidents"].create_index("incidentId", unique=True)
    db["incidents"].create_index("partnerIncidentId", unique=True)
    db["kb_articles"].create_index("sys_id", unique=True)
    print("   indexes     : created")


def seed_model(client: MongoClient) -> None:
    """Replace db_model: routing_rules (data_model.ROUTING_RULES, unique on keyword) and the config
    document "fallback" (FALLBACK_PREDICTION) that docker/mock-model/app.py returns when no keyword
    matches."""
    db = client["db_model"]
    print("\n── db_model ──────────────────────────────────────────────")

    db["routing_rules"].drop()
    db["routing_rules"].insert_many(ROUTING_RULES)
    print(f"   routing_rules : {len(ROUTING_RULES)} documents")

    db["config"].drop()
    db["config"].insert_one({"_id": "fallback", **FALLBACK_PREDICTION})
    print(f"   config        : fallback prediction stored")

    db["routing_rules"].create_index("keyword", unique=True)
    print("   indexes       : created")


def seed_knowledge(client: MongoClient) -> None:
    """Replace db_knowledge.documents (data_knowledge.DOCUMENTS, unique on document_id, indexed on
    category), the articles docker/mock-knowledge/app.py searches."""
    db = client["db_knowledge"]
    print("\n── db_knowledge ──────────────────────────────────────────")

    db["documents"].drop()
    db["documents"].insert_many(DOCUMENTS)
    print(f"   documents : {len(DOCUMENTS)} documents")

    db["documents"].create_index("document_id", unique=True)
    db["documents"].create_index("category")
    print("   indexes   : created")


def seed_external_rag(client: MongoClient) -> None:
    """Replace db_external_rag.documents (data_external_rag.DOCUMENTS), the index that
    docker/mock-external-rag/app.py searches. No indexes: the mock scans the whole collection."""
    db = client["db_external_rag"]
    print("\n── db_external_rag ───────────────────────────────────────")

    db["documents"].drop()
    db["documents"].insert_many(EXTERNAL_RAG_DOCUMENTS)
    print(f"   documents : {len(EXTERNAL_RAG_DOCUMENTS)} documents")


def seed_squid(client: MongoClient) -> None:
    """Collection names here are placeholders (data_squid.py's own docstring)
    until the real Squid configNames are known (an open item of the
    ITSM-integration contract migration). Must match cfg.squid.routing_config_name/group_config_name
    for agent/squid.py and agent/support.py's Squid-backed routes to resolve
    anything locally."""
    db = client["db_squid"]
    print("\n── db_squid ──────────────────────────────────────────────")

    db["routing_table"].drop()
    db["routing_table"].insert_many(ROUTING_TABLE)
    print(f"   routing_table : {len(ROUTING_TABLE)} documents")

    db["groups"].drop()
    db["groups"].insert_many(GROUPS)
    print(f"   groups        : {len(GROUPS)} documents")

    db["groups"].create_index("name", unique=True)
    print("   indexes       : created")


def main() -> None:
    """Seed the five mock databases in turn (tickets, model, knowledge, external RAG, Squid); exits
    with status 1 when MongoDB cannot be reached (_connect)."""
    print("Service Databases Mock — Database Seed Script")
    print("=" * 50)

    client = _connect()

    seed_tickets(client)
    seed_model(client)
    seed_knowledge(client)
    seed_external_rag(client)
    seed_squid(client)

    client.close()

    print("\n" + "=" * 50)
    print("✅ All databases seeded successfully.")
    print("   Start the gateway: uvicorn main:app --reload --port 8000")


if __name__ == "__main__":
    main()
