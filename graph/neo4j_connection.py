"""graph/neo4j_connection.py — Neo4j driver singleton."""

import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

load_dotenv()

_driver = None


def get_driver():
    """Return a cached Neo4j driver, creating it on first call."""
    global _driver
    if _driver is None:
        uri      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
        user     = os.getenv("NEO4J_USER",     "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "password")
        _driver = GraphDatabase.driver(uri, auth=(user, password))
    return _driver


def close_driver() -> None:
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None


def test_connection() -> bool:
    """Return True if Neo4j is reachable, False otherwise."""
    try:
        get_driver().verify_connectivity()
        return True
    except Exception:
        return False
