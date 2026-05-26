"""SQLite conversation history storage."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path


class ConversationHistory:
    """Store and retrieve conversation history."""

    def __init__(self, db_path: str = "data/history.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        """Create tables if they don't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        self.conn.commit()

    def create_conversation(self) -> int:
        """Create a new conversation and return its ID."""
        cursor = self.conn.execute(
            "INSERT INTO conversations (created_at) VALUES (?)",
            (datetime.now().isoformat(),),
        )
        self.conn.commit()
        return cursor.lastrowid

    def add_message(self, conversation_id: int, role: str, content: str, metadata: dict | None = None):
        """Add a message to a conversation."""
        self.conn.execute(
            "INSERT INTO messages (conversation_id, role, content, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, json.dumps(metadata) if metadata else None, datetime.now().isoformat()),
        )
        self.conn.commit()

    def get_messages(self, conversation_id: int) -> list[dict]:
        """Get all messages in a conversation."""
        cursor = self.conn.execute(
            "SELECT role, content, metadata, created_at FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        return [
            {
                "role": row[0],
                "content": row[1],
                "metadata": json.loads(row[2]) if row[2] else None,
                "created_at": row[3],
            }
            for row in cursor.fetchall()
        ]

    def close(self):
        """Close the database connection."""
        self.conn.close()
