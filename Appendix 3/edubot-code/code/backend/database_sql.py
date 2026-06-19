import json
import os
import sqlite3
import uuid
from datetime import datetime

DB_PATH = "db/code_local.db"


def init_sql_db():
    os.makedirs("db", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Store chat sessions
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL,
            title TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Store audit log & messages
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT NOT NULL, -- 'user' or 'assistant'
            content TEXT NOT NULL,
            sources TEXT, -- sources list stored as JSON (filenames, pages)
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES chat_sessions (session_id)
        )
    """)
    conn.commit()
    conn.close()


def save_message_to_db(session_id, tenant_id, role, content, sources=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # If it's a new session, register it
    cursor.execute(
        "INSERT OR IGNORE INTO chat_sessions (session_id, tenant_id, title) VALUES (?, ?, ?)",
        (session_id, tenant_id, content[:50] + "..."),
    )

    # Insert message
    cursor.execute(
        """
        INSERT INTO messages (session_id, role, content, sources)
        VALUES (?, ?, ?, ?)
    """,
        (session_id, role, content, json.dumps(sources) if sources else None),
    )

    conn.commit()
    conn.close()


def get_chat_history(session_id, limit=20):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT role, content FROM messages 
        WHERE session_id = ? 
        ORDER BY timestamp ASC LIMIT ?
    """,
        (session_id, limit),
    )
    rows = cursor.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1]} for r in rows]
