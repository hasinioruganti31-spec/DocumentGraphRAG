
"""SQLite database for Document GraphRAG document management."""

import sqlite3
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_DIR = PROJECT_ROOT / "data" / "database"
DATABASE_PATH = DATABASE_DIR / "documents.db"


class DocumentDatabase:

    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def get_connection(self):
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize_database(self):
        with self.get_connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    total_pages INTEGER DEFAULT 0,
                    total_chunks INTEGER DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    error_message TEXT
                )
            """)

    def add_document(self, document_id, original_filename, stored_path):
        uploaded_at = datetime.now(timezone.utc).isoformat()

        with self.get_connection() as connection:
            connection.execute("""
                INSERT INTO documents (
                    document_id,
                    original_filename,
                    stored_path,
                    status,
                    uploaded_at
                )
                VALUES (?, ?, ?, 'uploaded', ?)
            """, (
                document_id,
                original_filename,
                str(stored_path),
                uploaded_at
            ))

    def update_status(
        self,
        document_id,
        status,
        total_pages=None,
        total_chunks=None,
        error_message=None
    ):
        with self.get_connection() as connection:
            connection.execute("""
                UPDATE documents
                SET status = ?,
                    total_pages = COALESCE(?, total_pages),
                    total_chunks = COALESCE(?, total_chunks),
                    error_message = ?
                WHERE document_id = ?
            """, (
                status,
                total_pages,
                total_chunks,
                error_message,
                document_id
            ))

    def get_all_documents(self):
        with self.get_connection() as connection:
            rows = connection.execute("""
                SELECT * FROM documents
                ORDER BY uploaded_at DESC
            """).fetchall()

        return [dict(row) for row in rows]

    def get_document(self, document_id):
        with self.get_connection() as connection:
            row = connection.execute("""
                SELECT * FROM documents
                WHERE document_id = ?
            """, (document_id,)).fetchone()

        return dict(row) if row else None

    def delete_document_record(self, document_id):
        with self.get_connection() as connection:
            connection.execute("""
                DELETE FROM documents
                WHERE document_id = ?
            """, (document_id,))


if __name__ == "__main__":
    database = DocumentDatabase()
    print("Document database initialized successfully.")
    print(f"Database location: {database.db_path}")
