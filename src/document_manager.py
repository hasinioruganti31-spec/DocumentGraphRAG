
"""Document upload and management for Document GraphRAG."""

import uuid
from pathlib import Path

try:
    from src.database import DocumentDatabase
except ModuleNotFoundError:
    from database import DocumentDatabase


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = PROJECT_ROOT / "data" / "documents"


class DocumentManager:

    def __init__(self):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        self.database = DocumentDatabase()

    def upload_document(self, uploaded_file):
        original_filename = Path(uploaded_file.name).name

        if not original_filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported.")

        existing_documents = self.database.get_all_documents()

        if any(
            document["original_filename"].lower() == original_filename.lower()
            for document in existing_documents
        ):
            raise ValueError(
                f"A document named '{original_filename}' is already registered."
            )

        document_id = f"doc_{uuid.uuid4().hex}"
        stored_path = UPLOAD_DIR / f"{document_id}.pdf"

        try:
            file_bytes = uploaded_file.getvalue()

            if not file_bytes:
                raise ValueError("The uploaded PDF is empty.")

            if not file_bytes.startswith(b"%PDF-"):
                raise ValueError("The uploaded file is not a valid PDF.")

            with stored_path.open("xb") as file:
                file.write(file_bytes)

            self.database.add_document(
                document_id=document_id,
                original_filename=original_filename,
                stored_path=stored_path
            )

            return self.database.get_document(document_id)

        except Exception:
            stored_path.unlink(missing_ok=True)
            raise

    def list_documents(self):
        return self.database.get_all_documents()

    def get_document(self, document_id):
        return self.database.get_document(document_id)


if __name__ == "__main__":
    manager = DocumentManager()
    print("Document manager initialized successfully.")
    print("Registered documents:", len(manager.list_documents()))

