
import uuid
from pathlib import Path

from fastapi import UploadFile, HTTPException

from src.database import DocumentDatabase


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"

DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


class DocumentService:

    def __init__(self):
        self.database = DocumentDatabase()

    async def upload_document(self, file: UploadFile):

        # Validate filename
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="No filename provided."
            )

        if Path(file.filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported."
            )

        # Read uploaded file
        file_content = await file.read()

        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded PDF is empty."
            )

        # Validate PDF header
        if not file_content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        # Generate unique document ID
        document_id = f"doc_{uuid.uuid4().hex}"

        # Save using unique ID, not original filename
        stored_path = DOCUMENTS_DIR / f"{document_id}.pdf"

        try:
            with stored_path.open("xb") as pdf_file:
                pdf_file.write(file_content)

            self.database.add_document(
                document_id=document_id,
                original_filename=Path(file.filename).name,
                stored_path=stored_path
            )

            return {
                "document_id": document_id,
                "filename": Path(file.filename).name,
                "status": "uploaded",
                "message": "PDF uploaded successfully."
            }

        except Exception:
            if stored_path.exists():
                stored_path.unlink()
            raise

    def list_documents(self):
        return self.database.get_all_documents()

    def get_document(self, document_id):
        return self.database.get_document(document_id)
