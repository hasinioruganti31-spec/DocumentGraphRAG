from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks

from backend.app.services.document_service import DocumentService
from backend.app.services.ingestion_service import IngestionService

router = APIRouter(
    prefix="/api/documents",
    tags=["Documents"]
)

document_service = DocumentService()
ingestion_service = IngestionService()


@router.post("/upload")
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    result = await document_service.upload_document(file)

    document_id = result["document_id"]

    background_tasks.add_task(
        ingestion_service.process_document,
        document_id
    )

    result["status"] = "processing"
    result["message"] = "PDF uploaded. GraphRAG processing has started."

    return result


@router.get("/")
def list_documents():
    return {
        "documents": document_service.list_documents()
    }


@router.get("/{document_id}")
def get_document(document_id: str):
    document = document_service.get_document(document_id)

    if not document:
        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    return document