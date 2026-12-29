
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.chat_service import ChatService
from src.llm_generator import LLMGeneratorError


router = APIRouter(
    prefix="/api/chat",
    tags=["Chat"]
)

chat_service = ChatService()


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    document_ids: list[str] = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/ask")
def ask_question(request: ChatRequest):

    try:
        result = chat_service.answer_question(
            question=request.question,
            document_ids=request.document_ids,
            top_k=request.top_k,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except LLMGeneratorError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing your question."
        )
