
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes.documents import router as documents_router
from backend.app.routes.chat import router as chat_router


app = FastAPI(
    title="Document GraphRAG API",
    description=(
        "Knowledge Graph Enhanced Retrieval Augmented Generation "
        "for Document Question Answering"
    ),
    version="1.0.0",
)


# Allow the React frontend to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routers.
app.include_router(documents_router)
app.include_router(chat_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to Document GraphRAG API",
        "status": "running",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Document GraphRAG",
        "version": "1.0.0",
    }
