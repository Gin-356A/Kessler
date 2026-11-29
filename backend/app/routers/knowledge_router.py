import anyio
from fastapi import APIRouter, HTTPException

from app.models.knowledge_base_retrieval import (
    KnowledgeRetrievalRequest,
    KnowledgeRetrievalResponse,
    KnowledgeStatusResponse,
)
from app.services import kb_indexing_service, kb_lexical_service, kb_processing_service, kb_retrieval_service

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge"])


@router.get("/status", response_model=KnowledgeStatusResponse)
def get_knowledge_status() -> KnowledgeStatusResponse:
    return kb_retrieval_service.get_retrieval_status()


@router.post("/retrieve", response_model=KnowledgeRetrievalResponse)
async def retrieve_knowledge_evidence(request: KnowledgeRetrievalRequest) -> KnowledgeRetrievalResponse:
    try:
        return await anyio.to_thread.run_sync(kb_retrieval_service.retrieve_evidence, request)
    except kb_lexical_service.QueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except kb_retrieval_service.RetrievalSaturationError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (
        kb_retrieval_service.RetrievalUnavailableError,
        kb_indexing_service.IndexingError,
        kb_processing_service.ProcessingError,
    ) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
