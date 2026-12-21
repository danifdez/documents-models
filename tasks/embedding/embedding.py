from common.execution_registry import execution_handler
from services.embedding_service import get_embedding_service

@execution_handler("embedding", preload=get_embedding_service)
def create_embedding(payload) -> dict:
    embedding_service = get_embedding_service()
    query_embedding = embedding_service.encode_single(payload["text"])

    return { "results": query_embedding.tolist() }
