import json

from common.execution_registry import execution_handler
from rag.retriever import Retriever
from rag.reranker import Reranker
from rag.types import RAGContext
from common.vector_contract import load_vector_candidates
from lib import telemetry
from services.embedding_service import get_embedding_service


@execution_handler("search", preload=get_embedding_service)
def search_snippets(payload) -> dict:
    ctx = RAGContext(
        query=payload["query"],
        limit=payload["limit"],
        score_threshold=payload.get("score_threshold"),
        candidates=load_vector_candidates(payload),
    )

    with telemetry.span("Retrieve documents", attributes={"gen_ai.operation.name": "retrieval"}) as current:
        ctx = Retriever().run(ctx)
        ctx = Reranker().run(ctx)
        source = ctx.ranked_chunks if ctx.ranked_chunks else ctx.chunks
        if telemetry.captures_inference_content(current):
            current.set_attribute("gen_ai.retrieval.query.text", ctx.query)
            documents = [
                {"id": f"{chunk.metadata['source_id']}:{chunk.metadata['part_number']}", "score": chunk.score}
                for chunk in source
                if "source_id" in chunk.metadata and "part_number" in chunk.metadata
            ]
            current.set_attribute("gen_ai.retrieval.documents", json.dumps(documents))
    return {"results": [
        {"text": c.text, "score": c.score, "metadata": c.metadata}
        for c in source
    ]}
