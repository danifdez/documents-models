import json

from common.execution_registry import execution_handler
from rag.retriever import Retriever
from rag.reranker import Reranker
from rag.types import RAGContext
from common.vector_contract import load_vector_candidates, query_embedding_output
from lib import telemetry
from lib.llm.config import get_rag_config, get_task_config
from services.embedding_service import get_embedding_service


@execution_handler("search", preload=get_embedding_service)
def search_snippets(payload) -> dict:
    # Previously queued work must still use its frozen candidate set.
    if "vector_candidates" not in (payload.get("_input_artifacts") or {}):
        query = get_embedding_service().encode_query(payload["query"])
        result = query_embedding_output(query.tolist())
        if payload.get("retrievalProfile") == "ask":
            # Use the same local configuration as the generation worker.
            rag = get_rag_config()
            task = get_task_config("ask")
            limit = task.get("rag_default_limit", rag.get("default_limit", 5))
            threshold = task.get("rag_score_threshold", rag.get("score_threshold", 0.35))
            if threshold is not None and not -1 <= float(threshold) <= 1:
                raise ValueError("Invalid retrieval threshold")
            return {
                **result,
                "limit": max(1, min(int(limit), 100)),
                "score_threshold": float(threshold) if threshold is not None else None,
            }
        return result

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
