import hashlib
import json
import logging
from common.execution_registry import execution_handler
from rag.pipeline import create_ask_pipeline
from rag.types import RAGContext, RetrievedChunk
from lib.llm.config import get_rag_config, get_task_config
from common.vector_contract import load_vector_candidates
from lib.execution.output_artifact import HandlerOutput, json_output_artifact

logger = logging.getLogger(__name__)


@execution_handler("ask")
def ask_question(payload) -> HandlerOutput:
    rag = get_rag_config()
    task = get_task_config("ask")

    logger.info("ASK payload: question='%s', projectId=%s", payload.get("question"), payload.get("projectId"))

    selected = (payload.get("_input_artifacts") or {}).get("retrieved_passages")
    # Old queued assignments already have a frozen vector snapshot.
    candidates = load_vector_candidates(payload) if selected is None else []
    ctx = RAGContext(
        query=payload["question"],
        limit=task.get("rag_default_limit", rag.get("default_limit", 5)),
        max_tokens=task.get("rag_max_tokens", rag.get("max_tokens", 1000)),
        score_threshold=task.get("rag_score_threshold", rag.get("score_threshold", 0.35)),
        candidates=candidates,
        graph_context=payload.get("graphContext") or [],
        provided_context=str(payload.get("context") or ""),
    )

    candidate_count = len(candidates)
    if selected is not None:
        snapshot = json.loads(selected)
        candidate_count = snapshot["candidateCount"]
        ctx.chunks = [
            RetrievedChunk(text=hit["text"], score=hit["score"], metadata=hit["metadata"],
                           context=hit.get("context"))
            for hit in snapshot["hits"]
        ]
    pipeline = create_ask_pipeline(retrieved=selected is not None)
    ctx = pipeline.run(ctx)

    logger.info("ASK retriever: %d chunks, scores=%s", len(ctx.chunks), [round(c.score, 3) for c in ctx.chunks[:5]])
    logger.info("ASK graph_context: %d triples", len(ctx.graph_context))
    if ctx.graph_context:
        for t in ctx.graph_context[:10]:
            logger.info("  GRAPH: %s -[%s]-> %s", t.get("source"), t.get("predicate"), t.get("target"))
    logger.info("ASK context_text length: %d chars", len(ctx.context_text))
    logger.info("ASK prompt length: %d chars", len(ctx.prompt))
    logger.info("ASK response (%d chars): %s", len(ctx.response), ctx.response[:300] if ctx.response else "(empty)")

    evidence = {
        "schemaVersion": "rag-context/1",
        "candidateCount": candidate_count,
        "retrieved": [_chunk_identity(chunk) for chunk in ctx.chunks],
        "ranked": [_chunk_identity(chunk) for chunk in ctx.ranked_chunks],
        "relationshipCount": len(ctx.graph_context),
        "contextChars": len(ctx.context_text),
        "contextSha256": _text_hash(ctx.context_text),
    }
    response = ctx.response or "No relevant information was found to answer this question."
    return HandlerOutput({"response": response}, [
        json_output_artifact("rag_context", "rag_context_evidence", evidence),
    ])


def _chunk_identity(chunk):
    return {"sourceId": chunk.metadata.get("source_id"),
            "textSha256": _text_hash(chunk.text), "score": str(chunk.score)}


def _text_hash(value):
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()
