from typing import List, Any
from rag.types import RAGContext
from rag.retriever import Retriever
from rag.reranker import Reranker
from rag.context_builder import ContextBuilder
from rag.prompt_builder import PromptBuilder
from rag.generator import Generator


class RAGPipeline:
    """Chains a list of stage modules, each with a .run(ctx) method."""

    def __init__(self, stages: List[Any]):
        self.stages = stages

    def run(self, ctx: RAGContext) -> RAGContext:
        for stage in self.stages:
            ctx = stage.run(ctx)
        return ctx


def create_ask_pipeline(*, retrieved: bool = False) -> RAGPipeline:
    """Retrieve, rerank, build the supplied context, and generate."""
    return RAGPipeline([
        *([] if retrieved else [Retriever()]),
        Reranker(preserve_order=retrieved),
        ContextBuilder(),
        PromptBuilder(),
        Generator(),
    ])
