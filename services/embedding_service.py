from contextlib import contextmanager
from sentence_transformers import SentenceTransformer
from threading import Lock
from typing import List
from utils.device import get_device
from lib.llm.config import get_task_config
from lib import telemetry
from common.vector_contract import EMBEDDING_DIMENSIONS


class EmbeddingService:
    """Centralized, multilingual embedding service.

    Single service for every table (workspace RAG, assistant folder files
    and personal memory): they all share the same model and the same 768-dim
    geometry. E5 is asymmetric — passages and queries get distinct
    prefixes (``passage:`` / ``query:``) — so symmetric callers (e.g. dedupe by
    cosine similarity) must compare ``encode`` against ``encode``, never against
    ``encode_query``.
    """

    def __init__(self):
        task_config = get_task_config("embedding")
        self.model_name = task_config.get("model", "intfloat/multilingual-e5-base")
        self.device = get_device()
        self.model = SentenceTransformer(self.model_name, device=self.device)
        if self.model.get_embedding_dimension() != EMBEDDING_DIMENSIONS:
            raise ValueError(f"Embedding model dimension must match the vector schema ({EMBEDDING_DIMENSIONS})")
        self._inference_lock = Lock()

    def warm_up_batch(self) -> None:
        """Initialize padded GPU batches during explicit preload, outside user traces."""
        if self.device != "cuda":
            return
        with self._inference_lock:
            self.model.encode(
                ["query: opening hours", "query: What time does the library open on Saturday?"],
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def _encode(self, texts: List[str], normalize_embeddings: bool):
        with self._inference_lock, telemetry.inference_span(
            {"model": self.model_name}, "embeddings", provider="sentence-transformers", local=True,
        ) as current:
            embeddings = self.model.encode(texts, normalize_embeddings=normalize_embeddings)
            if current is not None:
                current.set_attribute("gen_ai.response.model", self.model_name)
                if embeddings.ndim > 1:
                    current.set_attribute("gen_ai.embeddings.dimension.count", int(embeddings.shape[-1]))
            return embeddings

    def encode(self, texts: List[str], normalize_embeddings: bool = True):
        """Encode passages (documents) with the E5 passage prefix."""
        prefixed = [f"passage: {t}" for t in texts]
        return self._encode(prefixed, normalize_embeddings)

    def encode_single(self, text: str, normalize_embeddings: bool = True):
        """Encode a single passage."""
        prefixed = f"passage: {text}"
        return self._encode([prefixed], normalize_embeddings)[0]

    def encode_queries(self, texts: List[str], normalize_embeddings: bool = True):
        """Encode independent E5 queries in input order with a single model call."""
        return self._encode([f"query: {text}" for text in texts], normalize_embeddings)

    def encode_query(self, text: str, normalize_embeddings: bool = True):
        return self.encode_queries([text], normalize_embeddings)[0]

    @contextmanager
    def share_device(self, model):
        """Park inactive weights in host RAM only when both models cannot fit."""
        import torch

        if self.device != "cuda" or model.device.type == "cuda":
            yield
            return
        with self._inference_lock:
            free, _ = torch.cuda.mem_get_info()
            # Leave room for attention buffers when scoring a padded batch.
            swap = free < model.get_memory_footprint() + 512 * 1024**2
            if swap:
                self.model.cpu()
                torch.cuda.empty_cache()
            try:
                model.to(self.device)
                yield
            finally:
                if swap:
                    model.cpu()
                    torch.cuda.empty_cache()
                    self.model.to(self.device)


# Singleton instance
_embedding_service = None
_embedding_service_lock = Lock()


def get_embedding_service() -> EmbeddingService:
    """Get the singleton embedding service instance"""
    global _embedding_service
    if _embedding_service is None:
        with _embedding_service_lock:
            if _embedding_service is None:
                _embedding_service = EmbeddingService()
    return _embedding_service
