"""Rank immutable retrieval groups. Only scores cross back to Backend."""

from functools import lru_cache
import json
import math

from common.execution_registry import execution_handler
from lib import telemetry
from lib.llm.config import get_task_config
from services.embedding_service import get_embedding_service


class CrossEncoder:
    def __init__(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        config = get_task_config("search-rank")
        self.name = config["model"]
        self.max_length = config["max_length"]
        self.batch_size = config["batch_size"]
        self.device = get_embedding_service().device
        self.tokenizer = AutoTokenizer.from_pretrained(self.name, revision=config.get("revision"))
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.name, revision=config.get("revision"),
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
        ).eval()

    def score(self, query: str, texts: list[str]) -> list[float]:
        import torch

        scores = []
        with torch.inference_mode():
            for offset in range(0, len(texts), self.batch_size):
                pairs = [(query, text) for text in texts[offset:offset + self.batch_size]]
                tokens = self.tokenizer(
                    pairs, return_tensors="pt", padding=True,
                    truncation=True, max_length=self.max_length,
                ).to(self.device)
                values = self.model(**tokens).logits.flatten().float().sigmoid().cpu().tolist()
                if len(values) != len(pairs) or not all(map(math.isfinite, values)):
                    raise ValueError("Invalid cross-encoder output")
                scores.extend(values)
        return scores


@lru_cache(maxsize=1)
def _encoder() -> CrossEncoder:
    return CrossEncoder()


def _warm_up() -> None:
    encoder = _encoder()
    with get_embedding_service().share_device(encoder.model):
        encoder.score("opening hours", ["The library opens at nine.", "Weekend hours"])


def _ranking_text(hit: dict) -> str:
    title = (hit.get("sourceName") or "").strip()
    text = hit["text"]
    return f"{title}\n{text}" if title else text


def _rank(encoder: CrossEncoder, query: str, group: dict) -> list[float]:
    texts = [_ranking_text(hit) for hit in group["hits"]]
    if not texts:
        return []
    with telemetry.inference_span(
        {"model": encoder.name}, "rerank", provider="transformers", local=True,
    ) as current:
        scores = encoder.score(query, texts)
        if current is not None:
            current.set_attribute("gen_ai.response.model", encoder.name)
        return scores


@execution_handler("search-rank", preload=_warm_up)
def rank_candidates(payload):
    query = payload["query"]
    queries = query if isinstance(query, list) else [query]
    groups = json.loads(payload["_input_artifacts"]["search_candidates"])["groups"]
    if not 1 <= len(queries) <= 20 or len(queries) != len(groups):
        raise ValueError("Expected one candidate group per query")
    if not any(group["hits"] for group in groups):
        return {"scores": [[] for _ in queries]}
    encoder = _encoder()
    with get_embedding_service().share_device(encoder.model):
        return {"scores": [_rank(encoder, q, group) for q, group in zip(queries, groups, strict=True)]}
