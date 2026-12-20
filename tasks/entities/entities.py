"""Self-contained steps for the durable entity-extraction workflow."""

import math
from numbers import Real
from threading import Lock
from typing import Any, Dict, List

from common.execution_registry import execution_handler
from lib.llm.config import get_task_config
from lib.llm.text import strip_dense_blobs

_ALLOWED_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "NORP",
    "EVENT",
    "FAC",
    "PRODUCT",
    "WORK_OF_ART",
    "LANGUAGE",
    "LAW",
}
_MODEL_LABELS = {
    "PER": "PERSON",
    "ORG": "ORG",
    "LOC": "LOC",
}
_entity_pipelines: Dict[tuple, Any] = {}
_entity_pipeline_lock = Lock()
_entity_inference_lock = Lock()


def _get_entity_pipeline(config: Dict[str, Any]):
    model_name = str(
        config.get("model") or "Davlan/xlm-roberta-base-ner-hrl"
    )
    revision = config.get("model_revision")
    device = str(config.get("device") or "cpu")
    key = (model_name, revision, device)
    if key not in _entity_pipelines:
        with _entity_pipeline_lock:
            if key not in _entity_pipelines:
                from transformers import (
                    AutoModelForTokenClassification,
                    AutoTokenizer,
                    pipeline as hf_pipeline,
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    model_name,
                    revision=revision,
                    fix_mistral_regex=True,
                )
                model = AutoModelForTokenClassification.from_pretrained(
                    model_name,
                    revision=revision,
                )
                _entity_pipelines[key] = hf_pipeline(
                    "token-classification",
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    aggregation_strategy="simple",
                )
    return _entity_pipelines[key]


def _text_windows(content: str, tokenizer: Any, stride: int) -> List[tuple]:
    encoded = tokenizer(
        content,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    offsets = encoded.get("offset_mapping")
    if not isinstance(offsets, list) or not offsets:
        return [(0, content)]

    max_length = int(getattr(tokenizer, "model_max_length", 512))
    special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
    window_tokens = max_length - special_tokens
    if window_tokens < 1 or stride < 0 or stride >= window_tokens:
        raise ValueError("entity-extraction-map stride is invalid")
    if len(offsets) <= window_tokens:
        return [(0, content)]

    windows: List[tuple] = []
    step = window_tokens - stride
    for token_start in range(0, len(offsets), step):
        token_end = min(token_start + window_tokens, len(offsets))
        char_start = int(offsets[token_start][0])
        char_end = int(offsets[token_end - 1][1])
        windows.append((char_start, content[char_start:char_end]))
        if token_end == len(offsets):
            break
    return windows


def _adjust_window_spans(window_result, window_start):
    for item in window_result:
        if not isinstance(item, dict):
            continue
        adjusted = dict(item)
        if isinstance(adjusted.get("start"), int):
            adjusted["start"] += window_start
        if isinstance(adjusted.get("end"), int):
            adjusted["end"] += window_start
        yield adjusted


def _confidence(item: Dict[str, Any]) -> float:
    value = item.get("score")
    if (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0 <= value <= 1
    ):
        return float(value)
    return 0.0


def _merge_word_fragments(window_result, content):
    """Repair consecutive same-label predictions split inside a single word."""
    merged = []
    for item in window_result:
        if not isinstance(item, dict):
            continue
        current = dict(item)
        if merged:
            previous = merged[-1]
            boundary = current.get("start")
            if (
                isinstance(boundary, int)
                and 0 < boundary < len(content)
                and previous.get("end") == boundary
                and previous.get("entity_group") == current.get("entity_group")
                and previous.get("entity_group") in _MODEL_LABELS
                and content[boundary - 1].isalnum()
                and content[boundary].isalnum()
                and isinstance(previous.get("start"), int)
                and isinstance(current.get("end"), int)
                and previous["start"] < boundary < current["end"] <= len(content)
            ):
                left_length = boundary - previous["start"]
                right_length = current["end"] - boundary
                previous["score"] = (
                    _confidence(previous) * left_length
                    + _confidence(current) * right_length
                ) / (left_length + right_length)
                previous["end"] = current["end"]
                previous["word"] = content[previous["start"]:previous["end"]]
                continue
        merged.append(current)
    return merged


def _classify_windows(safe_content, classifier, stride):
    parsed: List[Dict[str, Any]] = []
    with _entity_inference_lock:
        for window_start, window in _text_windows(
            safe_content,
            classifier.tokenizer,
            stride,
        ):
            window_result = classifier(window)
            if not isinstance(window_result, list):
                raise ValueError(
                    "entity-extraction-map classifier returned an invalid result"
                )
            merged = _merge_word_fragments(window_result, window)
            parsed.extend(_adjust_window_spans(merged, window_start))
    return parsed


def _mention_text(item, content, start, end):
    if (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start < end <= len(content)
    ):
        return content[start:end].strip()
    return str(item.get("word") or "").replace("▁", " ").strip()


def _extract_entities(
    content: str,
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    safe_content = strip_dense_blobs(content).strip()
    if not safe_content:
        raise ValueError("entity-extraction-map requires non-empty content")
    max_input_words = int(config.get("max_input_words", 1500))
    if len(safe_content.split()) > max_input_words:
        raise ValueError("entity-extraction-map content exceeds its word budget")

    classifier = _get_entity_pipeline(config)
    parsed = _classify_windows(safe_content, classifier, int(config.get("stride", 64)))
    ignored = {
        str(entity_type).strip().upper()
        for entity_type in config.get("ignored_entity_types", [])
    }
    result: List[Dict[str, Any]] = []
    seen_spans: Dict[tuple, int] = {}
    for item in parsed:
        model_label = str(
            item.get("entity_group") or item.get("entity") or ""
        ).strip().upper()
        entity = _MODEL_LABELS.get(model_label)
        if not entity or entity in ignored:
            continue

        start = item.get("start")
        end = item.get("end")
        word = _mention_text(item, safe_content, start, end)
        if not word:
            continue
        candidate: Dict[str, Any] = {"word": word, "entity": entity}
        if "score" in item:
            candidate["score"] = _confidence(item)
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(safe_content):
            candidate.update(start=start, end=end)
            span_key = (start, end)
            if span_key in seen_spans:
                index = seen_spans[span_key]
                if _confidence(candidate) > _confidence(result[index]):
                    result[index] = candidate
                continue
            seen_spans[span_key] = len(result)
        result.append(candidate)
    max_entities = int(config.get("max_entities", 200))
    return [
        {key: value for key, value in entry.items() if key not in ("start", "end")}
        for entry in _remove_nested_mentions(result)[:max_entities]
    ]


def _remove_nested_mentions(
    entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Remove partial predictions contained in the same source occurrence."""
    result = []
    for entry in entities:
        start, end = entry.get("start"), entry.get("end")
        if isinstance(start, int) and isinstance(end, int) and any(
            entry["entity"] == other["entity"]
            and isinstance(other_start := other.get("start"), int)
            and isinstance(other_end := other.get("end"), int)
            and other_start <= start < end <= other_end
            and (other_start < start or end < other_end)
            for other in entities
        ):
            continue
        result.append(entry)
    return result


def _dedupe(entities: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Choose the label supported by the most confidence across occurrences."""
    names: Dict[str, str] = {}
    evidence: Dict[str, Dict[str, float]] = {}
    for entry in entities:
        key = entry["word"].casefold()
        names.setdefault(key, entry["word"])
        labels = evidence.setdefault(key, {})
        label = entry["entity"]
        labels[label] = labels.get(label, 0.0) + _confidence(entry)
    return [
        {"word": names[key], "entity": max(labels, key=lambda label: labels[label])}
        for key, labels in evidence.items()
    ]


@execution_handler(
    "entity-extraction-map",
    preload=lambda: _get_entity_pipeline(get_task_config("entity-extraction-map")),
)
def entity_extraction_map(payload: Dict[str, Any]) -> Dict[str, Any]:
    content = payload.get("content")
    if not isinstance(content, str):
        raise ValueError("entity-extraction-map content must be a string")
    return {
        "entities": _extract_entities(
            content,
            get_task_config("entity-extraction-map"),
        )
    }


@execution_handler("entity-extraction-reduce")
def entity_extraction_reduce(payload: Dict[str, Any]) -> Dict[str, Any]:
    partials = payload.get("partials")
    if not isinstance(partials, list) or not partials:
        raise ValueError("entity-extraction-reduce requires partials")

    entities: List[Dict[str, Any]] = []
    for partial in partials:
        if not isinstance(partial, list):
            raise ValueError("entity-extraction-reduce partials must be arrays")
        for entry in partial:
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("word"), str)
                or not entry["word"].strip()
                or entry.get("entity") not in _ALLOWED_LABELS
            ):
                raise ValueError("entity-extraction-reduce received an invalid entity")
            entities.append({
                "word": entry["word"].strip(),
                "entity": entry["entity"],
                "score": _confidence(entry),
            })
    return {"entities": _dedupe(entities)}
