"""Apply the task and call-specific settings for summary inference."""

from lib.llm.config import llm_params_for
from services.llm_service import get_llm_service


def call_settings(task, role):
    return {**task, **task.get("inference_calls", {}).get(role, {})}


def generation_settings(settings, max_tokens):
    result = {
        "max_tokens": int(settings.get("max_tokens", max_tokens)),
        "temperature": float(settings.get("temperature", 0.0)),
        "seed": int(settings.get("seed", 0)),
    }
    sampling = {
        key: settings[key]
        for key in ("top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")
        if key in settings
    }
    if sampling:
        result["sampling_overrides"] = sampling
    return result


def call_model(task, role, default):
    override = task.get("inference_calls", {}).get(role, {})
    if "model" in override or "model_path" in override:
        settings = {**task, **override}
        if "model" in override and "model_path" not in override:
            settings.pop("model_path", None)
        return get_llm_service(**llm_params_for(settings))
    return default
