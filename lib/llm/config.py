"""
Configuration loader.

Loads general configuration from config/config.json and task
configuration from config/tasks.json.
If either file does not exist, it is created from the corresponding
default in common/.
Per-task overrides can be placed in config/tasks/<task-name>/config.json.
"""

import json
import math
import logging
import os
import shutil
import sys
import tempfile

logger = logging.getLogger(__name__)

# When packaged with PyInstaller (standalone), bundled data files (common/,
# config/, tasks/*) live under sys._MEIPASS; in a dev checkout they sit next to
# this module's parent directory.
_FROZEN = getattr(sys, 'frozen', False)
if _FROZEN:
    _PROJECT_DIR = sys._MEIPASS  # type: ignore[attr-defined]
else:
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # This module lives at core/lib/llm/; the project root (holding config/,
    # common/, tasks/, models/) is two levels up.
    _PROJECT_DIR = os.path.abspath(os.path.join(_BASE_DIR, '..', '..'))

_CONFIG_DIR = os.path.join(_PROJECT_DIR, 'config')
_CONFIG_FILENAME = 'config.json'
_CONFIG_DEFAULT = os.path.join(_PROJECT_DIR, 'common', 'config.default.json')
_TASKS_DEFAULT = os.path.join(_PROJECT_DIR, 'common', 'tasks.default.json')
_TASK_INFERENCE_EXAMPLE = os.path.join(_PROJECT_DIR, 'resources', 'inference', 'config.example.json')
_INFERENCE_DEFAULTS_FILE = os.path.join(_PROJECT_DIR, 'common', 'inference_defaults.json')

# The active config/tasks can be redirected to writable files outside the bundle.
# Standalone writes config there with the embedded services' dynamic ports + the
# chosen profile's feature flags; both are deep-merged on top of the defaults.
_CONFIG_FILE = os.environ.get('MODELS_CONFIG_PATH') or os.path.join(_CONFIG_DIR, _CONFIG_FILENAME)
_TASKS_FILE = os.environ.get('MODELS_TASKS_PATH') or os.path.join(_CONFIG_DIR, 'tasks.json')
_TASK_INFERENCE_FILE = os.environ.get('MODELS_INFERENCE_PATH') or os.path.join(
    os.path.dirname(_CONFIG_FILE), 'inference', _CONFIG_FILENAME,
)
_SUMMARY_TASKS = {'summarize-map', 'summarize-compose'}

# Fine-tuned adapters deployed per task: {"tasks": {"<task>": {"enabled": true,
# "path": "…/adapter.gguf", "sha256": "…", "scale": 1.0}}}. Whoever trains
# the adapter writes
# this file; here it only decides which task gets which LoRA.
_DEPLOYMENTS_FILE = os.path.join(_CONFIG_DIR, 'deployments.json')


def _deployments_file() -> str:
    """Where the deployments live, resolved on every read.

    An environment knob because the trainer lives outside this tree (the
    ai-train lab writes its own .ai-train/deployments.json), and both names are
    accepted so neither side has to know about the other's layout. Resolved per
    call, not at import: a worker spawned with a different environment has to
    obey it, and nothing here is worth the surprise of a value frozen by
    whichever module imported this one first.
    """
    return (
        os.environ.get('MODELS_DEPLOYMENTS_PATH')
        or os.environ.get('AI_TRAIN_DEPLOYMENTS_PATH')
        or _DEPLOYMENTS_FILE
    )

_config = None
_tasks = None
_inference_defaults = None
_summary_inference = None

# Used when the model filename matches no family pattern. Conservative, low-variance
# sampling so an unrecognised model still gets sane values instead of llama.cpp's
# generic defaults (which are tuned for none of our models in particular).
_INFERENCE_GLOBAL_FALLBACK = {
    'temperature': 0.7,
    'top_p': 0.95,
    'top_k': 0,
    'min_p': 0.01,
    'repetition_penalty': 1.0,
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override onto a copy of base."""
    result = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _ensure_file(target: str, default: str, label: str, *, writable_bundle_config: bool = False) -> None:
    if (_FROZEN and not writable_bundle_config) or os.path.exists(target):
        return
    if not os.path.exists(default):
        logger.warning("Default file not found: %s", default)
        return

    directory = os.path.dirname(target) or '.'
    os.makedirs(directory, exist_ok=True)
    # A worker and its engine can start at the same time. Publish a complete
    # file while preserving anything another process has already created.
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        seed = os.path.join(temporary, _CONFIG_FILENAME)
        shutil.copy2(default, seed)
        try:
            os.link(seed, target)
        except FileExistsError:
            return
    logger.info("Created %s from defaults", label)


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _load_config() -> dict:
    global _config
    if _config is not None:
        return _config
    _ensure_file(_CONFIG_FILE, _CONFIG_DEFAULT, 'config/config.json')
    _config = _deep_merge(_load_json(_CONFIG_DEFAULT), _load_json(_CONFIG_FILE))
    logger.info("Loaded config from %s (merged over defaults)", _CONFIG_FILE)
    return _config


def _load_tasks() -> dict:
    global _tasks
    if _tasks is not None:
        return _tasks
    _ensure_file(_TASKS_FILE, _TASKS_DEFAULT, 'config/tasks.json')
    _tasks = _deep_merge(_load_json(_TASKS_DEFAULT), _load_json(_TASKS_FILE))
    logger.info("Loaded tasks from %s (merged over defaults)", _TASKS_FILE)
    return _tasks


def get_config() -> dict:
    """Get the general configuration dict."""
    return _load_config()


def get_tasks() -> dict:
    """Get the full tasks configuration dict."""
    return _load_tasks()


def get_llm_defaults() -> dict:
    """Get shared LLM default parameters."""
    return _load_config().get('llm_defaults', {})


def get_rag_config() -> dict:
    """Get RAG configuration."""
    return _load_config().get('rag', {})


def get_worker_config() -> dict:
    """Get worker configuration."""
    return _load_config().get('worker', {})


def _adapter_deployment(entry: dict) -> dict:
    path = entry.get('path')
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Invalid LoRA deployment path")
    try:
        scale = float(entry.get('scale', 1.0))
    except (TypeError, ValueError):
        raise ValueError("Invalid LoRA scale") from None
    if type(entry.get('scale')) is bool or not math.isfinite(scale):
        raise ValueError("Invalid LoRA scale")
    deployment = {'path': path, 'scale': scale}
    if 'sha256' in entry:
        deployment['sha256'] = entry['sha256']
    return deployment


def active_deployments() -> dict:
    """Deployed adapters keyed by task, including a declared sha256 when present.

    Read on every call rather than cached: deploying an adapter is an
    interactive action, and a long-lived worker has to pick it up on the next
    execution instead of on the next restart. A missing file means no deployments;
    an invalid existing registry must not silently disable the requested adapter.
    """
    try:
        with open(_deployments_file(), 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        raise ValueError("LoRA deployment registry is invalid or unavailable") from None

    tasks = data.get('tasks') if isinstance(data, dict) else None
    if not isinstance(tasks, dict):
        raise ValueError("Invalid LoRA deployment registry")

    out = {}
    for name, entry in tasks.items():
        if not isinstance(entry, dict):
            raise ValueError("Invalid LoRA deployment entry")
        if not entry.get('enabled', True):
            continue
        deployment = _adapter_deployment(entry)
        out[name] = deployment
    return out


def _load_summary_inference() -> tuple[dict, dict]:
    global _summary_inference
    if _summary_inference is None:
        _ensure_file(
            _TASK_INFERENCE_FILE, _TASK_INFERENCE_EXAMPLE, 'inference config.json',
            writable_bundle_config=bool(os.environ.get('MODELS_INFERENCE_PATH') or os.environ.get('MODELS_CONFIG_PATH')),
        )
        _summary_inference = _load_json(_TASK_INFERENCE_EXAMPLE), _load_json(_TASK_INFERENCE_FILE)
    return _summary_inference


def _resolve_inference_model(settings: dict) -> dict:
    model = settings.get('model')
    if isinstance(model, str) and os.path.dirname(model):
        settings['model_path'] = os.path.abspath(os.path.join(os.path.dirname(_TASK_INFERENCE_FILE), model))
    return settings


def configured_summary_models() -> set[str]:
    """Resolve the model files explicitly selected in the local inference configuration."""
    defaults, local = _load_summary_inference()
    models = set()
    for target, settings in local.items():
        task_name = target.partition('.')[0]
        if task_name not in _SUMMARY_TASKS:
            continue
        model = settings.get('model')
        if model and model != defaults.get(target, {}).get('model'):
            task = get_task_config(task_name)
            task.pop('model_path', None)
            task.update(_resolve_inference_model({'model': model}))
            models.add(llm_params_for(task)['model_path'])
    return models


def _summary_inference_settings(task_name: str, task: dict) -> dict:
    defaults, local = _load_summary_inference()
    task_defaults = defaults.get(task_name, {})
    settings = {**task_defaults, **local.get(task_name, {})}
    # Keep model and token-budget settings inherited from existing task configuration
    # until the operator supplies a different value in the inference configuration.
    for key in ('model', 'output_max_tokens'):
        if settings.get(key) == task_defaults.get(key) and key in task:
            settings.pop(key, None)
    if settings.get('model') is not None:
        task.pop('model_path', None)
    updates = _resolve_inference_model({key: value for key, value in settings.items() if value is not None})
    calls = {}
    for call in ('initial', 'rewrite'):
        target = f'{task_name}.{call}'
        if target in defaults or target in local:
            values = {**defaults.get(target, {}), **local.get(target, {})}
            calls[call] = _resolve_inference_model({key: value for key, value in values.items() if value is not None})
    if calls:
        updates['inference_calls'] = calls
    return _deep_merge(task, updates)


def get_task_config(task_name: str) -> dict:
    """Get configuration for a specific task.

    Merges config/tasks/<task_name>/config.json on top if present, and the
    adapter deployed on this task (if any) on top of that: a fine-tuned task has
    to reach inference with its LoRA, or it would be evaluated as the base model
    without anyone noticing.
    """
    tasks = _load_tasks()
    base = dict(tasks.get(task_name, {}))

    override_path = os.path.join(
        _CONFIG_DIR, 'tasks', task_name, _CONFIG_FILENAME)
    if os.path.isfile(override_path):
        with open(override_path, 'r', encoding='utf-8') as f:
            overrides = json.load(f)
        base.update(overrides)

    if task_name in _SUMMARY_TASKS:
        base = _summary_inference_settings(task_name, base)

    deployment = active_deployments().get(task_name)
    if deployment:
        base['lora_path'] = deployment['path']
        base['lora_scale'] = deployment['scale']
        if 'sha256' in deployment:
            base['_deployment_sha256'] = deployment['sha256']

    return base


def get_all_task_names() -> list:
    """Get all task names."""
    return list(_load_tasks().keys())


def get_all_task_requirements() -> dict:
    """Get capabilities dict for all tasks."""
    tasks = _load_tasks()
    return {name: t.get('capabilities', []) for name, t in tasks.items()}


def _load_inference_defaults() -> dict:
    global _inference_defaults
    if _inference_defaults is not None:
        return _inference_defaults
    _inference_defaults = _load_json(_INFERENCE_DEFAULTS_FILE)
    return _inference_defaults


def get_inference_sampling(model_name: str | None) -> dict:
    """Resolve per-model sampling defaults by family, longest-match-first.

    `model_name` may be a full path or a filename (e.g. "Qwen3-8B-Q5_K_M.gguf"); only
    the lowercased basename is matched against the family patterns.

    Returns a dict with temperature/top_p/top_k/min_p/repetition_penalty (and
    presence_penalty when the family defines it). top_k is normalized: the configs use
    -1 as a 'disabled' marker, which becomes 0 here (llama.cpp reads top_k <= 0 as off).
    """
    data = _load_inference_defaults()
    families = data.get('families', {})
    patterns = data.get('patterns', [])

    key = os.path.basename(model_name or '').lower()
    params = None
    for pattern in patterns:  # patterns are pre-ordered longest-match-first
        if pattern in key:
            params = families.get(pattern)
            if params:
                break

    resolved = dict(params or data.get('global_fallback') or _INFERENCE_GLOBAL_FALLBACK)
    try:
        resolved['top_k'] = max(0, int(resolved.get('top_k', 0)))
    except (TypeError, ValueError):
        resolved['top_k'] = 0
    return resolved


def get_llm_params(task_name: str, model_name: str | None = None) -> dict:
    """Get full LLM parameters for a task, merging task overrides with defaults.

    If `model_name` is provided, it overrides the task's `model` field — useful when
    a task needs a specific LLM from its config that differs from the `model` field.
    """
    return llm_params_for(get_task_config(task_name), model_name)


def llm_params_for(task: dict, model_name: str | None = None) -> dict:
    """Full LLM parameters from an already-resolved task-config dict.

    Split out of `get_llm_params` so callers that already hold the config (e.g. the
    unit filters, which receive `cfg`) can reach the model without re-passing the
    task name just to look it back up.
    """
    defaults = get_llm_defaults()

    model_dir = task.get('model_dir', defaults.get('model_dir', 'models'))
    if not os.path.isabs(model_dir):
        mounted_models = os.environ.get('AI_TRAIN_INFERENCE_MODELS', '').strip()
        model_dir = mounted_models if model_dir == 'models' and mounted_models \
            else os.path.join(_PROJECT_DIR, model_dir)
    if model_name is None:
        model_name = task.get('model', defaults.get('model', ''))
    if 'model_path' in task:
        model_path = task['model_path']
    else:
        model_path = os.path.join(model_dir, model_name)

    lora_name = task.get('lora_model')
    lora_path = task.get('lora_path')
    if lora_path is None and lora_name:
        lora_path = lora_name if os.path.isabs(lora_name) else os.path.join(model_dir, lora_name)
    lora_scale = task.get('lora_scale', 1.0)

    return {
        'model_path': model_path,
        'n_ctx': task.get('n_ctx', defaults.get('n_ctx', 32768)),
        'n_threads': task.get('n_threads', defaults.get('n_threads', 4)),
        'n_batch': task.get('n_batch', defaults.get('n_batch', 64)),
        'n_gpu_layers': task.get('n_gpu_layers', defaults.get('n_gpu_layers', 0)),
        'lora_path': lora_path,
        'lora_scale': lora_scale,
        'lora_sha256': task.get('_deployment_sha256'),
    }
