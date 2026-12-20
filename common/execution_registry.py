from typing import Callable, Dict, Any, Optional

TASK_HANDLERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
MODEL_PRELOADERS: Dict[str, Callable[[], object]] = {}


def execution_handler(
    task_type: str, *, preload: Optional[Callable[[], object]] = None,
) -> Callable[[Callable], Callable]:
    def decorator(func: Callable) -> Callable:
        TASK_HANDLERS[task_type] = func
        if preload is not None:
            MODEL_PRELOADERS[task_type] = preload
        return func
    return decorator
