import logging
import multiprocessing
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Callable
from uuid import uuid4

from lib.execution.step_executor import execute_assignment
from lib.telemetry import shutdown as shutdown_telemetry

logger = logging.getLogger(__name__)

PROCESS_POLL_SECONDS = 0.05
PROCESS_STOP_GRACE_SECONDS = 1.0
PROCESS_SHUTDOWN_GRACE_SECONDS = 10.0

HandlerExecutor = Callable[..., dict]


class HandlerPreempted(RuntimeError):
    pass


class HandlerProcessFailed(RuntimeError):
    pass


@dataclass
class _HandlerSlot:
    process: BaseProcess
    connection: Connection


class HandlerProcessPool:
    def __init__(
        self,
        size: int,
        executor: HandlerExecutor = execute_assignment,
        initializer: Callable[[], None] | None = None,
    ) -> None:
        if size < 1:
            raise ValueError("Handler process pool size must be positive")
        self._context = multiprocessing.get_context("spawn")
        self._executor = executor
        self._initializer = initializer
        self._available: queue.Queue[_HandlerSlot] = queue.Queue(size)
        self._slots: list[_HandlerSlot] = []
        self._lock = threading.Lock()
        self._closed = False
        try:
            for _ in range(size):
                slot = self._spawn_slot()
                self._slots.append(slot)
                self._available.put(slot)
        except BaseException:
            self.close()
            raise

    def execute(
        self,
        assignment: dict,
        artifacts: dict[str, bytes],
        cancellation: threading.Event,
    ) -> tuple[dict, list[dict]]:
        slot = self._acquire(cancellation)
        command_id = str(uuid4())
        temporary_directory = None
        released = False
        try:
            try:
                temporary_directory = tempfile.mkdtemp(
                    prefix=(
                        "documents-handler-"
                        f"{assignment.get('attemptId', 'unknown')}-"
                    )
                )
            except OSError as error:
                raise HandlerProcessFailed(
                    "Could not create handler temporary directory"
                ) from error
            try:
                slot.connection.send(
                    {
                        "kind": "execute",
                        "commandId": command_id,
                        "assignment": assignment,
                        "artifacts": artifacts,
                        "temporaryDirectory": temporary_directory,
                    }
                )
                result, output_artifacts = self._await_response(
                    slot,
                    command_id,
                    assignment,
                    cancellation,
                )
            except RuntimeError:
                released = True
                raise
            self._available.put(slot)
            released = True
            return result, output_artifacts
        except (EOFError, OSError) as error:
            if not released:
                released = True
                self._replace(slot)
            raise HandlerProcessFailed(
                "Handler process communication failed"
            ) from error
        finally:
            if temporary_directory is not None:
                _remove_temporary_directory(temporary_directory)
            if not released:
                self._available.put(slot)

    def _await_response(
        self,
        slot: _HandlerSlot,
        command_id: str,
        assignment: dict,
        cancellation: threading.Event,
    ) -> tuple[dict, list[dict]]:
        while True:
            if cancellation.is_set():
                self._replace(slot)
                raise HandlerPreempted(
                    f"Handler for attempt {assignment.get('attemptId')} "
                    "was preempted"
                )
            if slot.connection.poll(PROCESS_POLL_SECONDS):
                return self._read_response(slot, command_id)
            if not slot.process.is_alive():
                self._replace(slot)
                raise HandlerProcessFailed(
                    "Handler process exited without a result"
                )

    def _read_response(
        self,
        slot: _HandlerSlot,
        command_id: str,
    ) -> tuple[dict, list[dict]]:
        try:
            response = slot.connection.recv()
        except EOFError as error:
            self._replace(slot)
            raise HandlerProcessFailed(
                "Handler process closed its result channel"
            ) from error
        if not isinstance(response, dict):
            self._replace(slot)
            raise HandlerProcessFailed(
                "Handler process returned an invalid envelope"
            )
        if response.get("commandId") != command_id:
            self._replace(slot)
            raise HandlerProcessFailed(
                "Handler process returned a mismatched command"
            )
        if response.get("kind") == "failed":
            self._replace(slot)
            raise HandlerProcessFailed(
                f"{response.get('errorType')}: "
                f"{response.get('message')}"
            )
        result = response.get("result")
        output_artifacts = response.get("outputArtifacts")
        if not isinstance(result, dict) or not isinstance(
            output_artifacts, list
        ):
            self._replace(slot)
            raise HandlerProcessFailed(
                "Handler process returned an invalid result"
            )
        return result, output_artifacts

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            slots = list(self._slots)
            self._slots.clear()
        for slot in slots:
            try:
                if slot.process.is_alive():
                    slot.connection.send({"kind": "shutdown"})
                    slot.process.join(PROCESS_SHUTDOWN_GRACE_SECONDS)
            except (EOFError, OSError):
                pass
            finally:
                _stop_process(slot.process)
                slot.connection.close()

    def _acquire(self, cancellation: threading.Event) -> _HandlerSlot:
        while True:
            if cancellation.is_set():
                raise HandlerPreempted("Handler was cancelled before dispatch")
            with self._lock:
                if self._closed:
                    raise RuntimeError("Handler process pool is closed")
            try:
                return self._available.get(timeout=PROCESS_POLL_SECONDS)
            except queue.Empty:
                continue

    def _replace(self, slot: _HandlerSlot) -> None:
        _stop_process(slot.process)
        slot.connection.close()
        with self._lock:
            if slot in self._slots:
                self._slots.remove(slot)
            if self._closed:
                return
            try:
                replacement = self._spawn_slot()
            except Exception as error:
                # A pool with a missing slot cannot continue accepting work.
                raise RuntimeError("Could not prepare replacement handler process") from error
            self._slots.append(replacement)
        self._available.put(replacement)

    def _spawn_slot(self) -> _HandlerSlot:
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_handler_slot_main,
            args=(child, self._executor, self._initializer),
            name="models-handler",
        )
        try:
            process.start()
            child.close()
            while not parent.poll(PROCESS_POLL_SECONDS):
                if not process.is_alive():
                    raise HandlerProcessFailed("Handler process exited during initialization")
            try:
                response = parent.recv()
            except EOFError as error:
                raise HandlerProcessFailed("Handler process exited during initialization") from error
            if not isinstance(response, dict) or response.get("kind") != "ready":
                detail = response.get("message") if isinstance(response, dict) else None
                raise HandlerProcessFailed(f"Handler process initialization failed: {detail or 'invalid response'}")
            return _HandlerSlot(process=process, connection=parent)
        except BaseException:
            if process.pid is not None:
                _stop_process(process)
            parent.close()
            raise
        finally:
            child.close()


def _handler_slot_main(
    connection: Connection,
    executor: HandlerExecutor,
    initializer: Callable[[], None] | None,
) -> None:
    _isolate_process_tree()
    try:
        try:
            if initializer is not None:
                initializer()
        except Exception as error:
            connection.send({"kind": "initialization_failed", "message": str(error)})
            return
        connection.send({"kind": "ready"})
        while True:
            command = connection.recv()
            if command.get("kind") == "shutdown":
                return
            if command.get("kind") != "execute":
                raise RuntimeError("Unknown handler process command")
            command_id = command.get("commandId")
            output_artifacts: list[dict] = []
            temporary_directory = command.get("temporaryDirectory")
            try:
                if not isinstance(temporary_directory, str):
                    raise RuntimeError(
                        "Handler command has no temporary directory"
                    )
                previous_environment, previous_tempdir = _use_temp_directory(
                    temporary_directory
                )
                try:
                    result = executor(
                        command["assignment"],
                        command.get("artifacts") or {},
                        output_artifacts=output_artifacts,
                    )
                finally:
                    _restore_temp_directory(
                        previous_environment,
                        previous_tempdir,
                    )
                response = {
                    "kind": "result",
                    "commandId": command_id,
                    "result": result,
                    "outputArtifacts": output_artifacts,
                }
            except Exception as error:
                response = {
                    "kind": "failed",
                    "commandId": command_id,
                    "errorType": type(error).__name__,
                    "message": str(error),
                }
            connection.send(response)
    except (EOFError, OSError):
        return
    finally:
        shutdown_telemetry()
        connection.close()


def _stop_process(process: BaseProcess) -> None:
    if process.is_alive():
        _terminate_process_tree(process, force=False)
        process.join(PROCESS_STOP_GRACE_SECONDS)
    _terminate_process_tree(process, force=True)
    if process.is_alive():
        process.join(PROCESS_STOP_GRACE_SECONDS)
    else:
        process.join(timeout=0)


def _isolate_process_tree() -> None:
    if os.name != "posix":
        return
    if os.getpgrp() != os.getpid():
        os.setsid()


def _terminate_process_tree(process: BaseProcess, force: bool) -> None:
    if os.name == "posix":
        try:
            os.killpg(
                process.pid,
                signal.SIGKILL if force else signal.SIGTERM,
            )
            return
        except OSError:
            # The child may not have isolated its process group yet.
            pass
    elif os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=PROCESS_STOP_GRACE_SECONDS,
            )
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
    if not process.is_alive():
        return
    if force:
        process.kill()
    else:
        process.terminate()


def _use_temp_directory(
    directory: str,
) -> tuple[dict[str, str | None], str | None]:
    previous = {name: os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")}
    for name in previous:
        os.environ[name] = directory
    previous_tempdir = tempfile.tempdir
    tempfile.tempdir = None
    return previous, previous_tempdir


def _restore_temp_directory(
    previous: dict[str, str | None],
    previous_tempdir: str | None,
) -> None:
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    tempfile.tempdir = previous_tempdir


def _remove_temporary_directory(directory: str) -> None:
    for _ in range(5):
        try:
            shutil.rmtree(directory)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(PROCESS_POLL_SECONDS)
    logger.warning("Could not remove handler temporary directory %s", directory)
