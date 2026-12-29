"""Bounded live dictation; evidence uses the same private worker connection."""
from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import http
import json
import logging
import math
import os
import time

from common.canonical_json import canonical_bytes, canonical_sha256
from lib.llm.config import get_config, get_task_config
from voice.evidence import load_runtime, recognize, sha256, MAX_AUDIO_BYTES, MAX_CALLS, MAX_EVIDENCE_BYTES

logger = logging.getLogger(__name__)
_loaded = None
_busy = False

# Estimate audio duration from the encoded stream at 64 kbit/s.
_BYTES_PER_SECOND = 8_000
_FIRST_WINDOW_SECONDS = 1.5


def _live_config():
    base = {'model':'base', 'device':'cpu', 'compute_type':'int8', 'window_seconds':5,
            'vad_filter':True, 'host':'127.0.0.1', 'port':9100}
    base.update(get_task_config('transcribe') or {})
    base.update(get_config().get('voice_live', {}))
    seconds = base['window_seconds']
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 0 < seconds <= 60 or type(base['vad_filter']) is not bool:
        raise ValueError('Invalid voice configuration')
    return base


def _warm_up(model, vad_filter):
    import numpy as np

    start = time.perf_counter()
    silence = np.zeros(16_000, dtype=np.float32)
    if vad_filter:
        from faster_whisper.vad import get_speech_timestamps
        get_speech_timestamps(silence)

    # Bypass VAD so silence reaches Whisper, then consume its lazy result.
    segments, _ = model.transcribe(
        silence, beam_size=1, vad_filter=False, condition_on_previous_text=False,
    )
    for _ in segments:
        pass
    logger.info("Voice warmup finished in %.1f ms", (time.perf_counter() - start) * 1000)


def get_runtime():
    global _loaded
    if _loaded is None:
        cfg = _live_config()
        runtime = load_runtime(cfg)
        _warm_up(runtime.model, cfg['vad_filter'])
        _loaded = runtime
    _loaded.assert_unchanged()
    return _loaded


@dataclass
class Session:
    buffer: bytearray = field(default_factory=bytearray)
    chunks: int = 0
    bytes_since_last_run: int = 0
    calls: int = 0
    evidence_sequence: int = 0
    evidence_bytes: int = 0
    capture: bool = False
    cancelled: bool = False
    stable_text: str = ''
    last_window_text: str = ''

    @property
    def accumulated_text(self):
        return (self.stable_text + ' ' + self.last_window_text).strip()


async def _send_json(ws, payload):
    await ws.send(json.dumps(payload, ensure_ascii=False, allow_nan=False))


async def _evidence(ws, session, kind, value):
    if not session.capture:
        return
    body = canonical_bytes(value)
    if len(body) > 64*1024 or session.evidence_bytes + len(body) > MAX_EVIDENCE_BYTES:
        raise ValueError('Voice evidence limit exceeded')
    session.evidence_sequence += 1
    session.evidence_bytes += len(body)
    await _send_json(ws, {'type':'evidence','sequence':session.evidence_sequence,'kind':kind,'value':value})


async def _run_inference(ws, session, blob, chunks, *, is_final):
    runtime = get_runtime()
    session.calls += 1
    if session.calls > MAX_CALLS:
        raise ValueError('Voice call limit exceeded')
    call = {'schemaVersion':'voice-call/1','index':session.calls,'phase':'started',
            'runtimeHash':canonical_sha256(runtime.evidence),
            'input':{'sha256':sha256(blob),'bytes':len(blob),'chunks':chunks},
            'final':is_final,'startedAt':datetime.now(timezone.utc).isoformat()}
    await _evidence(ws, session, 'stream_inference', call)
    try:
        text, details = await asyncio.to_thread(recognize, blob, runtime, _live_config()['vad_filter'])
        if session.cancelled:
            return None
        if len(text.encode()) > (16*1024 if session.capture else 1024*1024):
            raise ValueError('Voice output limit exceeded')
        await _evidence(ws, session, 'stream_inference', {**call, 'phase':'completed', **details,
                        'text':text,'finishedAt':datetime.now(timezone.utc).isoformat()})
        if is_final:
            session.stable_text = (session.stable_text + ' ' + text).strip()
            session.last_window_text = ''
        else:
            session.last_window_text = text
        return session.accumulated_text
    except Exception:
        if not session.cancelled:
            await _evidence(ws, session, 'stream_inference', {**call,'phase':'failed',
                'errorCode':'voice_processing_failed','finishedAt':datetime.now(timezone.utc).isoformat()})
        raise


class _VoiceConnection:
    def __init__(self, ws, threshold):
        self.ws = ws
        self.threshold = threshold
        self.next_threshold = min(threshold, int(_FIRST_WINDOW_SECONDS * _BYTES_PER_SECOND))
        self.session = Session()
        self.receiving = None
        self.pending = None
        self.waiting = []
        self.started = False
        self.stopping = False
        self.final_call = False

    def enqueue(self, final):
        if len(self.waiting) + self.session.calls >= MAX_CALLS:
            raise ValueError("Voice call limit exceeded")
        self.waiting.append((len(self.session.buffer), self.session.chunks, final))
        self.session.bytes_since_last_run = 0

    def accept_audio(self, message):
        session = self.session
        if (
            not self.started or self.stopping
            or not 0 < len(message) <= 256 * 1024
            or len(session.buffer) + len(message) > MAX_AUDIO_BYTES
            or session.chunks >= 4096
        ):
            raise ValueError("Voice input limit or state is invalid")
        session.buffer.extend(message)
        session.chunks += 1
        session.bytes_since_last_run += len(message)
        if session.bytes_since_last_run >= self.next_threshold:
            self.enqueue(False)
            self.next_threshold = self.threshold

    async def accept_control(self, message):
        value = json.loads(message)
        if not isinstance(value, dict):
            raise ValueError("Invalid voice control")
        kind = value.get("type")
        if kind == "start" and not self.started and set(value) == {"type", "capture"} and type(value["capture"]) is bool:
            self.session.capture = value["capture"]
            self.started = True
            await _evidence(self.ws, self.session, "stream_runtime", get_runtime().evidence)
            return
        if self.started and set(value) == {"type"}:
            if kind == "cancel":
                self.session.cancelled = True
                return
            if kind == "stop" and not self.stopping:
                self.stopping = True
                if self.session.buffer:
                    self.enqueue(True)
                return
        raise ValueError("Invalid voice control")

    async def receive(self):
        try:
            message = self.receiving.result()
        except Exception:
            self.session.cancelled = True
            return
        if isinstance(message, bytes):
            self.accept_audio(message)
        else:
            await self.accept_control(message)
        if not self.session.cancelled:
            self.receiving = asyncio.create_task(self.ws.recv())

    def launch(self):
        size, chunks, self.final_call = self.waiting.pop(0)
        self.pending = asyncio.create_task(_run_inference(
            self.ws, self.session, bytes(self.session.buffer[:size]), chunks, is_final=self.final_call,
        ))

    async def send_result(self):
        text = self.pending.result()
        self.pending = None
        if text is not None:
            await _send_json(self.ws, {"type": "partial", "text": text, "isFinal": self.final_call})
        return self.final_call

    async def run(self):
        self.receiving = asyncio.create_task(self.ws.recv())
        while True:
            tasks = [task for task in (self.receiving, self.pending) if task is not None]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if self.receiving in done:
                await self.receive()
                if self.session.cancelled:
                    return
            if self.pending in done and await self.send_result():
                return
            if self.pending is not None:
                continue
            if self.waiting:
                self.launch()
            elif self.stopping:
                await _send_json(self.ws, {"type": "partial", "text": "", "isFinal": True})
                return

    async def drain(self):
        self.session.cancelled = True
        if self.receiving:
            self.receiving.cancel()
            await asyncio.gather(self.receiving, return_exceptions=True)
        # Native inference cannot be safely interrupted as a Python thread.
        # Health stays busy until it drains; the pool must not reassign it early.
        if self.pending:
            await asyncio.gather(self.pending, return_exceptions=True)
        self.session.buffer.clear()


async def handle_connection(ws):
    global _busy
    if _busy:
        await ws.close(code=1013, reason="Voice worker is busy")
        return
    cfg = _live_config()
    threshold = max(1, int(cfg["window_seconds"] * _BYTES_PER_SECOND))
    connection = _VoiceConnection(ws, threshold)
    _busy = True
    try:
        await connection.run()
    except Exception:
        connection.session.cancelled = True
        logger.warning("Voice session failed")
        try:
            await _send_json(ws, {"type": "error", "message": "Voice processing failed"})
        except Exception:
            pass
    finally:
        await connection.drain()
        _busy = False


def _build_process_request():
    from websockets.datastructures import Headers
    from websockets.http11 import Response
    def process_request(_connection, request):
        if request.path=='/health':
            available=_loaded is not None and not _busy
            body=json.dumps({'status':'ok' if available else 'busy','model_loaded':_loaded is not None}).encode()
            return Response(http.HTTPStatus.OK if available else http.HTTPStatus.SERVICE_UNAVAILABLE,
                            'OK' if available else 'Unavailable', Headers([('Content-Type','application/json'),('Content-Length',str(len(body)))]),body)
        return None
    return process_request


async def main():
    import websockets
    cfg=_live_config()
    if cfg['host'] not in ('127.0.0.1','::1'):
        raise ValueError('Voice workers require numeric loopback')
    get_runtime()
    async with websockets.serve(handle_connection,cfg['host'],int(os.environ.get('VOICE_LIVE_PORT',cfg['port'])),
                               max_size=256*1024,max_queue=16,process_request=_build_process_request()):
        await asyncio.Future()


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
