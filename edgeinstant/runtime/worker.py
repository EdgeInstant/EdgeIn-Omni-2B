"""Optional bounded scheduler for a microphone/player transport."""

from concurrent.futures import TimeoutError
import logging
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import numpy as np

LOG = logging.getLogger(__name__)


class Transport:
    """Schedule frame and playback commands ahead of the next generation tick.

    A full input queue raises queue.Full, so the transport can apply backpressure.
    Read events continuously. An exhausted output queue terminates with an error
    instead of blocking microphone processing or growing unboundedly.
    """

    def __init__(self, session, *, input_capacity=None, output_capacity=None, notify=None, worker_pool=None):
        input_capacity = session.timing.input_queue if input_capacity is None else input_capacity
        output_capacity = session.timing.output_queue if output_capacity is None else output_capacity
        if input_capacity < 1 or output_capacity < 1:
            raise ValueError("Worker queues must be bounded and positive")
        self.session = session
        self._notify = notify
        self._closing = Event()
        self._input = Queue(maxsize=input_capacity)
        self._output = Queue(maxsize=output_capacity)
        self.done = Event()
        self._terminal_error = None
        if worker_pool is None:
            worker = Thread(target=self._run, name="edgeinstant-duplex", daemon=True)
            self._join = worker.join
            worker.start()
        else:
            self._join = worker_pool.submit(self._run).result

    def submit(self, callback, *args, **kwargs):
        """Enqueue an input or acknowledgement ahead of the generation ticks."""
        if self.done.is_set() or self._closing.is_set():
            raise RuntimeError("Duplex transport has exited")
        self._input.put_nowait((callback, args, kwargs))

    def feed(self, frame, *, playing=None):
        frame = np.array(frame, dtype=np.float32, copy=True)
        self.submit(self.session.feed, frame, playing=playing)

    def poll(self):
        events = []
        while True:
            try:
                events.append(self._output.get_nowait())
            except Empty:
                break
        if self.done.is_set() and self._terminal_error is not None:
            events.append(self._terminal_error)
            self._terminal_error = None
        return events

    def join(self, timeout=None):
        try:
            self._join(timeout)
        except TimeoutError:
            return False
        return self.done.is_set()

    def close(self):
        """Close a disconnected transport after its current command."""
        self._closing.set()
        try:
            self._input.put_nowait(None)
        except Full:
            pass

    def _next_ready(self):
        try:
            return self._input.get_nowait()
        except Empty:
            if self.session.ready():
                return self.session.tick, (), {}
            return None

    def _run(self):
        try:
            while True:
                pending = self._next_ready()
                if pending is None and not self._closing.is_set():
                    deadline = self.session.tool_deadline
                    try:
                        pending = self._input.get(timeout=None if deadline is None else max(0, deadline - monotonic()))
                    except Empty:
                        pending = self.session.tick, (), {}
                with self.session.realtime_work():
                    while pending is not None or self._closing.is_set():
                        closing = self._closing.is_set()
                        callback, args, kwargs = (self.session.close, (), {}) if closing else pending
                        for event in callback(*args, **kwargs):
                            self._output.put_nowait(event)
                            if self._notify is not None:
                                self._notify()
                        if closing or self.session.failed:
                            return
                        pending = self._next_ready()
        except Full:
            self._terminal_error = dict(type="error", operation="worker_output",
                                        message="Output queue is full")
        except Exception as error:
            LOG.exception("Duplex transport failed")
            self._terminal_error = dict(type="error", operation="worker", message=str(error),
                                        error_type=type(error).__name__)
        finally:
            self.done.set()
            if self._notify is not None:
                self._notify()
