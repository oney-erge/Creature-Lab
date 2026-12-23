"""Many simulations of one check-up: the robot's files read once, several runs at a time.

``Simulations`` is what everything that runs more than a few tests goes through (the check-up, the
push map, the motor margins, the physics check). It hands out tasks in one interface whether they
run here, one after another, or in worker processes, so a result never depends on which it was.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import threading
from collections.abc import Callable, Hashable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextvars import ContextVar
from typing import Any, Generic, TypeVar

T = TypeVar("T")

#: How many simulations run at a time, where the caller leaves it to Creature Lab.
ENV_WORKERS = "CREATURE_LAB_WORKERS"
#: Each worker is a Python with MuJoCo and ONNX Runtime loaded (about 200 MB), so there is a limit.
MAX_WORKERS = 8

_kept: ContextVar[dict[Hashable, Any] | None] = ContextVar("creature_lab_batch", default=None)


@contextlib.contextmanager
def files_unchanged() -> Iterator[None]:
    """While this is open, the robots' files are taken not to change: ``once`` keeps what it read.

    Outside a batch every run reads and checks the files again, so an edited robot or checkpoint
    is picked up by the next run.
    """
    if _kept.get() is not None:  # a batch inside a batch shares it
        yield
        return
    token = _kept.set({})
    try:
        yield
    finally:
        _kept.reset(token)


def in_batch() -> bool:
    """Is ``once`` keeping what it reads?"""
    return _kept.get() is not None


def once(key: Hashable, make: Callable[[], T]) -> T:
    """What ``make`` returns; inside a batch, what it returned the first time."""
    kept = _kept.get()
    if kept is None:
        return make()
    if key not in kept:
        kept[key] = make()
    return kept[key]


def default_workers() -> int:
    """Half the logical processors (one simulation fills a whole core), or ``ENV_WORKERS``."""
    asked = os.environ.get(ENV_WORKERS, "").strip()
    if asked:
        if not asked.isdigit() or int(asked) < 1:
            raise ValueError(f"{ENV_WORKERS} must be a whole number from 1, not {asked!r}")
        return int(asked)
    try:
        processors = len(os.sched_getaffinity(0))  # what a container or taskset allows
    except AttributeError:  # Windows and macOS
        processors = os.cpu_count() or 1
    return max(1, min(MAX_WORKERS, processors // 2))


class WorkerStopped(RuntimeError):
    """A worker process ended in the middle of a simulation."""

    def __init__(self) -> None:
        super().__init__(
            "A simulation worker stopped unexpectedly, most often because memory ran out. Run it "
            f"again one simulation at a time: --workers 1, or {ENV_WORKERS}=1."
        )


class Task(Generic[T]):
    """One submitted piece of work; ``result()`` returns what it gave, or raises what it raised."""

    def __init__(self, run: Callable[[], T] | None = None, future: Future[T] | None = None) -> None:
        self._run, self._future = run, future

    def result(self) -> T:
        if self._future is not None:
            try:
                return self._future.result()
            except BrokenProcessPool as error:
                raise WorkerStopped from error
        if self._run is not None:
            self._value, self._run = self._run(), None
        return self._value


class Simulations:
    """Runs tasks for one batch, ``workers`` at a time; use it in a ``with`` block.

    ``workers=1`` (the default) runs each task here when its result is asked for. ``None`` takes
    ``default_workers()``. With more than one, tasks run in processes started fresh, so a script
    that asks for them needs the usual ``if __name__ == "__main__":`` guard. Plug-ins declared in
    this session (a notebook, a script) exist in no file a worker could load, so with them the
    batch runs here.

    Leaving the block, also through an error, drops what has not started and waits for what has.
    """

    def __init__(self, workers: int | None = 1) -> None:
        from creature_lab.robots import plugins

        wanted = default_workers() if workers is None else workers
        if wanted < 1:
            raise ValueError("workers must be 1 or more")
        self.workers = 1 if plugins.has_session_plugins() else min(wanted, 61)  # Windows' limit
        self._load_plugins = plugins.loaded()
        self._pool: ProcessPoolExecutor | None = None
        self._scope = files_unchanged()

    def __enter__(self) -> Simulations:
        self._scope.__enter__()
        return self

    def __exit__(self, *error: Any) -> None:
        self._scope.__exit__(*error)
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def submit(self, function: Callable[..., T], *args: Any) -> Task[T]:
        """Queue ``function(*args)``: a function at the top of a module, so a worker finds it."""
        if self.workers == 1:
            return Task(run=lambda: function(*args))
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                self.workers,
                # Never a fork: MuJoCo, ONNX Runtime and a server's threads do not survive one.
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_start_worker,
                initargs=(self._load_plugins,),
            )
        return Task(future=self._pool.submit(function, *args))

    def map(self, function: Callable[..., T], items: Iterable[Any]) -> Iterator[T]:
        """``function(item)`` for each item, in order."""
        tasks = [self.submit(function, item) for item in items]
        return (task.result() for task in tasks)


def _start_worker(load_plugins: bool) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C: the parent stops the batch
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=_end_with, args=(parent.sentinel,), daemon=True).start()
    _kept.set({})  # a worker lives for one batch
    if load_plugins:
        from creature_lab.robots import plugins

        plugins.load_plugins()


def _end_with(sentinel: Any) -> None:
    """End this worker when its parent is gone. A check-up stopped from the app is terminated, and
    has no chance to stop its workers itself. They write no files, so ending at once is safe."""
    from multiprocessing.connection import wait

    wait([sentinel])
    os._exit(1)
