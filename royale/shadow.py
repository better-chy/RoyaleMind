"""Bounded, observational side channel. Never receives a Device or a Runner."""
import copy
import json
import queue
import threading

from .policies import Session


class Shadow:
    def __init__(self, policy, path, capacity=3):
        self.session = Session(policy)
        self.path = path
        self.tasks = queue.Queue(maxsize=capacity)
        self.failed = None
        self.dropped = 0
        self.closed = False
        self.thread = threading.Thread(target=self._consume, daemon=True, name="policy-shadow")
        self.thread.start()

    def submit(self, game, obs, receipt):
        if self.failed or self.closed:
            return "disabled"
        try:
            self.tasks.put_nowait((game, copy.deepcopy(obs), receipt))
        except queue.Full:
            self.dropped += 1
            return "dropped"
        return "queued"

    def _consume(self):
        try:
            with self.path.open("x", encoding="utf-8", buffering=1) as log:
                current = None
                while True:
                    task = self.tasks.get()
                    if task is None:
                        break
                    game, obs, receipt = task
                    if current != game:
                        self.session.start(game)
                        current = game
                    result = self.session.step(obs, receipt)
                    log.write(json.dumps(dict(game=game, frame_id=obs.frame,
                                              proposal=result), allow_nan=False) + "\n")
        except Exception as exc:
            self.failed = type(exc).__name__
        finally:
            try:
                self.session.close()
            except Exception as exc:
                self.failed = type(exc).__name__

    def close(self):
        if self.closed:
            return
        self.closed = True
        while self.thread.is_alive():
            try:
                self.tasks.put(None, timeout=.2)
                break
            except queue.Full:
                continue
        self.thread.join()
        self.path.with_suffix(".summary.json").write_text(
            json.dumps({"dropped": self.dropped, "error": self.failed}), encoding="utf-8")
