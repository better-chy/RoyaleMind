"""Bounded JSON-lines request/response transport for isolated policy interpreters."""

import json
import queue
import subprocess
import tempfile
import threading


class Worker:
    def __init__(self, command, root, label, timeout=5):
        self.label = label
        self.timeout = timeout
        self.replies = queue.Queue()
        self.serial = 0
        self.errors = tempfile.TemporaryFile()
        self.process = None
        try:
            self.process = subprocess.Popen(
                command,
                cwd=root,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.errors,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
            self.info = self._receive(120)
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.replies.put(line)
        finally:
            self.replies.put(None)

    def _receive(self, timeout):
        try:
            line = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"{self.label} inference timed out") from None
        if line is None:
            self.errors.seek(0)
            tail = self.errors.read().decode("utf-8", "replace")[-1200:]
            raise RuntimeError(f"{self.label} worker stopped: {tail}")
        reply = json.loads(line)
        if reply.get("v") != 1 or reply.get("id") != self.serial:
            raise RuntimeError(f"Unexpected {self.label} response")
        return reply

    def call(self, op, **fields):
        self.serial += 1
        msg = dict(v=1, id=self.serial, op=op, **fields)
        self.process.stdin.write(json.dumps(msg, allow_nan=False) + "\n")
        self.process.stdin.flush()
        return self._receive(self.timeout)

    def close(self):
        p = self.process
        if p is not None and not self.errors.closed:
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            if hasattr(self, "reader"):
                self.reader.join(timeout=2)
            p.stdout.close()
        self.errors.close()
