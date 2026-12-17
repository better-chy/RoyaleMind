"""Standalone WSL process. Stdout is reserved for the versioned JSONL protocol."""
import base64
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import types

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
ROOT = Path(__file__).resolve().parents[1] / "vendor" / "katacr"
sys.path.insert(0, str(ROOT))
# KataCR's training constants assert the author's private dataset exists.
# The inference path only needs these path symbols.
constants = types.ModuleType("katacr.build_dataset.constant")
constants.root = ROOT
constants.path_logs = ROOT / "logs"
constants.path_dataset = Path("/tmp")
sys.modules[constants.__name__] = constants


def serve(output):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from katacr.policy.offline.dataset import build_feature
    from katacr.policy.offline.starformer import StARConfig, StARformer, TrainConfig
    from katacr.utils.ckpt_manager import CheckpointManager

    def send(**fields):
        print(json.dumps(dict(v=1, **fields), allow_nan=False), file=output, flush=True)

    checkpoint = ROOT / "logs/Policy" / sys.argv[1] / "ckpt"
    with CheckpointManager(str(checkpoint)) as manager:
        info = manager.restore(3)
    cfg = StARConfig(**info["config"])
    if (cfg.n_step, cfg.n_cards, cfg.n_unit, cfg.n_bar_size, cfg.max_timestep,
            cfg.max_delay, cfg.pred_card_idx) != (50, 11, 155, 192, 299, 20, True):
        raise ValueError("Unexpected StARformer model configuration")
    model = StARformer(cfg)
    model.create_fns()
    state = model.get_state(TrainConfig(**info["config"]), train=False)
    state = state.replace(params=info["variables"]["params"], tx=None, opt_state=None)
    length = cfg.n_step

    # Scatter visible bar1 crops on device. Missing and special bar2 channels stay zero.
    # Match eval.py's right padding and gather logits at step_len - 1.
    @jax.jit
    def forward(state, history, n):
        s = {k: history[k] for k in ("arena_mask", "cards", "elixir")}
        strips = jnp.zeros((length, 576, 192), jnp.uint8)
        strips = strips.at[jnp.arange(length)[:, None], history["cells"][0]].set(
            history["strips"][0], mode="drop")
        first = strips.reshape(1, length, 32, 18, 192)
        s["arena"] = jnp.concatenate((history["arena"], first, jnp.zeros_like(first)), -1)
        a = {k: history[k] for k in ("select", "pos")}
        return model.predict(state, s, a, history["rtg"], history["time"], n,
                             jax.random.PRNGKey(42), True)

    history = {
        key: np.zeros((1, length, *shape), dtype=dtype)
        for key, shape, dtype in [
            ("arena", (32, 18, 2), np.int32), ("arena_mask", (32, 18), bool),
            ("cells", (64,), np.int32), ("strips", (64, 192), np.uint8),
            ("cards", (5,), np.int32), ("elixir", (), np.int32),
            ("select", (), np.int32), ("pos", (2,), np.int32),
            ("time", (), np.int32), ("rtg", (), np.float32),
        ]
    }

    def predict(count):
        result = jax.device_get(forward(state, history, np.array([count], np.int32)))
        if not all(np.isfinite(x).all() for x in result):
            raise ValueError("non-finite model output")
        return [a[0].tolist() for a in result]

    started = time.perf_counter()
    predict(1)
    send(id=0, device=str(jax.devices()[0]), jax=jax.__version__,
         warmup_ms=round((time.perf_counter() - started) * 1000, 2))
    match = None
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["v"] != 1:
            raise ValueError("Invalid protocol version")
        op = msg["op"]
        if op == "start":
            match, count, last = msg["match"], 0, -1
            for array in history.values():
                array.fill(0)
            send(id=msg["id"])
            continue
        if match is None or msg["match"] != match:
            raise ValueError("Inactive match")
        if op == "end":
            match = None
            send(id=msg["id"])
            continue
        if op != "step" or msg["frame"] <= last:
            raise ValueError("Out-of-order observation")
        last = msg["frame"]
        obs = msg["obs"]
        units = [dict(cls=cls, bel=side, xy=(x + .5, y + .5), bar1=None, bar2=None)
                 for cls, side, x, y in obs["units"]]
        for key, encoded in obs.get("bars", {}).items():
            gray = np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8).reshape(8, 24)
            units[int(key)]["bar1"] = np.repeat(gray[..., None], 3, axis=2)
        s, a = build_feature(dict(unit_infos=units, cards=obs["cards"], elixir=obs["elixir"]),
                             obs["previous"])
        bars = s["arena"][..., 2:194].reshape(576, 192)
        occupied = np.flatnonzero(bars.any(axis=1))
        if len(occupied) > 64:
            raise ValueError("Too many health bars")
        s["cells"] = np.full(64, 576, np.int32)
        s["cells"][:len(occupied)] = occupied
        s["strips"] = np.zeros((64, 192), np.uint8)
        s["strips"][:len(occupied)] = bars[occupied]
        s["arena"] = s["arena"][..., :2]
        if count == length:
            for array in history.values():
                array[:, :-1] = array[:, 1:]
        else:
            count += 1
        for key, value in {**s, **a, "time": obs["time"], "rtg": obs["rtg"]}.items():
            history[key][0, count - 1] = value
        t0 = time.perf_counter()
        action, _, xs, ys = predict(count)
        send(id=msg["id"], match=match, frame=last, action=action, history=count,
             x_logits=xs, y_logits=ys, bar_count=len(occupied),
             forward_ms=round((time.perf_counter() - t0) * 1000, 3))


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        serve(sys.__stdout__)
