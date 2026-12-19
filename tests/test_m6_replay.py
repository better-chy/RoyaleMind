from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from royale import m6_shadow as shadow
from royale.m6_receipts import ledger

PLAY = dict(kind="play", card="cannon", hand_index=1, tile_x=4, tile_y=8)


def frame(fid, action=None, status=None, screen="in_game"):
    return dict(frame_id=fid, device_capture_s=float(fid), state=dict(screen=screen),
                action=action, play_event=dict(kind=status, card="cannon") if status else None)


@pytest.mark.parametrize("suffix", ["bec209df", "DB306A84"])
def test_no_reuse_of_round_two_games(tmp_path, suffix):
    from royale.m6_sample import write

    write(tmp_path / "sample.jsonl", [dict(id=0, game="2026-" + suffix, frame_id=123)])
    with pytest.raises(ValueError, match="sealed"):
        shadow.run(tmp_path / "out", tmp_path, None)


def test_same_frame_terminal_precedes_next_play():
    rows = [frame(1, PLAY), frame(2, dict(PLAY, tile_x=6), "confirmed"), frame(3, status="timeout")]
    receipts, history = ledger(rows)
    assert [r["start"] for r in history] == [1, 2]
    assert [r.play.tile_x for r in receipts.values()] == [4, 6]
    with pytest.raises(ValueError, match="overlapping"):
        ledger([frame(1, PLAY), frame(2, PLAY)])
    with pytest.raises(ValueError, match="Missing terminal"):
        ledger(rows[:2])
    with pytest.raises(ValueError, match="Unpaired"):
        ledger(rows + [frame(4, status="confirmed")])
    with pytest.raises(ValueError, match="Unpaired"):
        ledger([frame(1, dict(PLAY, card="witch")), frame(2, status="confirmed")])


def test_replay_interrupts_audit_before_reentry(monkeypatch, tmp_path):
    (tmp_path / "manifest.json").write_text('{"configured_deck":[]}')
    rows = [frame(999, PLAY), frame(1001, status="unresolved", screen="unknown"), frame(1015)]
    monkeypatch.setattr(shadow, "read", lambda _: rows)
    rgb = Mock(return_value=None)
    monkeypatch.setattr(shadow, "native_rgb", rgb)
    state = SimpleNamespace(cards=[None, None, SimpleNamespace(name="cannon"), None, None], elixir=7)

    class FakeBranch:
        def __init__(self, *args):
            self.history = []
            self.audit = shadow.Audit()

        def step(self, image, fid, pts, receipt, action, sampled):
            assert receipt is None
            self.audit.step(state, fid, pts, action)
            return timing(fid), None

    monkeypatch.setattr(shadow, "Branch", FakeBranch)
    report, _, _ = shadow.replay(tmp_path, ".", set(), "general", dict.fromkeys(shadow.MODES),
                                 None, StringIO())
    assert rgb.call_count == 2
    assert report["recorded"] == {"unresolved": 1}
    assert report["history"][0]["fid"] == 1001
    for mode in shadow.MODES:
        assert report[mode]["audit"] == {999: ("unresolved", 1001, "waiting")}
    with pytest.raises(ValueError, match="Missing terminal"):
        ledger([rows[0], frame(1001, screen="unknown"), frame(1015, status="timeout")])


@pytest.mark.parametrize("status,terminal", [("confirmed", 3), ("timeout", 4), ("unresolved", 3)])
def test_recording_error_keeps_play_until_real_terminal(monkeypatch, tmp_path, status, terminal):
    (tmp_path / "manifest.json").write_text('{"configured_deck":[]}')
    exit_frame = status == "unresolved"
    rows = [frame(1, PLAY), frame(2, screen="error"),
            frame(terminal, status=status, screen="unknown" if exit_frame else "in_game")]
    monkeypatch.setattr(shadow, "read", lambda _: rows)
    rgb = Mock(return_value=None)
    monkeypatch.setattr(shadow, "native_rgb", rgb)
    cannon = SimpleNamespace(name="cannon", cost=3)
    preview = SimpleNamespace(name="knight")

    class FakeBranch:
        def __init__(self, *args):
            self.history, self.audit = [], shadow.Audit()

        def step(self, image, fid, pts, receipt, action, sampled):
            if fid != 1:
                assert receipt.status == status
            landed = fid == terminal and status == "confirmed"
            state = SimpleNamespace(cards=[preview, None, preview if landed else cannon, None, None],
                                    elixir=4 if landed else 7)
            self.audit.step(state, fid, pts, action)
            return timing(fid), None

    monkeypatch.setattr(shadow, "Branch", FakeBranch)
    report, _, _ = shadow.replay(tmp_path, ".", set(), "general", dict.fromkeys(shadow.MODES),
                                 None, StringIO())
    assert [call.args[2]["frame_id"] for call in rgb.call_args_list] == ([1] if exit_frame else [1, terminal])
    assert report["recording_errors"] == [dict(fid=2, pts=2., perception_ms=None)]
    assert not report["host_pass"]
    assert report["recorded"] == {status: 1}
    for mode in shadow.MODES:
        assert report[mode]["audit"][1][:2] == (status, terminal)
    with pytest.raises(ValueError, match="Missing terminal on battle exit"):
        ledger(rows[:2] + [frame(3, screen="unknown")])
    with pytest.raises(ValueError, match="Unpaired"):
        ledger([rows[0], frame(2, status="unresolved", screen="error")])


def timing(fid, seen=True, ms=43.):
    return dict(fid=fid, pts=float(fid), seen=seen, state_ms=ms, action_ms=None,
                proposal=None, inputs=None, tick=None, other=None)


def test_nondecision_miss_excluded_from_paired_latency():
    miss = dict(m53=timing(1), candidate=timing(1, False, 1.))
    result = shadow.stats([miss])
    assert result["paired_states"] == 0 and not result["complete_pairs"]
    assert result["candidate"]["failure_ms"]["p95"] == 1
    assert result["candidate"]["missing_state"] == result["m53"]["unpaired_success"] == 1
    assert result["m53"]["state_ms"] is result["state_ms_p95_ratio"] is None
    decision = dict(timing(2), tick=90, proposal=dict(kind="wait"), action_ms=75.)
    result = shadow.stats([miss, dict(m53=decision, candidate=decision)])
    assert result["paired_states"] == 1 and result["state_ms_p95_ratio"] == 1
    assert not result["paired_latency_pass"]


def test_failure_timing_waits_for_detector(monkeypatch):
    branch = object.__new__(shadow.Branch)
    branch.audit, branch.history = shadow.Audit(), []
    branch.reader = Mock()
    branch.reader.read_at.return_value = None
    clock = Mock(return_value=0)
    monkeypatch.setattr(shadow, "perf_counter_ns", clock)
    monkeypatch.setattr(shadow, "downscale_rgb", lambda rgb: rgb)
    branch.infer = Mock()
    branch.infer.return_value.result.side_effect = lambda: setattr(clock, "return_value", 42_000_000)
    result, _ = branch.step(None, 2, 2., None, PLAY, False)
    assert result["state_ms"] == 42 and not result["seen"]
    assert branch.audit.status[2][0] == "missing_state"
