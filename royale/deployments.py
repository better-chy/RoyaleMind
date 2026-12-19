"""Live V4 commands. Only a matching receipt can release the next deployment."""
from dataclasses import fields


def identity(game, slot):
    c = game["cards"][slot + 1]
    return c["base_id"], c["form"], c["cost"]


def confirmed_history(tensorizer, proposal, index):
    # The pinned V4 API records the entire decoded turn eagerly. Rebuild
    # a single, padded event from its original semantic IDs and target.
    event = tensorizer._empty_previous_action()
    event.gate[:] = proposal.gate
    event.micro_action_count[:] = 1
    for field in fields(event):
        if field.name not in ("gate", "micro_action_count"):
            getattr(event, field.name)[:, 0] = getattr(proposal, field.name)[:, index]
    return event


class LiveDeployments:
    """One outstanding plan per live episode. Replay and shadow use native history."""

    def __init__(self):
        self.pending = None

    def stage(self, tensorizer, tick, game, actions):
        if not actions:
            return
        if len(actions) > 2 or len({a[0] for a in actions}) != len(actions):
            raise ValueError("Unexpected V4 deployment sequence")
        history = tensorizer._previous_action
        if history.micro_action_count.item() != len(actions):
            raise ValueError("Unsupported mixed V4 action sequence")
        # Never leave a proposal (even a single stale tap) in model history.
        tensorizer._previous_action = tensorizer._empty_previous_action()
        self.pending = (tick, game["captured_s"], actions, history,
                        [identity(game, a[0]) for a in actions], 0)

    def process(self, tensorizer, game, placements, receipt, allow_play):
        """Consume feedback before tensorization. Return a validated continuation."""
        if self.pending is None:
            if receipt is not None:
                raise ValueError("Receipt without live deployment")
            return None, {}
        tick, start, actions, history, cards, index = self.pending
        if receipt is None:
            # Runner is either still awaiting confirmation or skipped a
            # rejected/stale proposal. Never retry without a fresh decision.
            if allow_play:
                self.pending = None
            return None, {}
        self.pending = None
        if receipt["action"] != actions[index]:
            raise ValueError("Receipt does not match pending deployment")
        info = dict(receipt_tick=tick, receipt_index=index, receipt_status=receipt["status"])
        if receipt["status"] != "confirmed":
            return None, info
        tensorizer._previous_action = confirmed_history(tensorizer, history, index)
        index += 1
        if index == len(actions):
            return None, info
        slot, x, y = actions[index]
        entry = placements.get(str(slot))
        # Bound total capture age including the first confirmation.
        # The runner separately checks wall-clock frame freshness.
        if not 0 < game["captured_s"] - start <= 1.25:
            reason = "expired"
        elif not allow_play or not game["hand_stable"]:
            reason = "blocked"
        elif identity(game, slot) != cards[index]:
            reason = "slot_changed"
        elif not game["cards"][slot+1]["ready"] or game["elixir"] < cards[index][2]:
            reason = "not_ready"
        elif not entry or not entry["row_major"][y][x]:
            reason = "no_longer_legal"
        else:
            self.pending = (tick, start, actions, history, cards, index)
            return actions[index], dict(info, sequence_tick=tick, sequence_index=index)
        return None, dict(info, continuation_cancelled=reason)
