"""Controls on the frozen SkimCue candidate bank for a matched mechanism study."""

import numpy as np

from .skimcue_tight_quota_20261126 import score_tight


def execution_delay_control(field, poses, capacity, held, expires, variance,
                            actions, delays, length, remaining, loss, recourse):
    """Suppress each root action's extra queue delay for its follow-up command."""
    forecast = delays.copy()
    bound = np.minimum(3., min(4., remaining) - actions[:, 5])
    wait = (actions[:, 0] < 0) & (actions[:, 1] < 0)
    for i in np.flatnonzero(wait):
        same_query = actions[:, 5] == actions[i, 5]
        # Keep real feasibility for now and at recourse. Only the execution
        # window used to value an already serviceable follow-up changes.
        serviceable = same_query & (delays[:, 2] < bound)
        forecast[serviceable, 2] = np.minimum(delays[serviceable, 2], delays[i, 2])
    return score_tight(field, poses, capacity, held, expires, variance,
                       actions, forecast, length, remaining, loss, recourse)


def select_control(actions, actual, forecast, separated):
    """Apply the Ask-type charge test, with optional separate root control."""
    report = actions[:, 0] >= 0
    command = actions[:, 1] >= 0
    no_report = np.where(report, np.inf, actual)
    selected = int(np.argmin(no_report))
    wait = ~report & ~command
    requested = report & ~command & np.isfinite(actual)
    if separated:
        requested &= actions[:, 5] == actions[selected, 5]
    purchase = np.full(len(actions), np.inf)
    for i in np.flatnonzero(requested):
        counterpart = np.flatnonzero(wait & (actions[:, 5] == actions[i, 5]))
        assert len(counterpart)
        # Root arms differ only by the report. The comparison includes the
        # measured link/packet model and the predicted charge for the report.
        if forecast[i] < forecast[counterpart[0]]:
            purchase[i] = forecast[i]
    if not np.any(np.isfinite(purchase)):
        return no_report
    ask = int(np.argmin(purchase))
    if not separated or not command[selected]:
        choice = ask
    else:
        same_control = np.all(actions[:, 1:] == actions[selected, 1:], axis=1)
        combined = np.flatnonzero(same_control & (actions[:, 0] == actions[ask, 0])
                                  & np.isfinite(actual))
        choice = int(combined[0]) if len(combined) else selected
    values = np.full(len(actions), np.inf)
    values[choice] = actual[choice]
    return values


def ask_type_scores(field, poses, capacity, held, expires, variance, actions,
                    delays, length, remaining, loss, recourse, *, separated=False):
    args = (field, poses, capacity, held, expires, variance, actions, delays,
            length, remaining, loss, recourse)
    actual = score_tight(*args)
    # Report-only arms and waits suffice for the separate purchase decision.
    # Restrict this second scoring pass to reduce its online computation.
    pure = actions[:, 1] < 0
    forecast = np.full(len(actions), np.inf)
    forecast[pure] = execution_delay_control(
        field, poses, capacity, held, expires, variance, actions[pure],
        delays[pure], length, remaining, loss, recourse)
    return select_control(actions, actual, forecast, separated)
