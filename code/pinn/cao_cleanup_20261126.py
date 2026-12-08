"""Finite-state relative value iteration for the cleanup scheduling adapter."""
import numpy as np

STEP = 1.024
AGES = 7
PACKET_BYTES = 41 + .9 * 81


def build_table(loss, byte_price=.0003):
    """Compute relative values for two report roles and idle.

    State: the ages of a candidate field report and an execution-context report.
    Capped-age penalties proxy uncertainty. One successful paid poll resets its
    stream. The live packet queue and hard quota are enforced outside this table.
    """
    age = np.indices((AGES, AGES)).reshape(2, -1).T
    increased = np.minimum(age + 1, AGES - 1)
    failed = np.ravel_multi_index(increased.T, (AGES, AGES))
    success = (1 - loss)**2
    refresh = []
    for role in range(2):
        updated = increased.copy()
        updated[:, role] = 0
        refresh.append(np.ravel_multi_index(updated.T, (AGES, AGES)))
    state_cost = .12 * STEP * ((age[:, 0]/(AGES-1))**2 + .5*(age[:, 1]/(AGES-1))**2)
    packet_cost = byte_price*(41 + (1-loss)*81)
    value = np.zeros(len(age))
    for _ in range(4000):
        stay = value[failed]
        q = state_cost[:, None] + np.column_stack(
            [stay, (1-success)*stay+success*value[refresh[0]]+packet_cost,
             (1-success)*stay+success*value[refresh[1]]+packet_cost])
        updated = q.min(axis=1)
        updated -= updated[0]
        if np.max(np.abs(updated-value)) < 1e-10:
            return q.reshape(AGES, AGES, 3)
        value = updated
    raise RuntimeError("Cleanup relative value iteration did not converge")


def poll_choice(table, g, service, now, horizon):
    """Select a field or execution report with public capacity and service checks."""
    available = []
    for robot in range(g.N):
        if g.capacity[robot] <= 1e-9 or now < g.poll_pending_until[robot] - 1e-9:
            continue
        if now - g.last_poll[robot] <= 1:
            continue
        report_delay, _, followup_delay = service.peek(now, robot, -1, False, STEP)
        usable = horizon - now - max(report_delay, STEP + followup_delay)
        if report_delay > STEP or usable <= 0:
            continue
        available.append((robot, float(min(g.capacity[robot], .12*usable))))
    if not available:
        return -1, {"reason": "no_usable_report"}
    i, inventory = max(available, key=lambda x: (g.age[x[0]]*x[1], -x[0]))
    j, context_inventory = max(available, key=lambda x: (
        g.epoch[x[0]] > g.ack[x[0]], -max(g.expiry[x[0]]-now, 0), g.age[x[0]], -x[0]))
    a = min(AGES-1, int(g.age[i]/STEP))
    b = min(AGES-1, int(g.age[j]/STEP)) if g.epoch[j] > g.ack[j] else 0
    q = table[a, b]
    option = int(np.argmin(q))
    return [-1, i, j][option], dict(field_robot=i, context_robot=j, bins=[a,b],
        values=q.tolist(), option=option, estimated_collectable=[inventory,context_inventory])
