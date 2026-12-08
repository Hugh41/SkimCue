"""
Calibrated kinematic model of the Webots hexapod robot
========================================================
Replaces the point-mass USV (ṗ = v) of the original benchmark with the
finite-body, heading-dependent robot used in RobotNavigation2.

Gait primitives (measured in Webots, ``controllers/gait_calibration``,
raw data ``results/robot_gait_calibration_raw.json``; 32 ms basic step,
three start headings, identical to 3 significant digits):

    primitive   forward speed v   yaw rate ω        source gait
    stop        0                 0                 legs held
    straight    0.259 m/s         0                 fuzzy_core._straight_pattern
    left        0.112 m/s         +25.2 deg/s       fuzzy_core._turn_pattern('left')
    right       0.112 m/s         −25.2 deg/s       fuzzy_core._turn_pattern('right')

The robot has no reverse gait and cannot turn in place (the in-place
T60L action was dropped from the BC action set).  Time-sharing the
primitives over 0.128 s gait slots (one 4-row gait cycle) realises, on
average, any (v, ω) in the convex hull

    U = conv{(0,0), (V_S,0), (V_T,+W_T), (V_T,−W_T)},

i.e. |ω| ≤ W_T and a·V_T ≤ v ≤ V_S − a(V_S − V_T) with a = |ω|/W_T.

Body: main-body mesh 0.40 m × 0.25 m (``meshes/robot_body``).  Its
actuation/sensing footprint is the body-aligned anisotropic Gaussian

    a_i(s) ∝ exp(−d_∥²/(2σ_∥²) − d_⊥²/(2σ_⊥²)),  ∫_Ω a_i ds = 1,

with σ_∥ = 0.20 m, σ_⊥ = 0.125 m (half body length / width) and (d_∥, d_⊥)
the offset of s from the body centre in the body frame.  The robot
measures z_i = ∫ a_i x ds over its shell, so Theorem 3 holds exactly.
"""

from __future__ import annotations

import numpy as np

# ── calibrated gait primitives ────────────────────────────────────────────
V_STRAIGHT = 0.259                    # m/s
V_TURN     = 0.112                    # m/s
W_TURN     = float(np.radians(25.2))  # rad/s  (turning radius 0.26 m)
GAIT_SLOT  = 0.128                    # s, one 4-row gait cycle at 32 ms

PRIM_NAMES = ("stop", "straight", "left", "right")
PRIM_VW = np.array([[0.0,        0.0],
                    [V_STRAIGHT, 0.0],
                    [V_TURN,     +W_TURN],
                    [V_TURN,     -W_TURN]])

# ── body geometry ─────────────────────────────────────────────────────────
BODY_LEN   = 0.40
BODY_WID   = 0.25
SIGMA_PAR  = 0.5 * BODY_LEN          # 0.200 m
SIGMA_PERP = 0.5 * BODY_WID          # 0.125 m
R_BODY     = 0.5 * BODY_LEN          # collision radius of the shell (m)

# ── heading tracking ─────────────────────────────────────────────────────
K_PSI = 2.0                          # heading gain (1/s)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi


def body_mask(S1: np.ndarray, S2: np.ndarray, DS: float,
              x: float, y: float, psi: float) -> np.ndarray:
    """Normalised body-aligned Gaussian footprint on the grid (∫a ds = 1)."""
    c, s = np.cos(psi), np.sin(psi)
    d1 = (S1 - x) * c + (S2 - y) * s
    d2 = -(S1 - x) * s + (S2 - y) * c
    a = np.exp(-0.5 * (d1 / SIGMA_PAR) ** 2 - 0.5 * (d2 / SIGMA_PERP) ** 2)
    tot = a.sum() * DS * DS
    if tot > 1e-12:
        a /= tot
    return a


def body_density(s1: np.ndarray, s2: np.ndarray,
                 x: np.ndarray, y: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Continuous footprint density a(s; p, ψ) (unit mass on ℝ²).

    Broadcasts over (points, vehicles); used for the PINN forcing term."""
    c, s = np.cos(psi), np.sin(psi)
    d1 = (s1 - x) * c + (s2 - y) * s
    d2 = -(s1 - x) * s + (s2 - y) * c
    return (np.exp(-0.5 * (d1 / SIGMA_PAR) ** 2 - 0.5 * (d2 / SIGMA_PERP) ** 2)
            / (2.0 * np.pi * SIGMA_PAR * SIGMA_PERP))


# 3×3 Gauss–Hermite rule for E[f(ξ)], ξ ~ N(0, I₂): nodes {−√3, 0, √3},
# weights {1/6, 2/3, 1/6}.  Exact for polynomials up to degree 5 per axis.
_GH_N = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
_GH_W = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
_Q1, _Q2 = np.meshgrid(_GH_N, _GH_N, indexing="ij")
QUAD_PAR  = (_Q1.ravel() * SIGMA_PAR).astype(np.float32)
QUAD_PERP = (_Q2.ravel() * SIGMA_PERP).astype(np.float32)
QUAD_W    = np.outer(_GH_W, _GH_W).ravel().astype(np.float32)
N_QUAD    = QUAD_W.size


def quad_points(x: float, y: float, psi: float):
    """World-frame quadrature nodes of the footprint: z ≈ Σ_k w_k x(q_k)."""
    c, s = np.cos(psi), np.sin(psi)
    return (x + c * QUAD_PAR - s * QUAD_PERP,
            y + s * QUAD_PAR + c * QUAD_PERP)


def legacy_box_points(x: float, y: float, eps: float):
    """The original USV code's 2×2 sub-points at ±ε/2 (world frame); padded
    to N_QUAD nodes by repetition so tensor shapes are unchanged."""
    o = np.array([-0.5 * eps, 0.5 * eps])
    gx, gy = np.meshgrid(o, o)
    px, py = (x + gx.ravel()), (y + gy.ravel())
    idx = np.arange(N_QUAD) % 4
    return px[idx].astype(np.float32), py[idx].astype(np.float32)


def body_probes(x: float, y: float, psi: float, eps: float):
    """Head/tail/left/right probe points at distance ε in the body frame."""
    c, s = np.cos(psi), np.sin(psi)
    s1 = np.array([x + eps * c, x - eps * c, x - eps * s, x + eps * s])
    s2 = np.array([y + eps * s, y - eps * s, y + eps * c, y - eps * c])
    return s1, s2


def probe_gradient(vals: np.ndarray, psi: float, eps: float) -> np.ndarray:
    """World-frame gradient from the four body-frame probe values."""
    g_par  = (vals[0] - vals[1]) / (2.0 * eps)
    g_perp = (vals[2] - vals[3]) / (2.0 * eps)
    c, s = np.cos(psi), np.sin(psi)
    return np.array([c * g_par - s * g_perp, s * g_par + c * g_perp])


def command_from_velocity(v_des: np.ndarray, psi: float) -> tuple:
    """Map a desired planar velocity to an admissible (v, ω) ∈ U.

    Heading is steered towards v_des; forward speed is the projection of
    v_des on the heading.  The pair is then projected onto U with priority
    on ω (heading first), then v clipped to the feasible band.
    """
    speed = float(np.hypot(v_des[0], v_des[1]))
    if speed < 1e-9:
        return 0.0, 0.0
    e = float(wrap(np.arctan2(v_des[1], v_des[0]) - psi))
    w = float(np.clip(K_PSI * e, -W_TURN, W_TURN))
    v = speed * max(np.cos(e), 0.0)
    a = abs(w) / W_TURN
    v = float(np.clip(v, a * V_TURN, V_STRAIGHT - a * (V_STRAIGHT - V_TURN)))
    return v, w


def duty_fractions(v: float, w: float) -> np.ndarray:
    """Convex weights of (stop, straight, left, right) that average to (v, ω)."""
    a = abs(w) / W_TURN
    f_turn = a
    f_str = max(0.0, (v - a * V_TURN) / V_STRAIGHT)
    f_stop = max(0.0, 1.0 - f_turn - f_str)
    f = np.array([f_stop, f_str, f_turn if w > 0 else 0.0,
                  f_turn if w < 0 else 0.0])
    return f / f.sum()


class RobotSwarm:
    """Planar robot team: state (x, y, ψ), gait-slot scheduler, body contact.

    mode="gait"  — each robot executes one calibrated primitive per gait
                   slot, chosen by a sigma-delta (error-accumulating) scheduler
                   so the slot-average tracks the commanded (v, ω).
    mode="avg"   — the averaged unicycle with (v, ω) ∈ U applied directly.
    mode="holonomic" — ablation: same shell and top speed V_S, but the body
                   moves along v_des instantly (no heading/turn constraint).
    """

    def __init__(self, state0: np.ndarray, L: float, dt: float,
                 margin: float, mode: str = "gait",
                 min_sep: float = 2.0 * R_BODY):
        self.state = np.array(state0, dtype=float).copy()
        self.n = self.state.shape[0]
        self.L, self.dt, self.margin = float(L), float(dt), float(margin)
        self.mode = mode
        self.min_sep = float(min_sep)
        self.slot_steps = max(1, int(round(GAIT_SLOT / dt)))
        self._k = 0
        self._acc = np.zeros((self.n, len(PRIM_NAMES)))
        self._prim = np.zeros(self.n, dtype=int)
        self.cmd = np.zeros((self.n, 2))
        self.applied = np.zeros((self.n, 2))
        self.contacts = 0

    @property
    def pos(self) -> np.ndarray:
        return self.state[:, :2]

    def step(self, v_des: np.ndarray) -> np.ndarray:
        """Advance one DT given desired planar velocities (n, 2)."""
        if self.mode == "holonomic":
            return self._step_holonomic(np.asarray(v_des, dtype=float))
        new_slot = (self._k % self.slot_steps) == 0
        for i in range(self.n):
            v, w = command_from_velocity(v_des[i], self.state[i, 2])
            self.cmd[i] = (v, w)
            if self.mode == "avg":
                self.applied[i] = (v, w)
                continue
            if new_slot:
                self._acc[i] += duty_fractions(v, w)
                j = int(np.argmax(self._acc[i]))
                self._acc[i, j] -= 1.0
                self._prim[i] = j
            self.applied[i] = PRIM_VW[self._prim[i]]
        self._k += 1
        self._integrate()
        self._resolve_contacts()
        return self.state

    def _step_holonomic(self, v_des: np.ndarray) -> np.ndarray:
        for i in range(self.n):
            v = v_des[i]
            sp = float(np.hypot(v[0], v[1]))
            if sp > V_STRAIGHT:
                v = v * (V_STRAIGHT / sp); sp = V_STRAIGHT
            self.state[i, :2] += self.dt * v
            if sp > 1e-6:
                self.state[i, 2] = np.arctan2(v[1], v[0])
            self.cmd[i] = self.applied[i] = (sp, 0.0)
        self._k += 1
        lo, hi = self.margin, self.L - self.margin
        self.state[:, :2] = np.clip(self.state[:, :2], lo, hi)
        self._resolve_contacts()
        return self.state

    def _integrate(self):
        dt = self.dt
        for i in range(self.n):
            v, w = self.applied[i]
            x, y, psi = self.state[i]
            if abs(w) < 1e-9:
                x += v * dt * np.cos(psi)
                y += v * dt * np.sin(psi)
            else:
                x += v / w * (np.sin(psi + w * dt) - np.sin(psi))
                y -= v / w * (np.cos(psi + w * dt) - np.cos(psi))
            psi = float(wrap(psi + w * dt))
            self.state[i] = (x, y, psi)
        lo, hi = self.margin, self.L - self.margin
        self.state[:, :2] = np.clip(self.state[:, :2], lo, hi)

    def _resolve_contacts(self):
        """Shells cannot overlap: symmetric push-apart (contact constraint)."""
        if self.min_sep <= 0.0:
            return
        lo, hi = self.margin, self.L - self.margin
        p = self.state[:, :2]
        for _ in range(3):
            hit = False
            for a in range(self.n):
                for b in range(a + 1, self.n):
                    d = p[b] - p[a]
                    dist = float(np.hypot(d[0], d[1]))
                    if dist < self.min_sep:
                        hit = True
                        if dist < 1e-9:
                            d = np.array([1.0, 0.0]); dist = 1e-9
                        push = 0.5 * (self.min_sep - dist) * d / dist
                        p[a] = np.clip(p[a] - push, lo, hi)
                        p[b] = np.clip(p[b] + push, lo, hi)
            if not hit:
                break
            self.contacts += 1


def initial_state(pos0: np.ndarray, L: float,
                  heading: str | float = "center") -> np.ndarray:
    """(n, 3) initial state; heading 'center' points every robot at Ω's centre."""
    pos0 = np.asarray(pos0, dtype=float)
    if isinstance(heading, str) and heading == "center":
        psi = np.arctan2(0.5 * L - pos0[:, 1], 0.5 * L - pos0[:, 0])
    elif isinstance(heading, str) and heading == "away":
        psi = np.arctan2(pos0[:, 1] - 0.5 * L, pos0[:, 0] - 0.5 * L)
    else:
        psi = np.full(len(pos0), float(heading))
    return np.column_stack([pos0, psi])
