"""
Empirical test of a DSD-based upper bound proxy on TV(P*, P_hat) in:
  1) PyMDPtoolbox "Forest" MDP
  2) A modified FrozenLake (no terminals/sinks; soft restarts)

What this does
--------------
For each (s,a):
  - Treat P*(·|s,a) as known (tabular).
  - Collect an offline dataset by simulating a behavior policy π_b.
  - Build empirical transition model P_hat from counts.
  - Compute:
      TV(s,a) = 0.5 * sum_{s'} |P*(s'|s,a) - P_hat(s'|s,a)|
      DSD(s,a) from the discrete Stein kernel κ_P* using a 1D cyclic permutation
  - Report the ratio TV/DSD across (s,a) and show scatter plots.

Important modeling choice
-------------------------
The DSD definition in your draft uses a discrete score that depends on P*.
We therefore compute the Stein kernel w.r.t. P*(·|s,a) exactly (tabular).

We also simplify the “state as vector” part by using a 1D cyclic permutation on state index:
  v(s') = (s'+1) mod nS,  hat(s') = (s'-1) mod nS
This makes the partial difference operator well-defined even for integer states (Forest/FrozenLake).

Dependencies
------------
pip install pymdptoolbox numpy matplotlib
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Utilities: TV, empirical P_hat
# -----------------------------

def smooth_transitions(P: np.ndarray, eps: float = 0.01) -> np.ndarray:
    """
    Mix every row of P with a uniform distribution:
        P_smooth(s'|s,a) = (1 - eps) * P(s'|s,a) + eps / |S|

    This guarantees P_smooth(s'|s,a) > 0 for all s', which is required
    for the discrete score function (and hence DSD) to be well-defined.
    """
    nS = P.shape[-1]
    return (1.0 - eps) * P + eps * np.ones_like(P) / nS


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between categorical distributions p,q."""
    return 0.5 * float(np.sum(np.abs(p - q)))


def empirical_phat_from_counts(counts_next: np.ndarray, nS: int, smoothing: float = 0.0) -> np.ndarray:
    """
    counts_next: shape (nS,) counts of next-states for fixed (s,a)
    returns: P_hat(·|s,a) shape (nS,)
    """
    c = counts_next.astype(np.float64)
    if smoothing > 0:
        c = c + smoothing
    total = c.sum()
    if total <= 0:
        # fallback uniform
        return np.ones(nS, dtype=np.float64) / nS
    return c / total


# ----------------------------------------
# DSD ingredients (1D cyclic permutations)
# ----------------------------------------

def v(s: int, nS: int) -> int:
    """Cyclic permutation v(s) = s+1 mod nS."""
    return (s + 1) % nS


def hat(s: int, nS: int) -> int:
    """Inverse cyclic permutation hat(s) = s-1 mod nS."""
    return (s - 1) % nS


def l_hamming_1d(x: int, y: int) -> float:
    """
    Exponential Hamming kernel in 1D:
      l(x,y) = exp(-1 * 1{x != y})
    """
    return math.exp(-1.0) if x != y else 1.0


def delta_star_x_l(x: int, y: int, nS: int) -> float:
    """Δ*_x l(x,y) = l(x,y) - l(hat(x), y)."""
    return l_hamming_1d(x, y) - l_hamming_1d(hat(x, nS), y)


def delta_star_y_l(x: int, y: int, nS: int) -> float:
    """Δ*_y l(x,y) = l(x,y) - l(x, hat(y))."""
    return l_hamming_1d(x, y) - l_hamming_1d(x, hat(y, nS))


def delta_star_x_delta_star_y_l(x: int, y: int, nS: int) -> float:
    """
    Δ*_x Δ*_y l(x,y)
      = [l(x,y) - l(hat(x),y)] - [l(x,hat(y)) - l(hat(x),hat(y))]
    """
    return (l_hamming_1d(x, y) - l_hamming_1d(hat(x, nS), y)
            - l_hamming_1d(x, hat(y, nS)) + l_hamming_1d(hat(x, nS), hat(y, nS)))


def score_sp(p: np.ndarray, s_next: int) -> float:
    """
    1D discrete score S_P(s_next) following Koppel et al. (2024):
      S_P(s') = P(v(s')) / P(s') - 1
    (If P(s')=0, define score as 0 to avoid inf; this is a practical guard.)
    """
    nS = p.shape[0]
    ps = float(p[s_next])
    if ps <= 0:
        return 0.0
    return float(p[v(s_next, nS)]) / ps - 1.0


def stein_kernel_kappa(p_star: np.ndarray, x: int, y: int) -> float:
    """
    Discrete Stein kernel κ_{P*}(x,y) specialized to 1D cyclic permutation.

    Using your Eq (26) structure in 1D (trace term becomes scalar):
      κ(x,y) =
        S(x) * l(x,y) * S(y)
        - S(x) * Δ*_y l(x,y)
        - Δ*_x l(x,y) * S(y)
        + Δ*_x Δ*_y l(x,y)
    """
    nS = p_star.shape[0]
    Sx = score_sp(p_star, x)
    Sy = score_sp(p_star, y)
    lxy = l_hamming_1d(x, y)
    term1 = Sx * lxy * Sy
    term2 = - Sx * delta_star_y_l(x, y, nS)
    term3 = - delta_star_x_l(x, y, nS) * Sy
    term4 = delta_star_x_delta_star_y_l(x, y, nS)
    return float(term1 + term2 + term3 + term4)


def dsd_u_statistic(next_samples: np.ndarray, p_star: np.ndarray) -> float:
    """
    Empirical DSD via U-statistic (excludes diagonal i==j):
      DSD = sqrt( (1/m(m-1)) * Σ_{i≠j} κ_{P*}(x_i, x_j) )
    next_samples: array of next-states drawn from dataset D(s,a)
    """
    m = int(next_samples.shape[0])
    if m <= 1:
        return 0.0
    # For stability: if m is huge, subsample.
    # This keeps runtime manageable without changing the API.
    max_m = 800
    if m > max_m:
        idx = np.random.choice(m, size=max_m, replace=False)
        xs = next_samples[idx]
        m = max_m
    else:
        xs = next_samples

    acc = 0.0
    for i in range(m):
        xi = int(xs[i])
        for j in range(m):
            if i == j:
                continue
            acc += stein_kernel_kappa(p_star, xi, int(xs[j]))
    raw = acc / (m * (m - 1))
    return math.sqrt(max(0.0, raw))


# -----------------------------
# Environments: Forest and Lake
# -----------------------------

def build_forest_from_pymdptoolbox(S: int = 30, r1: float = 4.0, r2: float = 2.0, p: float = 0.1,
                                   transition_smooth: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """
    PyMDPtoolbox Forest example with optional transition smoothing.

    transition_smooth > 0 mixes every row of P with a uniform distribution
    so that P(s'|s,a) > 0 for all s', which is required for a well-defined
    discrete score function (and hence DSD).

    Returns:
      P: shape (nA, nS, nS)
      R: shape (nS, nA)
    """
    from mdptoolbox import example
    P, R = example.forest(S=S, r1=r1, r2=r2, p=p)
    P = np.array(P, dtype=np.float64)  # (A,S,S)
    R = np.array(R, dtype=np.float64)  # (S,A) or (A,S,S) depending; forest gives (S,A)
    if R.ndim == 3:
        # convert to expected reward per (s,a)
        # R[a,s,s'] -> sum_s' P[a,s,s']*R[a,s,s']
        R2 = np.zeros((P.shape[1], P.shape[0]), dtype=np.float64)
        for a in range(P.shape[0]):
            R2[:, a] = (P[a] * R[a]).sum(axis=1)
        R = R2
    if transition_smooth > 0:
        P = smooth_transitions(P, eps=transition_smooth)
    return P, R


@dataclass
class FrozenLakeSoft:
    nrow: int = 4
    ncol: int = 4
    slip: float = 0.2  # probability to slip left/right instead of intended
    start_state: int = 0
    hole_states: Tuple[int, ...] = (5, 7, 11, 12)
    goal_state: int = 15
    restart_dist: str = "start"  # "start" or "uniform"
    transition_smooth: float = 0.01

    def __post_init__(self):
        self.nS = self.nrow * self.ncol
        self.nA = 4  # 0:L,1:D,2:R,3:U
        self.P = self._build_transition()
        if self.transition_smooth > 0:
            self.P = smooth_transitions(self.P, eps=self.transition_smooth)
        self.R = self._build_reward()

    def _s_to_xy(self, s: int) -> Tuple[int, int]:
        return (s // self.ncol, s % self.ncol)

    def _xy_to_s(self, r: int, c: int) -> int:
        return r * self.ncol + c

    def _move(self, s: int, a: int) -> int:
        r, c = self._s_to_xy(s)
        if a == 0:  # left
            c = max(0, c - 1)
        elif a == 1:  # down
            r = min(self.nrow - 1, r + 1)
        elif a == 2:  # right
            c = min(self.ncol - 1, c + 1)
        elif a == 3:  # up
            r = max(0, r - 1)
        return self._xy_to_s(r, c)

    def _restart_distribution(self) -> np.ndarray:
        if self.restart_dist == "uniform":
            return np.ones(self.nS, dtype=np.float64) / self.nS
        # default: restart to start state
        d = np.zeros(self.nS, dtype=np.float64)
        d[self.start_state] = 1.0
        return d

    def _build_transition(self) -> np.ndarray:
        """
        No terminal absorbing states.
        If you land in a hole or goal, the NEXT transition is a "soft restart"
        according to restart distribution (making the chain irreducible if restart is uniform,
        and typically still strongly connected even if restart is start-only).
        """
        nS, nA = self.nS, self.nA
        P = np.zeros((nA, nS, nS), dtype=np.float64)
        restart = self._restart_distribution()

        # slip model: intended with prob (1-slip), otherwise perpendicular left/right split
        perp = {
            0: (3, 1),  # L -> (U,D)
            1: (0, 2),  # D -> (L,R)
            2: (1, 3),  # R -> (D,U)
            3: (2, 0),  # U -> (R,L)
        }

        for s in range(nS):
            for a in range(nA):
                # If currently in hole/goal, soft restart immediately.
                if s in self.hole_states or s == self.goal_state:
                    P[a, s, :] = restart
                    continue

                a1, a2 = perp[a]
                s_int = self._move(s, a)
                s_p1 = self._move(s, a1)
                s_p2 = self._move(s, a2)

                P[a, s, s_int] += (1.0 - self.slip)
                P[a, s, s_p1] += self.slip / 2.0
                P[a, s, s_p2] += self.slip / 2.0

        # normalize row-stochastic
        row_sums = P.sum(axis=2, keepdims=True)
        P = np.divide(P, row_sums, out=np.zeros_like(P), where=row_sums > 0)
        return P

    def _build_reward(self) -> np.ndarray:
        """
        Reward for stepping into goal state (on the transition INTO goal),
        but goal is not terminal: after reaching goal, next step restarts.
        """
        nS, nA = self.nS, self.nA
        R = np.zeros((nS, nA), dtype=np.float64)
        for s in range(nS):
            for a in range(nA):
                # expected reward depends on where you go
                R[s, a] = self.P[a, s, self.goal_state] * 1.0
        return R


# -----------------------------
# Data collection (offline batch)
# -----------------------------

def simulate_dataset(P: np.ndarray,
                     n_steps: int,
                     behavior_policy: Callable[[int], int],
                     start_dist: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate a long continuing Markov chain to collect (s,a,s') transitions.

    P: (nA,nS,nS)
    start_dist: (nS,)
    Returns arrays s_t, a_t, s_{t+1} length n_steps
    """
    nA, nS, _ = P.shape
    s = int(np.random.choice(nS, p=start_dist))
    s_arr = np.empty(n_steps, dtype=np.int32)
    a_arr = np.empty(n_steps, dtype=np.int32)
    sp_arr = np.empty(n_steps, dtype=np.int32)

    for t in range(n_steps):
        a = int(behavior_policy(s))
        sp = int(np.random.choice(nS, p=P[a, s]))
        s_arr[t] = s
        a_arr[t] = a
        sp_arr[t] = sp
        s = sp
    return s_arr, a_arr, sp_arr


def make_random_behavior(nA: int, eps: float = 0.2) -> Callable[[int], int]:
    """
    ε-greedy-ish behavior without a Q-function:
      with prob eps choose uniform random action,
      otherwise choose a fixed "preferred" action by hashing state.
    This creates non-uniform visitation while still exploring.
    """
    def pi_b(s: int) -> int:
        if random.random() < eps:
            return random.randrange(nA)
        return (s * 1315423911) % nA
    return pi_b


# -----------------------------
# Experiment: compute TV and DSD
# -----------------------------

def compute_tv_dsd_tables(P_star: np.ndarray,
                          s_arr: np.ndarray,
                          a_arr: np.ndarray,
                          sp_arr: np.ndarray,
                          smoothing: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each (s,a), compute:
      - TV(P*, P_hat)
      - DSD(D(s,a), P*)
      - ratio TV / (DSD + tiny)

    Returns:
      tv_table: (nS,nA)
      dsd_table: (nS,nA)
      ratio_table: (nS,nA)
    """
    nA, nS, _ = P_star.shape
    tv_table = np.zeros((nS, nA), dtype=np.float64)
    dsd_table = np.zeros((nS, nA), dtype=np.float64)

    # bucket next-state samples by (s,a)
    buckets: List[List[int]] = [[[] for _ in range(nA)] for __ in range(nS)]
    for s, a, sp in zip(s_arr, a_arr, sp_arr):
        buckets[int(s)][int(a)].append(int(sp))

    for s in range(nS):
        for a in range(nA):
            p = P_star[a, s].copy()
            nxt = np.array(buckets[s][a], dtype=np.int32)

            # empirical P_hat from counts
            counts = np.zeros(nS, dtype=np.int64)
            if nxt.size > 0:
                for sp in nxt:
                    counts[sp] += 1
            phat = empirical_phat_from_counts(counts, nS=nS, smoothing=smoothing)

            tv_table[s, a] = tv_distance(p, phat)
            dsd_table[s, a] = dsd_u_statistic(nxt, p_star=p) if nxt.size > 1 else 0.0

    tiny = 1e-12
    ratio_table = tv_table / (dsd_table + tiny)
    return tv_table, dsd_table, ratio_table


def summarize_and_plot(name: str,
                       tv: np.ndarray,
                       dsd: np.ndarray,
                       ratio: np.ndarray) -> None:
    # mask out empty (dsd=0) entries for ratio stats
    mask = dsd > 0
    ratios = ratio[mask]
    tvs = tv[mask]
    dsds = dsd[mask]

    print(f"\n=== {name} ===")
    print(f"Nonempty (s,a) pairs: {mask.sum()} / {tv.size}")
    print(f"TV:   min={tv.min():.6g}, median={np.median(tv):.6g}, max={tv.max():.6g}")
    if mask.sum() > 0:
        print(f"DSD:  min={dsds.min():.6g}, median={np.median(dsds):.6g}, max={dsds.max():.6g}")
        print(f"TV/DSD: min={ratios.min():.6g}, median={np.median(ratios):.6g}, max={ratios.max():.6g}")
    else:
        print("DSD: all zero (insufficient samples per (s,a)). Increase n_steps.")

    # scatter: DSD vs TV
    plt.figure()
    plt.scatter(dsds, tvs, s=12)
    plt.xlabel("DSD(s,a)")
    plt.ylabel("TV(P*(·|s,a), P_hat(·|s,a))")
    plt.title(f"{name}: TV vs DSD (per (s,a))")
    plt.grid(True)

    # scatter: ratio vs TV (optional diagnostic)
    plt.figure()
    plt.scatter(tvs, ratios, s=12)
    plt.xlabel("TV")
    plt.ylabel("TV / DSD")
    plt.title(f"{name}: ratio TV/DSD (per (s,a))")
    plt.grid(True)

    plt.show()


# -----------------------------
# Main: run both environments
# -----------------------------

def run_forest(nS: int = 30,
               n_steps: int = 200_000,
               eps_behavior: float = 0.25,
               smoothing: float = 0.0) -> None:
    P, R = build_forest_from_pymdptoolbox(S=nS)
    nA, nS2, _ = P.shape
    assert nS2 == nS
    start_dist = np.ones(nS, dtype=np.float64) / nS  # continuing chain start

    pi_b = make_random_behavior(nA=nA, eps=eps_behavior)
    s_arr, a_arr, sp_arr = simulate_dataset(P, n_steps=n_steps, behavior_policy=pi_b, start_dist=start_dist)

    tv, dsd, ratio = compute_tv_dsd_tables(P, s_arr, a_arr, sp_arr, smoothing=smoothing)
    summarize_and_plot("Forest (PyMDPtoolbox)", tv, dsd, ratio)


def run_frozenlake_soft(nrow: int = 4,
                        ncol: int = 4,
                        slip: float = 0.2,
                        restart_dist: str = "start",  # "start" or "uniform"
                        n_steps: int = 400_000,
                        eps_behavior: float = 0.30,
                        smoothing: float = 0.0) -> None:
    env = FrozenLakeSoft(nrow=nrow, ncol=ncol, slip=slip, restart_dist=restart_dist)
    P = env.P
    nA, nS, _ = P.shape
    # continuing chain start
    if restart_dist == "uniform":
        start_dist = np.ones(nS, dtype=np.float64) / nS
    else:
        start_dist = np.zeros(nS, dtype=np.float64)
        start_dist[env.start_state] = 1.0

    pi_b = make_random_behavior(nA=nA, eps=eps_behavior)
    s_arr, a_arr, sp_arr = simulate_dataset(P, n_steps=n_steps, behavior_policy=pi_b, start_dist=start_dist)

    tv, dsd, ratio = compute_tv_dsd_tables(P, s_arr, a_arr, sp_arr, smoothing=smoothing)
    summarize_and_plot(f"FrozenLakeSoft (restart={restart_dist}, slip={slip})", tv, dsd, ratio)


def run_many_trials(env_name: str = "forest",
                    n_trials: int = 500,
                    n_steps_per_trial: int = 50_000,
                    **env_kwargs) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Run n_trials independent experiments, collect all (TV, DSD) pairs.

    Returns:
        all_tvs: array of TV values from all trials and (s,a) pairs
        all_dsds: array of DSD values (matched indices)
        n_violations: count where DSD > TV
    """
    all_tvs = []
    all_dsds = []

    for trial in range(n_trials):
        # Build environment
        if env_name == "forest":
            nS = env_kwargs.get("nS", 30)
            P, R = build_forest_from_pymdptoolbox(S=nS)
            nA = P.shape[0]
            start_dist = np.ones(nS, dtype=np.float64) / nS
        elif env_name == "frozenlake":
            env = FrozenLakeSoft(**{k: v for k, v in env_kwargs.items() if k in
                                    ['nrow', 'ncol', 'slip', 'restart_dist', 'transition_smooth']})
            P = env.P
            nA, nS = P.shape[0], P.shape[1]
            if env_kwargs.get("restart_dist", "start") == "uniform":
                start_dist = np.ones(nS, dtype=np.float64) / nS
            else:
                start_dist = np.zeros(nS, dtype=np.float64)
                start_dist[env.start_state] = 1.0
        else:
            raise ValueError(f"Unknown env: {env_name}")

        # Simulate
        eps_behavior = env_kwargs.get("eps_behavior", 0.25)
        pi_b = make_random_behavior(nA=nA, eps=eps_behavior)
        s_arr, a_arr, sp_arr = simulate_dataset(P, n_steps=n_steps_per_trial,
                                                 behavior_policy=pi_b, start_dist=start_dist)

        # Compute TV and DSD
        tv, dsd, _ = compute_tv_dsd_tables(P, s_arr, a_arr, sp_arr, smoothing=0.0)

        # Collect non-empty pairs (where we have enough samples for DSD)
        mask = dsd > 0
        all_tvs.extend(tv[mask].tolist())
        all_dsds.extend(dsd[mask].tolist())

        if (trial + 1) % 50 == 0:
            print(f"  Trial {trial + 1}/{n_trials} done...", flush=True)

    all_tvs = np.array(all_tvs)
    all_dsds = np.array(all_dsds)
    # The bound is TV ≤ C·DSD, so violations are when TV > DSD (with C=1)
    # A more relaxed check: TV > C·DSD for some C > 1
    n_violations = int(np.sum(all_tvs > all_dsds))  # violations when TV exceeds DSD

    return all_tvs, all_dsds, n_violations


def run_500_trials_experiment(n_trials: int = 500):
    """Run n_trials each for Forest and FrozenLake, report violations."""

    print("=" * 60, flush=True)
    print(f"Running {n_trials} trials for Forest MDP...", flush=True)
    print("=" * 60, flush=True)
    tvs_f, dsds_f, viol_f = run_many_trials(
        env_name="forest",
        n_trials=n_trials,
        n_steps_per_trial=10_000,
        nS=30,
        eps_behavior=0.25
    )
    print(f"\nForest Results:", flush=True)
    print(f"  Total (s,a) pairs collected: {len(tvs_f)}", flush=True)
    print(f"  Violations (TV > DSD): {viol_f} / {len(tvs_f)} = {100*viol_f/len(tvs_f):.2f}%", flush=True)

    print("\n" + "=" * 60, flush=True)
    print(f"Running {n_trials} trials for FrozenLake (restart=start)...", flush=True)
    print("=" * 60, flush=True)
    tvs_ls, dsds_ls, viol_ls = run_many_trials(
        env_name="frozenlake",
        n_trials=n_trials,
        n_steps_per_trial=10_000,
        restart_dist="start",
        slip=0.2,
        eps_behavior=0.30
    )
    print(f"\nFrozenLake (restart=start) Results:", flush=True)
    print(f"  Total (s,a) pairs collected: {len(tvs_ls)}", flush=True)
    print(f"  Violations (TV > DSD): {viol_ls} / {len(tvs_ls)} = {100*viol_ls/len(tvs_ls):.2f}%", flush=True)

    print("\n" + "=" * 60, flush=True)
    print(f"Running {n_trials} trials for FrozenLake (restart=uniform)...", flush=True)
    print("=" * 60, flush=True)
    tvs_lu, dsds_lu, viol_lu = run_many_trials(
        env_name="frozenlake",
        n_trials=n_trials,
        n_steps_per_trial=10_000,
        restart_dist="uniform",
        slip=0.2,
        eps_behavior=0.30
    )
    print(f"\nFrozenLake (restart=uniform) Results:", flush=True)
    print(f"  Total (s,a) pairs collected: {len(tvs_lu)}", flush=True)
    print(f"  Violations (TV > DSD): {viol_lu} / {len(tvs_lu)} = {100*viol_lu/len(tvs_lu):.2f}%", flush=True)

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Environment':<35} {'Pairs':>10} {'Violations':>12} {'Rate':>10}")
    print("-" * 67)
    print(f"{'Forest':<35} {len(tvs_f):>10} {viol_f:>12} {100*viol_f/max(1,len(tvs_f)):>9.2f}%")
    print(f"{'FrozenLake (restart=start)':<35} {len(tvs_ls):>10} {viol_ls:>12} {100*viol_ls/max(1,len(tvs_ls)):>9.2f}%")
    print(f"{'FrozenLake (restart=uniform)':<35} {len(tvs_lu):>10} {viol_lu:>12} {100*viol_lu/max(1,len(tvs_lu)):>9.2f}%")

    # Plot all three
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, (tvs, dsds, name) in zip(axes, [
        (tvs_f, dsds_f, "Forest"),
        (tvs_ls, dsds_ls, "FrozenLake (restart=start)"),
        (tvs_lu, dsds_lu, "FrozenLake (restart=uniform)")
    ]):
        ax.scatter(dsds, tvs, s=5, alpha=0.3)
        max_val = max(dsds.max(), tvs.max()) if len(dsds) > 0 else 1
        ax.plot([0, max_val], [0, max_val], 'r--', label='DSD = TV')
        ax.set_xlabel("DSD")
        ax.set_ylabel("TV")
        ax.set_title(name)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("500_trials_results.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    np.random.seed(0)
    random.seed(0)

    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "original":
        # Run original single-experiment version
        run_forest(nS=30, n_steps=200_000, eps_behavior=0.25, smoothing=0.0)
        run_frozenlake_soft(restart_dist="start", slip=0.2, n_steps=400_000, eps_behavior=0.30, smoothing=0.0)
        run_frozenlake_soft(restart_dist="uniform", slip=0.2, n_steps=250_000, eps_behavior=0.30, smoothing=0.0)
    else:
        # Run the multi-trial experiment
        n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 500
        run_500_trials_experiment(n_trials=n_trials)

