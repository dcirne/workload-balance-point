#!/usr/bin/env python3
"""
workload_balance_point.py: workers and assignments in sprint cycles.

Model behind Dalmo Cirne's essay "Chasing Bottlenecks: Where Does Value Go When Technology Makes Everyone Faster?" (New Era of Work, Part 2).
Assignments are the prey, workers are the predators.

How time works: staffing changes once per sprint. During a sprint, headcount and
fatigue stay fixed while work keeps arriving and getting done continuously, so work
that arrives mid-sprint can be finished in the same sprint. At the end of each sprint
the company hires or cuts based on the money that sprint's finished work brought in,
people who quit leave, and fatigue is updated.

HOW TO USE
    1. Change any value in the CONFIG section below.
    2. Run:  python3 workload_balance_point.py
    3. Read the plain-English summary it prints. Charts (PNG), one CSV per run,
       and a copy of the summary go to the output directory next to this file.

All values are illustrative choices, not measurements. Time is in weeks.
"""

# =============================================================================
# CONFIG: change these values, then run the script
# =============================================================================

# --- Sprint rhythm ----------------------------------------------------------
SPRINT_WEEKS = 2.0          # Δt: sprint length, weeks (2.0)

# --- Where work comes from --------------------------------------------------
WORK_BEGETS_WORK = 1.5      # r: new work generated per open assignment per week when the backlog is small, 1/week (1.5)
PRODUCT_SCOPE = 125.0       # K: most open assignments the product or market can hold, assignments (125)
OUTSIDE_WORK = 0.5          # i0: work arriving each week regardless of the backlog, assignments/week (0.5)

# --- How fast people work ---------------------------------------------------
PRODUCTIVITY = 0.03         # p: completions per worker per open assignment per week, 1/(worker·week) (0.03)

# --- Money and people -------------------------------------------------------
REVENUE_PER_ASSIGNMENT = 2200.0   # v: revenue from one completed assignment, dollars/assignment (2,200)
COST_PER_WORKER_WEEK = 3000.0     # κ: fully loaded cost of one worker, dollars/(worker·week) (3,000, about $156,000 a year)
FUNDING_HORIZON = 25.0            # H: weeks of pay the company sets aside before adding a hire; also how fast losses force cuts, weeks (25)
ATTRITION = 0.004                 # d: share of workers who quit per week when nobody is tired, 1/week (0.004, about 19% a year)

# --- Fatigue ----------------------------------------------------------------
COMFORT_LOAD = 3.0          # c: open assignments per worker a team carries without strain, assignments/worker (3)
FATIGUE_GAIN = 0.05         # α: fatigue gained per week per assignment per worker above c, 1/(week·assignment/worker) (0.05)
FATIGUE_RECOVERY = 0.25     # β: share of fatigue that fades each week on its own, 1/week (0.25)
SLACK_RECOVERY = 0.0        # ρ: extra recovery per week per assignment per worker below c, 1/(week·assignment/worker) (0 = none)
FATIGUE_QUITS = 0.01        # γ: extra share of workers who quit per week at full fatigue, 1/week (0.01, about 41% a year on top of d)
FATIGUE_DRAG = 0.5          # δ: share of productivity lost at full fatigue, fraction (0.5 = an exhausted team works at half speed)

# --- Experiments --------------------------------------------------------------
AI_MULTIPLIER = 2.5         # m: productivity multiplier in the AI scenarios, times (2.5)
AI_START_WEEK = 100         # week at which AI adoption begins, weeks (100)
AI_RAMP_WEEKS = 26          # weeks AI adoption takes to reach full effect, weeks (26, about six months)
SHORTFALL = 0.30            # shock test: the team starts this share below its balance headcount, fraction (0.30)
SMALL_NUDGE = 0.01          # size of the "small disturbance" used for comparison, fraction (0.01 = 1% short)
SPRINT_LENGTHS_TO_TEST = [1.0, 2.0, 4.0, 8.0, 16.0, 26.0]   # sprint lengths for the shock test, shortfall tolerance, and AI scenarios, weeks
LONGEST_SPRINT_SCANNED = 52.0   # the sprint-length scan runs from 0.5 weeks up to this, weeks (52)
SENSITIVITY_ATTRITION = 0.01  # rerun the headline results with this weekly attrition, 1/week (0.01, about 41% a year)

# --- Run length and output ----------------------------------------------------
SIMULATE_SPRINTS = 1000     # sprints per run, long enough to see where each run ends up (1,000)
TAIL_SPRINTS = 200          # the last sprints used to judge "settles" or "oscillates" and to average results (200)
PLOT_WEEKS = 400            # weeks shown in the time charts (400)
COLLAPSE_BELOW = 1.0        # the team has collapsed when headcount falls below this, workers (1 = fewer than one person left)
CHECK_STEP_WEEKS = 0.002    # step for the step-by-step (RK2) check of the exact within-sprint solution, weeks (0.002)
OUTPUT_DIR = "output"       # directory, next to this script, for charts, CSV files, and summary.txt

# =============================================================================
# END OF CONFIG. Code below.
# =============================================================================

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_params(attrition=ATTRITION, revenue=REVENUE_PER_ASSIGNMENT):
    """Collect the CONFIG values into one dictionary and derive η."""
    P = dict(dt=SPRINT_WEEKS, r=WORK_BEGETS_WORK, K=PRODUCT_SCOPE, i0=OUTSIDE_WORK,
             p=PRODUCTIVITY, v=revenue, kappa=COST_PER_WORKER_WEEK,
             H=FUNDING_HORIZON, d=attrition, c=COMFORT_LOAD, alpha=FATIGUE_GAIN,
             beta=FATIGUE_RECOVERY, rho=SLACK_RECOVERY, gamma=FATIGUE_QUITS, delta=FATIGUE_DRAG)
    # η (eta): hires funded per completed assignment, workers/assignment.
    # One assignment's revenue v buys v/κ worker-weeks; a hire needs H weeks set aside.
    P["eta"] = P["v"] / (P["kappa"] * P["H"])
    return P


def annual_turnover(weekly):
    """Share of the team that leaves in a year at a constant weekly rate."""
    return 1 - (1 - weekly) ** 52


# -----------------------------------------------------------------------------
# The model, one sprint of length Δt
#   during the sprint (w and f fixed, q = p_eff w):
#       da/dt = r a (1 - a/K) + i0 - q a          backlog, continuous
#       C     = q ∫ a dt                            completions over the sprint
#       N     = a(Δt) - a(0) + C                    new work over the sprint
#   at the end of the sprint:
#       w' = w + η C - Δt (1/H + d_eff) w          (= w + [v C - κ w Δt]/(κ H) - Δt d_eff w)
#       f' = fatigue after Δt weeks at the sprint's average load L = (∫ a dt) / (Δt w)
#   p_eff = p m (1 - δ f),  d_eff = d + γ f
# -----------------------------------------------------------------------------
def within_sprint(a0, q, r, K, i0, T):
    """Exact backlog during one sprint of T weeks with staff fixed, and the area under it (∫ a dt).
    The backlog equation is logistic growth plus a constant inflow minus a constant drain, which has a
    closed-form solution: a(t) moves between the two roots a_hi and a_lo of r a (1 - a/K) + i0 - q a = 0.
    With r = 0 it is linear. The check_integration function confirms this against step-by-step integration."""
    a0 = np.maximum(a0, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        b = r / K
        c1 = r - q
        s = np.sqrt(c1 ** 2 + 4 * b * i0)
        up = c1 >= 0                                      # pick the cancellation-free form of each root
        a_hi = np.where(up, (c1 + s) / (2 * b), 2 * i0 / (s - c1))
        a_lo = np.where(up, -2 * i0 / (c1 + s), (c1 - s) / (2 * b))
        R = (a0 - a_hi) / (a0 - a_lo)
        E = np.exp(-s * T)
        a_logistic = (a_hi - a_lo * R * E) / (1 - R * E)
        area_logistic = a_hi * T + np.log((1 - R * E) / (1 - R)) / b
        g = np.exp(c1 * T)
        a_linear = (a0 + i0 / c1) * g - i0 / c1
        area_linear = (a0 + i0 / c1) * (g - 1) / c1 - i0 * T / c1
    logistic = np.asarray(b) > 0
    return np.where(logistic, a_logistic, a_linear), np.where(logistic, area_logistic, area_linear)


def step(a, w, f, P, dt, m, r, K, i0):
    """Advance one sprint. Works on numbers or numpy arrays. Returns the new state and the sprint's flows."""
    p_eff = P["p"] * m * (1 - P["delta"] * f)
    d_eff = P["d"] + P["gamma"] * f
    a_next, area = within_sprint(a, p_eff * w, r, K, i0, dt)
    done = p_eff * w * area
    new = a_next - a + done
    load = area / dt / w
    w_next = w + P["eta"] * done - dt * (1 / P["H"] + d_eff) * w
    # Fatigue relaxes toward the level the sprint's load sustains (exact for a constant load,
    # so long sprints don't overshoot).
    drive = P["alpha"] * np.maximum(0, load - P["c"])
    k = P["beta"] + P["rho"] * np.maximum(0, P["c"] - load)
    with np.errstate(divide="ignore", invalid="ignore"):
        relaxed = drive / k + (f - drive / k) * np.exp(-k * dt)
    f_next = np.clip(np.where(k > 0, relaxed, f + drive * dt), 0, 1)
    return a_next, w_next, f_next, new, done, load


def check_integration(P):
    """Largest relative gap between the exact within-sprint solution and RK2 with CHECK_STEP_WEEKS,
    over a spread of states, sprint lengths, and scenarios (including r = 0)."""
    worst = 0.0
    for a0, w, m, r, K, i0, T in ((50, 30.33, 1, P["r"], P["K"], P["i0"], 2), (50, 21.2, 1, P["r"], P["K"], P["i0"], 16),
                                  (5, 30, 2.5, P["r"], P["K"], P["i0"], 4), (120, 2, 1, P["r"], P["K"], P["i0"], 26),
                                  (0, 30, 2.5, 0.0, P["K"], 45.5, 2), (200, 20, 2.5, 2.5 * P["r"], 2.5 * P["K"], P["i0"], 6)):
        q = P["p"] * m * w
        rate = lambda x: r * x * (1 - x / K) + i0 - q * x
        n = int(round(T / CHECK_STEP_WEEKS))
        h, a, area = T / n, float(a0), 0.0
        for _ in range(n):
            mid = a + 0.5 * h * rate(a)
            area += h * mid
            a += h * rate(mid)
        exact_a, exact_area = within_sprint(np.float64(a0), q, r, K, i0, T)
        worst = max(worst, abs(a - exact_a) / max(exact_a, 1e-9), abs(area - exact_area) / exact_area)
    return worst


def balance_point(P, m=1.0, r=None, K=None, i0=None):
    """Steady backlog a* and headcount w* with no fatigue (exact for this model, any sprint length)."""
    r, K, i0 = (P["r"] if r is None else r), (P["K"] if K is None else K), (P["i0"] if i0 is None else i0)
    a = (1 / P["H"] + P["d"]) / (P["eta"] * P["p"] * m)
    w = (r * (1 - a / K) + i0 / a) / (P["p"] * m)
    return a, w


def sprint_eigenvalues(P, dt, m=1.0, r=None, K=None, i0=None, h=1e-5):
    """Eigenvalues of the sprint-to-sprint map (backlog, workers) at the balance point, no fatigue,
    from a central finite difference. Magnitudes below 1 mean small disturbances die out."""
    r, K, i0 = (P["r"] if r is None else r), (P["K"] if K is None else K), (P["i0"] if i0 is None else i0)
    x0 = np.array(balance_point(P, m, r, K, i0))
    Q = dict(P, alpha=0.0, gamma=0.0)
    J = np.zeros((2, 2))
    for j in range(2):
        dx = np.zeros(2)
        dx[j] = h * x0[j]
        hi = np.array(step(*(x0 + dx), 0.0, Q, dt, m, r, K, i0)[:2], dtype=float)
        lo = np.array(step(*(x0 - dx), 0.0, Q, dt, m, r, K, i0)[:2], dtype=float)
        J[:, j] = (hi - lo) / (2 * dx[j])
    return np.linalg.eigvals(J)


def stability_limit(P, m=1.0, r=None, K=None, i0=None):
    """Shortest sprint length (0.1-week grid up to LONGEST_SPRINT_SCANNED, then refined) at which an
    eigenvalue reaches magnitude 1, and how. None if small disturbances die out at every length scanned."""
    radius = lambda dt: np.abs(sprint_eigenvalues(P, dt, m, r, K, i0)).max()
    grid = np.arange(0.1, LONGEST_SPRINT_SCANNED + 1e-9, 0.1)
    bad = [dt for dt in grid if radius(dt) >= 1]
    if not bad:
        return None, None
    hi = bad[0]
    lo = hi - 0.1
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if radius(mid) >= 1 else (mid, hi)
    mu = sprint_eigenvalues(P, hi, m, r, K, i0)
    top = mu[np.argmax(np.abs(mu))]
    kind = ("an eigenvalue crosses -1 (two-sprint boom-and-bust cycle)" if abs(top.imag) < 1e-9 and top.real < 0 else
            "a complex pair reaches magnitude 1 (growing oscillations)" if abs(top.imag) >= 1e-9 else
            "an eigenvalue crosses +1")
    return float(hi), kind


def simulate(P, dt, a0, w0, m=1.0, r=None, K=None, i0=None, n=SIMULATE_SPRINTS):
    """Run n sprints for several teams at once, each starting fresh (fatigue 0).
    dt, a0, w0 may be numbers or one value per team (1-D). m, r, K, i0 may also be one row per sprint
    (2-D: n sprints x teams). Results always have a team axis.
    A team stops once headcount falls below COLLAPSE_BELOW; its later values are NaN."""
    r, K, i0 = (P["r"] if r is None else r), (P["K"] if K is None else K), (P["i0"] if i0 is None else i0)
    at = lambda x, s: x[s] if np.ndim(x) == 2 else x
    teams = np.broadcast(np.atleast_1d(np.asarray(dt, float)), np.asarray(a0, float), np.asarray(w0, float),
                         *[np.asarray(at(x, 0), float) for x in (m, r, K, i0)]).shape
    dt = np.broadcast_to(np.asarray(dt, float), teams)
    a = np.broadcast_to(np.asarray(a0, float), teams).copy()
    w = np.broadcast_to(np.asarray(w0, float), teams).copy()
    f = np.zeros(teams)
    keys = ("backlog", "workers", "fatigue", "load", "ai_multiplier", "new_work", "completed")
    rec = {k: np.full((n,) + teams, np.nan) for k in keys}
    collapsed_at = np.full(teams, -1)
    for s in range(n):
        ms = at(m, s)
        a1, w1, f1, new, done, load = step(a, w, f, P, dt, ms, at(r, s), at(K, s), at(i0, s))
        for k, x in zip(keys, (a, w, f, load, np.broadcast_to(ms, teams), new, done)):
            rec[k][s] = x
        gone = (w1 < COLLAPSE_BELOW) & (collapsed_at < 0)
        collapsed_at[gone] = s + 1
        dead = collapsed_at >= 0
        a, w, f = np.where(dead, np.nan, a1), np.where(dead, np.nan, w1), np.where(dead, np.nan, f1)
    rec["throughput_per_week"] = rec["completed"] / dt
    rec["revenue"] = P["v"] * rec["completed"]
    rec["payroll"] = P["kappa"] * rec["workers"] * dt
    rec["operating_profit"] = rec["revenue"] - rec["payroll"]
    rec["collapsed_at"], rec["dt"] = collapsed_at, dt
    return rec


def describe(run, j=0):
    """Judge how team j's run ends: collapses, settles, cycles with a fixed period, or oscillates."""
    dt = float(run["dt"][j])
    if run["collapsed_at"][j] >= 0:
        s = int(run["collapsed_at"][j])
        return dict(outcome="collapses", detail=f"collapses (below {COLLAPSE_BELOW:g} worker) after {s} sprints ({s * dt:.0f} weeks)")
    w = run["workers"][-TAIL_SPRINTS:, j]
    tp = run["throughput_per_week"][-TAIL_SPRINTS:, j]
    out = dict(mean=w.mean(), low=w.min(), high=w.max(), tp=tp.mean())
    if (w.max() - w.min()) < 1e-4 * w.mean():
        out.update(outcome="settles", detail=f"settles at {w[-1]:.2f} workers")
        return out
    period = next((k for k in (2, 4, 8, 16, 32, 64) if np.abs(w[k:] - w[:-k]).max() < 1e-6 * w.mean()), None)
    if period is None and (w.max() - w.min()) < 0.01 * w.mean():
        out.update(outcome="hovers", detail=f"hovers at {w.mean():.2f} workers, swinging less than 1% and still settling")
        return out
    label = f"cycles every {period} sprints" if period else "oscillates without repeating"
    out.update(outcome=label, detail=f"{label}: mean {w.mean():.2f} workers, range {w.min():.2f} to {w.max():.2f}")
    return out


def ramp(start, end, dts, n=SIMULATE_SPRINTS):
    """Per-sprint path (one row per sprint, one column per sprint length) that moves linearly
    from start to end during AI adoption. A sprint uses the value reached when it begins."""
    weeks = np.arange(n)[:, None] * np.asarray(dts, float)[None, :]
    return start + (end - start) * np.clip((weeks - AI_START_WEEK) / AI_RAMP_WEEKS, 0, 1)


def scenarios(P, dts):
    """The AI scenarios, each run at every sprint length in dts:
    name -> (per-sprint settings, settings after adoption, settings before adoption).
    Fixed demand replaces work-begets-work (r = 0) with a constant stream of outside work equal to
    the baseline throughput, so the team starts at the same balance point and sells a fixed amount."""
    a0, w0 = balance_point(P)
    tp0 = P["p"] * a0 * w0                            # baseline completions per week
    m = ramp(1.0, AI_MULTIPLIER, dts)
    fixed = dict(r=0.0, i0=tp0)
    return {
        "work begets work, productivity only": (dict(m=m), dict(), dict()),
        "fixed demand, productivity only": (dict(m=m, r=0.0, i0=tp0), fixed, fixed),
        f"demand and scope x{AI_MULTIPLIER:g}": (dict(m=m, r=ramp(P["r"], P["r"] * AI_MULTIPLIER, dts),
                                                      K=ramp(P["K"], P["K"] * AI_MULTIPLIER, dts)),
                                                 dict(r=P["r"] * AI_MULTIPLIER, K=P["K"] * AI_MULTIPLIER), dict()),
        f"scope only x{AI_MULTIPLIER:g}": (dict(m=m, K=ramp(P["K"], P["K"] * AI_MULTIPLIER, dts)),
                                           dict(K=P["K"] * AI_MULTIPLIER), dict()),
    }


def first_length(dts, flags):
    """Shortest sprint length where flags is true, and whether every longer one is true too."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return None, True
    return float(dts[idx[0]]), bool(flags[idx[0]:].all())


def tolerance(P, dts):
    """Largest shortfall (1% steps) a team survives at each sprint length, counting only
    shortfalls below the first one that collapses."""
    a_s, w_s = balance_point(P)
    shorts = np.round(np.arange(0.01, 1.0, 0.01), 2)
    D, S = np.meshgrid(np.asarray(dts, float), shorts, indexing="ij")
    dead = simulate(P, D, a_s, (1 - S) * w_s)["collapsed_at"] >= 0
    return {float(dt): float(shorts[row.argmax()] - 0.01) if row.any() else 0.99 for dt, row in zip(dts, dead)}


def analyse(P):
    """Run every experiment for one parameter set and return the results."""
    R = dict(P=P)
    R["a_star"], R["w_star"] = balance_point(P)
    R["tp_star"] = P["p"] * R["a_star"] * R["w_star"]
    R["margin"] = 1 - P["kappa"] * R["w_star"] / (P["v"] * R["tp_star"])
    R["eig_at_dt"] = sprint_eigenvalues(P, P["dt"])
    R["limit"] = stability_limit(P)
    R["integration_gap"] = check_integration(P)

    # Sprint-length scan: long-run outcome after a small nudge and after the shock, with fatigue.
    dts = np.round(np.arange(0.5, LONGEST_SPRINT_SCANNED + 1e-9, 0.1), 2)
    R["scan_dts"] = dts
    for key, size in (("scan_nudge", SMALL_NUDGE), ("scan_shock", SHORTFALL)):
        run = simulate(P, dts, R["a_star"], (1 - size) * R["w_star"])
        tail = run["workers"][-64:]
        dead = run["collapsed_at"] >= 0
        live = np.where(dead, 1.0, tail)                  # collapsed teams are judged by the collapse flag
        unsettled = (live.max(axis=0) - live.min(axis=0)) > 1e-4 * live.mean(axis=0)
        R[key] = dict(tail=tail, collapse_from=first_length(dts, dead),
                      unsettled_from=first_length(dts, unsettled & ~dead))

    lengths = list(SPRINT_LENGTHS_TO_TEST)
    R["tolerance"] = tolerance(P, lengths)
    R["shock"], R["nudge"] = {}, {}
    for key, size in (("shock", SHORTFALL), ("nudge", SMALL_NUDGE)):
        run = simulate(P, np.array(lengths), R["a_star"], (1 - size) * R["w_star"])
        for j, dt in enumerate(lengths):
            R[key][dt] = dict(run=run, j=j, peak_f=float(np.nanmax(run["fatigue"][:, j])), **describe(run, j))

    # AI scenarios: the main run at SPRINT_WEEKS (column 0), then every tested sprint length.
    ai_dts = np.array([P["dt"]] + lengths)
    R["ai"] = {}
    for name, (paths, final, before) in scenarios(P, ai_dts).items():
        start = balance_point(P, 1.0, **before)
        run = simulate(P, ai_dts, *start, **paths)
        a_end, w_end = balance_point(P, AI_MULTIPLIER, **final)
        before_ai = int(AI_START_WEEK // P["dt"]) - 1
        R["ai"][name] = dict(run=run, start=start, w_balance=w_end, a_balance=a_end,
                             tp_before=float(run["throughput_per_week"][before_ai, 0]),
                             peak_f=float(np.nanmax(run["fatigue"][:, 0])),
                             limit=stability_limit(P, AI_MULTIPLIER, **final),
                             by_length={dt: describe(run, j + 1) for j, dt in enumerate(lengths)},
                             **describe(run, 0))
    return R


# -----------------------------------------------------------------------------
# Output: summary, CSV files, charts
# -----------------------------------------------------------------------------
def summary_text(R, title):
    P = R["P"]
    loss = 1 / P["H"] + P["d"]
    per_worker = loss / P["eta"]
    L = [f"=== {title} ===", ""]
    L.append(f"Attrition d = {P['d']:g} per week = {annual_turnover(P['d']):.1%} of the team a year. "
             f"At full fatigue it rises by γ = {P['gamma']:g} to {P['d'] + P['gamma']:g} per week = "
             f"{annual_turnover(P['d'] + P['gamma']):.1%} a year.")
    L.append(f"Hires funded per completed assignment η = v/(κ·H) = {P['v']:g}/({P['kappa']:g}·{P['H']:g}) "
             f"= {P['eta']:.5f} (one hire per {1 / P['eta']:.1f} completed assignments).")
    L.append(f"Headcount shrinks at 1/H + d = {1 / P['H']:.4f} + {P['d']:.4f} = {loss:.4f} per week "
             f"unless finished work funds replacements.")
    L.append(f"Within-sprint solution vs. step-by-step RK2 at {CHECK_STEP_WEEKS:g}-week steps: largest relative gap "
             f"{R['integration_gap']:.1e}.")
    L.append("")
    L.append(f"BALANCE POINT (no fatigue, same at every sprint length): a* = (1/H + d)/(η·p) = {R['a_star']:.2f} open assignments, "
             f"w* = {R['w_star']:.2f} workers, load {R['a_star'] / R['w_star']:.2f} per worker (comfort {P['c']:g}).")
    L.append(f"  Throughput {R['tp_star']:.2f} assignments a week; each worker finishes {R['tp_star'] / R['w_star']:.2f} a week; "
             f"operating margin {R['margin']:.1%} (revenue {P['v'] * R['tp_star'] / R['w_star']:,.0f} vs. cost "
             f"{P['kappa']:,.0f} per worker-week).")
    L.append("")
    eig = ", ".join(f"{x:.4f}" for x in R["eig_at_dt"])
    L.append(f"STABILITY: sprint-to-sprint eigenvalues at Δt = {P['dt']:g} weeks: {eig}.")
    lim, kind = R["limit"]
    L.append(f"  Small disturbances die out at every sprint length up to {LONGEST_SPRINT_SCANNED:g} weeks." if lim is None else
             f"  Small disturbances die out for sprints shorter than {lim:.2f} weeks; past that, {kind}.")
    fmt = lambda x: f"never (up to {LONGEST_SPRINT_SCANNED:g} weeks)" if x[0] is None else \
        f"{x[0]:.1f} weeks" + ("" if x[1] else " (but not at every longer length)")
    L.append(f"  Scan of sprint lengths 0.5 to {LONGEST_SPRINT_SCANNED:g} weeks in 0.1-week steps, with fatigue:")
    for key, label in (("scan_nudge", f"{SMALL_NUDGE:.0%} nudge"), ("scan_shock", f"{SHORTFALL:.0%}-short team")):
        L.append(f"    {label}: fails to settle from {fmt(R[key]['unsettled_from'])}; collapses from {fmt(R[key]['collapse_from'])}.")
    L.append("")
    L.append(f"SHOCK TEST: team starts {SHORTFALL:.0%} short ({(1 - SHORTFALL) * R['w_star']:.2f} workers), backlog at balance.")
    for dt in R["shock"]:
        s, n = R["shock"][dt], R["nudge"][dt]
        L.append(f"  {dt:4g}-week sprints: {s['detail']}; peak fatigue {s['peak_f']:.3f}.  "
                 f"{SMALL_NUDGE:.0%} nudge: {n['detail']}.")
    L.append("  Largest shortfall the team survives: " +
             "; ".join(f"{dt:g}-week sprints {x:.0%}" for dt, x in R["tolerance"].items()) + ".")
    L.append("")
    L.append(f"AI SCENARIOS (productivity x{AI_MULTIPLIER:g}, {P['dt']:g}-week sprints; "
             f"results over the last {TAIL_SPRINTS} sprints):")
    for name, s in R["ai"].items():
        tp = s.get("tp", float("nan"))
        L.append(f"  {name}: starts at {s['start'][1]:.2f} workers, {s['tp_before']:.2f} assignments/week. "
                 f"{s['detail']}. Throughput {tp:.2f} a week ({tp / s['tp_before'] - 1:+.1%}). "
                 f"Peak fatigue {s['peak_f']:.3f}.")
        lim, kind = s["limit"]
        stab = (f"stable at every sprint length up to {LONGEST_SPRINT_SCANNED:g} weeks" if lim is None else
                f"stable for sprints shorter than {lim:.2f} weeks, beyond which {kind}")
        L.append(f"      Balance point after AI: {s['a_balance']:.2f} open assignments, {s['w_balance']:.2f} workers; {stab}.")
        L.append("      By sprint length: " + "; ".join(f"{dt:g} wk: " + (x["detail"] if x["outcome"] == "collapses" else
                 (f"settles at {x['mean']:.2f}" if x["outcome"] == "settles" else
                  f"{x['outcome']}, mean {x['mean']:.2f}, range {x['low']:.2f}-{x['high']:.2f}") + f", throughput {x['tp']:.2f}")
                 for dt, x in s["by_length"].items()) + ".")
    L.append("")
    a_ai = R["a_star"] / AI_MULTIPLIER
    arr = lambda a: P["r"] * a * (1 - a / P["K"]) + P["i0"]
    L.append("WHAT DRIVES THE AI RESULTS:")
    L.append(f"  1. Completions scale with p·a·w, so a faster team drains the backlog instead of raising each worker's output: "
             f"the balance backlog falls from {R['a_star']:.2f} to {a_ai:.2f} (divided by m).")
    L.append(f"  2. At balance each worker finishes (1/H + d)/η = κ(1 + dH)/v = {per_worker:.2f} assignments a week whatever m is, "
             f"so headcount = revenue/(κ(1 + dH)) = throughput/{per_worker:.2f}.")
    L.append(f"  3. New work grows with the open backlog (the r term): {arr(R['a_star']):.2f} a week at a = {R['a_star']:.2f}, "
             f"{arr(a_ai):.2f} at a = {a_ai:.2f}, a drop of {1 - arr(a_ai) / arr(R['a_star']):.1%}. "
             f"With fixed demand (r = 0) nothing falls, so headcount does not change.")
    return "\n".join(L)


def write_csv(path, run, j=0):
    """One row per sprint for team j, stopping where it collapsed."""
    cols = ("backlog", "workers", "fatigue", "load", "ai_multiplier", "new_work", "completed",
            "throughput_per_week", "revenue", "payroll", "operating_profit")
    dt = float(run["dt"][j])
    series = {c: run[c][:, j] for c in cols}
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(("sprint", "week") + cols)
        for s in range(len(series["workers"])):
            if np.isnan(series["workers"][s]):
                break
            wr.writerow([s, f"{s * dt:g}"] + [f"{series[c][s]:.6g}" for c in cols])


def charts(R, out):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 9, "figure.dpi": 130})
    note = "Illustrative parameters, not measurements"

    # 1. Shock test
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for dt, s in R["shock"].items():
        run, j = s["run"], s["j"]
        wk = np.arange(run["workers"].shape[0]) * dt
        keep = wk <= PLOT_WEEKS
        ax[0].plot(wk[keep], run["workers"][keep, j], lw=1, marker="." if dt >= 8 else None, label=f"{dt:g}-week sprints")
        ax[1].plot(wk[keep], run["fatigue"][keep, j], lw=1, marker="." if dt >= 8 else None)
    ax[0].axhline(R["w_star"], color="gray", ls=":", lw=0.8)
    ax[0].set_title(f"Workers after starting {SHORTFALL:.0%} short")
    ax[1].set_title("Fatigue (0 = fresh, 1 = exhausted)")
    ax[0].legend(frameon=False, fontsize=7)
    for x in ax:
        x.set_xlabel("weeks")
    fig.text(0.99, 0.01, note, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "1_shock_test.png"))
    plt.close(fig)

    # 2. Long-run headcount over sprint length
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    dts = R["scan_dts"]
    for ax, key, label, color in ((axes[0], "scan_nudge", f"{SMALL_NUDGE:.0%} nudge", "#1f4e79"),
                                  (axes[1], "scan_shock", f"{SHORTFALL:.0%} short", "#c0504d")):
        pts = R[key]["tail"]
        ax.scatter(np.tile(dts, pts.shape[0]), pts.ravel(), s=0.5, color=color)
        ax.set_xlabel("sprint length (weeks)")
        ax.set_title(f"Long-run workers after a {label} start")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("workers in the last 64 sprints (gap = collapse)")
    fig.text(0.99, 0.01, note, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "2_sprint_length.png"))
    plt.close(fig)

    # 3. AI scenarios
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, s in R["ai"].items():
        run = s["run"]
        wk = np.arange(run["workers"].shape[0]) * run["dt"][0]
        keep = wk <= PLOT_WEEKS
        ax[0].plot(wk[keep], run["workers"][keep, 0], lw=1, label=name)
        ax[1].plot(wk[keep], run["throughput_per_week"][keep, 0], lw=1)
    ax[0].set_title(f"Workers when productivity rises x{AI_MULTIPLIER:g}")
    ax[1].set_title("Throughput (completed assignments per week)")
    ax[0].legend(frameon=False, fontsize=7)
    for x in ax:
        x.set_xlabel("weeks")
        x.set_ylim(bottom=0)
        x.axvline(AI_START_WEEK, color="gray", ls=":", lw=0.8)
    fig.text(0.99, 0.01, note, ha="right", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "3_ai_scenarios.png"))
    plt.close(fig)


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUTPUT_DIR)
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)

    base = analyse(build_params())
    sens = analyse(build_params(SENSITIVITY_ATTRITION))
    # Revenue per assignment that puts the higher-attrition team back on the baseline backlog:
    # a* = κ (1 + d H) / (v p)  =>  v = κ (1 + d H) / (p a*)
    v_fit = COST_PER_WORKER_WEEK * (1 + SENSITIVITY_ATTRITION * FUNDING_HORIZON) / (PRODUCTIVITY * base["a_star"])
    refit = analyse(build_params(SENSITIVITY_ATTRITION, v_fit))
    text = "\n\n".join([
        summary_text(base, "BASELINE"),
        summary_text(sens, f"SENSITIVITY: attrition {SENSITIVITY_ATTRITION:g} per week, everything else unchanged"),
        summary_text(refit, f"SENSITIVITY: attrition {SENSITIVITY_ATTRITION:g} per week, revenue per assignment "
                            f"raised to {v_fit:,.0f} to keep the baseline balance point")])
    print(text)
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")

    for dt, s in base["shock"].items():
        write_csv(os.path.join(out, "runs", f"shock_{dt:g}wk.csv"), s["run"], s["j"])
    for name, s in base["ai"].items():
        write_csv(os.path.join(out, "runs", "ai_" + name.replace(" ", "_").replace(",", "") + ".csv"), s["run"], 0)

    charts(base, out)
    print(f"\nCharts, CSV files, and summary.txt written to {out}")


if __name__ == "__main__":
    main()
