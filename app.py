"""
CareLift — Force-compliant patient transfer assistance with pose-aware safety.

A live, interactive simulation dashboard: a dual-arm robot assists an avatar
patient through sit-to-stand, bed-to-wheelchair and repositioning transfers,
with an independent safety monitor, admittance-controlled contact forces and
a caregiver-in-the-loop console.

Run (Windows / VS Code):
    python -m venv .venv
    .venv\\Scripts\\activate
    pip install -r requirements.txt
    streamlit run app.py

No API keys. No GPU. Deterministic seeds. Simulation only — not a medical device.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Palette — night-shift ward monitor: deep clinical navy, teal machinery,
# green force envelopes, violet pose overlay, amber caution, true-red e-stop.
# ----------------------------------------------------------------------------
PAL = {
    "bg0": "#081120", "bg1": "#0a1526", "surf": "#0d1b2e", "surf2": "#102338",
    "line": "#1c3a57", "line2": "#24466a",
    "text": "#e8f2fc", "mut": "#8fa9c4", "dim": "#5f7a99",
    "teal": "#19d3c5", "tealD": "#0f9e93", "cyan": "#38bdf8",
    "green": "#3fe08c", "amber": "#ffb224", "red": "#ff4d67", "redD": "#c81e3c",
    "violet": "#b7a4ff", "magenta": "#e879f9", "blue": "#5ab8ff",
    "steel": "#8fa8c7", "steelD": "#5c7699",
    "skin": "#e9bd93", "skinD": "#b98d63", "gown": "#9db8d6", "gownD": "#6f8cab",
}

SCEN = {
    "Sit-to-stand assist": {
        "key": "sts", "short": "SIT→STAND", "split": (0.58, 0.42),
        "labels": ("pelvis", "trunk"), "lift": 6.0, "move": 0.0, "sit": 0.0,
        "steps": ["Avatar sits at bed edge", "Estimator finds trunk & pelvis",
                  "Planner picks support points", "Robot lifts to stand",
                  "Force trace stays under limit"],
        "done": "STAND SECURED",
    },
    "Bed → wheelchair transfer": {
        "key": "transfer", "short": "BED→W/C", "split": (0.58, 0.42),
        "labels": ("pelvis", "trunk"), "lift": 5.2, "move": 2.4, "sit": 1.8,
        "steps": ["Avatar sits at bed edge", "Estimator finds trunk & pelvis",
                  "Planner picks support points", "Lift · pivot · seat in chair",
                  "Force trace stays under limit"],
        "done": "TRANSFER COMPLETE",
    },
    "Bedbound repositioning": {
        "key": "repose", "short": "REPOSITION", "split": (0.60, 0.40),
        "labels": ("pelvis", "knee"), "lift": 5.5, "move": 0.0, "sit": 0.0,
        "steps": ["Avatar lies in bed", "Estimator finds pelvis & knee",
                  "Planner picks support points", "Robot bridges & slides",
                  "Force trace stays under limit"],
        "done": "REPOSITION COMPLETE",
    },
}

DEFAULTS = {
    "scenario": "Sit-to-stand assist", "mass": 76, "height": 172, "share": 72,
    "speed": 1.0, "comp": 55, "limit": 350, "noise": 2.0, "rate": 30,
    "skel": True, "vec": True, "trail": True, "grid": True, "loop": True,
}
WIDGET_KEYS = ["k_scenario", "k_mass", "k_height", "k_share", "k_speed", "k_comp",
               "k_limit", "k_noise", "k_rate", "k_skel", "k_vec", "k_trail",
               "k_grid", "k_loop"]

S, X0, Y0 = 240.0, 455.0, 545.0   # world(m) -> scene(px)
G = 9.81


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------
def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smooth(a: float, b: float, t: float) -> float:
    """Smoothstep interpolation between edges a..b."""
    x = clamp((t - a) / (b - a + 1e-9), 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ik(sx: float, sy: float, tx: float, ty: float, l1: float, l2: float,
       pick: str = "up", facing: float = 1.0) -> tuple[float, float]:
    """Two-link IK; returns elbow. pick='up' or 'forward' (by facing)."""
    dx, dy = tx - sx, ty - sy
    d = clamp(math.hypot(dx, dy), abs(l1 - l2) + 1e-4, l1 + l2 - 1e-4)
    ux, uy = dx / max(d, 1e-6), dy / max(d, 1e-6)
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(l1 * l1 - a * a, 0.0))
    mx, my = sx + a * ux, sy + a * uy
    e1 = (mx - h * uy, my + h * ux)
    e2 = (mx + h * uy, my - h * ux)
    if pick == "up":
        return e1 if e1[1] >= e2[1] else e2
    return e1 if e1[0] * facing >= e2[0] * facing else e2


def spark(vals: list[float], color: str, w: int = 96, h: int = 26) -> str:
    """Tiny inline SVG sparkline."""
    v = list(vals) if len(vals) >= 2 else [0.0, 0.0]
    lo, hi = min(v), max(v)
    span = (hi - lo) or 1.0
    pts = " ".join(
        f"{i / (len(v) - 1) * w:.1f},{h - 3 - (x - lo) / span * (h - 7):.1f}"
        for i, x in enumerate(v))
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="1.6" opacity="0.9"/></svg>')


def dial(pct: float, color: str, val: str) -> str:
    r = 24.0
    c = 2 * math.pi * r
    dash = c * clamp(pct, 0.0, 1.0)
    return (f'<svg width="70" height="70" viewBox="0 0 70 70">'
            f'<circle cx="35" cy="35" r="{r}" fill="none" stroke="#12283e" stroke-width="7"/>'
            f'<circle cx="35" cy="35" r="{r}" fill="none" stroke="{color}" stroke-width="7" '
            f'stroke-linecap="round" stroke-dasharray="{dash:.1f} {c - dash:.1f}" '
            f'transform="rotate(-90 35 35)"/>'
            f'<text x="35" y="39" text-anchor="middle" font-size="12.5" font-weight="600" '
            f'font-family="IBM Plex Mono,monospace" fill="#e8f4ff">{val}</text></svg>')


def chip(text: str, color: str, bg: str = "rgba(255,255,255,0.03)") -> str:
    return (f'<span class="chip" style="color:{color};border-color:{color}55;'
            f'background:{bg}">{text}</span>')


# ----------------------------------------------------------------------------
# Episodes: seeded fleet history + live logging
# ----------------------------------------------------------------------------
def seed_fleet() -> list[dict]:
    """Believable, deterministic prior episodes for the fleet dashboard."""
    rng = np.random.default_rng(20261202)
    names = list(SCEN.keys())
    rows: list[dict] = []
    now = datetime.now()
    outcomes = (["SUCCESS"] * 20 + ["SUCCESS"] * 2 + ["SAFETY_HOLD"] * 3 + ["E_STOP"])
    for i in range(26):
        sc = SCEN[names[i % 3]]
        mass = float(rng.integers(52, 105))
        share = float(rng.uniform(0.62, 0.80))
        limit = int(rng.choice([300, 350, 400]))
        base = share * sc["split"][0] * mass * G
        out = outcomes[i]
        stops, verified = 0, 0
        if out == "SAFETY_HOLD":
            peak = limit + float(rng.uniform(18, 70)); stops, verified = 1, 1
        elif out == "E_STOP":
            peak = base * float(rng.uniform(1.0, 1.08))
        elif i >= 20:  # SUCCESS after a verified protective hold + override
            peak = base * float(rng.uniform(1.02, 1.1)); stops, verified = 1, 1
        else:
            peak = min(base * float(rng.uniform(1.02, 1.12)), limit - 8)
        manual = 0.62 * mass * G
        cur = max(15.0, (1 - share) * mass * G * 0.30 + 18)
        rows.append({
            "id": i + 1,
            "time": (now - timedelta(minutes=83 * (26 - i))).strftime("%m-%d %H:%M"),
            "scenario": sc["short"], "mass": round(mass), "peak": round(peak),
            "limit": limit, "dur": round(float(rng.uniform(5.2, 9.4)), 1),
            "stops": stops, "verified": verified, "outcome": out,
            "effort": round((1 - cur / manual) * 100), "seed": int(rng.integers(1000, 9999)),
        })
    return rows


def add_msg(sim: dict, topic: str, text: str, level: str = "ok") -> None:
    sim["msgs"].append((sim["t"], topic, text, level))
    sim["msgs"] = sim["msgs"][-7:]


def new_episode(cfg: dict, seed: int, ep_id: int) -> dict:
    """Fresh, fully-initialised episode state."""
    rng = np.random.default_rng(seed)
    sc = SCEN[cfg["scenario"]]
    sim = {
        "seed": seed, "rng": rng, "ep_id": ep_id, "scenario_key": sc["key"],
        "scenario_name": cfg["scenario"],
        "phase": "estimate", "t": 0.0, "s": 0.0, "u": 0.0, "u2": 0.0, "stab": 0.0,
        "facing": 1.0, "dwell": 0.0,
        "Fp": 0.0, "Ft": 0.0, "np_": 0.0, "nt_": 0.0, "peak": 0.0,
        "ay": 0.0, "yprev": None, "yprev2": None, "vy": 0.0,
        "conf": 0.55, "conf_acc": 0.0, "latvel": 0.0, "curl": 0.0,
        "slip": None, "nudge": 0.0, "distress": 0.0, "distress_hold": 0.0,
        "pend": {"slip": False, "nudge": False, "distress": False},
        "grace": 0.0, "override": False, "share_eff": cfg["share"],
        "hold_reason": "", "hold_kind": "", "resume_phase": "lift",
        "stops": [], "verified": 0, "logged": False,
        "hist": [], "events": [], "trail": [], "msgs": [], "flash": [],
        "heart": 0.0, "frame": 0,
        "scores": {"pelvis": round(0.94 + rng.uniform(0, 0.05), 2),
                   "trunk": round(0.90 + rng.uniform(0, 0.06), 2),
                   "knee": round(0.85 + rng.uniform(0, 0.07), 2),
                   "shoulder": round(0.66 + rng.uniform(0, 0.10), 2)},
        "started": datetime.now(),
    }
    add_msg(sim, "config", f"mode=sim seed={seed} task={sc['short']}", "cfg")
    add_msg(sim, "state", "ESTIMATE — depth stream 30 Hz, calibrating", "ok")
    return sim


def log_episode(sim: dict, cfg: dict, outcome: str) -> None:
    """Append the finished episode to the fleet log (once)."""
    if sim["logged"]:
        return
    sim["logged"] = True
    m = cfg["mass"]
    manual = 0.62 * m * G
    cur = max(15.0, (1 - sim["share_eff"]) * m * G * 0.30 + 18)
    ss = st.session_state
    ss.episodes.append({
        "id": sim["ep_id"], "time": sim["started"].strftime("%m-%d %H:%M"),
        "scenario": SCEN[sim["scenario_name"]]["short"], "mass": round(m),
        "peak": round(sim["peak"]), "limit": cfg["limit"],
        "dur": round(sim["t"], 1), "stops": len(sim["stops"]),
        "verified": sim["verified"], "outcome": outcome,
        "effort": round((1 - cur / manual) * 100), "seed": sim["seed"],
    })
    ss.episodes = ss.episodes[-60:]


# ----------------------------------------------------------------------------
# Kinematics: patient pose + robot geometry (pure functions of sim + cfg)
# ----------------------------------------------------------------------------
def pose(sim: dict, cfg: dict) -> dict:
    """World-space (metres, y-up) joint positions for the avatar patient."""
    k = cfg["height"] / 175.0
    key = sim["scenario_key"]
    ph, s, u, u2 = sim["phase"], sim["s"], sim["u"], sim["u2"]
    facing = sim["facing"]
    seat = (0.02, 0.55)
    stand = (0.24, 0.90 * k)

    if key == "repose":
        e = smooth(0.15, 0.85, s)
        bump = math.sin(math.pi * clamp(s, 0, 1))
        P = (-0.50 - 0.20 * e, 0.58 + 0.12 * bump)
        C = (-1.02 - 0.10 * e, 0.62 + 0.04 * bump)
        N = (-1.20 - 0.10 * e, 0.63 + 0.04 * bump)
        H = (-1.33 - 0.10 * e, 0.645 + 0.04 * bump)
        K = (-0.10 - 0.20 * e, 0.66 + 0.16 * bump)
        A = (0.22, 0.56)
        Sh = (C[0] + 0.03, C[1] - 0.02)
        Hd = (-0.80 - 0.12 * e, 0.60 + 0.05 * bump)
        E = ((Sh[0] + Hd[0]) / 2, 0.585)
        base = 0.05
        T1 = (P[0] + 0.05, P[1] + 0.03)
        T2 = (K[0] + 0.02, K[1] + 0.04)
    else:
        theta = math.radians(
            lerp(28, 4, smooth(0.25, 0.9, s)) + 14 * math.sin(math.pi * clamp(s / 0.45, 0, 1)))
        px_ = lerp(seat[0], stand[0], smooth(0.10, 0.85, s))
        py_ = lerp(seat[1], stand[1], smooth(0.18, 0.92, s))
        ax = 0.32
        if ph in ("move",) or (ph in ("sit", "stabilize", "complete", "hold", "estop")
                               and sim["u"] > 0 and key == "transfer"):
            uu = u if ph == "move" else 1.0
            facing = 1.0 if uu < 0.5 else -1.0
            px_ = lerp(stand[0], 1.30, uu)
            py_ = stand[1] - 0.04 * math.sin(math.pi * uu) + 0.02 * abs(math.sin(4 * math.pi * uu))
            ax = px_ + facing * (0.10 + 0.06 * math.sin(4 * math.pi * uu))
            theta = math.radians(lerp(4, 8, uu))
        if key == "transfer" and (ph == "sit" or (ph in ("stabilize", "complete") and sim["u2"] > 0)
                                  or (ph in ("hold", "estop") and sim["resume_phase"] == "sit")):
            w = u2 if ph == "sit" else 1.0
            px_ = lerp(1.30, 1.32, w)
            py_ = lerp(stand[1], 0.56, w)
            theta = math.radians(lerp(8, -12, w))
            facing = -1.0
            ax = px_ + facing * 0.30
        if sim["slip"]:
            prog = 1.0 - sim["slip"] / 0.7
            py_ -= 0.07 * math.sin(math.pi * prog)
            px_ += facing * 0.05 * math.sin(math.pi * prog)
        theta += math.radians(sim["curl"])
        P = (px_, py_)
        C = (P[0] + math.sin(theta) * 0.50 * k * facing, P[1] + math.cos(theta) * 0.50 * k)
        N = (C[0] + math.sin(theta) * 0.10 * k * facing, C[1] + math.cos(theta) * 0.10 * k)
        H = (N[0] + math.sin(theta) * 0.11 * k * facing, N[1] + math.cos(theta) * 0.11 * k + 0.02)
        A = (ax, 0.075)
        K = ik(P[0], P[1], A[0], A[1], 0.42 * k, 0.43 * k, "forward", facing)
        Sh = (C[0], C[1] - 0.03)
        hang = (Sh[0] + facing * 0.06, Sh[1] - 0.52 * k)
        rest = (K[0] + facing * 0.02, K[1] + 0.06)
        blend = smooth(0.15, 0.8, s) if key != "transfer" else (
            smooth(0.15, 0.8, s) * (1 - smooth(0.0, 0.6, u if ph != "lift" else 0)))
        Hd = (lerp(rest[0], hang[0], blend), lerp(rest[1], hang[1], blend))
        E = ik(Sh[0], Sh[1], Hd[0], Hd[1], 0.28 * k, 0.26 * k, "forward", -facing)
        base = P[0] + 0.55
        T1 = (P[0] + facing * 0.05, P[1] + 0.01)
        T2 = (C[0] + facing * 0.04, C[1])

    # far-side limbs (depth cue)
    fdx = -0.035 * facing
    Pf = (P[0] + fdx, P[1])
    Af = (A[0] + fdx, A[1])
    Kf = ik(Pf[0], Pf[1], Af[0], Af[1], 0.42 * k, 0.43 * k, "forward", facing)
    Shf = (Sh[0] + fdx, Sh[1])
    Hdf = (Hd[0] + fdx, Hd[1])
    Ef = ik(Shf[0], Shf[1], Hdf[0], Hdf[1], 0.28 * k, 0.26 * k, "forward", -facing)

    return {"P": P, "C": C, "N": N, "H": H, "K": K, "A": A, "Sh": Sh, "E": E, "Hd": Hd,
            "Pf": Pf, "Kf": Kf, "Af": Af, "Ef": Ef, "Hdf": Hdf,
            "T1": T1, "T2": T2, "base": base, "facing": facing, "k": k}


def robot_arms(pp: dict, sim: dict) -> dict:
    """Shoulder anchors, elbows and pad targets for the dual arms."""
    bx = pp["base"]
    ret = 0.10 * clamp(sim["dwell"] / 0.8, 0, 1) if sim["phase"] == "complete" else 0.0
    fx = pp["facing"] if sim["scenario_key"] != "repose" else 1.0
    T1 = (pp["T1"][0] + fx * ret, pp["T1"][1])
    T2 = (pp["T2"][0] + fx * ret, pp["T2"][1])
    U = (bx - 0.05, 1.25)
    L = (bx - 0.05, 0.85)
    eU = ik(U[0], U[1], T2[0], T2[1], 0.38, 0.40, "up")
    eL = ik(L[0], L[1], T1[0], T1[1], 0.42, 0.42, "up")
    return {"bx": bx, "U": U, "L": L, "eU": eU, "eL": eL, "T1": T1, "T2": T2}


# ----------------------------------------------------------------------------
# Physics + independent safety monitor
# ----------------------------------------------------------------------------
def trip(sim: dict, reason: str, kind: str, verified: bool) -> None:
    sim["resume_phase"] = sim["phase"]
    sim["phase"] = "hold"
    sim["hold_reason"] = reason
    sim["hold_kind"] = kind
    sim["stops"].append({"t": sim["t"], "kind": kind, "verified": verified})
    sim["verified"] += int(verified)
    sim["events"].append((sim["t"], "H"))
    add_msg(sim, "safety_status", f"TRIPPED — {kind} · protective hold, load secured", "err")
    sim["flash"].append(("🛑", f"Protective hold — {reason}"))


def step(sim: dict, cfg: dict, dt: float) -> Optional[str]:
    """Advance the simulation by dt seconds. Returns 'cycle' for auto-repeat."""
    sc = SCEN[sim["scenario_name"]]
    ph = sim["phase"]
    limit = float(cfg["limit"])
    m = float(cfg["mass"])
    split = sc["split"]
    tau = 0.05 + cfg["comp"] * 0.45
    rng: np.random.Generator = sim["rng"]

    def relax(target_p: float, target_t: float) -> None:
        h = dt / 6.0
        kk = 1 - math.exp(-h / max(tau, 0.03))
        for _ in range(6):
            sim["Fp"] += (target_p - sim["Fp"]) * kk
            sim["Ft"] += (target_t - sim["Ft"]) * kk
        sim["hist"].append((sim["t"], sim["Fp"], sim["Ft"]))
        sim["hist"] = [x for x in sim["hist"] if x[0] >= sim["t"] - 12.5][-320:]

    if ph in ("hold", "estop"):
        static = sim["share_eff"] * m * G
        relax(static * split[0], static * split[1])
        return None

    if ph == "complete":
        sim["dwell"] += dt
        relax(6.0, 4.0)
        if cfg["loop"] and sim["dwell"] > 2.4:
            return "cycle"
        return None

    sim["t"] += dt
    sim["frame"] += 1
    sim["grace"] = max(0.0, sim["grace"] - dt)
    t = sim["t"]

    # ---- phase sequencing -------------------------------------------------
    if ph == "estimate":
        sim["conf"] = lerp(sim["conf"], 0.97, 0.06)
        if t >= 1.6:
            sim["phase"] = "plan"
            add_msg(sim, "prediction",
                    f"pose locked conf={sim['conf']:.2f} · scoring support candidates", "pred")
    elif ph == "plan":
        if t >= 3.0:
            sim["phase"] = "lift"
            add_msg(sim, "prediction",
                    f"support=[{sc['labels'][0]} {split[0]:.2f}, {sc['labels'][1]} {split[1]:.2f}] "
                    f"slip_risk=0.06", "pred")
            add_msg(sim, "state", "LIFT — admittance engaged, force envelope armed", "ok")
    elif ph in ("lift", "move", "sit"):
        spd = cfg["speed"] * (0.6 if sim["override"] else 1.0)
        if ph == "lift":
            sim["s"] = min(1.0, sim["s"] + dt * spd / sc["lift"])
        elif ph == "move":
            sim["u"] = min(1.0, sim["u"] + dt * spd / sc["move"])
        else:
            sim["u2"] = min(1.0, sim["u2"] + dt * spd / sc["sit"])
        # queued disturbance injections
        if sim["pend"]["slip"] and (ph != "lift" or sim["s"] > 0.30):
            sim["pend"]["slip"] = False
            sim["slip"] = 0.7
            sim["events"].append((t, "S"))
            add_msg(sim, "prediction", "slip_risk=0.86 ⚠ pelvis lateral motion detected", "warn")
            sim["flash"].append(("⚡", "Disturbance injected — avatar is slipping"))
        if sim["pend"]["nudge"] and (ph != "lift" or sim["s"] > 0.25):
            sim["pend"]["nudge"] = False
            sim["nudge"] = 0.45
            sim["events"].append((t, "N"))
            add_msg(sim, "prediction", "load perturbation +30 N — compliant absorb expected", "pred")
        if sim["pend"]["distress"] and (ph != "lift" or sim["s"] > 0.25):
            sim["pend"]["distress"] = False
            sim["distress"] = 4.0
            sim["events"].append((t, "D"))
            add_msg(sim, "prediction", "guarding posture rising — distress classifier watching", "warn")

    # ---- disturbance timers ----------------------------------------------
    if sim["slip"] is not None:
        sim["slip"] -= dt
        if sim["slip"] <= 0:
            sim["slip"] = None
    sim["nudge"] = max(0.0, sim["nudge"] - dt)
    if sim["distress"] > 0:
        sim["distress"] -= dt
        sim["distress_hold"] += dt
    else:
        sim["distress_hold"] = 0.0
    sim["curl"] = 18.0 * clamp(sim["distress"] / 4.0, 0, 1) if sim["distress"] > 0 else 0.0

    slip_prog = (1.0 - sim["slip"] / 0.7) if sim["slip"] else 0.0
    sim["latvel"] = (0.62 * math.sin(math.pi * slip_prog) if sim["slip"]
                     else abs(sim["np_"]) * 0.006 + (0.15 * sim["nudge"] / 0.45))

    # ---- pose-derived vertical acceleration -------------------------------
    pp = pose(sim, cfg)
    y = pp["P"][1]
    if sim["yprev"] is not None and sim["yprev2"] is not None and dt > 1e-6:
        vy = (y - sim["yprev"]) / dt
        raw = clamp((vy - sim["vy"]) / dt, -0.9, 0.9)
        sim["ay"] = lerp(sim["ay"], raw, 0.15)
        sim["vy"] = vy
    sim["yprev2"], sim["yprev"] = sim["yprev"], y

    # ---- pose confidence at estimator rate --------------------------------
    sim["conf_acc"] += dt
    if sim["conf_acc"] >= 1.0 / cfg["rate"]:
        sim["conf_acc"] = 0.0
        target = (0.985 - 0.02 * cfg["noise"]
                  - (0.05 if sim["slip"] else 0) - (0.03 if sim["distress"] > 0 else 0))
        sim["conf"] = clamp(lerp(sim["conf"], target, 0.35) + rng.normal(0, 0.008), 0.5, 0.995)

    # ---- effective load share ---------------------------------------------
    if sim["phase"] == "stabilize":
        sim["stab"] += dt
        sim["share_eff"] = cfg["share"] * (1 - 0.88 * smooth(0, 1.4, sim["stab"]))
        if sim["stab"] >= 1.4:
            sim["phase"] = "complete"
            sim["dwell"] = 0.0
            log_episode(sim, cfg, "SUCCESS")
            add_msg(sim, "state",
                    f"RESULT success · peak {sim['peak']:.0f} N · dur {sim['t']:.1f} s", "ok")
            sim["flash"].append(("✅", f"{sc['done']} — peak {sim['peak']:.0f} N under {limit:.0f} N limit"))
    else:
        sim["share_eff"] = cfg["share"]

    # ---- admittance-controlled contact forces (200 Hz substeps) -----------
    h = dt / 10.0
    kk = 1 - math.exp(-h / max(tau, 0.03))
    w = m * G
    spike = (0.45 * w * cfg["share"] * split[0] * (1 - slip_prog / 0.35)
             if sim["slip"] and slip_prog < 0.35 else 0.0)
    nudge_f = 30.0 * (sim["nudge"] / 0.45)
    for _ in range(10):
        sim["np_"] += -sim["np_"] * h / 0.15 + cfg["noise"] * math.sqrt(h) * float(rng.normal())
        sim["nt_"] += -sim["nt_"] * h / 0.15 + cfg["noise"] * math.sqrt(h) * float(rng.normal())
        dyn = sim["share_eff"] * m * sim["ay"]
        fp_des = sim["share_eff"] * split[0] * (w + dyn) + spike + nudge_f + sim["np_"]
        ft_des = sim["share_eff"] * split[1] * (w + dyn) + 0.35 * spike + 0.5 * nudge_f + sim["nt_"]
        sim["Fp"] += (max(fp_des, 0.0) - sim["Fp"]) * kk
        sim["Ft"] += (max(ft_des, 0.0) - sim["Ft"]) * kk
    sim["peak"] = max(sim["peak"], sim["Fp"], sim["Ft"])
    sim["hist"].append((t, sim["Fp"], sim["Ft"]))
    sim["hist"] = [x for x in sim["hist"] if x[0] >= t - 12.5][-320:]
    if sim["frame"] % 2 == 0 and sim["phase"] in ("lift", "move", "sit"):
        sim["trail"].append(pp["P"])
        sim["trail"] = sim["trail"][-26:]

    # ---- INDEPENDENT SAFETY MONITOR ---------------------------------------
    if sim["grace"] <= 0 and sim["phase"] in ("lift", "move", "sit", "stabilize"):
        injected = bool(sim["slip"] or sim["nudge"] > 0 or sim["distress"] > 0)
        if sim["latvel"] > 0.28:
            trip(sim, f"Slip detected — lateral {sim['latvel']:.2f} m/s", "slip_detected", True)
        elif sim["distress_hold"] > 0.45:
            trip(sim, "Distress posture — pain guarding detected", "distress_posture", True)
        elif sim["Fp"] > limit or sim["Ft"] > limit:
            ch = sc["labels"][0] if sim["Fp"] > limit else sc["labels"][1]
            fv = max(sim["Fp"], sim["Ft"])
            trip(sim, f"Force envelope breach — {ch} {fv:.0f} N > {limit:.0f} N",
                 "force_breach", injected)
        elif sim["conf"] < 0.80:
            trip(sim, f"Pose confidence degraded ({sim['conf']:.2f})", "conf_low",
                 cfg["noise"] >= 7)

    # ---- motion phase transitions -----------------------------------------
    if sim["phase"] == "lift" and sim["s"] >= 1.0:
        if sc["move"] > 0:
            sim["phase"] = "move"
            add_msg(sim, "state", "MOVE — assisted pivot toward wheelchair", "ok")
        else:
            sim["phase"] = "stabilize"
            add_msg(sim, "state", "STABILIZE — handing load back to patient", "ok")
    elif sim["phase"] == "move" and sim["u"] >= 1.0:
        sim["phase"] = "sit"
        add_msg(sim, "state", "SEAT — controlled descent into chair", "ok")
    elif sim["phase"] == "sit" and sim["u2"] >= 1.0:
        sim["phase"] = "stabilize"
        add_msg(sim, "state", "STABILIZE — releasing support", "ok")

    # ---- telemetry heartbeat + trail ---------------------------------------
    sim["heart"] += dt
    if sim["heart"] >= 1.0 and sim["phase"] in ("lift", "move", "sit"):
        sim["heart"] = 0.0
        add_msg(sim, "state",
                f"{sim['phase'].upper()} s={sim['s']:.2f} F={max(sim['Fp'], sim['Ft']):.0f} N "
                f"conf={sim['conf']:.2f}", "ok")
    return None


# ----------------------------------------------------------------------------
# SVG — the live scene (camera-feed style viewer)
# ----------------------------------------------------------------------------
def svg_scene(sim: dict, cfg: dict) -> str:
    c = PAL
    wall = time.time()
    sc = SCEN[sim["scenario_name"]]
    pp = pose(sim, cfg)
    ra = robot_arms(pp, sim)
    k = pp["k"]
    fx = pp["facing"]
    limit = float(cfg["limit"])
    ph = sim["phase"]
    stopped = ph in ("hold", "estop")
    status_col = c["red"] if stopped else (c["amber"] if sim["override"] else c["teal"])

    def X(x: float) -> float: return X0 + x * S
    def Y(y: float) -> float: return Y0 - y * S
    def Pt(p: tuple) -> str: return f"{X(p[0]):.1f},{Y(p[1]):.1f}"
    q = {n: (X(p[0]), Y(p[1])) for n, p in pp.items() if isinstance(p, tuple)}

    o: list[str] = []
    o.append(f'<svg viewBox="0 0 1000 620" xmlns="http://www.w3.org/2000/svg" '
             f'font-family="IBM Plex Mono,monospace">')
    o.append(f'''<defs>
<radialGradient id="sc-spot" cx="{52 + 3 * math.sin(wall * 0.23):.1f}%" cy="42%" r="75%">
<stop offset="0%" stop-color="#14b8a6" stop-opacity="0.10"/><stop offset="55%" stop-color="#0ea5e9" stop-opacity="0.04"/>
<stop offset="100%" stop-color="#000" stop-opacity="0"/></radialGradient>
<linearGradient id="sc-steel" x1="0" y1="0" x2="1" y2="1">
<stop offset="0%" stop-color="#a9c2dd"/><stop offset="100%" stop-color="#5c7699"/></linearGradient>
<linearGradient id="sc-gown" x1="0" y1="0" x2="0" y2="1">
<stop offset="0%" stop-color="#b3cbe4"/><stop offset="100%" stop-color="#6f8cab"/></linearGradient>
<linearGradient id="sc-matt" x1="0" y1="0" x2="0" y2="1">
<stop offset="0%" stop-color="#e6eef8"/><stop offset="100%" stop-color="#a9bfd6"/></linearGradient>
<linearGradient id="sc-scan" x1="0" y1="0" x2="1" y2="0">
<stop offset="0%" stop-color="#b7a4ff" stop-opacity="0"/><stop offset="100%" stop-color="#b7a4ff" stop-opacity="0.55"/></linearGradient>
<radialGradient id="sc-vign" cx="50%" cy="50%" r="72%">
<stop offset="55%" stop-color="#ff4d67" stop-opacity="0"/><stop offset="100%" stop-color="#ff2040" stop-opacity="0.34"/></radialGradient>
<filter id="sc-glow" x="-80%" y="-80%" width="260%" height="260%">
<feGaussianBlur stdDeviation="3.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
<marker id="sc-arrow" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="7" markerHeight="7" orient="auto">
<path d="M0,0 L8,4 L0,8 z" fill="{c['green']}"/></marker>
</defs>''')
    o.append('<rect width="1000" height="620" fill="url(#sc-spot)')
    o[-1] += '/>'

    # ward grid + floor
    if cfg["grid"]:
        for gx in np.arange(-1.5, 2.01, 0.5):
            o.append(f'<line x1="{X(gx):.0f}" y1="92" x2="{X(gx):.0f}" y2="{Y0}" stroke="#3d6a94" stroke-opacity="0.10"/>')
        for gy in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            o.append(f'<line x1="20" y1="{Y(gy):.0f}" x2="980" y2="{Y(gy):.0f}" stroke="#3d6a94" stroke-opacity="0.06"/>')
    o.append(f'<line x1="14" y1="{Y0}" x2="986" y2="{Y0}" stroke="{c["line2"]}" stroke-width="2"/>')
    o.append(f'<ellipse cx="{X(pp["P"][0]):.0f}" cy="{Y0 + 14}" rx="240" ry="18" fill="{c["teal"]}" opacity="0.05"/>')
    for i in range(10):  # drifting dust motes
        dx = (i * 97 + wall * 9 * (i % 3 + 1)) % 1000
        dy = 100 + (i * 53) % 380 + 7 * math.sin(wall * 0.7 + i)
        o.append(f'<circle cx="{dx:.0f}" cy="{dy:.0f}" r="1.5" fill="{c["teal"]}" opacity="{0.05 + 0.05 * abs(math.sin(wall + i)):.2f}"/>')

    # shadows
    for sx, rw in ((pp["base"], 70), (pp["P"][0], 55), (-0.9, 190), (1.31, 85)):
        o.append(f'<ellipse cx="{X(sx):.0f}" cy="{Y0 + 5}" rx="{rw}" ry="7" fill="#000" opacity="0.35"/>')

    # ---- bed ---------------------------------------------------------------
    o.append(f'<rect x="{X(-1.74):.0f}" y="{Y(0.95):.0f}" width="10" height="{0.63 * S:.0f}" rx="4" fill="#2b4a6f"/>')
    for lx in (-1.62, -0.16):
        o.append(f'<rect x="{X(lx) - 4:.0f}" y="{Y(0.34):.0f}" width="8" height="{0.34 * S:.0f}" fill="#22405f"/>')
    o.append(f'<rect x="{X(-1.70):.0f}" y="{Y(0.42):.0f}" width="{1.66 * S:.0f}" height="{0.10 * S:.0f}" rx="4" fill="#1b3552"/>')
    o.append(f'<rect x="{X(-1.70):.0f}" y="{Y(0.50):.0f}" width="{1.66 * S:.0f}" height="{0.10 * S:.0f}" rx="7" fill="url(#sc-matt)"/>')
    o.append(f'<rect x="{X(-1.70):.0f}" y="{Y(0.50):.0f}" width="{1.66 * S:.0f}" height="4" fill="{c["teal"]}" opacity="0.45"/>')
    o.append(f'<rect x="{X(-1.62):.0f}" y="{Y(0.585):.0f}" width="{0.34 * S:.0f}" height="{0.085 * S:.0f}" rx="9" fill="#f2f6fb"/>')
    o.append(f'<rect x="{X(-1.28):.0f}" y="{Y(0.545):.0f}" width="{0.72 * S:.0f}" height="{0.055 * S:.0f}" rx="6" fill="#8fb0cf" opacity="0.85"/>')

    # ---- wheelchair ----------------------------------------------------------
    wx, wy = X(1.31), Y(0.335)
    o.append(f'<circle cx="{wx:.0f}" cy="{wy:.0f}" r="{0.30 * S:.0f}" fill="none" stroke="#3a5c85" stroke-width="7"/>')
    for a in range(6):
        ang = a * math.pi / 3 + 0.3
        o.append(f'<line x1="{wx:.0f}" y1="{wy:.0f}" x2="{wx + 66 * math.cos(ang):.0f}" y2="{wy + 66 * math.sin(ang):.0f}" stroke="#3a5c85" stroke-width="2.5"/>')
    o.append(f'<circle cx="{wx:.0f}" cy="{wy:.0f}" r="8" fill="#22405f" stroke="#5c7699" stroke-width="2"/>')
    o.append(f'<circle cx="{X(1.04):.0f}" cy="{Y(0.09):.0f}" r="{0.085 * S:.0f}" fill="none" stroke="#3a5c85" stroke-width="5"/>')
    o.append(f'<path d="M {X(1.04):.0f} {Y(0.17):.0f} L {X(1.10):.0f} {Y(0.52):.0f} L {X(1.52):.0f} {Y(0.52):.0f} L {X(1.56):.0f} {Y(1.06):.0f}" fill="none" stroke="#4a6d99" stroke-width="6" stroke-linecap="round"/>')
    o.append(f'<rect x="{X(1.10):.0f}" y="{Y(0.56):.0f}" width="{0.42 * S:.0f}" height="{0.06 * S:.0f}" rx="5" fill="#1f4d5e" stroke="{c["tealD"]}" stroke-width="1.5"/>')
    o.append(f'<rect x="{X(1.50):.0f}" y="{Y(1.04):.0f}" width="{0.07 * S:.0f}" height="{0.50 * S:.0f}" rx="5" fill="#1f4d5e" stroke="{c["tealD"]}" stroke-width="1.5"/>')
    o.append(f'<rect x="{X(0.92):.0f}" y="{Y(0.16):.0f}" width="{0.13 * S:.0f}" height="6" rx="3" fill="#4a6d99"/>')
    o.append(f'<line x1="{X(1.56):.0f}" y1="{Y(1.06):.0f}" x2="{X(1.63):.0f}" y2="{Y(1.10):.0f}" stroke="#4a6d99" stroke-width="6" stroke-linecap="round"/>')

    # ---- depth camera ---------------------------------------------------------
    camx = X(-1.55)
    o.append(f'<path d="M {camx:.0f} {Y(0.9):.0f} L {camx - 22:.0f} {Y0:.0f} M {camx:.0f} {Y(0.9):.0f} L {camx + 22:.0f} {Y0:.0f} M {camx:.0f} {Y(0.9):.0f} L {camx:.0f} {Y(1.50):.0f}" stroke="#33547a" stroke-width="4" fill="none"/>')
    o.append(f'<rect x="{camx - 17:.0f}" y="{Y(1.60):.0f}" width="34" height="20" rx="5" fill="#22405f" stroke="{c["tealD"]}" stroke-width="1.5"/>')
    o.append(f'<circle cx="{camx + 10:.0f}" cy="{Y(1.555):.0f}" r="4.5" fill="{c["violet"]}" filter="url(#sc-glow)"/>')
    cone_op = 0.42 if ph == "estimate" else 0.12
    o.append(f'<path d="M {camx + 17:.0f} {Y(1.555):.0f} L {X(pp["P"][0] - 0.45):.0f} {Y(0.25):.0f} M {camx + 17:.0f} {Y(1.555):.0f} L {X(pp["P"][0] + 0.40):.0f} {Y(1.62):.0f}" stroke="{c["violet"]}" stroke-width="1.5" stroke-dasharray="5 6" opacity="{cone_op}"/>')
    o.append(f'<text x="{camx - 34:.0f}" y="{Y(1.68):.0f}" font-size="10" fill="{c["mut"]}">RGB-D · 30 Hz</text>')

    # ---- motion trail -----------------------------------------------------------
    if cfg["trail"]:
        for i, tp in enumerate(sim["trail"]):
            op = 0.04 + 0.20 * i / max(len(sim["trail"]), 1)
            o.append(f'<circle cx="{X(tp[0]):.0f}" cy="{Y(tp[1]):.0f}" r="3" fill="{c["teal"]}" opacity="{op:.2f}"/>')

    # ---- robot body ---------------------------------------------------------------
    bx = X(ra["bx"])
    wheel_ang = ra["bx"] * S / 17.0
    for wdx in (-41, 41):
        cxw = bx + wdx
        o.append(f'<circle cx="{cxw:.0f}" cy="{Y(0.075):.0f}" r="17" fill="#152c47" stroke="#33547a" stroke-width="3"/>')
        for a in range(3):
            ang = wheel_ang + a * math.pi / 3
            o.append(f'<line x1="{cxw - 12 * math.cos(ang):.0f}" y1="{Y(0.075) - 12 * math.sin(ang):.0f}" x2="{cxw + 12 * math.cos(ang):.0f}" y2="{Y(0.075) + 12 * math.sin(ang):.0f}" stroke="#33547a" stroke-width="2"/>')
    o.append(f'<rect x="{bx - 65:.0f}" y="{Y(0.20):.0f}" width="130" height="{0.14 * S:.0f}" rx="12" fill="url(#sc-steel)"/>')
    o.append(f'<rect x="{bx - 58:.0f}" y="{Y(0.185):.0f}" width="116" height="5" rx="2.5" fill="{status_col}" opacity="{0.75 + 0.25 * math.sin(wall * 4):.2f}" filter="url(#sc-glow)"/>')
    o.append(f'<rect x="{bx - 13:.0f}" y="{Y(1.34):.0f}" width="26" height="{1.15 * S:.0f}" rx="9" fill="url(#sc-steel)"/>')
    o.append(f'<rect x="{bx - 26:.0f}" y="{Y(1.50):.0f}" width="52" height="34" rx="12" fill="#22405f" stroke="#33547a" stroke-width="2"/>')
    eye_op = 0.7 + 0.3 * math.sin(wall * 3)
    o.append(f'<rect x="{bx - 17:.0f}" y="{Y(1.455):.0f}" width="34" height="9" rx="4.5" fill="{status_col}" opacity="{eye_op:.2f}" filter="url(#sc-glow)"/>')
    o.append(f'<text x="{bx:.0f}" y="{Y(1.56):.0f}" text-anchor="middle" font-size="10" fill="{c["mut"]}">CL-02</text>')

    # ---- patient ---------------------------------------------------------------
    def limb(a: str, b: str, wdt: float, col: str, op: float = 1.0) -> str:
        return (f'<line x1="{q[a][0]:.1f}" y1="{q[a][1]:.1f}" x2="{q[b][0]:.1f}" y2="{q[b][1]:.1f}" '
                f'stroke="{col}" stroke-width="{wdt}" stroke-linecap="round" opacity="{op}"/>')
    o.append(limb("Pf", "Kf", 15, c["skinD"], 0.9))
    o.append(limb("Kf", "Af", 13, c["skinD"], 0.9))
    o.append(limb("Sh", "Ef", 10, c["skinD"], 0.9))
    o.append(limb("Ef", "Hdf", 9, c["skinD"], 0.9))
    o.append(limb("P", "C", 27, "url(#sc-gown)"))
    o.append(limb("P", "K", 16, c["skin"]))
    o.append(limb("K", "A", 14, c["skin"]))
    o.append(f'<ellipse cx="{q["A"][0] + fx * 8:.1f}" cy="{q["A"][1] + 3:.1f}" rx="15" ry="6.5" fill="{c["skinD"]}"/>')
    o.append(limb("Sh", "E", 11, c["skin"]))
    o.append(limb("E", "Hd", 10, c["skin"]))
    o.append(f'<circle cx="{q["Hd"][0]:.1f}" cy="{q["Hd"][1]:.1f}" r="6" fill="{c["skin"]}"/>')
    o.append(limb("C", "N", 12, c["skin"]))
    o.append(f'<circle cx="{q["H"][0]:.1f}" cy="{q["H"][1]:.1f}" r="{0.105 * k * S:.1f}" fill="{c["skin"]}"/>')
    o.append(f'<circle cx="{q["H"][0] - 6:.1f}" cy="{q["H"][1] - 7:.1f}" r="{0.085 * k * S:.1f}" fill="#f6d7b4" opacity="0.5"/>')

    # skeleton overlay + confidence pills
    if cfg["skel"]:
        bones = [("P", "C"), ("C", "N"), ("N", "H"), ("P", "K"), ("K", "A"),
                 ("Sh", "E"), ("E", "Hd"), ("P", "Kf"), ("Kf", "Af")]
        for a, b in bones:
            o.append(f'<line x1="{q[a][0]:.1f}" y1="{q[a][1]:.1f}" x2="{q[b][0]:.1f}" y2="{q[b][1]:.1f}" stroke="{c["violet"]}" stroke-width="2" opacity="0.8"/>')
        for jn in ("P", "C", "N", "H", "K", "A", "Sh", "E", "Hd"):
            o.append(f'<circle cx="{q[jn][0]:.1f}" cy="{q[jn][1]:.1f}" r="4" fill="{c["violet"]}" opacity="0.95" filter="url(#sc-glow)"/>')
        for jn, lbl, dy in (("C", sc["labels"][1] if sim["scenario_key"] != "repose" else "trunk", -14),
                            ("P", "pelvis", 20)):
            cv = sim["conf"] - (0.01 if jn == "P" else 0)
            tx, ty = q[jn][0] + 16, q[jn][1] + dy
            o.append(f'<rect x="{tx:.0f}" y="{ty - 11:.0f}" width="86" height="16" rx="8" fill="#0d2033" stroke="{c["violet"]}55"/>')
            o.append(f'<text x="{tx + 8:.0f}" y="{ty + 1:.0f}" font-size="10" fill="{c["violet"]}">{lbl} {cv:.2f}</text>')

    # ---- robot arms + pads + force bars ------------------------------------------
    def arm(shoulder: tuple, elbow: tuple, target: tuple, force: float, label: str) -> None:
        sx, sy = X(shoulder[0]), Y(shoulder[1])
        ex, ey = X(elbow[0]), Y(elbow[1])
        tx, ty = X(target[0]), Y(target[1])
        o.append(f'<path d="M {sx:.1f} {sy:.1f} L {ex:.1f} {ey:.1f} L {tx:.1f} {ty:.1f}" fill="none" stroke="url(#sc-steel)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>')
        o.append(f'<path d="M {sx:.1f} {sy:.1f} L {ex:.1f} {ey:.1f} L {tx:.1f} {ty:.1f}" fill="none" stroke="{c["teal"]}" stroke-width="2.5" stroke-linecap="round" opacity="0.5"/>')
        for jx, jy in ((sx, sy), (ex, ey)):
            o.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="7.5" fill="#22405f" stroke="{c["teal"]}" stroke-width="2"/>')
        ang = math.degrees(math.atan2(ty - ey, tx - ex)) + 90
        util = force / max(limit, 1)
        pad_col = c["green"] if util < 0.75 else (c["amber"] if util < 1.0 else c["red"])
        o.append(f'<g transform="rotate({ang:.1f} {tx:.1f} {ty:.1f})"><rect x="{tx - 17:.1f}" y="{ty - 8:.1f}" width="34" height="16" rx="8" fill="#15303f" stroke="{pad_col}" stroke-width="2.5" filter="url(#sc-glow)"/></g>')
        if cfg["vec"] and ph not in ("estimate", "plan"):
            body = q["P"] if label == sc["labels"][0] else q["C"]
            vx, vy = body[0] - tx, body[1] - ty
            vl = math.hypot(vx, vy) or 1
            ln = clamp(util * 46, 8, 52)
            o.append(f'<line x1="{tx:.1f}" y1="{ty:.1f}" x2="{tx + vx / vl * ln:.1f}" y2="{ty + vy / vl * ln:.1f}" stroke="{c["green"]}" stroke-width="2.5" marker-end="url(#sc-arrow)" opacity="0.85"/>')
        # vertical force bar
        bxp, base_y, hgt = tx + 24, ty - 12, 64.0
        fh = clamp(util, 0, 1.18) * hgt
        o.append(f'<rect x="{bxp:.1f}" y="{base_y - hgt:.1f}" width="13" height="{hgt}" rx="6" fill="#0d2033" stroke="{c["line2"]}"/>')
        o.append(f'<rect x="{bxp + 2:.1f}" y="{base_y - fh:.1f}" width="9" height="{max(fh, 2):.1f}" rx="4" fill="{pad_col}" filter="url(#sc-glow)" opacity="{1.0 if ph != "complete" else 0.4:.2f}"/>')
        o.append(f'<line x1="{bxp - 3:.1f}" y1="{base_y - hgt:.1f}" x2="{bxp + 16:.1f}" y2="{base_y - hgt:.1f}" stroke="{c["red"]}" stroke-width="2" stroke-dasharray="3 2"/>')
        o.append(f'<text x="{bxp + 6:.1f}" y="{base_y - hgt - 7:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="{pad_col}">{force:.0f}N</text>')
        o.append(f'<text x="{bxp + 6:.1f}" y="{base_y + 13:.1f}" text-anchor="middle" font-size="9" fill="{c["mut"]}">{label[:4]}</text>')

    arm(ra["L"], ra["eL"], ra["T1"], sim["Fp"], sc["labels"][0])
    arm(ra["U"], ra["eU"], ra["T2"], sim["Ft"], sc["labels"][1])

    # ---- planning candidates ------------------------------------------------------
    if ph == "plan":
        cand = {"pelvis": pp["P"], sc["labels"][1]: pp["T2"], "knee": pp["K"], "shoulder": pp["Sh"]}
        chosen = {sc["labels"][0], sc["labels"][1]}
        late = sim["t"] > 2.3
        for name, wp in cand.items():
            cxp, cyp = X(wp[0]), Y(wp[1])
            sel = name in chosen
            col = c["green"] if (sel and late) else c["cyan"]
            r = 11 + (3 * math.sin(wall * 6) if sel and late else 0)
            o.append(f'<circle cx="{cxp:.1f}" cy="{cyp:.1f}" r="{r:.1f}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{"" if sel and late else "4 4"}" opacity="0.9"/>')
            o.append(f'<text x="{cxp - 44:.1f}" y="{cyp - 14:.1f}" font-size="10" fill="{col}">{name} {sim["scores"].get(name, 0.8):.2f}</text>')
        if late:
            for i, tt in enumerate((ra["T1"], ra["T2"])):
                o.append(f'<text x="{X(tt[0]) - 40:.1f}" y="{Y(tt[1]) + 4:.1f}" font-size="11" font-weight="700" fill="{c["green"]}">S{i + 1}</text>')

    # ---- estimation scan sweep ------------------------------------------------------
    if ph == "estimate":
        bx0, bx1 = X(pp["P"][0] - 0.65), X(pp["P"][0] + 0.55)
        sweep = bx0 + (bx1 - bx0) * ((sim["t"] / 1.6 * 2) % 1.0)
        o.append(f'<rect x="{sweep - 55:.1f}" y="120" width="55" height="{Y0 - 130:.0f}" fill="url(#sc-scan)" opacity="0.6"/>')
        o.append(f'<line x1="{sweep:.1f}" y1="120" x2="{sweep:.1f}" y2="{Y0 - 8:.0f}" stroke="{c["violet"]}" stroke-width="2" filter="url(#sc-glow)"/>')
        vr = np.random.default_rng(int(sim["t"] * 20))
        for _ in range(14):
            ddx = bx0 + vr.uniform(0, bx1 - bx0)
            ddy = 150 + vr.uniform(0, Y0 - 190)
            if ddx < sweep:
                o.append(f'<circle cx="{ddx:.0f}" cy="{ddy:.0f}" r="2" fill="{c["violet"]}" opacity="0.7"/>')

    # ---- HUD ---------------------------------------------------------------------------
    for cxr, cyr, dxr, dyr in ((12, 12, 1, 1), (988, 12, -1, 1), (12, 608, 1, -1), (988, 608, -1, -1)):
        o.append(f'<path d="M {cxr + dxr * 18} {cyr} L {cxr} {cyr} L {cxr} {cyr + dyr * 18}" stroke="{c["teal"]}" stroke-width="2" fill="none" opacity="0.5"/>')
    phase_lbl = {"estimate": "SENSE / ESTIMATE", "plan": "CONTACT PLANNING", "lift": "COMPLIANT LIFT",
                 "move": "ASSISTED PIVOT", "sit": "CONTROLLED SEAT", "stabilize": "STABILIZE",
                 "complete": "COMPLETE", "hold": "PROTECTIVE HOLD", "estop": "E-STOP"}[ph]
    o.append(f'<rect x="26" y="24" width="252" height="46" rx="10" fill="#0d2033" stroke="{status_col}66"/>')
    o.append(f'<circle cx="44" cy="42" r="5" fill="{status_col}" filter="url(#sc-glow)"/>')
    o.append(f'<text x="58" y="46" font-size="12.5" font-weight="700" fill="{c["text"]}">{phase_lbl}</text>')
    prog = overall_progress(sim)
    o.append(f'<rect x="42" y="55" width="220" height="5" rx="2.5" fill="#12283e"/>')
    o.append(f'<rect x="42" y="55" width="{220 * prog:.0f}" height="5" rx="2.5" fill="{status_col}"/>')
    blink = 1.0 if wall % 1.0 < 0.6 else 0.25
    o.append(f'<circle cx="795" cy="36" r="5" fill="{c["red"]}" opacity="{blink}"/>')
    o.append(f'<text x="806" y="40" font-size="11" font-weight="700" fill="{c["text"]}">LIVE · CAM 01 SIDE</text>')
    o.append(f'<text x="795" y="58" font-size="10.5" fill="{c["mut"]}">t={sim["t"]:5.1f}s · ctrl 200 Hz · est {cfg["rate"]} Hz</text>')
    o.append(f'<text x="26" y="592" font-size="10" fill="{c["mut"]}">■ force envelope</text>')
    o.append(f'<rect x="130" y="584" width="9" height="9" rx="2" fill="{c["green"]}"/><text x="143" y="592" font-size="10" fill="{c["mut"]}">safe</text>')
    o.append(f'<rect x="176" y="584" width="9" height="9" rx="2" fill="{c["amber"]}"/><text x="189" y="592" font-size="10" fill="{c["mut"]}">near</text>')
    o.append(f'<rect x="222" y="584" width="9" height="9" rx="2" fill="{c["red"]}"/><text x="235" y="592" font-size="10" fill="{c["mut"]}">breach</text>')
    o.append(f'<text x="974" y="592" text-anchor="end" font-size="10" fill="{c["mut"]}">{sc["short"]} · {cfg["mass"]} kg · {cfg["height"]} cm · seed {sim["seed"]} · faces anonymized</text>')

    # ---- banners + vignette -------------------------------------------------------------
    if stopped:
        pulse = 0.45 + 0.25 * math.sin(wall * 5)
        o.append(f'<rect width="1000" height="620" fill="url(#sc-vign)" opacity="{pulse:.2f}"/>')
        title = "EMERGENCY STOP LATCHED" if ph == "estop" else "PROTECTIVE HOLD"
        sub = ("All motion halted · load secured · re-arm to continue" if ph == "estop"
               else f"{sim['hold_reason']} · load secured · caregiver action required")
        o.append(f'<rect x="230" y="252" width="540" height="86" rx="14" fill="#160a14" stroke="{c["red"]}" stroke-width="2" opacity="0.95"/>')
        o.append(f'<text x="500" y="288" text-anchor="middle" font-size="21" font-weight="700" fill="{c["red"]}" filter="url(#sc-glow)">■ {title}</text>')
        o.append(f'<text x="500" y="316" text-anchor="middle" font-size="11.5" fill="#ffb9c6">{sub}</text>')
    elif ph == "complete":
        eff = effort_pct(sim, cfg)
        o.append(f'<rect x="250" y="256" width="500" height="78" rx="14" fill="#07181a" stroke="{c["green"]}" stroke-width="2" opacity="0.95"/>')
        o.append(f'<text x="500" y="290" text-anchor="middle" font-size="20" font-weight="700" fill="{c["green"]}" filter="url(#sc-glow)">✓ {sc["done"]}</text>')
        o.append(f'<text x="500" y="316" text-anchor="middle" font-size="11.5" fill="#b8f4d4">peak {sim["peak"]:.0f} N under {limit:.0f} N limit · caregiver effort −{eff:.0f}%</text>')
        for i in range(8):
            ppy = 250 - ((wall * 40 + i * 31) % 120)
            o.append(f'<circle cx="{300 + i * 58:.0f}" cy="{ppy:.0f}" r="2.2" fill="{c["green"]}" opacity="{0.5 - (250 - ppy) / 300:.2f}"/>')
    o.append("</svg>")
    return "".join(o)


def overall_progress(sim: dict) -> float:
    sc = SCEN[sim["scenario_name"]]
    ph = sim["phase"]
    if ph == "estimate":
        return 0.10 * clamp(sim["t"] / 1.6, 0, 1)
    if ph == "plan":
        return 0.10 + 0.08 * clamp((sim["t"] - 1.6) / 1.4, 0, 1)
    if ph == "complete":
        return 1.0
    base = 0.18
    if sc["move"] > 0:
        if ph == "lift":
            return base + 0.50 * sim["s"]
        if ph == "move":
            return base + 0.50 + 0.16 * sim["u"]
        if ph == "sit":
            return base + 0.66 + 0.10 * sim["u2"]
        return 0.94 + 0.06 * clamp(sim["stab"] / 1.4, 0, 1)
    if ph == "lift":
        return base + 0.74 * sim["s"]
    return 0.92 + 0.08 * clamp(sim["stab"] / 1.4, 0, 1)


def effort_pct(sim: dict, cfg: dict) -> float:
    manual = 0.62 * cfg["mass"] * G
    cur = max(15.0, (1 - sim["share_eff"]) * cfg["mass"] * G * 0.30 + 18)
    return (1 - cur / manual) * 100


# ----------------------------------------------------------------------------
# SVG — live force strip-chart
# ----------------------------------------------------------------------------
def svg_force(sim: dict, cfg: dict) -> str:
    c = PAL
    sc = SCEN[sim["scenario_name"]]
    limit = float(cfg["limit"])
    W, H, L, R, T, B = 380, 186, 40, 12, 30, 26
    t1 = max(sim["t"], 12.0)
    t0 = t1 - 12.0
    hist = [h for h in sim["hist"] if h[0] >= t0]
    ymax = max(limit * 1.28, sim["peak"] * 1.12, 120)

    def fx(t: float) -> float: return L + (t - t0) / 12.0 * (W - L - R)
    def fy(f: float) -> float: return H - B - clamp(f / ymax, 0, 1.05) * (H - T - B)

    o = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="IBM Plex Mono,monospace">',
         f'<rect width="{W}" height="{H}" rx="12" fill="{c["surf"]}" stroke="{c["line"]}"/>']
    o.append(f'<text x="14" y="19" font-size="10.5" font-weight="700" letter-spacing="1.5" fill="{c["mut"]}">CONTACT FORCE · N</text>')
    o.append(f'<circle cx="228" cy="15" r="4" fill="{c["green"]}"/><text x="236" y="19" font-size="10.5" fill="{c["text"]}">{sc["labels"][0][:5]} {sim["Fp"]:.0f}</text>')
    o.append(f'<circle cx="306" cy="15" r="4" fill="{c["blue"]}"/><text x="314" y="19" font-size="10.5" fill="{c["text"]}">{sc["labels"][1][:5]} {sim["Ft"]:.0f}</text>')
    for gf in (0, ymax / 3, 2 * ymax / 3, ymax):
        gy = fy(gf)
        o.append(f'<line x1="{L}" y1="{gy:.1f}" x2="{W - R}" y2="{gy:.1f}" stroke="#1a3450" stroke-width="1"/>')
        o.append(f'<text x="{L - 5}" y="{gy + 3:.1f}" text-anchor="end" font-size="8.5" fill="{c["dim"]}">{gf:.0f}</text>')
    ly = fy(limit)
    o.append(f'<line x1="{L}" y1="{ly:.1f}" x2="{W - R}" y2="{ly:.1f}" stroke="{c["red"]}" stroke-width="1.6" stroke-dasharray="6 4"/>')
    o.append(f'<text x="{W - R - 2}" y="{ly - 4:.1f}" text-anchor="end" font-size="9" font-weight="700" fill="{c["red"]}">LIMIT {limit:.0f}</text>')
    if len(hist) >= 2:
        pts_p = " ".join(f"{fx(t):.1f},{fy(fp):.1f}" for t, fp, ft in hist)
        pts_t = " ".join(f"{fx(t):.1f},{fy(ft):.1f}" for t, fp, ft in hist)
        area = f"{fx(hist[0][0]):.1f},{fy(0):.1f} " + pts_p + f" {fx(hist[-1][0]):.1f},{fy(0):.1f}"
        o.append(f'<defs><linearGradient id="fc-a" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="{c["green"]}" stop-opacity="0.28"/><stop offset="100%" stop-color="{c["green"]}" stop-opacity="0"/></linearGradient></defs>')
        o.append(f'<polygon points="{area}" fill="url(#fc-a)"/>')
        o.append(f'<polyline points="{pts_t}" fill="none" stroke="{c["blue"]}" stroke-width="1.8" opacity="0.9"/>')
        o.append(f'<polyline points="{pts_p}" fill="none" stroke="{c["green"]}" stroke-width="2.2"/>')
        for t, fp, ft in hist[::4]:
            if fp > limit or ft > limit:
                o.append(f'<circle cx="{fx(t):.1f}" cy="{fy(max(fp, ft)):.1f}" r="2.6" fill="{c["red"]}"/>')
        lt, lp, ltt = hist[-1]
        o.append(f'<circle cx="{fx(lt):.1f}" cy="{fy(lp):.1f}" r="3.4" fill="{c["green"]}"/>')
        o.append(f'<circle cx="{fx(lt):.1f}" cy="{fy(ltt):.1f}" r="3" fill="{c["blue"]}"/>')
    ev_col = {"S": c["amber"], "D": c["magenta"], "N": c["cyan"], "H": c["red"]}
    for t, kind in sim["events"]:
        if t >= t0:
            ex = fx(t)
            o.append(f'<circle cx="{ex:.1f}" cy="{H - 12}" r="6.5" fill="{ev_col[kind]}22" stroke="{ev_col[kind]}"/>')
            o.append(f'<text x="{ex:.1f}" y="{H - 8.5}" text-anchor="middle" font-size="8" font-weight="700" fill="{ev_col[kind]}">{kind}</text>')
    o.append(f'<text x="{L}" y="{H - 8}" font-size="8.5" fill="{c["dim"]}">−12 s</text>')
    o.append(f'<text x="{W - R}" y="{H - 8}" text-anchor="end" font-size="8.5" fill="{c["dim"]}">now</text>')
    o.append("</svg>")
    return "".join(o)


# ----------------------------------------------------------------------------
# SVG — live system pipeline
# ----------------------------------------------------------------------------
def svg_pipeline(sim: dict) -> str:
    c = PAL
    ph = sim["phase"]
    stopped = ph in ("hold", "estop")
    nodes = [
        ("Depth camera", "RGB-D stream", "30 Hz", True, c["teal"]),
        ("Pose estimator", "SMPL + uncertainty", "30 Hz", ph == "estimate", c["violet"]),
        ("Support planner", "contact scoring", "10 Hz", ph == "plan", c["cyan"]),
        ("Admittance ctrl", "force-compliant", "200 Hz", ph in ("lift", "move", "sit", "stabilize"), c["green"]),
        ("Safety monitor", "independent watchdog", "200 Hz", stopped, c["red"] if stopped else c["teal"]),
        ("Caregiver UI", "override + e-stop", "live", ph in ("hold", "estop", "complete"),
         c["amber"] if ph in ("hold", "estop") else c["teal"]),
    ]
    o = ['<svg viewBox="0 0 1000 112" xmlns="http://www.w3.org/2000/svg" font-family="IBM Plex Mono,monospace">',
         f'<rect width="1000" height="112" rx="12" fill="{c["surf"]}" stroke="{c["line"]}"/>']
    for i, (name, sub, hz, active, col) in enumerate(nodes):
        x = 10 + i * 166
        glow = 'filter="url(#pp-glow)"' if active else ""
        o.append(f'<defs><filter id="pp-glow" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="2.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs>')
        o.append(f'<rect x="{x}" y="18" width="150" height="76" rx="11" fill="{"#0f2a33" if active else "#0c1a2c"}" stroke="{col if active else c["line2"]}" stroke-width="{2 if active else 1.2}" {glow}/>')
        o.append(f'<circle cx="{x + 16}" cy="34" r="4" fill="{col}" opacity="{1 if active else 0.45}"/>')
        o.append(f'<text x="{x + 28}" y="38" font-size="11.5" font-weight="700" fill="{c["text"] if active else c["mut"]}">{name}</text>')
        o.append(f'<text x="{x + 16}" y="58" font-size="9" fill="{c["dim"]}">{sub}</text>')
        o.append(f'<rect x="{x + 16}" y="68" width="52" height="16" rx="8" fill="{col}18" stroke="{col}55"/>')
        o.append(f'<text x="{x + 42}" y="79.5" text-anchor="middle" font-size="9" fill="{col}">{hz}</text>')
        if i < 5:
            ax = x + 152
            o.append(f'<path d="M {ax} 56 L {ax + 12} 56 M {ax + 7} 51 L {ax + 12} 56 L {ax + 7} 61" stroke="{c["tealD"]}" stroke-width="2" fill="none"/>')
    o.append("</svg>")
    return "".join(o)


# ----------------------------------------------------------------------------
# HTML telemetry panels
# ----------------------------------------------------------------------------
def html_gauges(sim: dict, cfg: dict) -> str:
    c = PAL
    m = cfg["mass"]
    manual = 0.62 * m * G
    cur = max(15.0, (1 - sim["share_eff"]) * m * G * 0.30 + 18)
    conf_col = c["green"] if sim["conf"] >= 0.9 else (c["amber"] if sim["conf"] >= 0.8 else c["red"])
    cw = clamp(cur / manual, 0, 1) * 100
    return f'''<div class="panel gauge-grid">
<div class="gauge"><div class="g-lbl">ROBOT LOAD SHARE</div>{dial(sim["share_eff"], c["teal"], f"{sim['share_eff']*100:.0f}%")}</div>
<div class="gauge"><div class="g-lbl">CAREGIVER BACK LOAD</div>
<div class="g-big">{cur:.0f}<span class="g-unit"> N</span></div>
<div class="bar"><div class="bar-ghost"></div><div class="bar-fill" style="width:{cw:.0f}%;background:linear-gradient(90deg,{c['teal']},{c['green']})"></div></div>
<div class="g-sub">manual lift ≈ {manual:.0f} N</div></div>
<div class="gauge"><div class="g-lbl">POSE CONFIDENCE</div>
<div class="g-big" style="color:{conf_col}">{sim['conf']:.2f}</div>
<div class="bar"><div class="bar-fill" style="width:{sim['conf']*100:.0f}%;background:{conf_col}"></div><div class="bar-tick" style="left:80%"></div></div>
<div class="g-sub">min 0.80 · {cfg['rate']} Hz</div></div>
</div>'''


def html_safety(sim: dict, cfg: dict) -> str:
    c = PAL
    sc = SCEN[sim["scenario_name"]]
    limit = float(cfg["limit"])
    util = max(sim["Fp"], sim["Ft"]) / limit
    stopped = sim["phase"] in ("hold", "estop")
    rows = [
        ("Force envelope", f"{util*100:.0f}% of {limit:.0f} N", util < 0.85, util < 1.0),
        ("Slip detector", f"{sim['latvel']:.2f} m/s lat.", sim["latvel"] < 0.18, sim["latvel"] <= 0.28),
        ("Distress posture", f"guard {sim['curl']:.0f}°", sim["curl"] < 6, sim["distress_hold"] <= 0.45),
        ("Pose confidence", f"{sim['conf']:.2f}", sim["conf"] >= 0.9, sim["conf"] >= 0.80),
        ("Watchdog", "armed · 200 Hz" if not stopped else "TRIPPED", not stopped, not stopped),
        ("E-stop circuit", "closed" if sim["phase"] != "estop" else "LATCHED",
         sim["phase"] != "estop", sim["phase"] != "estop"),
    ]
    tr = ""
    for name, val, ok, warn_ok in rows:
        col = c["green"] if ok else (c["amber"] if warn_ok else c["red"])
        tr += (f'<div class="srow"><span class="sdot" style="background:{col};box-shadow:0 0 8px {col}"></span>'
               f'<span class="sname">{name}</span><span class="sval" style="color:{col}">{val}</span></div>')
    state = ("TRIPPED — " + sim["hold_kind"] if sim["phase"] == "hold"
             else "E-STOP LATCHED" if sim["phase"] == "estop"
             else "OVERRIDE ACTIVE · speed capped" if sim["override"] else "ARMED · monitoring 6 channels")
    scol = c["red"] if stopped else (c["amber"] if sim["override"] else c["green"])
    return f'''<div class="panel"><div class="p-head"><span class="p-title">🛡 INDEPENDENT SAFETY MONITOR</span>
<span class="chip" style="color:{scol};border-color:{scol}66">{state}</span></div>{tr}
<div class="g-sub" style="margin-top:8px">ISO/TS 15066 quasi-static envelope · safe-state = protective hold, load secured</div></div>'''


def html_console(sim: dict) -> str:
    c = PAL
    topic_col = {"state": c["teal"], "prediction": c["violet"], "safety_status": c["green"], "config": c["amber"]}
    lines = ""
    for t, topic, text, level in reversed(sim["msgs"][-6:]):
        col = c["red"] if level == "err" else (c["amber"] if level == "warn" else topic_col.get(topic, c["mut"]))
        lines += (f'<div class="cline"><span class="ct">[{t:6.2f}]</span>'
                  f'<span style="color:{col}">/carelift/{topic}</span>'
                  f'<span class="cm">{text}</span></div>')
    return f'<div class="panel"><div class="p-head"><span class="p-title">◉ TOPIC CONSOLE · rosbridge/ws</span></div>{lines}</div>'


def html_steps(sim: dict, cfg: dict) -> str:
    sc = SCEN[sim["scenario_name"]]
    ph = sim["phase"]
    idx = {"estimate": 1, "plan": 2, "lift": 3, "move": 3, "sit": 3, "stabilize": 3,
           "complete": 5, "hold": 3, "estop": 3}[ph]
    out = '<div class="steps">'
    for i, s in enumerate(sc["steps"]):
        if i < idx:
            cls, mark = "done", "✓"
        elif i == idx:
            cls, mark = ("err" if ph in ("hold", "estop") else "active"), "●"
        else:
            cls, mark = "todo", "○"
        out += f'<span class="step {cls}"><b>{mark}</b> {i+1} · {s}</span>'
    out += ('</div><div class="g-sub" style="margin-top:6px">Drive the demo: inject a slip mid-lift and watch the '
            'independent monitor catch it — raise compliance to soften the force spike, or ride the E-STOP.</div>')
    return out


def fleet_stats() -> dict:
    eps = st.session_state.episodes
    n = len(eps)
    succ = sum(1 for e in eps if e["outcome"] == "SUCCESS")
    stops = sum(e["stops"] for e in eps)
    ver = sum(e["verified"] for e in eps)
    return {
        "n": n, "succ_rate": succ / max(n, 1) * 100,
        "precision": (ver / stops * 100) if stops else None, "stops": stops, "ver": ver,
        "peak_mu": float(np.mean([e["peak"] for e in eps])) if eps else 0,
        "eff_mu": float(np.mean([e["effort"] for e in eps])) if eps else 0,
        "peaks": [e["peak"] for e in eps[-20:]], "effs": [e["effort"] for e in eps[-20:]],
        "succs": [100 * sum(1 for x in eps[:i+1] if x["outcome"] == "SUCCESS") / (i+1) for i in range(max(n-20, 0), n)],
    }


def html_kpis(sim: dict, cfg: dict) -> str:
    c = PAL
    f = fleet_stats()
    util = sim["peak"] / cfg["limit"]
    pcol = c["green"] if util < 0.85 else (c["amber"] if util < 1 else c["red"])
    prec = f["precision"]
    prec_s = f"{prec:.0f}%" if prec is not None else "—"
    cards = [
        ("PEAK CONTACT FORCE", f"{sim['peak']:.0f}<span class='k-unit'> N</span>", pcol,
         f"live · limit {cfg['limit']} N · fleet μ {f['peak_mu']:.0f} N", spark(f["peaks"], pcol)),
        ("TRANSFER SUCCESS RATE", f"{f['succ_rate']:.0f}<span class='k-unit'> %</span>", c["teal"],
         f"{f['n']} episodes · multi-seed fleet", spark(f["succs"], c["teal"])),
        ("SAFETY-STOP PRECISION", prec_s, c["violet"],
         f"{f['ver']}/{f['stops']} stops verified vs injected truth", spark([f["ver"], f["ver"]+0.01], c["violet"])),
        ("CAREGIVER EFFORT REDUCTION", f"−{effort_pct(sim, cfg):.0f}<span class='k-unit'> %</span>", c["green"],
         f"live · fleet μ −{f['eff_mu']:.0f}% vs manual lift", spark(f["effs"], c["green"])),
    ]
    out = '<div class="kgrid">'
    for title, val, col, sub, sp in cards:
        out += (f'<div class="kcard"><div class="k-top"><span class="k-lbl">{title}</span>'
                f'<span class="k-dot" style="background:{col}"></span></div>'
                f'<div class="k-val" style="color:{col}">{val}</div>'
                f'<div class="k-foot"><span class="k-sub">{sub}</span>{sp}</div></div>')
    return out + "</div>"


def html_episodes(sim: dict, cfg: dict) -> str:
    c = PAL
    oc = {"SUCCESS": c["green"], "SAFETY_HOLD": c["amber"], "E_STOP": c["red"],
          "ABORTED": c["dim"], "LIVE": c["teal"]}
    live_phase = sim["phase"].upper()
    rows = (f'<tr class="live-row"><td>#{sim["ep_id"]}</td><td>now</td>'
            f'<td>{SCEN[sim["scenario_name"]]["short"]}</td><td>{cfg["mass"]} kg</td>'
            f'<td class="num">{sim["peak"]:.0f}</td><td class="num">{cfg["limit"]}</td>'
            f'<td class="num">{sim["t"]:.1f}s</td><td class="num">{len(sim["stops"])}</td>'
            f'<td>{chip("● LIVE · " + live_phase, oc["LIVE"])}</td></tr>')
    for e in reversed(st.session_state.episodes[-12:]):
        rows += (f'<tr><td>#{e["id"]}</td><td>{e["time"]}</td><td>{e["scenario"]}</td>'
                 f'<td>{e["mass"]} kg</td><td class="num">{e["peak"]}</td><td class="num">{e["limit"]}</td>'
                 f'<td class="num">{e["dur"]}s</td><td class="num">{e["stops"]}</td>'
                 f'<td>{chip(e["outcome"], oc.get(e["outcome"], c["mut"]))}</td></tr>')
    return f'''<div class="panel"><div class="p-head"><span class="p-title">▤ EPISODE LOG · MCAP → Postgres mirror</span>
<span class="g-sub">newest first · export in sidebar</span></div>
<div class="ep-scroll"><table class="ep-table"><thead><tr><th>ID</th><th>TIME</th><th>TASK</th><th>MASS</th>
<th>PEAK N</th><th>LIMIT N</th><th>DUR</th><th>STOPS</th><th>OUTCOME</th></tr></thead><tbody>{rows}</tbody></table></div></div>'''


def html_status(sim: dict, cfg: dict) -> str:
    c = PAL
    ph = sim["phase"]
    pcol = {"estimate": c["violet"], "plan": c["cyan"], "lift": c["green"], "move": c["green"],
            "sit": c["green"], "stabilize": c["teal"], "complete": c["green"],
            "hold": c["red"], "estop": c["red"]}[ph]
    safety = ("HOLD" if ph == "hold" else "E-STOP" if ph == "estop"
              else "OVERRIDE" if sim["override"] else "ARMED")
    scol = c["red"] if ph in ("hold", "estop") else (c["amber"] if sim["override"] else c["green"])
    return f'''<div class="statusbar">
{chip("● " + ph.upper(), pcol)}{chip("🛡 " + safety, scol)}
{chip(f"t = {sim['t']:.1f} s", c["mut"])}{chip("SIM · seed " + str(sim["seed"]), c["cyan"])}
{chip("EP #" + str(sim["ep_id"]), c["mut"])}</div>'''


# ----------------------------------------------------------------------------
# CSS — the artifact's own visual language (incl. themed scrollbars)
# ----------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        '<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">',
        unsafe_allow_html=True)
    st.markdown("""<style>
html{color-scheme:dark}
.stApp{
 background:
 url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.045'/%3E%3C/svg%3E"),
 radial-gradient(1100px 620px at 10% -10%, rgba(20,184,166,.16), transparent 60%),
 radial-gradient(900px 540px at 92% 8%, rgba(56,130,246,.12), transparent 60%),
 radial-gradient(1000px 720px at 72% 108%, rgba(167,139,250,.10), transparent 62%),
 linear-gradient(180deg,#081120 0%,#0a1526 55%,#081120 100%);
 font-family:'Inter',system-ui,sans-serif;color:#e8f2fc}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stStatusWidget"],[data-testid="stDecoration"]{display:none;visibility:hidden}
[data-testid="stHeader"]{background:transparent;z-index:9}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#091323,#0a1a2e);border-right:1px solid #1c3a57;z-index:10}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#081120}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#0f766e,#155e75);border-radius:8px;border:2px solid #081120}
::-webkit-scrollbar-thumb:hover{background:#22d3ee}
*{scrollbar-width:thin;scrollbar-color:#0f766e #081120}
h1,h2,h3,.brand{font-family:'Space Grotesk',sans-serif!important}
.brand{font-size:26px;font-weight:700;letter-spacing:-.02em;line-height:1.05}
.brand b{background:linear-gradient(90deg,#19d3c5,#38bdf8);-webkit-background-clip:text;background-clip:text;color:transparent}
.tagline{font-size:11px;color:#8fa9c4;letter-spacing:.14em;font-family:'IBM Plex Mono',monospace;margin-top:2px}
.statusbar{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-end;padding-top:6px}
.chip{display:inline-flex;align-items:center;gap:5px;font-family:'IBM Plex Mono',monospace;font-size:10.5px;font-weight:600;
 padding:3px 9px;border-radius:999px;border:1px solid;letter-spacing:.04em;white-space:nowrap}
.scene-wrap{border:1px solid #1c3a57;border-radius:16px;overflow-x:auto;overflow-y:hidden;
 background:linear-gradient(180deg,#0c1930,#0a1424);box-shadow:0 0 40px rgba(20,184,166,.07), inset 0 0 60px rgba(8,17,32,.6)}
.scene-wrap svg{display:block;width:100%;min-width:640px;height:auto}
.pipe-wrap{overflow-x:auto;border-radius:12px}.pipe-wrap svg{display:block;width:100%;min-width:720px;height:auto}
.panel{background:linear-gradient(180deg,#0d1b2e,#0c1828);border:1px solid #1c3a57;border-radius:14px;padding:12px 14px;margin-bottom:12px}
.p-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;flex-wrap:wrap}
.p-title{font-family:'IBM Plex Mono',monospace;font-size:10.5px;font-weight:700;letter-spacing:.12em;color:#8fa9c4}
.gauge-grid{display:grid;grid-template-columns:86px 1fr 1fr;gap:12px;align-items:center}
.g-lbl{font-family:'IBM Plex Mono',monospace;font-size:8.5px;letter-spacing:.1em;color:#5f7a99;margin-bottom:4px}
.g-big{font-family:'IBM Plex Mono',monospace;font-size:21px;font-weight:600;color:#e8f2fc}
.g-unit{font-size:11px;color:#8fa9c4}
.g-sub{font-size:10px;color:#5f7a99;font-family:'IBM Plex Mono',monospace}
.bar{position:relative;height:8px;border-radius:5px;background:#12283e;margin:6px 0 4px;overflow:visible}
.bar-fill{position:absolute;left:0;top:0;height:8px;border-radius:5px}
.bar-ghost{position:absolute;left:0;top:0;height:8px;width:100%;border-radius:5px;background:repeating-linear-gradient(90deg,#22405f 0 4px,transparent 4px 8px);opacity:.5}
.bar-tick{position:absolute;top:-3px;width:2px;height:14px;background:#ff4d67}
.srow{display:flex;align-items:center;gap:9px;padding:4.5px 0;border-bottom:1px dashed #14283f}
.srow:last-of-type{border-bottom:none}
.sdot{width:8px;height:8px;border-radius:50%;flex:none}
.sname{font-size:11.5px;color:#c6d9ec;flex:1}
.sval{font-family:'IBM Plex Mono',monospace;font-size:10.5px;font-weight:600}
.cline{font-family:'IBM Plex Mono',monospace;font-size:9.8px;line-height:1.75;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ct{color:#5f7a99;margin-right:6px}.cm{color:#c6d9ec;margin-left:7px}
.steps{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}
.step{font-family:'IBM Plex Mono',monospace;font-size:9.8px;padding:4px 10px;border-radius:999px;border:1px solid #1c3a57;color:#5f7a99}
.step.done{color:#3fe08c;border-color:#3fe08c44;background:#3fe08c0d}
.step.active{color:#2dd4bf;border-color:#2dd4bf88;background:#14b8a61a;box-shadow:0 0 12px rgba(20,184,166,.25)}
.step.err{color:#ff4d67;border-color:#ff4d6788;background:#ff4d6714}
.kgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;margin:14px 0}
.kcard{background:linear-gradient(160deg,#0e2033,#0c1828);border:1px solid #1c3a57;border-radius:15px;padding:14px 16px;position:relative;overflow:hidden}
.kcard::before{content:"";position:absolute;inset:0 0 auto 0;height:2px;background:linear-gradient(90deg,#19d3c5,#38bdf8,#b7a4ff);opacity:.55}
.k-top{display:flex;justify-content:space-between;align-items:center}
.k-lbl{font-family:'IBM Plex Mono',monospace;font-size:9px;letter-spacing:.13em;color:#8fa9c4}
.k-dot{width:8px;height:8px;border-radius:50%}
.k-val{font-family:'IBM Plex Mono',monospace;font-size:29px;font-weight:600;margin:7px 0 5px}
.k-unit{font-size:14px;color:#8fa9c4}
.k-foot{display:flex;justify-content:space-between;align-items:flex-end;gap:8px}
.k-sub{font-size:10px;color:#5f7a99;line-height:1.4}
.ep-scroll{max-height:264px;overflow-y:auto;border-radius:10px;border:1px solid #14283f}
.ep-table{width:100%;border-collapse:collapse;font-size:11px}
.ep-table th{position:sticky;top:0;background:#0f2237;color:#8fa9c4;font-family:'IBM Plex Mono',monospace;font-size:9px;
 letter-spacing:.1em;text-align:left;padding:8px 10px;border-bottom:1px solid #1c3a57;z-index:1}
.ep-table td{padding:7px 10px;border-bottom:1px solid #10233a;color:#c6d9ec;font-family:'IBM Plex Mono',monospace;font-size:10.5px}
.ep-table tr:hover td{background:#10233a}
.ep-table .num{color:#e8f2fc}
.live-row td{background:#14b8a60e}
.side-h{font-family:'IBM Plex Mono',monospace;font-size:10px;font-weight:700;letter-spacing:.18em;color:#2dd4bf;
 margin:18px 0 6px;padding-bottom:5px;border-bottom:1px solid #14324a}
.arch-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:13px;margin:12px 0}
.arch-card{background:#0c1a2c;border:1px solid #1c3a57;border-radius:14px;padding:15px 16px}
.arch-card h4{font-family:'Space Grotesk',sans-serif;font-size:14px;margin:0 0 6px;color:#e8f2fc}
.arch-card p{font-size:11.5px;color:#8fa9c4;line-height:1.55;margin:0}
.std-row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 4px}
.foot{font-size:10.5px;color:#5f7a99;font-family:'IBM Plex Mono',monospace;text-align:center;padding:18px 0 8px;line-height:1.8}
.sec-title{font-family:'Space Grotesk',sans-serif;font-size:17px;font-weight:600;margin:20px 0 4px;color:#e8f2fc}
.sec-sub{font-size:11.5px;color:#8fa9c4;margin-bottom:10px}
/* widgets */
.stButton>button,.stDownloadButton>button{background:#0d1e33;border:1px solid #24466a;color:#d7e9f7;border-radius:10px;
 font-family:'IBM Plex Mono',monospace;font-size:11.5px;font-weight:600;letter-spacing:.03em;transition:all .15s}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#2dd4bf;color:#7ff3e6;background:#0f2a40;box-shadow:0 0 14px rgba(45,212,191,.25)}
.stButton>button:disabled{opacity:.35}
.st-key-estop button{background:radial-gradient(circle at 30% 25%,#ff6079,#c81e3c)!important;border:1px solid #ff8fa3!important;
 color:#fff!important;font-weight:700!important;font-size:13px!important;letter-spacing:.1em!important;
 box-shadow:0 0 20px rgba(255,59,92,.45)!important;padding:10px 8px!important}
.st-key-estop button:hover{box-shadow:0 0 30px rgba(255,59,92,.8)!important;transform:scale(1.02)}
.st-key-act_slip button{border-color:#ffb22488!important;color:#ffd58a!important}
.st-key-act_distress button{border-color:#e879f988!important;color:#f3c4fb!important}
.st-key-act_nudge button{border-color:#38bdf888!important;color:#a8ddff!important}
.st-key-act_go button{background:linear-gradient(90deg,#0f9e93,#0ea5e9)!important;color:#04222b!important;border:none!important;font-weight:700!important}
div[data-baseweb="slider"]>div:first-child{background:#12283e!important}
div[data-baseweb="slider"]>div:first-child>div{background:linear-gradient(90deg,#0f9e93,#22d3ee)!important}
div[data-baseweb="slider"] div[role="slider"]{background:#eafffb!important;border:4px solid #14b8ac!important;box-shadow:0 0 12px rgba(34,211,238,.55)!important}
div[data-baseweb="slider"] div[role="slider"]>div{background:#14b8ac!important;color:#032a26!important;font-family:'IBM Plex Mono',monospace!important}
[data-testid="stSliderTickBar"]{color:#5f7a99!important}
div[data-baseweb="select"]>div{background:#0d1e33!important;border-color:#24466a!important}
ul[role="listbox"]{background:#0d1b2e!important;border:1px solid #1e3a5f!important}
li[role="option"]:hover{background:#123049!important}
li[aria-selected="true"]{background:#0f3d3a!important;color:#5eead4!important}
[data-testid="stToggle"] [aria-checked="true"],[data-testid="stCheckbox"] [aria-checked="true"]{background:#14b8ac!important}
[data-testid="stWidgetLabel"] label{color:#c6d9ec!important;font-size:12px!important}
.stExpander{border:1px solid #1c3a57;border-radius:12px;background:#0c1a2c}
@media (max-width:900px){
 [data-testid="stAppViewContainer"] .main [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
 [data-testid="stAppViewContainer"] .main [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{min-width:100%!important;flex:1 1 100%!important}
 .st-key-actbar [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
 .st-key-actbar [data-testid="stColumn"]{min-width:30%!important;flex:1 1 30%!important}
 .kgrid,.arch-grid{grid-template-columns:repeat(2,1fr)}
 .statusbar{justify-content:flex-start}
}
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar — the permanent control region
# ----------------------------------------------------------------------------
def build_sidebar(sim: dict) -> tuple[dict, bool, bool]:
    ss = st.session_state
    with st.sidebar:
        st.markdown('<div class="side-h">TRANSFER SCENARIO</div>', unsafe_allow_html=True)
        scenario = st.selectbox("Task", list(SCEN.keys()), index=list(SCEN.keys()).index(DEFAULTS["scenario"]),
                                key="k_scenario", label_visibility="collapsed")
        c1, c2 = st.columns(2)
        rand = c1.button("🎲 New patient", use_container_width=True, help="New deterministic seed for avatar + noise")
        reset = c2.button("⟲ Defaults", use_container_width=True, help="Reset every control to its default")

        st.markdown('<div class="side-h">PATIENT MODEL</div>', unsafe_allow_html=True)
        mass = st.slider("Patient mass (kg)", 45, 110, DEFAULTS["mass"], 1, key="k_mass",
                         help="Drives gravitational load and biomechanical effort estimates")
        height = st.slider("Patient height (cm)", 150, 195, DEFAULTS["height"], 1, key="k_height",
                           help="Scales the SMPL-style segment geometry live")
        share = st.slider("Robot load share (%)", 40, 95, DEFAULTS["share"], 1, key="k_share",
                          help="Fraction of body weight carried by the robot — the rest stays with the patient/caregiver")

        st.markdown('<div class="side-h">COMPLIANT CONTROL</div>', unsafe_allow_html=True)
        speed = st.slider("Lift speed (×)", 0.4, 2.0, DEFAULTS["speed"], 0.05, key="k_speed",
                          help="Faster lifts raise dynamic force; override caps this at 0.6×")
        comp = st.slider("Admittance compliance (%)", 0, 100, DEFAULTS["comp"], 1, key="k_comp",
                         help="Softer virtual dynamics filter force spikes — stiffness ↔ compliance trade-off")
        limit = st.slider("Force limit per contact (N)", 150, 500, DEFAULTS["limit"], 10, key="k_limit",
                          help="ISO/TS 15066-style quasi-static envelope; the monitor trips above this")
        rate = st.select_slider("Estimator rate", options=[10, 20, 30], value=DEFAULTS["rate"],
                                format_func=lambda v: f"{v} Hz", key="k_rate")

        st.markdown('<div class="side-h">ENVIRONMENT</div>', unsafe_allow_html=True)
        noise = st.slider("Sensor noise σ (N)", 0.0, 10.0, DEFAULTS["noise"], 0.5, key="k_noise",
                          help="High noise degrades pose confidence — a testable failure mode")

        st.markdown('<div class="side-h">DISPLAY</div>', unsafe_allow_html=True)
        skel = st.toggle("Pose skeleton overlay", value=DEFAULTS["skel"], key="k_skel")
        vec = st.toggle("Force vectors", value=DEFAULTS["vec"], key="k_vec")
        trail = st.toggle("Motion trail", value=DEFAULTS["trail"], key="k_trail")
        grid = st.toggle("Ward grid & guides", value=DEFAULTS["grid"], key="k_grid")
        loop = st.toggle("Auto-repeat demo", value=DEFAULTS["loop"], key="k_loop",
                         help="Continuously cycle episodes like a live demo reel")

        st.markdown('<div class="side-h">EXPORT</div>', unsafe_allow_html=True)
        df = pd.DataFrame(ss.episodes)
        st.download_button("⬇ Episodes CSV", df.to_csv(index=False).encode(),
                           "carelift_episodes.csv", "text/csv", use_container_width=True)
        report = {"episode": sim["ep_id"], "scenario": sim["scenario_name"], "seed": sim["seed"],
                  "phase": sim["phase"], "t": round(sim["t"], 2), "peak_N": round(sim["peak"], 1),
                  "limit_N": limit, "stops": sim["stops"], "effort_reduction_pct": round(effort_pct(sim, cfg_stub(mass, share)), 1),
                  "fleet": fleet_stats()}
        st.download_button("⬇ Run report JSON", json.dumps(report, indent=2, default=str).encode(),
                           f"carelift_run_{sim['ep_id']}.json", "application/json", use_container_width=True)
        st.download_button("⬇ Frame snapshot SVG", ss.last_svg.encode(),
                           f"carelift_frame_{sim['ep_id']}.svg", "image/svg+xml", use_container_width=True)
        st.markdown('<div class="g-sub" style="margin-top:14px">SIMULATION · deterministic seeds · no API keys · laptop CPU only</div>',
                    unsafe_allow_html=True)
    cfg = {"scenario": scenario, "mass": mass, "height": height, "share": share / 100.0,
           "speed": speed, "comp": comp / 100.0, "limit": limit, "noise": noise, "rate": rate,
           "skel": skel, "vec": vec, "trail": trail, "grid": grid, "loop": loop}
    return cfg, rand, reset


def cfg_stub(mass: float, share_pct: float) -> dict:
    d = dict(DEFAULTS)
    d["mass"] = mass
    d["share"] = share_pct / 100.0
    return d


# ----------------------------------------------------------------------------
# Layout, actions, render, main loop
# ----------------------------------------------------------------------------
def ensure_sim(cfg: dict) -> dict:
    ss = st.session_state
    if ss.get("sim") is None:
        ss.sim = new_episode(cfg, 1042, ss.ep_counter)
        ss.ep_counter += 1
        ss.last_svg = svg_scene(ss.sim, cfg)
    return ss.sim


def layout(sim: dict, cfg: dict) -> tuple[dict, dict]:
    ss = st.session_state
    ph: dict = {}
    h1, h2, h3 = st.columns([1.35, 1.65, 0.62])
    with h1:
        st.markdown('''<div style="display:flex;gap:11px;align-items:center">
<svg width="38" height="38" viewBox="0 0 38 38"><rect width="38" height="38" rx="10" fill="#0f2a33" stroke="#19d3c5" stroke-width="1.5"/>
<path d="M8 25 Q19 8 30 25" fill="none" stroke="#19d3c5" stroke-width="3" stroke-linecap="round"/>
<circle cx="10" cy="27" r="3.4" fill="#3fe08c"/><circle cx="28" cy="27" r="3.4" fill="#3fe08c"/></svg>
<div><div class="brand">Care<b>Lift</b></div><div class="tagline">FORCE-COMPLIANT TRANSFER · POSE-AWARE SAFETY</div></div></div>''',
                    unsafe_allow_html=True)
    with h2:
        ph["status"] = st.empty()
    with h3:
        with st.container(key="estop"):
            flags["estop"] = st.button("⬛ E-STOP", use_container_width=True,
                                       disabled=sim["phase"] == "estop", help="Independent emergency stop — latches until re-armed")
    st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

    left, right = st.columns([2.05, 1.0], gap="medium")
    with left:
        ph["scene"] = st.empty()
        flags["pause"] = flags["restart"] = flags["nudge"] = flags["slip"] = flags["distress"] = False
        flags["go"] = flags["abort"] = flags["rearm"] = False
        with st.container(key="actbar"):
            a1, a2, a3, a4, a5 = st.columns(5)
            motion = sim["phase"] in ("lift", "move", "sit")
            if sim["phase"] == "hold":
                with a1:
                    with st.container(key="act_go"):
                        flags["go"] = st.button("🛡 Override · resume", use_container_width=True,
                                                help="Caregiver acknowledges the incident; motion resumes at capped speed")
                with a2:
                    flags["abort"] = st.button("⏹ Abort & log", use_container_width=True)
            elif sim["phase"] == "estop":
                with a1:
                    with st.container(key="act_go"):
                        flags["rearm"] = st.button("🔓 Re-arm system", use_container_width=True)
            elif sim["phase"] == "complete" and not cfg["loop"]:
                with a1:
                    with st.container(key="act_go"):
                        flags["go"] = st.button("▶ Next transfer", use_container_width=True)
                with a2:
                    flags["restart"] = st.button("↺ Replay seed", use_container_width=True)
            else:
                with a1:
                    flags["pause"] = st.button("⏸ Pause" if ss.running else "▶ Resume", use_container_width=True)
                with a2:
                    flags["restart"] = st.button("↺ Restart", use_container_width=True)
            if sim["phase"] not in ("hold", "estop") and not (sim["phase"] == "complete" and not cfg["loop"]):
                with a3:
                    with st.container(key="act_nudge"):
                        flags["nudge"] = st.button("〜 Nudge load", use_container_width=True, disabled=not motion,
                                                   help="Sub-threshold perturbation — the compliant controller should absorb it")
                with a4:
                    with st.container(key="act_slip"):
                        flags["slip"] = st.button("⚡ Inject slip", use_container_width=True, disabled=not motion,
                                                  help="Avatar slips mid-lift — expect a protective hold")
                with a5:
                    with st.container(key="act_distress"):
                        flags["distress"] = st.button("✚ Distress", use_container_width=True, disabled=not motion,
                                                      help="Pain-guarding posture — distress detector should pause the transfer")
        ph["pipe"] = st.empty()
        ph["steps"] = st.empty()
    with right:
        ph["force"] = st.empty()
        ph["gauges"] = st.empty()
        ph["safety"] = st.empty()
        ph["console"] = st.empty()
    ph["kpi"] = st.empty()
    st.markdown('<div class="sec-title">Episode log</div><div class="sec-sub">Every run is recorded with peak force, duration, stops and outcome — the fleet KPIs above update live.</div>', unsafe_allow_html=True)
    ph["episodes"] = st.empty()
    return ph, flags


def handle_flags(sim: dict, cfg: dict, flags: dict) -> dict:
    ss = st.session_state
    if flags["estop"] and sim["phase"] != "estop":
        sim["resume_phase"] = sim["phase"] if sim["phase"] in ("lift", "move", "sit") else "lift"
        sim["phase"] = "estop"
        sim["hold_reason"] = "Operator emergency stop"
        log_episode(sim, cfg, "E_STOP")
        add_msg(sim, "safety_status", "E-STOP latched by operator — safe state, load secured", "err")
        sim["flash"].append(("🛑", "E-STOP latched — all motion halted"))
    if flags["pause"]:
        ss.running = not ss.running
    if flags["restart"]:
        if not sim["logged"] and sim["t"] > 2:
            log_episode(sim, cfg, "ABORTED")
        sim = new_episode(cfg, sim["seed"], ss.ep_counter); ss.ep_counter += 1
        ss.sim = sim; ss.running = True
    if flags["nudge"]:
        sim["pend"]["nudge"] = True
    if flags["slip"]:
        sim["pend"]["slip"] = True
    if flags["distress"]:
        sim["pend"]["distress"] = True
    if flags["abort"]:
        log_episode(sim, cfg, "SAFETY_HOLD")
        sim = new_episode(cfg, sim["seed"] + 1, ss.ep_counter); ss.ep_counter += 1
        ss.sim = sim; ss.running = True
    if flags["rearm"]:
        sim = new_episode(cfg, sim["seed"], ss.ep_counter); ss.ep_counter += 1
        ss.sim = sim; ss.running = True
        add_msg(sim, "config", "safety circuit re-armed by caregiver", "cfg")
    if flags["go"]:
        if sim["phase"] == "hold":
            sim["phase"] = sim["resume_phase"]
            sim["grace"] = 0.5
            sim["slip"] = None; sim["distress"] = 0.0; sim["distress_hold"] = 0.0; sim["nudge"] = 0.0
            sim["override"] = True
            add_msg(sim, "config", "caregiver override acknowledged — speed capped 0.6×", "cfg")
            sim["flash"].append(("🛡", "Caregiver override — resuming at capped speed"))
            ss.running = True
        else:  # next transfer
            sim = new_episode(cfg, sim["seed"] + 1, ss.ep_counter); ss.ep_counter += 1
            ss.sim = sim; ss.running = True
    return sim


def static_sections() -> None:
    st.markdown('<div class="sec-title">System architecture</div><div class="sec-sub">Sense → estimate → plan → control, with an independent watchdog and full observability. Learned modules run at 10–30 Hz; the real-time loop is decoupled at 200 Hz+.</div>', unsafe_allow_html=True)
    st.markdown('''<div class="arch-grid">
<div class="arch-card"><h4>🧠 Perception & estimation</h4><p>Depth stream → 3D pose + SMPL fit with uncertainty. Mass-distribution and contact-region annotation feed the planner; confidence is a first-class safety signal.</p></div>
<div class="arch-card"><h4>🦾 Planning & compliant control</h4><p>Support-point scoring picks pelvis/trunk (or pelvis/knee) contacts. An admittance controller shapes virtual dynamics so force spikes are absorbed, never transmitted to fragile tissue.</p></div>
<div class="arch-card"><h4>🛡 Safety & observability</h4><p>Independent monitor enforces force/velocity/confidence envelopes with e-stop and safe-state fallback (protective hold, load secured). Every episode is logged for MCAP/Postgres review.</p></div>
</div>
<div class="std-row">
<span class="chip" style="color:#2dd4bf;border-color:#2dd4bf55">ISO 10218</span>
<span class="chip" style="color:#2dd4bf;border-color:#2dd4bf55">ISO/TS 15066</span>
<span class="chip" style="color:#2dd4bf;border-color:#2dd4bf55">ISO 13482</span>
<span class="chip" style="color:#2dd4bf;border-color:#2dd4bf55">IEC 60601 pathway</span>
<span class="chip" style="color:#b7a4ff;border-color:#b7a4ff55">HARA / FMEA before human contact</span>
<span class="chip" style="color:#8fa9c4;border-color:#8fa9c455">on-device processing · faces anonymized</span>
</div>''', unsafe_allow_html=True)
    with st.expander("📋 Project brief — why CareLift exists"):
        st.markdown("""
**Problem.** Patient handling is a leading cause of nurse musculoskeletal injury, and staffing shortages are making it worse. Mechanical lifts are slow and impersonal; humanoid concepts lack validated safe-contact strategies.

**Solution.** A pose estimator tracks posture and weight distribution, a contact planner selects supported lift points, an admittance controller limits forces, and an independent safety monitor halts motion on abnormal patient behaviour — slipping, pain guarding, degraded perception.

**Users.** Hospitals, nursing homes and home-care providers. Robot-as-a-service lease + training contracts.

**Differentiation.** Pose-aware contact planning with *explicit, independently monitored* safety for fragile users — the caregiver always holds override and e-stop authority.

**Roadmap.** Q1 patient-specific biomechanical models · Q2 pain & distress posture detection · Q3 fall-prevention prediction · Q4 design-partner pilots and certification work.
""")
    st.markdown('''<div class="foot">CareLift v0.1 · simulation MVP — not a medical device · no human-contact trials without clinical oversight<br>
Python · NumPy · Streamlit · deterministic seeds · human override always available</div>''', unsafe_allow_html=True)


def render_all(ph: dict, sim: dict, cfg: dict) -> None:
    ss = st.session_state
    ss.last_svg = svg_scene(sim, cfg)
    ph["scene"].markdown(f'<div class="scene-wrap">{ss.last_svg}</div>', unsafe_allow_html=True)
    ph["status"].markdown(html_status(sim, cfg), unsafe_allow_html=True)
    ph["force"].markdown(svg_force(sim, cfg), unsafe_allow_html=True)
    ph["gauges"].markdown(html_gauges(sim, cfg), unsafe_allow_html=True)
    ph["safety"].markdown(html_safety(sim, cfg), unsafe_allow_html=True)
    ph["console"].markdown(html_console(sim), unsafe_allow_html=True)
    ph["pipe"].markdown(f'<div class="pipe-wrap">{svg_pipeline(sim)}</div>', unsafe_allow_html=True)
    ph["steps"].markdown(html_steps(sim, cfg), unsafe_allow_html=True)
    ph["kpi"].markdown(html_kpis(sim, cfg), unsafe_allow_html=True)
    ph["episodes"].markdown(html_episodes(sim, cfg), unsafe_allow_html=True)
    while sim["flash"]:
        icon, msg = sim["flash"].pop(0)
        st.toast(msg, icon=icon)


flags: dict = {}


def main() -> None:
    st.set_page_config(page_title="CareLift — Pose-Aware Transfer Assist", page_icon="🦾",
                       layout="wide", initial_sidebar_state="expanded")
    inject_css()
    ss = st.session_state
    if "episodes" not in ss:
        ss.episodes = seed_fleet()
        ss.ep_counter = 27
        ss.running = True
        ss.sim = None
        ss.last_svg = ""
    cfg_prev = ss.get("cfg", dict(DEFAULTS))
    sim = ensure_sim(cfg_prev)
    cfg, rand, reset = build_sidebar(sim)
    ss.cfg = cfg
    if reset:
        for k in WIDGET_KEYS:
            ss.pop(k, None)
        ss.sim = None
        ss.running = True
        st.rerun()
    if rand:
        if not sim["logged"] and sim["t"] > 2:
            log_episode(sim, cfg, "ABORTED")
        sim = new_episode(cfg, int(np.random.default_rng().integers(1000, 9999)), ss.ep_counter)
        ss.ep_counter += 1
        ss.sim = sim
        ss.running = True
    if sim["scenario_key"] != SCEN[cfg["scenario"]]["key"]:
        if not sim["logged"] and sim["t"] > 2:
            log_episode(sim, cfg, "ABORTED")
        sim = new_episode(cfg, sim["seed"], ss.ep_counter)
        ss.ep_counter += 1
        ss.sim = sim
        ss.running = True
    ph, btn = layout(sim, cfg)
    sim = handle_flags(sim, cfg, btn)
    static_sections()
    render_all(ph, sim, cfg)

    # ---- live loop: 20 fps render, 200 Hz simulated control substeps --------
    if ss.running:
        frames = 0
        while ss.running:
            t0 = time.perf_counter()
            sig = step(sim, cfg, 0.05 * cfg["speed"])
            if sig == "cycle":
                sim = new_episode(cfg, sim["seed"] + 1, ss.ep_counter)
                ss.ep_counter += 1
                ss.sim = sim
            render_all(ph, sim, cfg)
            frames += 1
            if sim["phase"] == "complete" and not cfg["loop"]:
                break
            if frames >= 460:
                st.rerun()
            time.sleep(max(0.004, 0.05 - (time.perf_counter() - t0)))


if __name__ == "__main__":
    main()