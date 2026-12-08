import pygame
import numpy as np
import common
from common import *     

def _pos(swarm):
    """Positions in model units."""
    return np.array([a.pos for a in swarm]) / SCALE


# ---------------------------------------------------------------- your measures

def ring_squeeze(swarm, lo=0, hi=100):
    """Spread of agent distances from the center (small = ring-like)."""
    swarm_pos = _pos(swarm)
    swarm_center = np.average(swarm_pos, axis=0)
    swarm_dists = np.linalg.norm(swarm_pos - swarm_center, axis=1)
    r_lo, r_hi = np.percentile(swarm_dists, [lo, hi])
    #print(r_lo, r_hi)
    return r_hi - r_lo, r_hi


def speed_extremes(swarm, lo=0, hi=95):
    """Low and high percentiles of agent speeds."""
    # Speeds = vector lengths. Taking percentiles of the raw xdot array would
    # pool the x and y components together, which isn't what you want.
    swarm_speed = np.linalg.norm(np.array([a.xdot for a in swarm]), axis=1)
    r_lo, r_hi = np.percentile(swarm_speed, [lo, hi])
    return r_lo, r_hi

# ------------------------------------------------- symmetry / invariance measures

def net_velocity(swarm):
    """Translation invariance. 0 = velocities cancel, 1 = everyone moves together."""
    v = np.array([a.xdot for a in swarm])
    return np.linalg.norm(v.sum(axis=0)) / (np.linalg.norm(v, axis=1).sum() + 1e-12)


def angular_momentum(swarm):
    """Rotation invariance. Returns (net fraction in [-1, 1], mean absolute value).
    The absolute value catches counter-rotating groups that cancel in the net."""
    r = _pos(swarm)
    r = r - r.mean(axis=0)
    v = np.array([a.xdot for a in swarm])
    cross = r[:, 0] * v[:, 1] - r[:, 1] * v[:, 0]       # 2D cross product r x v, measures torque as always
    return cross.sum() / (np.abs(cross).sum() + 1e-12), np.abs(cross).mean()


def phase_drift(swarm):
    """Phase-shift invariance. 0 = no net phase drift, +/-1 = all phases drift together."""
    w = np.array([a.thdot for a in swarm])
    return w.mean() / (np.abs(w).mean() + 1e-12)


def phase_angle_lock(swarm, w_max=3):
    """Color-twist invariance: does phase = w * (polar angle) + constant?
    Returns (best integer w, lock strength R in [0, 1], phase offset c)."""
    d = _pos(swarm)
    d = d - d.mean(axis=0)
    phi = np.arctan2(d[:, 1], d[:, 0])
    th = np.array([a.th for a in swarm])
    best = (0, -1.0, 0.0)
    for w in range(-w_max, w_max + 1):
        z = np.mean(np.exp(1j * (th - w * phi))) # 
        if abs(z) > best[1]:
            best = (w, abs(z), np.angle(z))
    return best

def luke_eccentricity(swarm):
    swarm_pos = _pos(swarm)
    centered = swarm_pos - np.mean(swarm_pos, axis=0)
    U, s, _ = np.linalg.svd(centered, full_matrices=False)
    return s[0]/np.sqrt(len(swarm)), s[1]/np.sqrt(len(swarm))

def percent_stuck(swarm,boundaries):
    stuck = set()
    for b in boundaries:
        for a in swarm:
            if a.rect.colliderect(b.rect):
                stuck.add(a)
    return(len(stuck)/SWARM_SIZE * 100)

def phase_smoothness(swarm, k=4):
    """Average cos(phase difference) between each agent and its k nearest neighbors.
    ~1: neighbors share colors. ~0: colors unrelated to position. <0: neighbors tend to be opposite."""
    pos = _pos(swarm)
    th = np.array([a.th for a in swarm])
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)   # all pairwise distances, think about it as just subtracting across the position "vector" (where each element is 2D) and then norming all the elements
    np.fill_diagonal(d, np.inf)                                     # make sure an agent doesn't choose itself
    nbrs = np.argsort(d, axis=1)[:, :k]                             # indices of the k closest agents
    return np.mean(np.cos(th[nbrs] - th[:, None]))

# ---------------------------------------------------------------- convenience

def measure_all(swarm, boundaries):
    """Everything in one dict, handy for logging once per frame or every k frames."""
    L_net, L_abs = angular_momentum(swarm)
    s_lo, s_hi = speed_extremes(swarm)
    w, R_lock, angle = phase_angle_lock(swarm)
    ax1, ax2 = luke_eccentricity(swarm)
    ratio = ax2/ax1
    squeeze, size = ring_squeeze(swarm, 5, 95)
    return {
        "ring_squeeze": squeeze,
        "ring_size": size,
        "speed_lo": s_lo, "speed_hi": s_hi,
        "net_velocity": net_velocity(swarm),
        "L_net": L_net, "L_abs": L_abs,
        "phase_drift": phase_drift(swarm),
        "lock_w": w, "lock_R": R_lock, "lockangle": np.degrees(angle),
        "ecc_ratio": ratio,
        "ax_major": ax1, "ax_minor": ax2,
        "%_stuck": percent_stuck(swarm, boundaries),
        "smoothness": phase_smoothness(swarm)
    }
