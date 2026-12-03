"""Coupling-metric prototype: joint feasible action space + FeAR-RDW.

Joint feasible space (per user i): over a grid of physical actions
(heading direction x speed, plus the stay-still action), an action is
FEASIBLE if a constant-velocity rollout over horizon T triggers no reset:
never within USER_RADIUS of a wall/obstacle and never within `user_dist`
of any other user's position at the matching time. The other users' future
positions come from a deterministic source (recorded simulator trajectory
replay, or a scripted scenario) -- NEVER a learned critic. The feasible
volume V_i is the feasible fraction of the action grid.

FeAR-RDW (Feasible Action-space Reduction, transplanted to RDW from the
FeAR responsibility metric; continuous-space version arXiv 2505.17739):
  fear(j -> i) = (V_i^cf(j) - V_i^full) / max(V_i^cf(j), eps)
with two counterfactuals for user j:
  freeze -- j stays at its current position for the whole horizon
            (FeAR-faithful "move de rigueur": measures the influence of j's
            MOTION; identically 0 for a user that is in fact standing still);
  remove -- j absent (measures the influence of j's PRESENCE, motion+body).
Positive fear = j's motion/presence shrinks i's feasible space.

Approximations (prototype, recorded honestly):
- i's candidate actions are constant physical velocities; steering gains are
  not applied inside the rollout (the action set is over physical motion,
  which is what resets are triggered by).
- In >2-user scenes the counterfactual on j does not propagate to the other
  users' trajectories (k's recorded path is kept); exact for 2 users.
"""
import math

from .simulator import USER_RADIUS

EPS = 1e-9


def action_grid(n_dirs=36, speeds=(0.35, 0.7, 1.05, 1.4)):
    dirs = [2.0 * math.pi * k / n_dirs - math.pi for k in range(n_dirs)]
    return dirs, list(speeds)


def feasible_mask(env, x, y, others_traj, T=3.0, dt=0.1, n_dirs=36,
                  speeds=(0.35, 0.7, 1.05, 1.4), user_dist=0.5,
                  margin=USER_RADIUS):
    """Feasibility over the action grid for a user at (x, y).

    others_traj: sequence of frames, others_traj[k] = list of (x, y) of every
    other user at time k*dt, k = 0..n_steps (may be an empty list per frame).
    Returns (volume, mask, still_ok):
      mask[d][s] over action_grid(n_dirs, speeds); still_ok = stay-still
      feasibility; volume = feasible fraction of the n_dirs*len(speeds)+1
      actions.
    """
    n_steps = int(round(T / dt))
    if others_traj is not None and len(others_traj) < n_steps + 1:
        raise ValueError("others_traj shorter than horizon")
    dirs, spd = action_grid(n_dirs, speeds)
    ud2 = user_dist * user_dist
    mask = [[True] * len(spd) for _ in dirs]
    n_feas = 0
    for di, a in enumerate(dirs):
        ca, sa = math.cos(a), math.sin(a)
        for si, v in enumerate(spd):
            ok = True
            for k in range(1, n_steps + 1):
                px = x + v * k * dt * ca
                py = y + v * k * dt * sa
                if env.collides(px, py, margin=margin):
                    ok = False
                    break
                if others_traj is not None:
                    hit = False
                    for (ox, oy) in others_traj[k]:
                        if (px - ox) ** 2 + (py - oy) ** 2 < ud2:
                            hit = True
                            break
                    if hit:
                        ok = False
                        break
            mask[di][si] = ok
            n_feas += ok
    # stay-still action: infeasible if any other user comes within user_dist
    still_ok = True
    if others_traj is not None:
        for k in range(n_steps + 1):
            for (ox, oy) in others_traj[k]:
                if (x - ox) ** 2 + (y - oy) ** 2 < ud2:
                    still_ok = False
                    break
            if not still_ok:
                break
    n_feas += still_ok
    volume = n_feas / (len(dirs) * len(spd) + 1)
    return volume, mask, still_ok


def _traj_view(full_traj, exclude=(), freeze=None):
    """full_traj[k] = list of (x, y) for ALL users at time k*dt.

    Returns per-frame others lists with users in `exclude` removed and users
    in dict `freeze` (idx -> (x, y)) pinned to a constant position.
    """
    out = []
    for frame in full_traj:
        row = []
        for idx, p in enumerate(frame):
            if idx in exclude:
                continue
            row.append(freeze[idx] if freeze and idx in freeze else p)
        out.append(row)
    return out


def fear_matrix(env, full_traj, T=3.0, dt=0.1, n_dirs=36,
                speeds=(0.35, 0.7, 1.05, 1.4), user_dist=0.5,
                margin=USER_RADIUS):
    """Feasible volumes and pairwise FeAR for all users.

    full_traj[k][u] = (x, y) of user u at time k*dt (k=0 is 'now').
    Returns dict:
      V[i]              feasible volume with all other users' actual futures
      V_solo[i]         feasible volume with all other users removed
      fear_freeze[j][i] influence of j's MOTION on i
      fear_remove[j][i] influence of j's PRESENCE on i
    """
    n = len(full_traj[0])
    kw = dict(T=T, dt=dt, n_dirs=n_dirs, speeds=speeds, user_dist=user_dist,
              margin=margin)

    def vol(i, exclude=(), freeze=None):
        x, y = full_traj[0][i]
        ex = set(exclude) | {i}
        v, _, _ = feasible_mask(env, x, y, _traj_view(full_traj, ex, freeze),
                                **kw)
        return v

    V = [vol(i) for i in range(n)]
    V_solo = [vol(i, exclude=range(n)) for i in range(n)]
    fear_freeze = [[0.0] * n for _ in range(n)]
    fear_remove = [[0.0] * n for _ in range(n)]
    for j in range(n):
        for i in range(n):
            if i == j:
                continue
            v_fr = vol(i, freeze={j: full_traj[0][j]})
            v_rm = vol(i, exclude=(j,))
            fear_freeze[j][i] = (v_fr - V[i]) / max(v_fr, EPS)
            fear_remove[j][i] = (v_rm - V[i]) / max(v_rm, EPS)
    return {"V": V, "V_solo": V_solo,
            "fear_freeze": fear_freeze, "fear_remove": fear_remove}


def straight_traj(starts, headings, speeds, T=3.0, dt=0.1, stop_at=None,
                  env=None, margin=USER_RADIUS):
    """Scripted constant-velocity trajectories for handcrafted scenarios.

    starts[u], headings[u], speeds[u]; each user walks straight; if env is
    given, a user stops (stays) at the last collision-free position; if
    stop_at is given (list of distances or None per user), the user stops
    after walking that far. Returns full_traj for fear_matrix.
    """
    n = len(starts)
    n_steps = int(round(T / dt))
    traj = []
    cur = [tuple(map(float, s)) for s in starts]
    walked = [0.0] * n
    traj.append(list(cur))
    for _k in range(n_steps):
        nxt = []
        for u in range(n):
            x, y = cur[u]
            step = speeds[u] * dt
            if stop_at is not None and stop_at[u] is not None \
                    and walked[u] + step > stop_at[u]:
                nxt.append((x, y))
                continue
            px = x + step * math.cos(headings[u])
            py = y + step * math.sin(headings[u])
            if env is not None and env.collides(px, py, margin=margin):
                nxt.append((x, y))
            else:
                nxt.append((px, py))
                walked[u] += step
        cur = nxt
        traj.append(list(cur))
    return traj


def traj_from_recording(rec_traj, frame0, sim_dt=0.02, dt=0.1, T=3.0,
                        pad=True):
    """Subsample a MultiUserSimulator recording into fear_matrix input.

    rec_traj: out["traj"] from run_episode(record=True) (per-frame list of
    per-user (x, y) at sim_dt). frame0: index of 'now'. Positions beyond the
    end of the recording repeat the last frame if pad else raise.
    """
    stride = int(round(dt / sim_dt))
    n_steps = int(round(T / dt))
    out = []
    last = len(rec_traj) - 1
    for k in range(n_steps + 1):
        idx = frame0 + k * stride
        if idx > last:
            if not pad:
                raise IndexError("recording too short for horizon")
            idx = last
        out.append(list(rec_traj[idx]))
    return out
