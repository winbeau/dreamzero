"""Case study (CVPR'27 Sparse-rethinking), generality round (2026-11-09): DreamZero's side of FastWAM's time-structure checks.

One LIBERO call denoises one block of ``F`` (2) latent frames on a ``gh`` x ``gw`` (5 x 10) token grid per frame (agentview left half,
wrist right half; tokens of 2 x 2 latent pixels) jointly with the actions, on 16 UniPC steps, the DiT run on the ``dit_step_mask``
steps (CFG: cond + uncond). Frame 0 of the block (the near frame) covers the executed actions (frame stride 3).

``cs_jump`` (the JUMP-sparse arm, no dense step): step 0 runs the DiT with no block video key (action / state rows only; every video
token stays on noise, x^0 = 0); step 1 with the near-frame set ``s1`` (key + log(N / n)); its clean estimate's change from the current
frame x ``gain`` spread over every token (near frame: block-local inverse distance over the 4 nearest computed tokens of the same view;
far frame: near + ``far_lambda`` (near - current)) is the draft; the steps in between run nothing (video along the draft, action along
step 1's velocity); the last step runs the DiT with the near-frame half ``last`` (key + log(N / n)), its tokens' velocity replacing the
draft's.

``cs_gen`` (dense diagnostics, beside a normal dense call): F(s); step 1's sparse forwards of the strat / near sets (kappa_1 against the
dense step, late-layer self / neighbour shares, and the all-token SDPA forward against the pass); c(s) / c_grip(s) by continuing the
call from step s's recorded state (UniPC states copied) with the action clean estimate's executed xyz scaled by 1 + eps (about the
normalized 0) or its gripper + g.
"""

from __future__ import annotations

import copy
import math

import torch
from einops import rearrange

try:
    import pacewam as _sparse_core
except ImportError:
    _sparse_core = None

PATCH = 2  # DiT patch (1, 2, 2)


def tokens(lat: torch.Tensor) -> torch.Tensor:
    """[B, F, C, H, W] latents -> [F * gh * gw, C * 4] tokens (batch 0, fp32)."""
    return rearrange(lat[0].float(), "f c (h y) (w z) -> (f h w) (c y z)", y=PATCH, z=PATCH)


def untokens(tok: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Inverse of ``tokens`` into the layout / dtype of ``like`` [B, F, C, H, W] (fp32 kept)."""
    f, c, h, w = like.shape[1:]
    return rearrange(tok, "(f h w) (c y z) -> f c (h y) (w z)", f=f, h=h // PATCH, w=w // PATCH, c=c, y=PATCH, z=PATCH)[None]


def geometry(n_frames: int, gh: int, gw: int):
    """Per token: (frame, row, col, view) LongTensors."""
    j = torch.arange(n_frames * gh * gw)
    rem = j % (gh * gw)
    return j // (gh * gw), rem // gw, rem % gw, (rem % gw) // (gw // 2)


def cf_csmc_bias(
    m_fut: torch.Tensor,
    kept: torch.Tensor | list[int],
    n_frames: int,
    height: int,
    width: int,
    tau: float = 0.02,
    lam: float = 1.0,
    n_exec_frames: int | None = None,
) -> tuple[torch.Tensor, dict[tuple[int, int], float]]:
    """Stratum-exact (camera, frame) Mass Conservation bias (and Execution-Anchored ea_csmc).
    For each camera c in {0, 1} and future frame f in {0, ..., n_frames - 1}:
        rho_{c,f} = sum_{j in S_{c,f}} m_fut[j] / sum_{j in V_{c,f}} m_fut[j]
        b_raw_{c,f} = clip(log((1 + tau) / (rho_{c,f} + tau)), 0, 6)
    When ``n_exec_frames`` is set (ea_csmc), non-executed lookahead frames f >= n_exec_frames are
    execution-anchored: b_{c,f} = min(b_raw_{c,f}, b_raw_{c,0}) (whenever S_{c,0} is non-empty).
    Empty strata S_{c,f} or zero-mass strata return 0.0 gracefully.
    """
    if _sparse_core is not None:
        return _sparse_core.reweight.cf_csmc_bias(
            m_fut, kept, n_frames, height, width, tau=tau, lam=lam, n_exec_frames=n_exec_frames
        )
    m = m_fut.detach().float().reshape(-1).cpu()
    per = height * width
    vw = width // 2
    n_tok = n_frames * per
    if int(m.numel()) != n_tok:
        raise ValueError(f"cf_csmc_bias: m_fut len {int(m.numel())} != {n_tok}")
    kept_list = kept.detach().cpu().tolist() if torch.is_tensor(kept) else [int(j) for j in kept]
    tau_f = max(0.0, float(tau))
    lam_f = float(lam)
    j_all = torch.arange(n_tok, dtype=torch.long)
    fr_all = j_all // per
    cam_all = ((j_all % per) % width >= vw).long()

    strata_kept: dict[tuple[int, int], list[int]] = {}
    for j in kept_list:
        key = (int(((j % per) % width) >= vw), int(j // per))
        strata_kept.setdefault(key, []).append(j)

    b_raw: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        for f in range(n_frames):
            s_cf = strata_kept.get((c, f))
            if not s_cf:
                b_raw[(c, f)] = 0.0
                continue
            v_mask = (cam_all == c) & (fr_all == f)
            tot = float(m[v_mask].sum().item())
            if tot <= 1e-12:
                b_raw[(c, f)] = 0.0
                continue
            kept_mass = float(m[s_cf].sum().item())
            rho = max(0.0, min(1.0, kept_mass / tot))
            denom = rho + tau_f
            if denom <= 1e-12:
                dl = 6.0
            else:
                dl = max(0.0, min(6.0, math.log((1.0 + tau_f) / denom)))
            b_raw[(c, f)] = dl

    b_cf: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        has_f0 = bool(strata_kept.get((c, 0)))
        for f in range(n_frames):
            dl = b_raw[(c, f)]
            if n_exec_frames is not None and f >= n_exec_frames and has_f0 and strata_kept.get((c, f)):
                dl = min(dl, b_raw[(c, 0)])
            b_cf[(c, f)] = lam_f * dl

    out = torch.tensor(
        [b_cf[(int(((j % per) % width) >= vw), int(j // per))] for j in kept_list],
        dtype=torch.float32,
    )
    return out, b_cf


def zsig_ea_csmc_bias(
    m_fut: torch.Tensor,
    signal: torch.Tensor,
    kept: torch.Tensor | list[int],
    n_frames: int,
    height: int,
    width: int,
    tau: float = 0.02,
    lam: float = 1.0,
    n_exec_frames: int | None = None,
    power: float = 1.0,
    use_z_ratio: bool = True,
    subtract_floor: bool = False,
    ea_z_ratio: bool = False,
) -> tuple[torch.Tensor, dict[tuple[int, int], float]]:
    """Softmax-Coupled Signal-Conserving Reweighting (zsig_ea / zsig2_ea / sig_ea / ezsig2_ea / ezsig1_ea).
    Conserves motion-weighted attention output using Stage-1 token change d_j = ||x0[j] - z0[j]||_2
    and the exact softmax denominator contraction factor Z_ratio.
    When ``subtract_floor=True`` (ezsig2_ea / ezsig1_ea), subtracts per-frame isotropic denoising
    noise floor d_floor(f) = Quantile_0.25({d_j : j in F_f}) via Pythagoras max(0, d_j^2 - d_floor^2).
    When ``ea_z_ratio=True``, accounts for the execution-anchor clamp on lookahead frames in Z_ratio.
    ``m_fut`` must be per-query mean action attention mass so sum(m_fut) = m_fut_tot in [0, 1].
    """
    if _sparse_core is not None:
        return _sparse_core.reweight.zsig_ea_csmc_bias(
            m_fut, signal, kept, n_frames, height, width,
            tau=tau, lam=lam, n_exec_frames=n_exec_frames,
            power=power, use_z_ratio=use_z_ratio, subtract_floor=subtract_floor, ea_z_ratio=ea_z_ratio,
        )
    m = m_fut.detach().float().reshape(-1).cpu().clamp_min(0.0)
    d = signal.detach().float().reshape(-1).cpu().clamp_min(0.0)
    per = height * width
    vw = width // 2
    n_tok = n_frames * per
    if int(m.numel()) != n_tok:
        raise ValueError(f"zsig_ea_csmc_bias: m_fut len {int(m.numel())} != {n_tok}")
    if int(d.numel()) != n_tok:
        raise ValueError(f"zsig_ea_csmc_bias: signal len {int(d.numel())} != {n_tok}")
    kept_list = kept.detach().cpu().tolist() if torch.is_tensor(kept) else [int(j) for j in kept]
    tau_f = max(0.0, float(tau))
    lam_f = float(lam)
    pow_f = float(power)
    if pow_f == 0.0:
        w = torch.ones_like(m)
    elif subtract_floor:
        w = torch.zeros_like(d)
        for f in range(n_frames):
            d_f = d[f * per : (f + 1) * per]
            if d_f.numel() == 0:
                continue
            d_fl = float(torch.quantile(d_f, 0.25).item())
            e_ex = (d_f * d_f - d_fl * d_fl).clamp_min(0.0)
            if pow_f == 2.0:
                w[f * per : (f + 1) * per] = e_ex
            elif pow_f == 1.0:
                w[f * per : (f + 1) * per] = e_ex.sqrt()
            else:
                w[f * per : (f + 1) * per] = e_ex.sqrt().pow(pow_f)
    else:
        w = d.pow(pow_f)
    ms = m * w

    j_all = torch.arange(n_tok, dtype=torch.long)
    fr_all = j_all // per
    cam_all = ((j_all % per) % width >= vw).long()

    strata_kept: dict[tuple[int, int], list[int]] = {}
    for j in kept_list:
        key = (int(((j % per) % width) >= vw), int(j // per))
        strata_kept.setdefault(key, []).append(j)

    m_cf_dict: dict[tuple[int, int], float] = {}
    rho_mass: dict[tuple[int, int], float] = {}
    rho_sig: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        for f in range(n_frames):
            v_mask = (cam_all == c) & (fr_all == f)
            m_cf = float(m[v_mask].sum().item())
            ms_cf = float(ms[v_mask].sum().item())
            m_cf_dict[(c, f)] = m_cf
            s_cf = strata_kept.get((c, f))
            if s_cf and m_cf > 1e-12:
                rm = max(0.0, min(1.0, float(m[s_cf].sum().item()) / m_cf))
                rs = max(0.0, min(1.0, float(ms[s_cf].sum().item()) / ms_cf)) if ms_cf > 1e-12 else rm
                rho_mass[(c, f)] = rm
                rho_sig[(c, f)] = rs
            else:
                rho_mass[(c, f)] = 0.0
                rho_sig[(c, f)] = 0.0

    if use_z_ratio:
        raw_tot = sum(m_cf_dict.values())
        scale = ((1.0 - 1e-6) / raw_tot) if raw_tot > (1.0 - 1e-6) else 1.0
        m_fut_tot = min(1.0 - 1e-6, raw_tot)
        kept_ratio_sum = 0.0
        for c in (0, 1):
            has_f0 = bool(strata_kept.get((c, 0)))
            for f in range(n_frames):
                s_cf = strata_kept.get((c, f))
                m_cf = m_cf_dict[(c, f)] * scale
                if s_cf and m_cf > 1e-12:
                    rs_eff = rho_sig[(c, f)]
                    if ea_z_ratio and n_exec_frames is not None and f >= n_exec_frames and has_f0:
                        rs_eff = max(rs_eff, rho_sig[(c, 0)])
                    eff_r = min(1.0, rho_mass[(c, f)] / max(rs_eff, 1e-12))
                    kept_ratio_sum += m_cf * eff_r
        z_raw = (1.0 - m_fut_tot) / max(1e-6, 1.0 - kept_ratio_sum)
        z_ratio = max(max(1e-6, 1.0 - m_fut_tot), min(1.0, z_raw))
    else:
        z_ratio = 1.0

    b_raw: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        for f in range(n_frames):
            s_cf = strata_kept.get((c, f))
            if not s_cf or m_cf_dict[(c, f)] <= 1e-12:
                b_raw[(c, f)] = 0.0
                continue
            num = z_ratio * (1.0 + tau_f)
            den = rho_sig[(c, f)] + tau_f
            dl = max(-2.0, min(6.0, math.log(max(num, 1e-12) / max(den, 1e-12))))
            b_raw[(c, f)] = dl

    b_cf: dict[tuple[int, int], float] = {}
    for c in (0, 1):
        has_f0 = bool(strata_kept.get((c, 0)))
        for f in range(n_frames):
            dl = b_raw[(c, f)]
            if n_exec_frames is not None and f >= n_exec_frames and has_f0 and strata_kept.get((c, f)):
                dl = min(dl, b_raw[(c, 0)])
            b_cf[(c, f)] = lam_f * dl

    out = torch.tensor(
        [b_cf[(int(((j % per) % width) >= vw), int(j // per))] for j in kept_list],
        dtype=torch.float32,
    )
    return out, b_cf


def dcov_stagger_plan(h: int, w: int, counts: list[int]) -> list[list[tuple[int, int]]]:
    """Zero-anchor sequential greedy min-d_cov without replacement across frames.
    For f = 0..F-1, picks counts[f] points from pool = [p not in union_set and p not in f_set]
    (resetting union_set only when full) minimizing lexicographic:
        (frame_dcov(f_set | {p}), union_dcov(union_set | {p}), center_dist(p), r, c).
    """
    if _sparse_core is not None:
        return _sparse_core.selection.dcov_stagger_plan(h, w, counts)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    pts = [(r, c) for r in range(h) for c in range(w)]
    n_pts = len(pts)
    if n_pts == 0:
        return [[] for _ in range(n_frames)]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = {p: {q: math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts} for p in pts}
    c_dist = {p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2 for p in pts}

    def _dcov_with(cur_min_d: dict[tuple[int, int], float], p: tuple[int, int], is_empty: bool) -> float:
        if is_empty:
            return sum(dist[u][p] for u in pts) / n_pts
        return sum(min(cur_min_d[u], dist[u][p]) for u in pts) / n_pts

    plan: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]
    union_set: set[tuple[int, int]] = set()
    union_min_d: dict[tuple[int, int], float] = {u: float("inf") for u in pts}

    for f in range(n_frames):
        need = max(0, min(int(counts[f]), n_pts))
        f_set: set[tuple[int, int]] = set()
        f_min_d: dict[tuple[int, int], float] = {u: float("inf") for u in pts}
        for _ in range(need):
            if len(union_set) >= n_pts:
                union_set.clear()
                union_min_d = {u: float("inf") for u in pts}
            pool = [p for p in pts if p not in union_set and p not in f_set]
            if not pool:
                union_set.clear()
                union_min_d = {u: float("inf") for u in pts}
                pool = [p for p in pts if p not in f_set]
            f_empty = not f_set
            u_empty = not union_set
            best = min(
                pool,
                key=lambda p: (
                    round(_dcov_with(f_min_d, p, f_empty), 10),
                    round(_dcov_with(union_min_d, p, u_empty), 10),
                    round(c_dist[p], 10),
                    p[0],
                    p[1],
                ),
            )
            plan[f].append(best)
            f_set.add(best)
            union_set.add(best)
            for u in pts:
                d_ub = dist[u][best]
                if d_ub < f_min_d[u]:
                    f_min_d[u] = d_ub
                if d_ub < union_min_d[u]:
                    union_min_d[u] = d_ub
    return plan


def shift_dcov_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """Cranley-Patterson randomized dcov_stagger: one uniform toroidal shift (dr, dc) per call.
    Guarantees exact uniform marginal pi_j = counts[f] / (h * w) (zero skew on any grid)
    while preserving 100% cross-frame disjointness and low spatial coverage variance."""
    if _sparse_core is not None:
        return _sparse_core.selection.shift_dcov_plan(h, w, counts, seed, _torch=torch)
    base = dcov_stagger_plan(h, w, counts)
    if h <= 0 or w <= 0:
        return base
    g = torch.Generator(device="cpu").manual_seed((int(seed) + 4001) & 0x7FFFFFFF)
    dr = int(torch.randint(0, h, (1,), generator=g).item())
    dc = int(torch.randint(0, w, (1,), generator=g).item())
    return [[((r + dr) % h, (c + dc) % w) for (r, c) in pts_f] for pts_f in base]


def sys_zorder_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """Morton Z-order systematic sampling across frames with exact uniform marginal pi_j = counts[f] / (h * w).
    Applies a uniform cyclic shift along the 2D Morton curve; 100% cross-frame disjoint whenever sum(counts) <= h * w."""
    if _sparse_core is not None:
        return _sparse_core.selection.sys_zorder_plan(h, w, counts, seed, _torch=torch)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    n_pts = h * w
    if n_pts == 0:
        return [[] for _ in range(n_frames)]

    def _morton(r: int, c: int) -> int:
        z = 0
        for bit in range(4):
            z |= ((r >> bit) & 1) << (2 * bit + 1)
            z |= ((c >> bit) & 1) << (2 * bit)
        return z

    z_pts = sorted(((r, c) for r in range(h) for c in range(w)), key=lambda p: _morton(p[0], p[1]))
    ks = [max(0, min(int(c), n_pts)) for c in counts]
    k_tot = sum(ks)
    if k_tot == 0:
        return [[] for _ in range(n_frames)]

    g = torch.Generator(device="cpu").manual_seed((int(seed) + 5003) & 0x7FFFFFFF)
    rot = int(torch.randint(0, n_pts, (1,), generator=g).item())
    u_frac = min(float(torch.rand(1, generator=g).item()), 1.0 - 1e-9)

    if k_tot <= n_pts:
        slots = [(rot + min(n_pts - 1, int(math.floor(((u_frac + t) * n_pts) / float(k_tot))))) % n_pts for t in range(k_tot)]
        plan: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]
        assigned = [0] * n_frames
        for sl in slots:
            f_best = min(
                (f for f in range(n_frames) if assigned[f] < ks[f]),
                key=lambda f: ((assigned[f] + 0.5) / float(ks[f]), f),
            )
            plan[f_best].append(z_pts[sl])
            assigned[f_best] += 1
        return plan

    plan = []
    for f, kf in enumerate(ks):
        if kf <= 0:
            plan.append([])
            continue
        rot_f = (rot + int(round(f * float(n_pts) / float(n_frames)))) % n_pts
        plan.append([
            z_pts[(rot_f + min(n_pts - 1, int(math.floor(((u_frac + t) * n_pts) / float(kf))))) % n_pts]
            for t in range(kf)
        ])
    return plan


def _gilbert2d_order(h: int, w: int) -> list[tuple[int, int]]:
    """Generalized Hilbert curve (gilbert2d) over an arbitrary h x w grid, returned as (r, c) cells in curve order.
    A Hamiltonian path with unit (4-connected) steps on 4x4 / 5x5 / 7x7 (no Morton-Z discontinuous jumps)."""
    if _sparse_core is not None:
        return _sparse_core.selection._gilbert2d_order(h, w)
    out: list[tuple[int, int]] = []
    if h <= 0 or w <= 0:
        return out

    def _sgn(v: int) -> int:
        return (v > 0) - (v < 0)

    def _gen(x: int, y: int, ax: int, ay: int, bx: int, by: int) -> None:
        wd, ht = abs(ax + ay), abs(bx + by)
        dax, day, dbx, dby = _sgn(ax), _sgn(ay), _sgn(bx), _sgn(by)
        if ht == 1:
            for _ in range(wd):
                out.append((y, x))
                x, y = x + dax, y + day
            return
        if wd == 1:
            for _ in range(ht):
                out.append((y, x))
                x, y = x + dbx, y + dby
            return
        ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
        w2, h2 = abs(ax2 + ay2), abs(bx2 + by2)
        if 2 * wd > 3 * ht:
            if (w2 % 2) and (wd > 2):
                ax2, ay2 = ax2 + dax, ay2 + day
            _gen(x, y, ax2, ay2, bx, by)
            _gen(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
        else:
            if (h2 % 2) and (ht > 2):
                bx2, by2 = bx2 + dbx, by2 + dby
            _gen(x, y, bx2, by2, ax2, ay2)
            _gen(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
            _gen(x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby), -bx2, -by2, -(ax - ax2), -(ay - ay2))

    if w >= h:
        _gen(0, 0, w, 0, 0, h)
    else:
        _gen(0, 0, 0, h, w, 0)
    return out


def _sys_interleave(n_pts: int, ks: list[int], seed: int) -> list[list[int]]:
    """Curve-index systematic sampling shared by sys_hilbert / sys_zorder_u (same RNG stream as sys_zorder: rot, then u_frac).
    k_tot = sum(ks) equispaced slots along a length-n_pts curve, one uniform cyclic shift rot, Bresenham-interleaved over
    frames by (assigned + 0.5) / k_f; a slot already held by every eligible frame moves cyclically to the next free index.
    Gives the exact marginal pi_j = k_f / n_pts, zero within-frame duplicates and union = min(n_pts, k_tot) for ALL budgets;
    when k_tot <= n_pts it is bit-identical to sys_zorder_plan's disjoint branch."""
    n_frames = len(ks)
    plan_idx: list[list[int]] = [[] for _ in range(n_frames)]
    k_tot = sum(ks)
    if n_pts <= 0 or k_tot == 0:
        return plan_idx
    g = torch.Generator(device="cpu").manual_seed((int(seed) + 5003) & 0x7FFFFFFF)
    rot = int(torch.randint(0, n_pts, (1,), generator=g).item())
    u_frac = min(float(torch.rand(1, generator=g).item()), 1.0 - 1e-9)
    used: list[set[int]] = [set() for _ in range(n_frames)]
    for t in range(k_tot):
        sl0 = (rot + int(math.floor(((u_frac + t) * n_pts) / float(k_tot)))) % n_pts
        for off in range(n_pts):
            sl = (sl0 + off) % n_pts
            elig = [f for f in range(n_frames) if len(plan_idx[f]) < ks[f] and sl not in used[f]]
            if elig:
                f_best = min(elig, key=lambda f: ((len(plan_idx[f]) + 0.5) / float(ks[f]), f))
                plan_idx[f_best].append(sl)
                used[f_best].add(sl)
                break
    return plan_idx


def sys_hilbert_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """Systematic sampling along the generalized Hilbert curve (gilbert2d) across frames (see _sys_interleave):
    exact uniform marginal, zero within-frame duplicates, union = min(h * w, sum(counts)) for every budget."""
    if _sparse_core is not None:
        return _sparse_core.selection.sys_hilbert_plan(h, w, counts, seed, _torch=torch)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    n_pts = h * w
    if n_pts == 0:
        return [[] for _ in range(n_frames)]
    h_pts = _gilbert2d_order(h, w)
    ks = [max(0, min(int(c), n_pts)) for c in counts]
    return [[h_pts[i] for i in idx] for idx in _sys_interleave(n_pts, ks, seed)]


def sys_zorder_u_plan(h: int, w: int, counts: list[int], seed: int) -> list[list[tuple[int, int]]]:
    """sys_zorder with the k_tot > n_pts branch fixed: same Morton curve and RNG stream, single Bresenham-interleaved branch
    for ALL budgets (see _sys_interleave). Bit-identical to sys_zorder_plan whenever sum(counts) <= h * w; otherwise the
    cross-frame union is maximal (= h * w) instead of collapsing through rot_f aliasing."""
    if _sparse_core is not None:
        return _sparse_core.selection.sys_zorder_u_plan(h, w, counts, seed, _torch=torch)
    n_frames = len(counts)
    if n_frames == 0:
        return []
    n_pts = h * w
    if n_pts == 0:
        return [[] for _ in range(n_frames)]

    def _morton(r: int, c: int) -> int:
        z = 0
        for bit in range(4):
            z |= ((r >> bit) & 1) << (2 * bit + 1)
            z |= ((c >> bit) & 1) << (2 * bit)
        return z

    z_pts = sorted(((r, c) for r in range(h) for c in range(w)), key=lambda p: _morton(p[0], p[1]))
    ks = [max(0, min(int(c), n_pts)) for c in counts]
    return [[z_pts[i] for i in idx] for idx in _sys_interleave(n_pts, ks, seed)]


def strat_set(n: int, n_frames: int, gh: int, gw: int, seed: int, frames: tuple = None) -> torch.Tensor:
    """``n`` tokens stratified over the (frame, view) blocks of ``frames`` (all by default), as equal as possible (earlier blocks take
    the remainder), uniform within a block (torch generator ``seed``); sorted."""
    fr, _, _, view = geometry(n_frames, gh, gw)
    frames = tuple(range(n_frames)) if frames is None else frames
    blocks = [torch.nonzero((fr == f) & (view == v)).flatten() for f in frames for v in (0, 1)]
    per = [n // len(blocks) + (1 if i < n % len(blocks) else 0) for i in range(len(blocks))]
    g = torch.Generator().manual_seed(int(seed))
    return torch.sort(torch.cat([b[torch.randperm(len(b), generator=g)[:k]] for b, k in zip(blocks, per)])).values


def spread(zf: torch.Tensor, rows: torch.Tensor, z0: torch.Tensor, n_frames: int, gh: int, gw: int, far_lambda: float,
           k: int = 4) -> torch.Tensor:
    """Draft of every token [T, D] from the computed near-frame ``rows`` (values ``zf[rows]``): a near-frame token not computed takes
    the inverse-distance mean of the ``k`` nearest computed tokens of its view; the far frames = near + far_lambda (near - z0)."""
    fr, hh, ww, view = geometry(n_frames, gh, gw)
    per = gh * gw
    out = z0.clone()
    rows = rows.cpu()
    out[rows] = zf[rows]
    for t in range(per):
        if bool((rows == t).any()):
            continue
        src = rows[(view[rows] == view[t]) & (fr[rows] == 0)]
        if not src.numel():
            continue
        d = ((hh[src] - hh[t]).float() ** 2 + (ww[src] - ww[t]).float() ** 2).sqrt()
        o = torch.argsort(d, stable=True)[:k]
        wgt = 1.0 / d[o]
        out[t] = (wgt[:, None].to(zf.device) * zf[src[o]]).sum(dim=0) / float(wgt.sum())
    near = out[:per]
    for f in range(1, n_frames):
        out[f * per:(f + 1) * per] = near + far_lambda * (near - z0[:per])
    return out


def pixel_mask(rows: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Bool latents mask [B, F, C, H, W] of the tokens ``rows``."""
    t = torch.zeros(like.shape[1] * (like.shape[3] // PATCH) * (like.shape[4] // PATCH), like.shape[2] * PATCH * PATCH,
                    dtype=torch.bool, device=like.device)
    t[rows.to(like.device)] = True
    return untokens(t, like).bool()


class JumpState:
    """The JUMP-sparse arm across the steps of one call.

    dz-cause (2026-11-09) switches, all off by default (= generality's JN arms): ``mode: r`` (the R arm: the native dense schedule on
    steps 0 .. last-1, only the last step reads ``last``; the loop handles it, ``native``); ``anchor: dense`` (step 1 runs the native
    DiT on every block video key, the draft = every token's clean estimate x ``gain``, no spread, no extrapolation); ``extra``
    (steps that also run the DiT on ``last``, as the last step: its tokens and the action take the model's velocity, the rest stays
    on the draft); ``record_draft`` (the near frame's draft and current-frame tokens are logged)."""

    MODES, ANCHORS = ("jump", "r", "pure"), ("near", "dense")

    def __init__(self, cfg: dict, n_frames: int, gh: int, gw: int):
        self.cfg, self.n_frames, self.gh, self.gw = cfg, n_frames, gh, gw
        per = gh * gw
        self.mode, self.anchor = str(cfg.get("mode", "jump")), str(cfg.get("anchor", "near"))
        if self.mode not in self.MODES or self.anchor not in self.ANCHORS:
            raise ValueError(f"cs_jump: mode {self.mode!r} / anchor {self.anchor!r} not in {self.MODES} / {self.ANCHORS}")
        self.extra = sorted({int(x) for x in cfg.get("extra", ())})
        self.native = self.mode in ("r", "pure")
        self.warmup = int(cfg.get("warmup", 1))
        self.s1 = strat_set(int(cfg.get("s1", 40)), n_frames, gh, gw, int(cfg.get("seed", 1234)), frames=(0,))
        self.last = strat_set(int(cfg.get("last", per // 2)), n_frames, gh, gw, int(cfg.get("seed", 1234)) + 1, frames=(0,))
        # chain2-curves (2026-11-10): the last step's near-frame set and per-key bias given explicitly (the adapter builds them from
        # the call's body mask); ``record_recv``: the attention every read key receives on the last step (sink finding)
        # reweight-pure / GeoMass (2026-12-07): optional split action/video biases (last_bias_act [n], last_bias_vid [n] or [n, n])
        self._last_bias = None
        self._last_bias_act = None
        self._last_bias_vid = None
        if cfg.get("last_rows") is not None:
            rows = [int(x) for x in cfg["last_rows"]]
            if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= per:
                raise ValueError("cs_jump last_rows: distinct near-frame tokens required")
            order = sorted(range(len(rows)), key=lambda i: rows[i])
            self.last = torch.tensor([rows[i] for i in order], dtype=torch.long)
            if "last_bias_act" in cfg or "last_bias_vid" in cfg:
                ba = cfg.get("last_bias_act")
                bv = cfg.get("last_bias_vid")
                if ba is not None:
                    if len(ba) != len(rows):
                        raise ValueError("cs_jump last_bias_act length mismatch")
                    self._last_bias_act = torch.tensor([float(ba[i]) for i in order], dtype=torch.float32)
                if bv is not None:
                    bv_t = torch.as_tensor(bv, dtype=torch.float32)
                    ord_t = torch.tensor(order, dtype=torch.long)
                    if bv_t.ndim == 1 and int(bv_t.shape[0]) == len(rows):
                        self._last_bias_vid = bv_t[ord_t]
                    elif bv_t.ndim == 2 and tuple(bv_t.shape) == (len(rows), len(rows)):
                        self._last_bias_vid = bv_t[ord_t][:, ord_t]
                    else:
                        raise ValueError(f"cs_jump last_bias_vid bad shape {tuple(bv_t.shape)} for n={len(rows)}")
            else:
                bias = [float(x) for x in cfg.get("last_bias") or ()]
                if len(bias) != len(rows):
                    raise ValueError("cs_jump last_rows: distinct near-frame tokens with one last_bias each")
                self._last_bias = torch.tensor([bias[i] for i in order], dtype=torch.float32)
        self.record_recv = bool(cfg.get("record_recv", False))
        # Unified domain-agnostic dynamic selection (2026-12-07):
        # select_rule in ("change", "attn", "change_plus", "role_split", "uniform_all", "random")
        self.select_rule = cfg.get("select_rule")
        if self.select_rule is not None and self.select_rule not in ("change", "attn", "change_plus", "role_split", "uniform_all", "random"):
            raise ValueError(f"cs_jump: unknown select_rule {self.select_rule!r}")
        self.keep_ratio = float(cfg.get("keep_ratio", 0.2))
        self.reweight_lam = float(cfg.get("reweight_lam", 0.0))
        self.reweight_mode = str(cfg.get("reweight_mode", "ht"))
        if self.reweight_mode not in ("ht", "s2_w95", "s1", "geomass_ht", "eb_ht", "eb_ht_near", "mc", "csmc", "csmc10", "cf_csmc", "ea_csmc", "zsig_ea", "zsig2_ea", "sig_ea", "ezsig2_ea", "ezsig1_ea", "steer"):
            raise ValueError(f"cs_jump: unknown reweight_mode {self.reweight_mode!r}")
        self.csmc_tau = float(cfg.get("csmc_tau", 0.02))
        self.mc_cap_extra = float(cfg.get("mc_cap_extra", 1.5))
        self.steer_clamp = float(cfg.get("steer_clamp", 20.0))
        self.camera_balanced = bool(cfg.get("camera_balanced", False))
        self.near_only = bool(cfg.get("near_only", False))
        self.far_gamma = float(cfg.get("far_gamma", 0.5))
        self.wr_far_ratio = float(cfg.get("wr_far_ratio", 0.2))
        self.wr_far_min = int(cfg.get("wr_far_min", 0))
        self.wr_sampler = str(cfg.get("wr_sampler", "ucov"))
        if self.wr_sampler not in ("ucov", "min_dcov", "min_dcov_noborder", "fps", "random", "rand_stagger", "quad_rand_stagger", "dcov_stagger", "shift_dcov", "sys_zorder", "sys_zorder_u", "sys_hilbert"):
            raise ValueError(f"cs_jump: unknown wr_sampler {self.wr_sampler!r}")
        self.wr_budget_frac = float(cfg.get("wr_budget_frac", 0.5))
        self.lookahead_gamma = float(cfg.get("lookahead_gamma", 1.0))
        self.vid_reweight_lam = float(cfg.get("vid_reweight_lam", 0.0))
        self.call_seed = int(cfg.get("seed", 1234))
        self.eb_c = float(cfg.get("eb_c", 3.0))
        self.ht_denom = cfg.get("ht_denom")  # optional denominator for HT log(ht_denom / k); default n_tok
        self.nms_decay = float(cfg.get("nms_decay", 0.5))
        self.attn_alpha = float(cfg.get("attn_alpha", 0.0))
        self.reweight_target = str(cfg.get("reweight_target", "action"))
        if self.reweight_target not in ("action", "both", "both_noself"):
            raise ValueError(f"cs_jump: unknown reweight_target {self.reweight_target!r}")
        self.score_layer = int(cfg.get("score_layer", 18))
        self.per_frame = bool(cfg.get("per_frame", False))
        self.video_full_kv = bool(cfg.get("video_full_kv", False))
        self._last_bias_act_by_layer = None
        self._last_bias_act_steer = None
        self.draft = None
        self.act = None
        self.runs: list = []
        self.rec: dict = {}

    def _allocate_quotas(self, weights: list[float], total: int, min_one: bool = False) -> list[int]:
        n = len(weights)
        if total <= 0 or n == 0:
            return [0] * n
        s = sum(max(0.0, float(w)) for w in weights)
        ws = [1.0 / n] * n if s <= 1e-12 else [max(0.0, float(w)) / s for w in weights]
        if min_one and total >= n:
            take = [1] * n
            rem = total - n
            raw = [w * rem for w in ws]
            add = [int(math.floor(x)) for x in raw]
            for i in sorted(range(n), key=lambda i: (-(raw[i] - add[i]), i))[:rem - sum(add)]:
                add[i] += 1
            return [a + b for a, b in zip(take, add)]
        raw = [w * total for w in ws]
        take = [int(math.floor(x)) for x in raw]
        for i in sorted(range(n), key=lambda i: (-(raw[i] - take[i]), i))[:total - sum(take)]:
            take[i] += 1
        return take

    @staticmethod
    def _fps_grid(h: int, w: int, k: int, anchors: tuple[tuple[int, int], ...] = ()) -> list[tuple[int, int]]:
        if k <= 0:
            return []
        pts = [(r, c) for r in range(h) for c in range(w)]
        if k >= len(pts):
            return pts
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        chosen: list[tuple[int, int]] = []
        for a in anchors:
            if 0 <= a[0] < h and 0 <= a[1] < w and a not in chosen:
                chosen.append(a)
                if len(chosen) == k:
                    return chosen
        if not chosen:
            chosen.append(min(pts, key=lambda p: ((p[0] - cy) ** 2 + (p[1] - cx) ** 2, p[0], p[1])))
        chosen_set = set(chosen)
        while len(chosen) < k:
            best = max(
                (p for p in pts if p not in chosen_set),
                key=lambda p: (
                    min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in chosen),
                    -((p[0] - cy) ** 2 + (p[1] - cx) ** 2),
                    -p[0], -p[1],
                ),
            )
            chosen.append(best)
            chosen_set.add(best)
        return chosen

    @staticmethod
    def _min_dcov_grid(
        h: int,
        w: int,
        k: int,
        anchors: tuple[tuple[int, int], ...] = (),
        exclude: tuple[tuple[int, int], ...] | list[tuple[int, int]] | set[tuple[int, int]] = (),
        penalize_border: bool = True,
    ) -> list[tuple[int, int]]:
        """Deterministic greedy minimization of average 2D coverage radius d_cov(S) on an h x w grid."""
        if k <= 0:
            return []
        pts = [(r, c) for r in range(h) for c in range(w)]
        excl = set(exclude)
        avail_count = sum(1 for p in pts if p not in excl)
        k = min(int(k), avail_count)
        if k <= 0:
            return []
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        dist = {p: {q: math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts} for p in pts}
        is_border = {p: (int(p[0] == 0 or p[0] == h - 1 or p[1] == 0 or p[1] == w - 1) if penalize_border else 0) for p in pts}
        c_dist = {p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2 for p in pts}

        chosen: list[tuple[int, int]] = []
        chosen_set: set[tuple[int, int]] = set()
        for a in anchors:
            if 0 <= a[0] < h and 0 <= a[1] < w and a not in excl and a not in chosen_set:
                chosen.append(a)
                chosen_set.add(a)
                if len(chosen) == k:
                    return chosen

        if chosen:
            min_d = {u: min(dist[u][q] for q in chosen) for u in pts}
        else:
            min_d = {u: float("inf") for u in pts}

        while len(chosen) < k:
            pool = [p for p in pts if p not in chosen_set and p not in excl]
            if not pool:
                break
            if not chosen:
                best = min(
                    pool,
                    key=lambda p: (round(sum(dist[u][p] for u in pts), 10), is_border[p], c_dist[p], p[0], p[1]),
                )
            else:
                best = min(
                    pool,
                    key=lambda p: (
                        round(sum(min(min_d[u], dist[u][p]) for u in pts), 10),
                        is_border[p],
                        c_dist[p],
                        p[0],
                        p[1],
                    ),
                )
            chosen.append(best)
            chosen_set.add(best)
            for u in pts:
                d_ub = dist[u][best]
                if d_ub < min_d[u]:
                    min_d[u] = d_ub
        return chosen

    @classmethod
    def _min_dcov_1sat(cls, h: int, w: int, anchors: tuple[tuple[int, int], ...] = ()) -> int:
        pts = [(r, c) for r in range(h) for c in range(w)]
        order = cls._min_dcov_grid(h, w, len(pts), anchors=anchors)
        min_d = {u: float("inf") for u in pts}
        for idx, q in enumerate(order, 1):
            for u in pts:
                d = math.hypot(u[0] - q[0], u[1] - q[1])
                if d < min_d[u]:
                    min_d[u] = d
            if max(min_d.values()) <= 1.0 + 1e-9:
                return idx
        return len(pts)

    @staticmethod
    def _ucov_plan(
        h: int,
        w: int,
        counts: list[int],
        anchors: tuple[tuple[int, int], ...] = (),
        exclude: tuple[tuple[int, int], ...] | list[tuple[int, int]] | set[tuple[int, int]] = (),
    ) -> list[list[tuple[int, int]]]:
        """GeoMass v3 unified spatial coverage (lex_ucf): zero-hyperparameter lexicographic union-first
        min-d_cov selection on an h x w grid across len(counts) frames."""
        n_frames = len(counts)
        if n_frames == 0:
            return []
        pts = [(r, c) for r in range(h) for c in range(w)]
        n_pts = len(pts)
        excl = set(exclude)
        avail_pts = [p for p in pts if p not in excl]
        n_avail = len(avail_pts)
        if n_avail == 0:
            return [[] for _ in range(n_frames)]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        dist = {p: {q: math.hypot(p[0] - q[0], p[1] - q[1]) for q in pts} for p in pts}
        c_dist = {p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2 for p in pts}

        valid_anchors: list[tuple[int, int]] = []
        for a in anchors:
            if 0 <= a[0] < h and 0 <= a[1] < w and a not in excl and a not in valid_anchors:
                valid_anchors.append(a)

        plan: list[list[tuple[int, int]]] = [[] for _ in range(n_frames)]
        frame_sets: list[set[tuple[int, int]]] = [set() for _ in range(n_frames)]
        frame_min_d: list[dict[tuple[int, int], float]] = [{u: float("inf") for u in pts} for _ in range(n_frames)]
        union_set: set[tuple[int, int]] = set()
        union_min_d: dict[tuple[int, int], float] = {u: float("inf") for u in pts}

        def _dcov_with(cur_min_d: dict[tuple[int, int], float], p: tuple[int, int], is_empty: bool) -> float:
            if is_empty:
                return sum(dist[u][p] for u in pts) / n_pts
            return sum(min(cur_min_d[u], dist[u][p]) for u in pts) / n_pts

        anchor_idx = 0
        max_need = min(n_avail, max((int(c) for c in counts), default=0))
        for _ in range(max_need):
            for f in range(n_frames):
                if len(plan[f]) >= n_avail:
                    continue
                if len(union_set) >= n_avail:
                    union_set.clear()
                    union_min_d = {u: float("inf") for u in pts}
                if anchor_idx < len(valid_anchors) and valid_anchors[anchor_idx] not in frame_sets[f]:
                    best = valid_anchors[anchor_idx]
                    anchor_idx += 1
                else:
                    pool = [p for p in avail_pts if p not in union_set and p not in frame_sets[f]]
                    if not pool:
                        pool = [p for p in avail_pts if p not in frame_sets[f]]
                    u_empty = not union_set
                    f_empty = not frame_sets[f]
                    best = min(
                        pool,
                        key=lambda p: (
                            round(_dcov_with(union_min_d, p, u_empty), 10),
                            round(c_dist[p], 10),
                            round(_dcov_with(frame_min_d[f], p, f_empty), 10),
                            p[0],
                            p[1],
                        ),
                    )
                plan[f].append(best)
                frame_sets[f].add(best)
                union_set.add(best)
                for u in pts:
                    d_ub = dist[u][best]
                    if d_ub < frame_min_d[f][u]:
                        frame_min_d[f][u] = d_ub
                    if d_ub < union_min_d[u]:
                        union_min_d[u] = d_ub
        return [plan[f][:max(0, min(int(counts[f]), n_avail))] for f in range(n_frames)]

    @classmethod
    def _ucov_1sat(cls, h: int, w: int, anchors: tuple[tuple[int, int], ...] = ()) -> int:
        pts = [(r, c) for r in range(h) for c in range(w)]
        order = cls._ucov_plan(h, w, [len(pts)], anchors=anchors)[0]
        min_d = {u: float("inf") for u in pts}
        for idx, q in enumerate(order, 1):
            for u in pts:
                d = math.hypot(u[0] - q[0], u[1] - q[1])
                if d < min_d[u]:
                    min_d[u] = d
            if max(min_d.values()) <= 1.0 + 1e-9:
                return idx
        return len(pts)

    def set_dynamic_selection(self, scores: torch.Tensor, av_by_layer: dict | None = None,
                              av_full: dict | None = None) -> None:
        """Select top-k future tokens from ``scores`` [n_frames * gh * gw] and set HT / GeoMass v3 s2_w95 / mc / steer bias."""
        n_tok = self.n_frames * self.gh * self.gw
        per = self.gh * self.gw
        vw = self.gw // 2
        sc = scores.detach().float().reshape(-1).cpu()
        if int(sc.numel()) != n_tok:
            raise ValueError(f"set_dynamic_selection: got {int(sc.numel())} scores, expected {n_tok}")
        k = max(1, min(n_tok, int(round(n_tok * self.keep_ratio))))
        role_meta = None
        if self.select_rule == "random":
            g = torch.Generator(device="cpu").manual_seed((int(self.call_seed) + 1) & 0x7FFFFFFF)
            idx = torch.randperm(n_tok, generator=g)[:k].sort().values
        elif self.select_rule == "role_split" and self.per_frame:
            # Per-frame stratified camera-role selection across all F future frames with execution-horizon weighting.
            cam_per = self.gh * vw
            if abs(self.lookahead_gamma - 1.0) < 1e-6 or self.n_frames <= 1:
                f_base, f_rem = divmod(k, self.n_frames)
                kf_list = [f_base + (1 if f < f_rem else 0) for f in range(self.n_frames)]
            else:
                w_tot = 1.0 + max(0.0, float(self.lookahead_gamma)) * (self.n_frames - 1)
                k0 = max(1, min(per, int(round(k / w_tot))))
                k_rem = max(0, k - k0)
                fb, fr = divmod(k_rem, self.n_frames - 1)
                kf_list = [k0] + [min(per, fb + (1 if i < fr else 0)) for i in range(self.n_frames - 1)]
            idx_3rd, idx_wr = [], []
            exec_3rd, exec_wr = set(), set()
            rem_flip = 0
            stagger_pool: list[int] = []
            stagger_round = 0
            def _take_stagger(kw_need: int) -> list[tuple[int, int]]:
                nonlocal stagger_pool, stagger_round
                picked_p, picked_set = [], set()
                while len(picked_p) < kw_need:
                    if not stagger_pool:
                        g = torch.Generator(device="cpu").manual_seed((int(self.call_seed) + 1009 + stagger_round * 97) & 0x7FFFFFFF)
                        stagger_pool = torch.randperm(cam_per, generator=g).tolist()
                        stagger_round += 1
                    cand = stagger_pool.pop(0)
                    if cand not in picked_set:
                        picked_p.append(cand)
                        picked_set.add(cand)
                return [(p // vw, p % vw) for p in picked_p]

            q_cells: list[list[int]] = [[], [], [], []]
            r_cut, c_cut = self.gh // 2, vw // 2
            for rr in range(self.gh):
                for cc in range(vw):
                    qid = (0 if rr < r_cut else 2) + (0 if cc < c_cut else 1)
                    q_cells[qid].append(rr * vw + cc)
            q_pools: list[list[int]] = [[], [], [], []]
            q_rounds = [0, 0, 0, 0]
            gq0 = torch.Generator(device="cpu").manual_seed((int(self.call_seed) + 2027) & 0x7FFFFFFF)
            q_order = torch.randperm(4, generator=gq0).tolist()
            q_cursor = 0
            def _take_quad_stagger(kw_need: int) -> list[tuple[int, int]]:
                nonlocal q_cursor
                picked_p, picked_set = [], set()
                while len(picked_p) < kw_need:
                    qid = q_order[q_cursor % 4]
                    q_cursor += 1
                    cells = q_cells[qid]
                    if not cells:
                        continue
                    if not q_pools[qid]:
                        gq = torch.Generator(device="cpu").manual_seed((int(self.call_seed) + 3001 + qid * 131 + q_rounds[qid] * 97) & 0x7FFFFFFF)
                        perm_q = torch.randperm(len(cells), generator=gq).tolist()
                        q_pools[qid] = [cells[i] for i in perm_q]
                        q_rounds[qid] += 1
                    cand = q_pools[qid].pop(0)
                    if cand not in picked_set:
                        picked_p.append(cand)
                        picked_set.add(cand)
                return [(p // vw, p % vw) for p in picked_p]

            k3_list, kw_list = [], []
            for f in range(self.n_frames):
                kf = kf_list[f]
                if kf <= 0:
                    k3_list.append(0)
                    kw_list.append(0)
                    continue
                if abs(self.wr_budget_frac - 0.5) < 1e-6:
                    k3, kw = kf // 2, kf // 2
                    if kf % 2 == 1:
                        if rem_flip % 2 == 0:
                            k3 += 1
                        else:
                            kw += 1
                        rem_flip += 1
                else:
                    kw = max(0, min(kf, int(round(kf * self.wr_budget_frac))))
                    k3 = kf - kw
                k3_list.append(min(k3, cam_per))
                kw_list.append(min(kw, cam_per))

            dcov_frames = (
                dcov_stagger_plan(self.gh, vw, kw_list) if self.wr_sampler == "dcov_stagger"
                else shift_dcov_plan(self.gh, vw, kw_list, int(self.call_seed)) if self.wr_sampler == "shift_dcov"
                else sys_zorder_plan(self.gh, vw, kw_list, int(self.call_seed)) if self.wr_sampler == "sys_zorder"
                else sys_zorder_u_plan(self.gh, vw, kw_list, int(self.call_seed)) if self.wr_sampler == "sys_zorder_u"
                else sys_hilbert_plan(self.gh, vw, kw_list, int(self.call_seed)) if self.wr_sampler == "sys_hilbert"
                else None
            )

            for f in range(self.n_frames):
                k3, kw = k3_list[f], kw_list[f]
                if k3 <= 0 and kw <= 0:
                    continue
                if k3 > 0:
                    cand = [f * per + r * self.gw + c for r in range(self.gh) for c in range(vw)]
                    cand_t = torch.tensor(cand, dtype=torch.long)
                    top_l = torch.topk(sc[cand_t], k3).indices
                    ch3 = cand_t[top_l].tolist()
                    idx_3rd.extend(ch3)
                    if f == 0:
                        exec_3rd.update(ch3)
                if kw > 0:
                    if self.wr_sampler in ("dcov_stagger", "shift_dcov", "sys_zorder", "sys_zorder_u", "sys_hilbert"):
                        pts_f = dcov_frames[f]
                    elif self.wr_sampler == "quad_rand_stagger":
                        pts_f = _take_quad_stagger(kw)
                    elif self.wr_sampler == "rand_stagger":
                        pts_f = _take_stagger(kw)
                    elif self.wr_sampler == "random":
                        g = torch.Generator(device="cpu").manual_seed((int(self.call_seed) + 1009 + f) & 0x7FFFFFFF)
                        perm = torch.randperm(cam_per, generator=g)[:kw].tolist()
                        pts_f = [(p // vw, p % vw) for p in perm]
                    elif self.wr_sampler == "fps":
                        pts_f = self._fps_grid(self.gh, vw, kw, anchors=())
                    elif self.wr_sampler == "ucov":
                        pts_f = self._ucov_plan(self.gh, vw, [kw], anchors=())[0]
                    else:
                        pts_f = self._min_dcov_grid(self.gh, vw, kw, anchors=())
                    chw = [f * per + r * self.gw + (vw + c) for (r, c) in pts_f]
                    idx_wr.extend(chw)
                    if f == 0:
                        exec_wr.update(chw)
            s_3rd_exec_idx = [r * self.gw + c for r in range(self.gh) for c in range(vw)]
            s_3rd_exec = sc[torch.tensor(s_3rd_exec_idx, dtype=torch.long)]
            exec_3rd_local = [((j // self.gw) * vw + (j % self.gw)) for j in sorted(exec_3rd)]
            all_wr = set(idx_wr)
            idx = torch.tensor(sorted(set(idx_3rd + idx_wr)), dtype=torch.long)
            role_meta = {
                "wr_per": cam_per,
                "n_tips": 0,
                "n_wr_near": len(exec_wr),
                "n_wr_far": len(all_wr) - len(exec_wr),
                "n_3rd_near": len(exec_3rd),
                "n_3rd_far": len(idx_3rd) - len(exec_3rd),
                "sampled_wr": all_wr,
                "all_wr": all_wr,
                "exec_wr": exec_wr,
                "exec_3rd": exec_3rd,
                "exec_3rd_local": exec_3rd_local,
                "s_3rd_exec": s_3rd_exec,
            }
        elif self.select_rule in ("role_split", "uniform_all"):
            # GeoMass camera-role selection (50/50 camera budget by default):
            if abs(self.wr_budget_frac - 0.5) < 1e-6:
                k_3rd = (k + 1) // 2
                k_wr = k - k_3rd
            else:
                k_wr = max(0, min(k, int(round(k * self.wr_budget_frac))))
                k_3rd = k - k_wr
            cam_per = self.gh * vw
            tips = ((self.gh - 1, 1), (self.gh - 1, 2)) if vw >= 5 else ((self.gh - 1, 1),)
            ucov_anchors = ((0, 0),) + tuple(tips)
            if self.select_rule == "role_split":
                f_list = [0] if (self.near_only or self.far_gamma <= 0.0) else list(range(self.n_frames))
                cand = []
                cand_sc = []
                for f in f_list:
                    w_f = 1.0 if f == 0 else (self.far_gamma ** f)
                    for r in range(self.gh):
                        for c in range(vw):
                            j = f * per + r * self.gw + c
                            cand.append(j)
                            cand_sc.append(float(sc[j]) * w_f)
                cand_t = torch.tensor(cand, dtype=torch.long)
                top_l = torch.topk(torch.tensor(cand_sc, dtype=torch.float32), min(k_3rd, len(cand))).indices
                idx_3rd = cand_t[top_l].tolist()
                s_3rd_exec_idx = [r * self.gw + c for r in range(self.gh) for c in range(vw)]
                s_3rd_exec = sc[torch.tensor(s_3rd_exec_idx, dtype=torch.long)]
            else:
                pts_3rd = self._ucov_plan(self.gh, vw, [min(k_3rd, cam_per)], anchors=((0, 0),))[0]
                idx_3rd = [r * self.gw + c for (r, c) in pts_3rd]
                if k_3rd > cam_per and self.n_frames > 1:
                    idx_3rd += [per + r * self.gw + c for (r, c) in self._ucov_plan(self.gh, vw, [min(k_3rd - cam_per, cam_per)], anchors=((0, 0),))[0]]
                s_3rd_exec = torch.ones(cam_per, dtype=torch.float32)

            exec_3rd = {j for j in idx_3rd if j < per}
            exec_3rd_local = [((j // self.gw) * vw + (j % self.gw)) for j in sorted(exec_3rd)]

            n_wr_far_overflow = max(0, k_wr - cam_per)
            spill = 0
            if self.select_rule == "role_split" and not self.near_only and self.n_frames > 1 and self.wr_far_ratio > 0.0 and self.wr_sampler != "random":
                k_1sat = self._ucov_1sat(self.gh, vw, anchors=ucov_anchors) if self.wr_sampler == "ucov" else self._min_dcov_1sat(self.gh, vw, anchors=tips)
                spill = min(max(0, k_wr - k_1sat), int(round(self.wr_far_ratio * k_wr)))
                if spill < self.wr_far_min:
                    spill = 0
            n_wr_far = min(cam_per, max(n_wr_far_overflow, spill)) if self.n_frames > 1 else 0
            n_wr_near = k_wr - n_wr_far

            def _sample_grid(k_n: int, anc=(), excl=(), f_off: int = 0):
                if self.wr_sampler == "random":
                    g = torch.Generator(device="cpu").manual_seed((int(self.call_seed) + 1009 + f_off) & 0x7FFFFFFF)
                    ex = set(excl)
                    avail = [(r, c) for r in range(self.gh) for c in range(vw) if (r, c) not in ex]
                    perm = torch.randperm(len(avail), generator=g)[:min(k_n, len(avail))].tolist()
                    return [avail[p] for p in perm]
                if self.wr_sampler == "ucov":
                    return self._ucov_plan(self.gh, vw, [k_n], anchors=anc, exclude=excl)[0]
                if self.wr_sampler == "fps":
                    if excl:
                        ex = set(excl)
                        pts_all = [(r, c) for r in range(self.gh) for c in range(vw) if (r, c) not in ex]
                        return pts_all[:k_n]
                    return self._fps_grid(self.gh, vw, k_n, anchors=anc)
                return self._min_dcov_grid(
                    self.gh, vw, k_n, anchors=anc, exclude=excl,
                    penalize_border=(self.wr_sampler != "min_dcov_noborder"),
                )

            near_anc = ucov_anchors if self.wr_sampler == "ucov" else (() if self.wr_sampler == "random" else tips)
            pts_near = _sample_grid(n_wr_near, anc=near_anc, f_off=0)
            idx_wr_near = [r * self.gw + (vw + c) for (r, c) in pts_near]
            tip_set = set() if self.wr_sampler == "random" else {r * self.gw + (vw + c) for (r, c) in tips if (r, c) in pts_near}
            sampled_wr = {j for j in idx_wr_near if j not in tip_set}
            idx_wr_far = []
            if n_wr_far > 0 and self.n_frames > 1:
                n_disjoint = min(n_wr_far, cam_per - len(pts_near))
                pts_far = _sample_grid(n_disjoint, anc=(), excl=pts_near, f_off=1)
                if n_wr_far > len(pts_far):
                    pts_far = _sample_grid(n_wr_far, anc=tuple(pts_far), f_off=2)
                idx_wr_far = [per + r * self.gw + (vw + c) for (r, c) in pts_far]
                sampled_wr.update(idx_wr_far)
            idx_wr = idx_wr_near + idx_wr_far
            exec_wr = set(idx_wr_near)
            all_wr = set(idx_wr)
            idx = torch.tensor(sorted(set(idx_3rd + idx_wr)), dtype=torch.long)
            n_3rd_near = len(exec_3rd)
            n_3rd_far = len(idx_3rd) - n_3rd_near
            role_meta = {
                "wr_per": cam_per,
                "n_tips": len(tip_set),
                "n_wr_near": n_wr_near,
                "n_wr_far": n_wr_far,
                "n_3rd_near": n_3rd_near,
                "n_3rd_far": n_3rd_far,
                "sampled_wr": sampled_wr,
                "all_wr": all_wr,
                "exec_wr": exec_wr,
                "exec_3rd": exec_3rd,
                "exec_3rd_local": exec_3rd_local,
                "s_3rd_exec": s_3rd_exec,
            }
        elif self.select_rule == "change_plus" and av_by_layer and self.score_layer in av_by_layer:
            p_ref = av_by_layer[self.score_layer].detach().float().reshape(-1).cpu()
            comb = sc * (p_ref.clamp_min(1e-8) ** self.attn_alpha) if self.attn_alpha != 0.0 else sc.clone()
            f_weights = [float(p_ref[f * per:(f + 1) * per].sum()) for f in range(self.n_frames)]
            f_quotas = self._allocate_quotas(f_weights, k, min_one=(k >= 4))
            picked = []
            for f, kf in enumerate(f_quotas):
                if kf <= 0:
                    continue
                v_idx = [
                    [f * per + r * self.gw + c for r in range(self.gh) for c in range(v * vw, (v + 1) * vw)]
                    for v in (0, 1)
                ]
                v_weights = [float(p_ref[vi].sum()) for vi in v_idx]
                v_quotas = self._allocate_quotas(v_weights, kf, min_one=(kf >= 2))
                for vi, kv in zip(v_idx, v_quotas):
                    if kv <= 0:
                        continue
                    rem_scores = {j: float(comb[j]) for j in vi}
                    for _ in range(min(kv, len(rem_scores))):
                        best = max(rem_scores, key=lambda j: (rem_scores[j], -j))
                        picked.append(best)
                        del rem_scores[best]
                        if self.nms_decay < 1.0:
                            br, bc = (best % per) // self.gw, (best % per) % self.gw
                            for j in list(rem_scores):
                                jr, jc = (j % per) // self.gw, (j % per) % self.gw
                                if max(abs(jr - br), abs(jc - bc)) <= 1:
                                    rem_scores[j] *= self.nms_decay
            idx = torch.tensor(sorted(picked), dtype=torch.long)
        elif self.camera_balanced:
            # FastWAM DECISIONS.md exact camera-balanced selection: 50/50 agentview + wrist
            frames = [0] if self.near_only else (list(range(self.n_frames)) if self.per_frame else [None])
            f_base, f_rem = divmod(k, len(frames))
            picked = []
            for fi, f in enumerate(frames):
                kf = f_base + (1 if fi < f_rem else 0)
                if kf <= 0:
                    continue
                v_base, v_rem = divmod(kf, 2)
                for v in (0, 1):
                    kv = v_base + (1 if v < v_rem else 0)
                    if kv <= 0:
                        continue
                    f_list = [f] if f is not None else list(range(self.n_frames))
                    cand = [ff * per + r * self.gw + c for ff in f_list for r in range(self.gh) for c in range(v * vw, (v + 1) * vw)]
                    cand_t = torch.tensor(cand, dtype=torch.long)
                    top_local = torch.topk(sc[cand_t], min(kv, len(cand))).indices
                    picked.extend(cand_t[top_local].tolist())
            idx = torch.tensor(sorted(picked), dtype=torch.long)
        elif self.near_only:
            # Select top-k strictly from near frame [0..per) (executed horizon, without camera balance)
            idx = torch.topk(sc[:per], min(k, per)).indices.sort().values.cpu()
        elif self.per_frame and self.n_frames > 1:
            base, rem = divmod(k, self.n_frames)
            parts = []
            for f in range(self.n_frames):
                kf = base + (1 if f < rem else 0)
                if kf > 0:
                    local = torch.topk(sc[f * per:(f + 1) * per], kf).indices
                    parts.append(local + f * per)
            idx = torch.cat(parts).sort().values.cpu()
        else:
            idx = torch.topk(sc, k).indices.sort().values.cpu()
        self.last = idx
        self._last_bias_act_by_layer = None
        self._last_bias_act_steer = None
        if self.reweight_mode == "steer" and self.reweight_lam != 0.0 and av_full:
            # Exact FastWAM _steer_bias: b[l, h, a] = clip(lam * log(m_F / m_Fk), 0, steer_clamp)
            s_map = {}
            for l_idx, p_l in av_full.items():
                pl = p_l.detach().float().cpu()  # [H, Q_a, N_fut]
                m_f = pl.sum(dim=-1)
                m_fk = pl[..., idx].sum(dim=-1)
                raw = torch.log(m_f.clamp_min(1e-30) / m_fk.clamp_min(1e-30))
                s_map[int(l_idx)] = (self.reweight_lam * raw).clamp(min=0.0, max=self.steer_clamp)
            self._last_bias_act_steer = s_map
            self._last_bias_act = None
            self._last_bias_vid = None
        elif self.reweight_mode in ("cf_csmc", "ea_csmc") and self.reweight_lam != 0.0 and av_by_layer:
            # Stratum-exact (camera, frame) Mass Conservation (ea_csmc execution-anchors f >= 1 to f == 0)
            m_fut = torch.stack([p.detach().float().reshape(-1).cpu() for p in av_by_layer.values()]).mean(dim=0)
            b, b_cf = cf_csmc_bias(
                m_fut,
                idx,
                self.n_frames,
                self.gh,
                self.gw,
                tau=self.csmc_tau,
                lam=self.reweight_lam,
                n_exec_frames=(1 if self.reweight_mode == "ea_csmc" else None),
            )
            self.rec["cf_csmc_b"] = {f"c{c}_f{f}": round(float(v), 4) for (c, f), v in b_cf.items()}
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        elif self.reweight_mode in ("zsig_ea", "zsig2_ea", "sig_ea", "ezsig2_ea", "ezsig1_ea") and self.reweight_lam != 0.0 and av_by_layer:
            # Softmax-coupled signal-conserving reweighting (av_by_layer is per-query mean m_fut, sum in [0, 1])
            m_fut = torch.stack([p.detach().float().reshape(-1).cpu() for p in av_by_layer.values()]).mean(dim=0)
            is_ez = self.reweight_mode in ("ezsig2_ea", "ezsig1_ea")
            b, b_cf = zsig_ea_csmc_bias(
                m_fut,
                sc,
                idx,
                self.n_frames,
                self.gh,
                self.gw,
                tau=self.csmc_tau,
                lam=self.reweight_lam,
                n_exec_frames=1,
                power=(2.0 if self.reweight_mode in ("zsig2_ea", "ezsig2_ea") else 1.0),
                use_z_ratio=(self.reweight_mode != "sig_ea"),
                subtract_floor=is_ez,
                ea_z_ratio=is_ez,
            )
            self.rec["cf_csmc_b"] = {f"c{c}_f{f}": round(float(v), 4) for (c, f), v in b_cf.items()}
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        elif self.reweight_mode in ("csmc", "csmc10") and self.reweight_lam != 0.0 and av_by_layer:
            # 2-scalar Camera-Stratified Mass Conservation from step-0 mean action attention
            m_fut = torch.stack([p.detach().float().reshape(-1).cpu() for p in av_by_layer.values()]).mean(dim=0)
            tau = 0.10 if self.reweight_mode == "csmc10" else 0.02
            _, _, _, view = geometry(self.n_frames, self.gh, self.gw)
            third_m = view == 0
            wrist_m = view == 1
            idx_list = idx.tolist()
            k3_idx = [j for j in idx_list if bool(third_m[j])]
            kw_idx = [j for j in idx_list if bool(wrist_m[j])]
            rho_3 = (float(m_fut[k3_idx].sum()) / max(float(m_fut[third_m].sum()), 1e-12)) if k3_idx else 0.0
            rho_w = (float(m_fut[kw_idx].sum()) / max(float(m_fut[wrist_m].sum()), 1e-12)) if kw_idx else 0.0
            b_3 = max(0.0, min(6.0, math.log((1.0 + tau) / (max(0.0, min(1.0, rho_3)) + tau))))
            b_w = max(0.0, min(6.0, math.log((1.0 + tau) / (max(0.0, min(1.0, rho_w)) + tau))))
            b = torch.tensor(
                [self.reweight_lam * (b_w if bool(wrist_m[jj]) else b_3) for jj in idx_list],
                dtype=torch.float32,
            )
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        elif self.reweight_mode == "mc" and self.reweight_lam != 0.0 and av_by_layer:
            ht = math.log(n_tok / int(idx.numel()))
            b_map = {}
            for l_idx, p_l in av_by_layer.items():
                pl = p_l.detach().float().reshape(-1).cpu()
                zf = float(pl.sum())
                zs = float(pl[idx].sum())
                raw_b = math.log(max(zf, 1e-8) / max(zs, 1e-8))
                b_map[int(l_idx)] = max(0.0, min(self.reweight_lam * raw_b, ht + self.mc_cap_extra))
            self._last_bias_act_by_layer = b_map
            self._last_bias_act = None
            self._last_bias_vid = None
        elif self.reweight_mode in ("s2_w95", "s1") and self.reweight_lam != 0.0 and role_meta is not None:
            # GeoMass v3 Winsorized Parseval (Wiener) Energy-Ratio EB-HT (Pool (i) Executed-Only, b_far=0):
            n_exec = int(role_meta["wr_per"])
            c_eb = float(self.eb_c)
            exec_wr = role_meta["exec_wr"]
            exec_3rd = role_meta["exec_3rd"]
            exec_3rd_loc = role_meta["exec_3rd_local"]
            p_wr = min(1.0, len(exec_wr) / float(max(1, n_exec)))
            b_wr = math.log((n_exec + c_eb) / float(n_exec * p_wr + c_eb)) if p_wr < 1.0 else 0.0
            if len(exec_3rd_loc) >= n_exec:
                p_3rd = 1.0
            else:
                s_ex = role_meta["s_3rd_exec"].float().clamp_min(0.0)
                w_ex = (s_ex.clamp_max(torch.quantile(s_ex, 0.95)) ** 2) if self.reweight_mode == "s2_w95" else s_ex
                tot_w = float(w_ex.sum())
                if tot_w > 1e-12 and exec_3rd_loc:
                    p_3rd = float(w_ex[exec_3rd_loc].sum()) / tot_w
                else:
                    p_3rd = len(exec_3rd_loc) / float(max(1, n_exec))
            p_3rd = min(1.0, max(0.0, p_3rd))
            b_3rd = math.log((n_exec + c_eb) / float(n_exec * p_3rd + c_eb)) if p_3rd < 1.0 else 0.0
            b = torch.zeros((int(idx.numel()),), dtype=torch.float32)
            for ii, jj in enumerate(idx.tolist()):
                if jj in exec_wr:
                    b[ii] = self.reweight_lam * b_wr
                elif jj in exec_3rd:
                    b[ii] = self.reweight_lam * b_3rd
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        elif self.reweight_mode in ("eb_ht", "eb_ht_near") and self.reweight_lam != 0.0 and role_meta is not None:
            # GeoMass v2 Empirical-Bayes / Laplace-smoothed unified wrist HT (Action-stream only by default):
            # b_3rd = 0; all wrist tokens (incl. fingertip Voronoi centers) get log((P_w + c) / (k_w + c)).
            wr_per = int(role_meta["wr_per"])
            all_wr = role_meta["all_wr"]
            k_w = int(role_meta["n_wr_near"]) if self.reweight_mode == "eb_ht_near" else min(len(all_wr), wr_per)
            c_eb = float(self.eb_c)
            lg_w = math.log((wr_per + c_eb) / float(k_w + c_eb)) if (0 < k_w < wr_per) else 0.0
            b = torch.zeros((int(idx.numel()),), dtype=torch.float32)
            if lg_w != 0.0:
                for ii, jj in enumerate(idx.tolist()):
                    if jj in all_wr:
                        b[ii] = self.reweight_lam * lg_w
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        elif self.reweight_mode == "geomass_ht" and self.reweight_lam != 0.0 and role_meta is not None:
            # Exact §3.3.2 GeoMass analytical HT bias:
            # sampled wrist gets log(F_fut) + log(N_w_pool / n_w_sampled);
            # deterministic fingertips get log(F_fut); deterministic 3rd-person gets log(F_eff_3rd).
            lg_f = math.log(float(self.n_frames))
            n_wr_s = len(role_meta["sampled_wr"])
            n_wr_pool = max(1, role_meta["wr_per"] - role_meta["n_tips"])
            lg_w = math.log(n_wr_pool / float(max(1, n_wr_s))) if n_wr_s > 0 else 0.0
            f_eff_3rd = float(self.n_frames) / (1.0 + role_meta["n_3rd_far"] / float(max(1, role_meta["n_3rd_near"])))
            lg_3rd = math.log(max(1.0, f_eff_3rd))
            b = torch.zeros((int(idx.numel()),), dtype=torch.float32)
            for ii, jj in enumerate(idx.tolist()):
                if jj in role_meta["sampled_wr"]:
                    b[ii] = self.reweight_lam * (lg_f + lg_w)
                elif (jj % per) % self.gw >= vw:
                    b[ii] = self.reweight_lam * lg_f
                else:
                    b[ii] = self.reweight_lam * lg_3rd
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        elif self.reweight_lam != 0.0:
            denom = float(self.ht_denom) if self.ht_denom is not None else float(n_tok)
            b = torch.full((int(idx.numel()),), self.reweight_lam * math.log(max(denom, float(idx.numel())) / int(idx.numel())), dtype=torch.float32)
            self._last_bias_act = b
            if self.reweight_target == "both_noself" or self.vid_reweight_lam != 0.0:
                lv = self.vid_reweight_lam if self.vid_reweight_lam != 0.0 else 1.0
                n_k = int(b.numel())
                bv = (lv * b).unsqueeze(0).expand(n_k, n_k).clone()
                bv.fill_diagonal_(0.0)
                self._last_bias_vid = bv
            elif self.reweight_target == "both":
                self._last_bias_vid = b.clone()
            else:
                self._last_bias_vid = None
        else:
            self._last_bias_act = None
            self._last_bias_vid = None

    def bias_pair(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return (bias_act [n] | None, bias_vid [n] or [n, n] | None) for GeoMass split-stream mode."""
        ba = None if self._last_bias_act is None else self._last_bias_act.clone()
        bv = None if self._last_bias_vid is None else self._last_bias_vid.clone()
        return ba, bv

    def last_bias(self) -> torch.Tensor:
        if self._last_bias is not None:
            return self._last_bias.clone()
        n_tok = self.n_frames * self.gh * self.gw
        return torch.full((int(self.last.numel()),), math.log(n_tok / int(self.last.numel())))

    def reads_last(self, index: int, n_steps: int) -> bool:
        return index == n_steps - 1 or index in self.extra

    def select(self, index: int, n_steps: int):
        """The block video keys of the DiT on step ``index`` (None: no DiT on this step; "all": the native DiT, every key)."""
        n_tok = self.n_frames * self.gh * self.gw
        if index == 0:
            return torch.zeros(0, dtype=torch.long), None
        if index == 1:
            if self.anchor == "dense":
                return "all", None
            return self.s1, torch.full((int(self.s1.numel()),), math.log(n_tok / int(self.s1.numel())))
        if self.reads_last(index, n_steps):
            return self.last, self.last_bias()
        return None, None

    def video_flow(self, index: int, n_steps: int, sample: torch.Tensor, sigma: float, model_flow, z0: torch.Tensor) -> torch.Tensor:
        """The video velocity of step ``index`` [B, F, C, H, W] (fp32 -> sample dtype)."""
        if index == 0:
            return (sample.float() / sigma).to(sample.dtype)
        if index == 1:
            x0 = tokens(sample.float() - sigma * model_flow.float())
            z0t = tokens(z0).repeat(self.n_frames, 1) if z0.shape[1] == 1 else tokens(z0)
            g = float(self.cfg.get("gain", 1.0))
            if self.anchor == "dense":  # dz-cause D: every token's own clean estimate, no spread / extrapolation
                d = z0t + g * (x0 - z0t)
            else:
                zf = z0t.clone()
                zf[self.s1] = z0t[self.s1] + g * (x0[self.s1] - z0t[self.s1])
                d = spread(zf, self.s1, z0t, self.n_frames, self.gh, self.gw, float(self.cfg.get("far_lambda", 0.5)))
            self.draft = untokens(d, sample).to(sample.device)
            if self.cfg.get("record_draft"):
                per = self.gh * self.gw
                self.rec = {"draft_near_f16": f16_b64(d[:per]), "z0_near_f16": f16_b64(z0t[:per]), "shape": [per, int(d.shape[1])]}
        v = (sample.float() - self.draft) / sigma
        if self.reads_last(index, n_steps):
            m = pixel_mask(self.last, sample)
            v = torch.where(m, model_flow.float(), v)
        return v.to(sample.dtype)


def f16_b64(x: torch.Tensor) -> str:
    """A tensor as base64 float16 bytes (row-major), for the probe logs."""
    import base64

    return base64.b64encode(x.detach().float().cpu().half().numpy().tobytes()).decode()


def kappa(xs: torch.Tensor, y: torch.Tensor, z0: torch.Tensor, rows: torch.Tensor) -> float:
    """sum <x - z0, y - z0> / sum |y - z0|^2 over the tokens ``rows`` (token layout [T, D])."""
    dy = y[rows] - z0[rows]
    return float(((xs[rows] - z0[rows]) * dy).sum() / (dy * dy).sum().clamp_min(1e-12))


def f_curve(rec: list, z0t: torch.Tensor, n_frames: int, gh: int, gw: int) -> dict:
    """F(s) per token group from the recorded (sample, sigma, video velocity) of every step."""
    fr, _, _, view = geometry(n_frames, gh, gw)
    groups = {"all": torch.ones_like(fr, dtype=torch.bool), "near": fr == 0, "far": fr > 0, "agent": view == 0, "wrist": view == 1,
              "near_agent": (fr == 0) & (view == 0), "near_wrist": (fr == 0) & (view == 1), "far_agent": (fr > 0) & (view == 0),
              "far_wrist": (fr > 0) & (view == 1)}
    dd = [tokens(r["v"].float() - r["sig_v"] * r["fv"].float()) - z0t for r in rec]
    den = (dd[-1] ** 2).sum(dim=-1)
    out = {}
    for name, m in groups.items():
        m = m.to(den.device)
        out[name] = [round(float(((dd[s] * dd[-1]).sum(dim=-1)[m].sum()) / den[m].sum()), 6) for s in range(len(rec))]
    return out


def copy_schedulers(sched_v, sched_a):
    return copy.deepcopy(sched_v), copy.deepcopy(sched_a)
