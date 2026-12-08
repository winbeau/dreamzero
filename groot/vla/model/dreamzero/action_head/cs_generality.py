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
        # select_rule in ("change", "attn", "change_plus", "role_split", "uniform_all")
        self.select_rule = cfg.get("select_rule")
        if self.select_rule is not None and self.select_rule not in ("change", "attn", "change_plus", "role_split", "uniform_all"):
            raise ValueError(f"cs_jump: unknown select_rule {self.select_rule!r}")
        self.keep_ratio = float(cfg.get("keep_ratio", 0.2))
        self.reweight_lam = float(cfg.get("reweight_lam", 0.0))
        self.reweight_mode = str(cfg.get("reweight_mode", "ht"))
        if self.reweight_mode not in ("ht", "geomass_ht", "eb_ht", "eb_ht_near", "mc", "steer"):
            raise ValueError(f"cs_jump: unknown reweight_mode {self.reweight_mode!r}")
        self.mc_cap_extra = float(cfg.get("mc_cap_extra", 1.5))
        self.steer_clamp = float(cfg.get("steer_clamp", 20.0))
        self.camera_balanced = bool(cfg.get("camera_balanced", False))
        self.near_only = bool(cfg.get("near_only", False))
        self.far_gamma = float(cfg.get("far_gamma", 0.25))
        self.wr_far_ratio = float(cfg.get("wr_far_ratio", 0.2))
        self.wr_far_min = int(cfg.get("wr_far_min", 2))
        self.eb_c = float(cfg.get("eb_c", 3.0))
        self.ht_denom = cfg.get("ht_denom")  # optional denominator for HT log(ht_denom / k); default n_tok
        self.nms_decay = float(cfg.get("nms_decay", 0.5))
        self.attn_alpha = float(cfg.get("attn_alpha", 0.0))
        self.reweight_target = str(cfg.get("reweight_target", "action"))
        if self.reweight_target not in ("action", "both"):
            raise ValueError(f"cs_jump: unknown reweight_target {self.reweight_target!r}")
        self.score_layer = int(cfg.get("score_layer", 18))
        self.per_frame = bool(cfg.get("per_frame", False))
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
        is_border = {p: int(p[0] == 0 or p[0] == h - 1 or p[1] == 0 or p[1] == w - 1) for p in pts}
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

    def set_dynamic_selection(self, scores: torch.Tensor, av_by_layer: dict | None = None,
                              av_full: dict | None = None) -> None:
        """Select top-k future tokens from ``scores`` [n_frames * gh * gw] and set HT / GeoMass-EB-HT / mc / steer bias."""
        n_tok = self.n_frames * self.gh * self.gw
        per = self.gh * self.gw
        vw = self.gw // 2
        sc = scores.detach().float().reshape(-1).cpu()
        if int(sc.numel()) != n_tok:
            raise ValueError(f"set_dynamic_selection: got {int(sc.numel())} scores, expected {n_tok}")
        k = max(1, min(n_tok, int(round(n_tok * self.keep_ratio))))
        role_meta = None
        if self.select_rule in ("role_split", "uniform_all"):
            # GeoMass v2 unified camera-role selection (50/50 camera budget):
            # - 3rd-person (static): execution-horizon discounted foreground change (role_split) or min_dcov_grid (uniform_all)
            # - Wrist (ego-motion): deterministic min_dcov_grid anchored at fingertips + coverage-guarded 80/20 disjoint far spill
            k_3rd = (k + 1) // 2
            k_wr = k - k_3rd
            cam_per = self.gh * vw
            tips = ((self.gh - 1, 1), (self.gh - 1, 2)) if vw >= 5 else ((self.gh - 1, 1),)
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
            else:
                pts_3rd = self._min_dcov_grid(self.gh, vw, min(k_3rd, cam_per), anchors=())
                idx_3rd = [r * self.gw + c for (r, c) in pts_3rd]
                if k_3rd > cam_per and self.n_frames > 1:
                    idx_3rd += [per + r * self.gw + c for (r, c) in self._min_dcov_grid(self.gh, vw, min(k_3rd - cam_per, cam_per), anchors=())]

            n_wr_far_overflow = max(0, k_wr - cam_per)
            spill = 0
            if self.select_rule == "role_split" and not self.near_only and self.n_frames > 1 and self.wr_far_ratio > 0.0:
                k_1sat = self._min_dcov_1sat(self.gh, vw, anchors=tips)
                spill = min(max(0, k_wr - k_1sat), int(round(self.wr_far_ratio * k_wr)))
                if spill < self.wr_far_min:
                    spill = 0
            n_wr_far = min(cam_per, max(n_wr_far_overflow, spill)) if self.n_frames > 1 else 0
            n_wr_near = k_wr - n_wr_far

            pts_near = self._min_dcov_grid(self.gh, vw, n_wr_near, anchors=tips)
            idx_wr_near = [r * self.gw + (vw + c) for (r, c) in pts_near]
            tip_set = {r * self.gw + (vw + c) for (r, c) in tips[:n_wr_near]}
            sampled_wr = {j for j in idx_wr_near if j not in tip_set}
            idx_wr_far = []
            if n_wr_far > 0 and self.n_frames > 1:
                n_disjoint = min(n_wr_far, cam_per - len(pts_near))
                pts_far = self._min_dcov_grid(self.gh, vw, n_disjoint, anchors=(), exclude=pts_near)
                if n_wr_far > len(pts_far):
                    pts_far = self._min_dcov_grid(self.gh, vw, n_wr_far, anchors=tuple(pts_far))
                idx_wr_far = [per + r * self.gw + (vw + c) for (r, c) in pts_far]
                sampled_wr.update(idx_wr_far)
            idx_wr = idx_wr_near + idx_wr_far
            all_wr = set(idx_wr)
            idx = torch.tensor(sorted(set(idx_3rd + idx_wr)), dtype=torch.long)
            n_3rd_near = sum(1 for j in idx_3rd if j < per)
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
            self._last_bias_vid = b.clone() if self.reweight_target == "both" else None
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
            self._last_bias_vid = b.clone() if self.reweight_target == "both" else None
        elif self.reweight_lam != 0.0:
            denom = float(self.ht_denom) if self.ht_denom is not None else float(n_tok)
            b = torch.full((int(idx.numel()),), self.reweight_lam * math.log(max(denom, float(idx.numel())) / int(idx.numel())), dtype=torch.float32)
            self._last_bias_act = b
            self._last_bias_vid = b.clone() if self.reweight_target == "both" else None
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
