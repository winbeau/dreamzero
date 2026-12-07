"""CPU checks for GeoMass pure spatial sparsity on DreamZero (JumpState mode='pure', split Action/Video biases & 2D noself)."""

import math
from types import SimpleNamespace

import pytest
import torch

from groot.vla.model.dreamzero.action_head.cs_generality import JumpState
from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import CausalWanSelfAttention


def test_jumpstate_pure_bias_pair_and_sorting():
    rows = [46, 5, 12, 20]
    ba = [0.69, 1.5, 0.69, 0.69]
    bv = [
        [0.0, 1.5, 0.7, 0.7],
        [0.7, 0.0, 0.7, 0.7],
        [0.7, 1.5, 0.0, 0.7],
        [0.7, 1.5, 0.7, 0.0],
    ]
    jst = JumpState({"mode": "pure", "warmup": 1, "last_rows": rows, "last_bias_act": ba, "last_bias_vid": bv}, 2, 5, 10)
    assert jst.mode == "pure" and jst.native and jst.warmup == 1
    assert jst.last.tolist() == [5, 12, 20, 46]
    act_b, vid_b = jst.bias_pair()
    assert act_b.tolist() == pytest.approx([1.5, 0.69, 0.69, 0.69])
    assert vid_b.shape == (4, 4)
    assert torch.diagonal(vid_b).abs().max().item() == 0.0
    # After sorting [46, 5, 12, 20] -> [5, 12, 20, 46], index 0 is old index 1 (token 5), column 0 is token 5
    assert float(vid_b[1, 0]) == pytest.approx(1.5)  # token 12 attending to token 5


def test_cs_attention_split_bias_matches_manual():
    """Verify _cs_attention with split bias_act [n] and 2D noself bias_vid [n, n] matches manual SDPA."""
    g = torch.Generator().manual_seed(42)
    B, H, D = 1, 4, 16
    hist, n_new, n_act = 50, 100, 33
    idx = torch.tensor([3, 12, 20, 46, 47, 35, 38], dtype=torch.long)
    n = int(idx.numel())

    q_vid = torch.randn(B, n_new, H, D, generator=g)
    q_act = torch.randn(B, n_act, H, D, generator=g)
    new_k = torch.randn(B, hist + n_new, H, D, generator=g)
    new_v = torch.randn(B, hist + n_new, H, D, generator=g)
    k_act = torch.randn(B, n_act, H, D, generator=g)
    v_act = torch.randn(B, n_act, H, D, generator=g)

    ba = torch.linspace(0.5, 2.0, n)
    bv = torch.full((n, n), 1.2)
    bv.fill_diagonal_(0.0)

    fake = SimpleNamespace(cs_select={"idx": idx, "bias_act": ba, "bias_vid": bv}, cs_layer=0)
    out = CausalWanSelfAttention._cs_attention(fake, q_vid, q_act, new_k, new_v, k_act, v_act, n_new)
    assert out.shape == (B, n_new + n_act, H, D)

    # Manual reference
    keys = torch.cat([new_k[:, :hist], new_k[:, hist + idx], k_act], dim=1)
    vals = torch.cat([new_v[:, :hist], new_v[:, hist + idx], v_act], dim=1)
    K = keys.shape[1]
    scale = 1.0 / math.sqrt(D)
    # Action rows
    la = torch.einsum("bqhd,bkhd->bhqk", q_act, keys) * scale
    la[:, :, :, hist:hist + n] += ba[None, None, None, :]
    ref_a = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(la, dim=-1), vals)
    assert torch.allclose(out[:, n_new:], ref_a, atol=1e-5, rtol=1e-5)

    # Video rows on idx
    lv = torch.einsum("bqhd,bkhd->bhqk", q_vid[:, idx], keys) * scale
    lv[:, :, :, hist:hist + n] += bv[None, None, :, :]
    ref_v_idx = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(lv, dim=-1), vals)
    assert torch.allclose(out[:, idx], ref_v_idx, atol=1e-5, rtol=1e-5)
