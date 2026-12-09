"""Mathematically Closed Evolutionary Operators & Variable-N Demography for Project Chiasma (V4).

Implements all causal requirements from the pre-implementation audits:
1. Dynamic energy-regulated Beverton-Holt demography (`N_w(t) in [0, B_max]`): makes both the
   twofold demographic cost of males (`A15_E2_mate_2x`) and Haigh mutational meltdown (`A08`/`A09`)
   physically operative rather than masked by fixed-N replacement.
2. Identical `k_tour = 3` tournament selection and `max_offspring_per_parent = 6` cap across
   clonal parents and both sexual parents, logging empirical reproductive variance and `N_e`.
3. Single-parent deterministic Fiedler natural-module cut mapped via 1-to-1 functional matching `pi`
   onto Parent 2, combined with a symmetric `Bernoulli(0.5)` coin flip and pre-flip capacity guard
   so `E[|V_child|] == 0.5 * (|V_p1| + |V_p2|)` holds identically without forcing a 50:50 bisection.
4. Nearest-homolog boundary edge transfer with mean collision aggregation (zero systematic edge drop,
   zero unbounded weight blow-up).
5. Density- and weight-scale-matched `Headless-Chicken` random partner generator (`A05_E1_headless`).
6. Node-bound irreversible mutational load `d_hid` (copied on duplication, initialized to parent mean
   active load on de novo node activation) + 16 Mendelian I/O transduction loci `d_in, d_out`,
   preventing hidden back-mutation via edge/node pruning.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import ChiasmaConfig
from ..neural.topology_net import (
    GenomeBatch,
    compute_functional_signatures,
    duplicate_active_node,
)


@dataclass
class ReproductionDiagnostics:
    mean_alive_next: float
    extinct_worlds: int
    effective_ne_mean: float
    mean_delta_nodes: float
    mean_delta_edges: float
    cap_hit_fraction: float
    mean_mutations_per_child: float
    least_loaded_kmin_mean: float


def _batched_greedy_matching(sim: torch.Tensor, mask1: torch.Tensor, mask2: torch.Tensor) -> torch.Tensor:
    """Fast GPU batched 1-to-1 greedy maximum-similarity matching on `(M, H, H)`.

    Returns `p1_to_p2` of shape `(M, H)` long, containing matched index in `0..H-1` or `-1` if unmatched.
    """
    m_batch, h, _ = sim.shape
    dev = sim.device
    valid = (mask1.unsqueeze(2) > 0.5) & (mask2.unsqueeze(1) > 0.5)
    work = torch.where(valid, sim, torch.full_like(sim, -1e9))

    p1_to_p2 = torch.full((m_batch, h), -1, dtype=torch.int64, device=dev)
    max_steps = int(min(mask1.sum(dim=-1).max().item(), mask2.sum(dim=-1).max().item()))
    batch_idx = torch.arange(m_batch, device=dev)

    for _ in range(max_steps):
        flat_vals = work.view(m_batch, h * h)
        best_val, best_flat = flat_vals.max(dim=-1)
        active_pair = best_val > -1e8
        if not bool(active_pair.any().item()):
            break
        r = best_flat // h
        c = best_flat % h
        b_act = batch_idx[active_pair]
        r_act = r[active_pair]
        c_act = c[active_pair]
        p1_to_p2[b_act, r_act] = c_act
        work[b_act, r_act, :] = -1e9
        work[b_act, :, c_act] = -1e9

    return p1_to_p2


def _deterministic_fiedler_cut_p1(p1: GenomeBatch) -> torch.Tensor:
    """Computes a deterministic natural-module cut `in_C1` (`(M, H)` bool) on Parent 1's active graph.

    Uses the symmetric normalized Laplacian of internal recurrent magnitudes + shared I/O cosine
    coupling, with a `1e-5 * (u / H)` diagonal tie-breaker eliminating eigenvalue degeneracy,
    inactive nodes isolated at eigenvalue `+10.0`, and deterministic sign anchoring on the
    lowest-index active node. Exploits exact block-diagonality by restricting `eigh` to the
    active `0..k_max-1` sub-block (staying inside cuSOLVER's single-warp `N <= 32` kernel).
    """
    m_batch, h = p1.node_mask.shape
    dev = p1.device
    full_active = p1.node_mask > 0.5  # (M, H)
    act_cols = full_active.any(dim=0).nonzero(as_tuple=False).view(-1)
    if act_cols.numel() == 0:
        return torch.zeros((m_batch, h), dtype=torch.bool, device=dev)

    k_max = max(2, min(h, int(act_cols[-1].item()) + 1))
    active = full_active[:, :k_max]
    nm_sub = p1.node_mask[:, :k_max]

    w_hh_abs = (p1.w_hh[:, :k_max, :k_max] * p1.m_hh[:, :k_max, :k_max]).abs()
    w_in_eff = (p1.w_in[:, :, :k_max] * p1.m_in[:, :, :k_max]).transpose(1, 2)  # (M, k_max, D_in)
    w_out_eff = p1.w_out[:, :k_max, :] * p1.m_out[:, :k_max, :]                 # (M, k_max, D_out)

    in_aff = torch.bmm(w_in_eff, w_in_eff.transpose(1, 2)).clamp_min(0.0)
    out_aff = torch.bmm(w_out_eff, w_out_eff.transpose(1, 2)).clamp_min(0.0)

    adj = w_hh_abs + w_hh_abs.transpose(1, 2) + 0.20 * in_aff + 0.20 * out_aff
    eye = torch.eye(k_max, device=dev, dtype=torch.float32).unsqueeze(0)
    adj = adj * (1.0 - eye) * (nm_sub.unsqueeze(2) * nm_sub.unsqueeze(1))

    deg = adj.sum(dim=-1)  # (M, k_max)
    inv_sqrt_deg = torch.where(deg > 1e-7, deg.clamp_min(1e-7).rsqrt(), torch.zeros_like(deg))
    norm_adj = adj * inv_sqrt_deg.unsqueeze(2) * inv_sqrt_deg.unsqueeze(1)

    # Active nodes have L = I - D^{-1/2} A D^{-1/2} in [0, 2]; inactive nodes sit at +10.0
    tie = (torch.arange(k_max, device=dev, dtype=torch.float32) * 1e-5 / float(h)).view(1, k_max)
    diag_vals = torch.where(active, 1.0 + tie, torch.full_like(deg, 10.0))
    lap_sub = torch.diag_embed(diag_vals) - norm_adj

    # cuSOLVER runs single-warp Jacobi in ~13 ms for k_max <= 32; CPU LAPACK avoids cuSOLVER cliff for k_max > 32
    if k_max <= 32 or dev.type != "cuda":
        _, evecs = torch.linalg.eigh(lap_sub)
        psi2 = evecs[:, :, 1]
    else:
        _, evecs_cpu = torch.linalg.eigh(lap_sub.cpu())
        psi2 = evecs_cpu[:, :, 1].to(dev)

    # Deterministic sign anchor: lowest-index active node has psi2 >= 0
    first_active_idx = active.to(torch.int64).argmax(dim=-1, keepdim=True)  # (M, 1)
    anchor_val = psi2.gather(1, first_active_idx)
    sign_fix = torch.where(anchor_val >= 0.0, torch.ones_like(anchor_val), -torch.ones_like(anchor_val))
    psi2 = psi2 * sign_fix

    in_c1_sub = active & (psi2 >= 0.0)

    # Vectorized non-trivial split guarantee whenever |V1| >= 2
    n_act = active.sum(dim=-1)
    n_c1 = in_c1_sub.sum(dim=-1)
    degenerate = (n_act >= 2) & ((n_c1 == 0) | (n_c1 == n_act))
    if bool(degenerate.any().item()):
        deg_idx = degenerate.nonzero(as_tuple=False).view(-1)
        masked_psi = torch.where(active[deg_idx], psi2[deg_idx], torch.full_like(psi2[deg_idx], 1e9))
        order = torch.argsort(masked_psi, dim=-1)
        half_counts = (n_act[deg_idx] // 2).clamp_min(1).unsqueeze(1)
        ranks = torch.arange(k_max, device=dev).unsqueeze(0).expand(deg_idx.numel(), -1)
        pick_mask = ranks < half_counts
        new_sub = torch.zeros_like(active[deg_idx])
        new_sub.scatter_(1, order, pick_mask)
        in_c1_sub[deg_idx] = new_sub & active[deg_idx]

    in_c1 = torch.zeros((m_batch, h), dtype=torch.bool, device=dev)
    in_c1[:, :k_max] = in_c1_sub
    return in_c1


@torch.no_grad()
def recombine_parent_pairs(
    p1: GenomeBatch,
    p2: GenomeBatch,
    probe_seq: torch.Tensor,
    rng: torch.Generator,
    mode: str = "aligned_fiedler",  # "aligned_fiedler" | "unaligned_index" | "aligned_blend"
    crossover_prob: float = 0.80,
    precomputed_sigs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[GenomeBatch, float, float]:
    """Recombines `M` parent pairs `(p1, p2)` into `M` child genomes.

    Returns `(children, mean_delta_nodes, mean_delta_edges)` where:
      `delta_nodes = |V_child| - 0.5 * (|V_p1| + |V_p2|)`
      `delta_edges = |E_child| - 0.5 * (|E_p1| + |E_p2|)`.
    """
    assert p1.batch_size == p2.batch_size
    cfg = p1.cfg
    m_batch = p1.batch_size
    h = cfg.max_hidden
    dev = p1.device

    if mode in ("aligned_fiedler", "aligned_blend"):
        if precomputed_sigs is not None:
            sig1, sig2 = precomputed_sigs
        else:
            sig1 = compute_functional_signatures(p1, probe_seq)
            sig2 = compute_functional_signatures(p2, probe_seq)
        sim = torch.bmm(sig1, sig2.transpose(1, 2))  # (M, H, H)
        p1_to_p2 = _batched_greedy_matching(sim, p1.node_mask, p2.node_mask)
    else:
        # Unaligned baseline: direct slot-index correspondence without functional matching
        eye_sim = torch.eye(h, device=dev, dtype=torch.float32).unsqueeze(0).expand(m_batch, -1, -1)
        sim = eye_sim
        both_act = (p1.node_mask > 0.5) & (p2.node_mask > 0.5)
        slots = torch.arange(h, device=dev, dtype=torch.int64).unsqueeze(0).expand(m_batch, -1)
        p1_to_p2 = torch.where(both_act, slots, torch.full_like(slots, -1))

    # Nearest homolog fallback maps for boundary edges & unmatched node cluster assignment
    v2_mask = (p2.node_mask > 0.5).unsqueeze(1)  # (M, 1, H)
    sim_for_1to2 = torch.where(v2_mask, sim, torch.full_like(sim, -1e9))
    nearest_1to2 = sim_for_1to2.argmax(dim=-1)  # (M, H)

    v1_mask = (p1.node_mask > 0.5).unsqueeze(2)  # (M, H, 1)
    sim_for_2to1 = torch.where(v1_mask, sim, torch.full_like(sim, -1e9))
    nearest_2to1 = sim_for_2to1.argmax(dim=1)   # (M, H)

    if mode == "aligned_blend":
        # Strongest topology-compatible homologous weight averaging baseline (ChatGPT 2.3 / Claude D4)
        child = p1.clone()
        do_cx = torch.rand((m_batch,), generator=rng).to(dev) < crossover_prob
        for bi in range(m_batch):
            if not bool(do_cx[bi].item()):
                if float(torch.rand((), generator=rng).item()) < 0.5:
                    _copy_single_genome_(child, bi, p2, bi)
                continue
            p2_map = p1_to_p2[bi]
            matched_u = (p2_map >= 0).nonzero(as_tuple=False).view(-1)
            for u_t in matched_u.tolist():
                v_t = int(p2_map[u_t].item())
                child.b_hid[bi, u_t] = 0.5 * (p1.b_hid[bi, u_t] + p2.b_hid[bi, v_t])
                child.w_in[bi, :, u_t] = 0.5 * (p1.w_in[bi, :, u_t] + p2.w_in[bi, :, v_t])
                child.m_in[bi, :, u_t] = torch.maximum(p1.m_in[bi, :, u_t], p2.m_in[bi, :, v_t])
                child.w_out[bi, u_t, :] = 0.5 * (p1.w_out[bi, u_t, :] + p2.w_out[bi, v_t, :])
                child.m_out[bi, u_t, :] = torch.maximum(p1.m_out[bi, u_t, :], p2.m_out[bi, v_t, :])
                for u2_t in matched_u.tolist():
                    v2_t = int(p2_map[u2_t].item())
                    child.w_hh[bi, u_t, u2_t] = 0.5 * (p1.w_hh[bi, u_t, u2_t] + p2.w_hh[bi, v_t, v2_t])
                    child.m_hh[bi, u_t, u2_t] = max(p1.m_hh[bi, u_t, u2_t], p2.m_hh[bi, v_t, v2_t])
            child.b_out[bi] = 0.5 * (p1.b_out[bi] + p2.b_out[bi])
        _mix_mendelian_io_and_ancestry_(child, p1, p2, do_cx, rng)
        child.enforce_mask_consistency_()
        dn = float((child.active_node_counts() - 0.5 * (p1.active_node_counts() + p2.active_node_counts())).mean().item())
        de = float((child.active_edge_counts() - 0.5 * (p1.active_edge_counts() + p2.active_edge_counts())).mean().item())
        return child, dn, de

    # Cut ONLY in Parent 1 (natural Fiedler cut or contiguous index half for unaligned baseline)
    if mode == "aligned_fiedler":
        in_c1 = _deterministic_fiedler_cut_p1(p1)
    else:
        act1 = p1.node_mask > 0.5
        cumsum1 = act1.to(torch.int64).cumsum(dim=-1)
        tot1 = act1.sum(dim=-1, keepdim=True)
        in_c1 = act1 & (cumsum1 <= (tot1 // 2).clamp_min(1))

    # Map C1 / C1_bar onto Parent 2 via 1-to-1 `p1_to_p2`, assigning unmatched V2 nodes via `nearest_2to1`
    act1 = p1.node_mask > 0.5
    act2 = p2.node_mask > 0.5
    in_c1_bar = act1 & (~in_c1)

    # Move only the active `0..k_src-1` slice to CPU numpy (eliminates >85% of zero-padded PCIe DMA!)
    act_union = (act1 | act2).any(dim=0).nonzero(as_tuple=False).view(-1)
    k_src = max(2, min(h, int(act_union[-1].item()) + 1)) if act_union.numel() > 0 else 2
    k_dst = min(h, 2 * k_src)
    has_eta = bool((p1.eta_hh[:, :k_src, :k_src].abs().max() > 0).item()) or bool(
        (p2.eta_hh[:, :k_src, :k_src].abs().max() > 0).item()
    )

    sim_np = sim[:, :k_src, :k_src].cpu().numpy()
    act1_np = act1[:, :k_src].cpu().numpy()
    act2_np = act2[:, :k_src].cpu().numpy()
    c1_np = in_c1[:, :k_src].cpu().numpy()
    c1b_np = in_c1_bar[:, :k_src].cpu().numpy()
    p12_np = p1_to_p2[:, :k_src].cpu().numpy()
    n21_np = nearest_2to1[:, :k_src].cpu().numpy()

    do_cx_np = (torch.rand((m_batch,), generator=rng).numpy() < crossover_prob)
    coin_np = (torch.rand((m_batch,), generator=rng).numpy() < 0.5)

    p1_cpu = _to_numpy_dict_sliced(p1, k_src, has_eta)
    p2_cpu = _to_numpy_dict_sliced(p2, k_src, has_eta)
    ch_cpu = _empty_numpy_dict_sliced(cfg, m_batch, k_dst, has_eta)

    for bi in range(m_batch):
        if not do_cx_np[bi]:
            src = p1_cpu if coin_np[bi] else p2_cpu
            _copy_np_row_sliced(ch_cpu, bi, src, bi, k_src, has_eta)
            continue

        # Build C2 and C2_bar on Parent 2 unambiguously from Parent 1's partition
        v2_active = np.flatnonzero(act2_np[bi])
        p2_to_p1 = np.full(k_src, -1, dtype=np.int64)
        for u1 in np.flatnonzero(act1_np[bi]):
            v2 = p12_np[bi, u1]
            if 0 <= v2 < k_src:
                p2_to_p1[v2] = u1

        c2_mask = np.zeros(k_src, dtype=bool)
        c2b_mask = np.zeros(k_src, dtype=bool)
        for v2 in v2_active:
            u1_match = p2_to_p1[v2]
            ref_u1 = u1_match if u1_match >= 0 else min(k_src - 1, int(n21_np[bi, v2]))
            if c1_np[bi, ref_u1]:
                c2_mask[v2] = True
            else:
                c2b_mask[v2] = True

        c1_nodes = list(np.flatnonzero(c1_np[bi]))
        c1b_nodes = list(np.flatnonzero(c1b_np[bi]))
        c2_nodes = list(np.flatnonzero(c2_mask))
        c2b_nodes = list(np.flatnonzero(c2b_mask))

        # Pre-coin-flip symmetric capacity guard: guarantees |C1|+|C2_bar| <= H AND |C1_bar|+|C2| <= H
        # BEFORE drawing `coin_np[bi]`, preserving E[|V_child|] == 0.5 * (|V1| + |V2|) identically!
        while len(c1_nodes) + len(c2b_nodes) > h:
            if len(c1_nodes) >= len(c2b_nodes) and len(c1_nodes) > 1:
                c1b_nodes.append(c1_nodes.pop())
            elif len(c2b_nodes) > 1:
                c2_nodes.append(c2b_nodes.pop())
            else:
                break
        while len(c1b_nodes) + len(c2_nodes) > h:
            if len(c1b_nodes) >= len(c2_nodes) and len(c1b_nodes) > 1:
                c1_nodes.append(c1b_nodes.pop())
            elif len(c2_nodes) > 1:
                c2b_nodes.append(c2_nodes.pop())
            else:
                break

        if not coin_np[bi]:
            don_a, comp_a, src_a = c1_nodes, c1b_nodes, p1_cpu
            don_b, comp_b, src_b = c2b_nodes, c2_nodes, p2_cpu
        else:
            don_a, comp_a, src_a = c1b_nodes, c1_nodes, p1_cpu
            don_b, comp_b, src_b = c2_nodes, c2b_nodes, p2_cpu
        map_a_to_b_1to1 = p12_np[bi]
        map_b_to_a_1to1 = p2_to_p1

        ka = len(don_a)
        kb = len(don_b)
        ktot = ka + kb

        if ktot == 0:
            _copy_np_row_sliced(ch_cpu, bi, p1_cpu, bi, k_src, has_eta)
            continue

        # Pack donor A into slots 0..ka-1 and donor B into slots ka..ka+kb-1
        ch_cpu["node_mask"][bi, :ktot] = 1.0
        if ka > 0:
            idx_a = np.asarray(don_a, dtype=np.int64)
            ch_cpu["b_hid"][bi, :ka] = src_a["b_hid"][bi, idx_a]
            ch_cpu["d_hid"][bi, :ka] = src_a["d_hid"][bi, idx_a]
            ch_cpu["m_in"][bi, :, :ka] = src_a["m_in"][bi][:, idx_a]
            ch_cpu["w_in"][bi, :, :ka] = src_a["w_in"][bi][:, idx_a]
            ch_cpu["m_out"][bi, :ka, :] = src_a["m_out"][bi][idx_a, :]
            ch_cpu["w_out"][bi, :ka, :] = src_a["w_out"][bi][idx_a, :]
            ch_cpu["m_hh"][bi, :ka, :ka] = src_a["m_hh"][bi, idx_a][:, idx_a]
            ch_cpu["w_hh"][bi, :ka, :ka] = src_a["w_hh"][bi, idx_a][:, idx_a]
            if has_eta:
                ch_cpu["eta_in"][bi, :, :ka] = src_a["eta_in"][bi][:, idx_a]
                ch_cpu["eta_out"][bi, :ka, :] = src_a["eta_out"][bi][idx_a, :]
                ch_cpu["eta_hh"][bi, :ka, :ka] = src_a["eta_hh"][bi, idx_a][:, idx_a]

        if kb > 0:
            idx_b = np.asarray(don_b, dtype=np.int64)
            ch_cpu["b_hid"][bi, ka:ktot] = src_b["b_hid"][bi, idx_b]
            ch_cpu["d_hid"][bi, ka:ktot] = src_b["d_hid"][bi, idx_b]
            ch_cpu["m_in"][bi, :, ka:ktot] = src_b["m_in"][bi][:, idx_b]
            ch_cpu["w_in"][bi, :, ka:ktot] = src_b["w_in"][bi][:, idx_b]
            ch_cpu["m_out"][bi, ka:ktot, :] = src_b["m_out"][bi][idx_b, :]
            ch_cpu["w_out"][bi, ka:ktot, :] = src_b["w_out"][bi][idx_b, :]
            ch_cpu["m_hh"][bi, ka:ktot, ka:ktot] = src_b["m_hh"][bi, idx_b][:, idx_b]
            ch_cpu["w_hh"][bi, ka:ktot, ka:ktot] = src_b["w_hh"][bi, idx_b][:, idx_b]
            if has_eta:
                ch_cpu["eta_in"][bi, :, ka:ktot] = src_b["eta_in"][bi][:, idx_b]
                ch_cpu["eta_out"][bi, ka:ktot, :] = src_b["eta_out"][bi][idx_b, :]
                ch_cpu["eta_hh"][bi, ka:ktot, ka:ktot] = src_b["eta_hh"][bi, idx_b][:, idx_b]

        # Nearest-homolog boundary edge transfer with mean aggregation on collisions
        if ka > 0 and kb > 0:
            slot_of_b = {node_b: ka + loc_j for loc_j, node_b in enumerate(don_b)}
            slot_of_a = {node_a: loc_i for loc_i, node_a in enumerate(don_a)}

            # Directed boundary A -> B: prioritize 1-to-1 match pi(v_old) in don_b, else argmax_{v in don_b} sim
            if len(comp_a) > 0:
                don_b_arr = np.asarray(don_b, dtype=np.int64)
                target_slots_for_comp_a = []
                for v_old in comp_a:
                    m_b = int(map_a_to_b_1to1[v_old])
                    if m_b >= 0 and m_b in slot_of_b:
                        cand_b = m_b
                    else:
                        best_j = int(np.argmax(sim_np[bi, v_old, don_b_arr]))
                        cand_b = int(don_b_arr[best_j])
                    target_slots_for_comp_a.append(slot_of_b[cand_b])

                for loc_i, u_a in enumerate(don_a):
                    acc_w: dict[int, list[float]] = {}
                    acc_eta: dict[int, list[float]] = {}
                    for v_old, dst_slot in zip(comp_a, target_slots_for_comp_a):
                        if src_a["m_hh"][bi, u_a, v_old] > 0.5:
                            acc_w.setdefault(dst_slot, []).append(float(src_a["w_hh"][bi, u_a, v_old]))
                            if has_eta:
                                acc_eta.setdefault(dst_slot, []).append(float(src_a["eta_hh"][bi, u_a, v_old]))
                    for dst_slot, w_list in acc_w.items():
                        ch_cpu["m_hh"][bi, loc_i, dst_slot] = 1.0
                        ch_cpu["w_hh"][bi, loc_i, dst_slot] = w_list[0] if len(w_list) == 1 else (sum(w_list) / len(w_list))
                        if has_eta:
                            el = acc_eta[dst_slot]
                            ch_cpu["eta_hh"][bi, loc_i, dst_slot] = el[0] if len(el) == 1 else (sum(el) / len(el))

            # Directed boundary B -> A: prioritize 1-to-1 inverse pi^{-1}(u_old) in don_a, else argmax_{u in don_a} sim
            if len(comp_b) > 0:
                don_a_arr = np.asarray(don_a, dtype=np.int64)
                target_slots_for_comp_b = []
                for u_old in comp_b:
                    m_a = int(map_b_to_a_1to1[u_old])
                    if m_a >= 0 and m_a in slot_of_a:
                        cand_a = m_a
                    else:
                        best_i = int(np.argmax(sim_np[bi, don_a_arr, u_old]))
                        cand_a = int(don_a_arr[best_i])
                    target_slots_for_comp_b.append(slot_of_a[cand_a])

                for loc_j, v_b in enumerate(don_b):
                    src_slot = ka + loc_j
                    acc_w_ba: dict[int, list[float]] = {}
                    acc_eta_ba: dict[int, list[float]] = {}
                    for u_old, dst_slot in zip(comp_b, target_slots_for_comp_b):
                        if src_b["m_hh"][bi, v_b, u_old] > 0.5:
                            acc_w_ba.setdefault(dst_slot, []).append(float(src_b["w_hh"][bi, v_b, u_old]))
                            if has_eta:
                                acc_eta_ba.setdefault(dst_slot, []).append(float(src_b["eta_hh"][bi, v_b, u_old]))
                    for dst_slot, w_list in acc_w_ba.items():
                        ch_cpu["m_hh"][bi, src_slot, dst_slot] = 1.0
                        ch_cpu["w_hh"][bi, src_slot, dst_slot] = w_list[0] if len(w_list) == 1 else (sum(w_list) / len(w_list))
                        if has_eta:
                            el = acc_eta_ba[dst_slot]
                            ch_cpu["eta_hh"][bi, src_slot, dst_slot] = el[0] if len(el) == 1 else (sum(el) / len(el))

        # Discrete Mendelian motor bias inheritance
        ch_cpu["b_out"][bi] = src_a["b_out"][bi] if not coin_np[bi] else src_b["b_out"][bi]
        ch_cpu["region"][bi] = p1_cpu["region"][bi]
        ch_cpu["alive"][bi] = True

    child = _from_numpy_dict_sliced(cfg, ch_cpu, k_dst, has_eta, dev)
    do_cx_t = torch.from_numpy(do_cx_np).to(dev)
    _mix_mendelian_io_and_ancestry_(child, p1, p2, do_cx_t, rng)
    child.enforce_mask_consistency_()

    dn = float((child.active_node_counts() - 0.5 * (p1.active_node_counts() + p2.active_node_counts())).mean().item())
    de = float((child.active_edge_counts() - 0.5 * (p1.active_edge_counts() + p2.active_edge_counts())).mean().item())
    return child, dn, de


def _mix_mendelian_io_and_ancestry_(
    child: GenomeBatch,
    p1: GenomeBatch,
    p2: GenomeBatch,
    do_cx: torch.Tensor,
    rng: torch.Generator,
) -> None:
    """50:50 discrete Mendelian segregation of the 64 fixed I/O transduction subunits & ancestry barcode
    strictly on recombined offspring (`do_cx == True`); non-recombined offspring retain their single donor.
    """
    m = child.batch_size
    dev = child.device
    n_loci = int(child.d_loci.shape[1])
    cx_col = do_cx.view(m, 1)

    mask_loci = (torch.rand((m, n_loci), generator=rng) < 0.5).to(dev)
    mixed_loci = torch.where(mask_loci, p1.d_loci, p2.d_loci)
    child.d_loci = torch.where(cx_col, mixed_loci, child.d_loci)

    mask_anc = (torch.rand((m, 32), generator=rng) < 0.5).to(dev)
    mixed_anc = torch.where(mask_anc, p1.ancestry_sig, p2.ancestry_sig)
    anc = torch.where(cx_col, mixed_anc, child.ancestry_sig)
    child.ancestry_sig = anc / anc.norm(dim=-1, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def build_headless_chicken_partners(
    reference_parents: GenomeBatch, rng: torch.Generator
) -> GenomeBatch:
    """Constructs non-evolved random genomes matching exact per-organism node counts, edge counts,
    and active weight mean/std of `reference_parents` (Jones 1995 macromutation control).
    """
    ref = reference_parents
    cfg = ref.cfg
    m = ref.batch_size
    h = cfg.max_hidden
    d_in = cfg.obs_dim
    d_out = cfg.act_dim
    dev = ref.device

    def _layer_stats(w: torch.Tensor, mask: torch.Tensor, default_sd: float) -> tuple[float, float]:
        vals = w[mask > 0.5]
        if vals.numel() < 4:
            return 0.0, default_sd
        return float(vals.mean().item()), float(vals.std().clamp_min(0.05).item())

    mu_in, sd_in = _layer_stats(ref.w_in, ref.m_in, 0.45)
    mu_hh, sd_hh = _layer_stats(ref.w_hh, ref.m_hh, 0.35)
    mu_out, sd_out = _layer_stats(ref.w_out, ref.m_out, 0.45)
    mu_bh, sd_bh = _layer_stats(ref.b_hid, ref.node_mask, 0.10)

    hc = ref.clone()
    hc.node_mask.zero_()
    hc.m_in.zero_()
    hc.m_hh.zero_()
    hc.m_out.zero_()

    n_nodes_list = ref.active_node_counts().to(torch.int64).cpu().tolist()
    e_in_list = ref.m_in.sum(dim=(1, 2)).to(torch.int64).cpu().tolist()
    e_hh_list = ref.m_hh.sum(dim=(1, 2)).to(torch.int64).cpu().tolist()
    e_out_list = ref.m_out.sum(dim=(1, 2)).to(torch.int64).cpu().tolist()

    m_in_cpu = torch.zeros((m, d_in, h), dtype=torch.float32)
    m_hh_cpu = torch.zeros((m, h, h), dtype=torch.float32)
    m_out_cpu = torch.zeros((m, h, d_out), dtype=torch.float32)
    nm_cpu = torch.zeros((m, h), dtype=torch.float32)

    for bi in range(m):
        k = max(cfg.min_active_hidden, min(h, int(n_nodes_list[bi])))
        nm_cpu[bi, :k] = 1.0

        tot_in = d_in * k
        c_in = min(tot_in, max(1, int(e_in_list[bi])))
        perm_in = torch.randperm(tot_in, generator=rng)[:c_in]
        sub_in = torch.zeros((tot_in,), dtype=torch.float32)
        sub_in[perm_in] = 1.0
        m_in_cpu[bi, :, :k] = sub_in.view(d_in, k)

        tot_hh = k * k
        c_hh = min(tot_hh, int(e_hh_list[bi]))
        if c_hh > 0:
            perm_hh = torch.randperm(tot_hh, generator=rng)[:c_hh]
            sub_hh = torch.zeros((tot_hh,), dtype=torch.float32)
            sub_hh[perm_hh] = 1.0
            m_hh_cpu[bi, :k, :k] = sub_hh.view(k, k)

        tot_out = k * d_out
        c_out = min(tot_out, max(1, int(e_out_list[bi])))
        perm_out = torch.randperm(tot_out, generator=rng)[:c_out]
        sub_out = torch.zeros((tot_out,), dtype=torch.float32)
        sub_out[perm_out] = 1.0
        m_out_cpu[bi, :k, :] = sub_out.view(k, d_out)

    hc.node_mask = nm_cpu.to(dev)
    hc.m_in = m_in_cpu.to(dev)
    hc.m_hh = m_hh_cpu.to(dev)
    hc.m_out = m_out_cpu.to(dev)

    hc.w_in = (torch.randn((m, d_in, h), generator=rng) * sd_in + mu_in).to(dev)
    hc.w_hh = (torch.randn((m, h, h), generator=rng) * sd_hh + mu_hh).to(dev)
    hc.w_out = (torch.randn((m, h, d_out), generator=rng) * sd_out + mu_out).to(dev)
    hc.b_hid = (torch.randn((m, h), generator=rng) * sd_bh + mu_bh).to(dev)
    hc.b_out = (torch.randn((m, d_out), generator=rng) * 0.10).to(dev)
    hc.enforce_mask_consistency_()
    return hc


@torch.no_grad()
def mutate_offspring_batch_(
    genomes: GenomeBatch,
    rng: torch.Generator,
    ratchet_enabled: bool = False,
    hebb_enabled: bool = False,
) -> tuple[float, float]:
    """Applies identical per-offspring genetic & structural mutations across all arms.

    Returns `(mean_mutations_per_child, cap_hit_fraction)`.
    """
    cfg = genomes.cfg
    n = genomes.batch_size
    h = cfg.max_hidden
    d_in = cfg.obs_dim
    d_out = cfg.act_dim
    dev = genomes.device

    mut_counts = torch.zeros((n,), dtype=torch.float32, device=dev)

    # Deterministic device-native RNG seeded from `rng` (avoids 110+ MB/gen single-thread CPU Box-Muller + PCIe DMA!)
    dev_rng = torch.Generator(device=dev)
    dev_rng.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=rng).item()))

    # 1. Synaptic weight & bias Gaussian perturbation (per-offspring trigger)
    do_w = (torch.rand((n,), generator=rng) < cfg.weight_mut_prob_per_offspring).to(dev)
    mut_counts += do_w.to(torch.float32)
    w_mask = do_w.view(n, 1, 1).to(torch.float32)

    genomes.w_in.add_(torch.randn((n, d_in, h), generator=dev_rng, device=dev) * (cfg.weight_mut_sigma * w_mask)).clamp_(-cfg.synaptic_weight_limit, cfg.synaptic_weight_limit)
    genomes.w_hh.add_(torch.randn((n, h, h), generator=dev_rng, device=dev) * (cfg.weight_mut_sigma * w_mask)).clamp_(-cfg.synaptic_weight_limit, cfg.synaptic_weight_limit)
    genomes.w_out.add_(torch.randn((n, h, d_out), generator=dev_rng, device=dev) * (cfg.weight_mut_sigma * w_mask)).clamp_(-cfg.synaptic_weight_limit, cfg.synaptic_weight_limit)
    genomes.b_hid.add_(torch.randn((n, h), generator=dev_rng, device=dev) * (0.5 * cfg.weight_mut_sigma * do_w.view(n, 1).to(torch.float32))).clamp_(-cfg.synaptic_weight_limit, cfg.synaptic_weight_limit)
    genomes.b_out.add_(torch.randn((n, d_out), generator=dev_rng, device=dev) * (0.5 * cfg.weight_mut_sigma * do_w.view(n, 1).to(torch.float32))).clamp_(-cfg.synaptic_weight_limit, cfg.synaptic_weight_limit)

    if hebb_enabled:
        eta_sig = 0.15 * cfg.hebb_eta_max
        genomes.eta_in.add_(torch.randn((n, d_in, h), generator=dev_rng, device=dev) * (eta_sig * w_mask)).clamp_(-cfg.hebb_eta_max, cfg.hebb_eta_max)
        genomes.eta_hh.add_(torch.randn((n, h, h), generator=dev_rng, device=dev) * (eta_sig * w_mask)).clamp_(-cfg.hebb_eta_max, cfg.hebb_eta_max)
        genomes.eta_out.add_(torch.randn((n, h, d_out), generator=dev_rng, device=dev) * (eta_sig * w_mask)).clamp_(-cfg.hebb_eta_max, cfg.hebb_eta_max)

    # 2. Neutral ancestry barcode drift (enables multi-generational kinship estimation)
    anc_drift = torch.randn((n, 32), generator=dev_rng, device=dev) * 0.05
    genomes.ancestry_sig = (genomes.ancestry_sig + anc_drift)
    genomes.ancestry_sig.div_(genomes.ancestry_sig.norm(dim=-1, keepdim=True).clamp_min(1e-6))

    # 3-5. Execute sparse structural mutations on a single bulk CPU copy of affected rows
    # (eliminates ~8,000 per-scalar PCIe `.nonzero()`/`.item()` synchronization stalls per generation!)
    do_add = torch.rand((n,), generator=rng) < cfg.add_edge_prob
    do_prn = torch.rand((n,), generator=rng) < cfg.prune_edge_prob
    do_dup = torch.rand((n,), generator=rng) < cfg.dup_node_prob
    do_dea = torch.rand((n,), generator=rng) < cfg.deactivate_node_prob

    cap_hits = 0
    dup_attempts = 0
    any_struct = do_add | do_prn | do_dup | do_dea

    if bool(any_struct.any().item()):
        s_idx_cpu = any_struct.nonzero(as_tuple=False).view(-1)
        s_idx_dev = s_idx_cpu.to(dev)
        m_sub = int(s_idx_cpu.numel())
        g_to_loc = torch.full((n,), -1, dtype=torch.int64)
        g_to_loc[s_idx_cpu] = torch.arange(m_sub, dtype=torch.int64)

        sub_cpu = GenomeBatch(
            cfg=cfg,
            node_mask=genomes.node_mask[s_idx_dev].cpu(),
            m_in=genomes.m_in[s_idx_dev].cpu(),
            m_hh=genomes.m_hh[s_idx_dev].cpu(),
            m_out=genomes.m_out[s_idx_dev].cpu(),
            w_in=genomes.w_in[s_idx_dev].cpu(),
            w_hh=genomes.w_hh[s_idx_dev].cpu(),
            w_out=genomes.w_out[s_idx_dev].cpu(),
            b_hid=genomes.b_hid[s_idx_dev].cpu(),
            b_out=genomes.b_out[s_idx_dev].cpu(),
            eta_in=genomes.eta_in[s_idx_dev].cpu(),
            eta_hh=genomes.eta_hh[s_idx_dev].cpu(),
            eta_out=genomes.eta_out[s_idx_dev].cpu(),
            d_hid=genomes.d_hid[s_idx_dev].cpu(),
            d_loci=genomes.d_loci[s_idx_dev].cpu(),
            alive=genomes.alive[s_idx_dev].cpu(),
            sex=genomes.sex[s_idx_dev].cpu(),
            region=genomes.region[s_idx_dev].cpu(),
            ancestry_sig=genomes.ancestry_sig[s_idx_dev].cpu(),
        )
        mut_inc_cpu = torch.zeros((n,), dtype=torch.float32)

        for orig_i in do_add.nonzero(as_tuple=False).view(-1).tolist():
            i = int(g_to_loc[orig_i].item())
            act_u = (sub_cpu.node_mask[i] > 0.5).nonzero(as_tuple=False).view(-1)
            if act_u.numel() == 0:
                continue
            branch = int(torch.randint(0, 3, (1,), generator=rng).item())
            u_pick = int(act_u[int(torch.randint(0, act_u.numel(), (1,), generator=rng).item())].item())
            if branch == 0:
                x_pick = int(torch.randint(0, d_in, (1,), generator=rng).item())
                if float(sub_cpu.m_in[i, x_pick, u_pick].item()) < 0.5:
                    sub_cpu.m_in[i, x_pick, u_pick] = 1.0
                    sub_cpu.w_in[i, x_pick, u_pick] = float(torch.randn((), generator=rng).item()) * 0.20
                    mut_inc_cpu[orig_i] += 1.0
            elif branch == 1:
                v_pick = int(act_u[int(torch.randint(0, act_u.numel(), (1,), generator=rng).item())].item())
                if float(sub_cpu.m_hh[i, u_pick, v_pick].item()) < 0.5:
                    sub_cpu.m_hh[i, u_pick, v_pick] = 1.0
                    sub_cpu.w_hh[i, u_pick, v_pick] = float(torch.randn((), generator=rng).item()) * 0.20
                    mut_inc_cpu[orig_i] += 1.0
            else:
                c_pick = int(torch.randint(0, d_out, (1,), generator=rng).item())
                if float(sub_cpu.m_out[i, u_pick, c_pick].item()) < 0.5:
                    sub_cpu.m_out[i, u_pick, c_pick] = 1.0
                    sub_cpu.w_out[i, u_pick, c_pick] = float(torch.randn((), generator=rng).item()) * 0.20
                    mut_inc_cpu[orig_i] += 1.0

        for orig_i in do_prn.nonzero(as_tuple=False).view(-1).tolist():
            i = int(g_to_loc[orig_i].item())
            branch = int(torch.randint(0, 3, (1,), generator=rng).item())
            mat = sub_cpu.m_in[i] if branch == 0 else (sub_cpu.m_hh[i] if branch == 1 else sub_cpu.m_out[i])
            ones = (mat > 0.5).nonzero(as_tuple=False)
            if ones.shape[0] > 2:
                pick = ones[int(torch.randint(0, ones.shape[0], (1,), generator=rng).item())]
                mat[int(pick[0].item()), int(pick[1].item())] = 0.0
                mut_inc_cpu[orig_i] += 1.0

        for orig_i in do_dup.nonzero(as_tuple=False).view(-1).tolist():
            i = int(g_to_loc[orig_i].item())
            act_u = (sub_cpu.node_mask[i] > 0.5).nonzero(as_tuple=False).view(-1)
            if act_u.numel() == 0:
                continue
            dup_attempts += 1
            src_u = int(act_u[int(torch.randint(0, act_u.numel(), (1,), generator=rng).item())].item())
            dst_u = duplicate_active_node(sub_cpu, i, src_u)
            if dst_u < 0:
                cap_hits += 1
            else:
                mut_inc_cpu[orig_i] += 1.0

        for orig_i in do_dea.nonzero(as_tuple=False).view(-1).tolist():
            i = int(g_to_loc[orig_i].item())
            act_u = (sub_cpu.node_mask[i] > 0.5).nonzero(as_tuple=False).view(-1)
            if act_u.numel() > cfg.min_active_hidden:
                drop_u = int(act_u[int(torch.randint(0, act_u.numel(), (1,), generator=rng).item())].item())
                sub_cpu.node_mask[i, drop_u] = 0.0
                mut_inc_cpu[orig_i] += 1.0

        _scatter_genomes_(genomes, s_idx_dev, _gather_to_device(sub_cpu, dev))
        mut_counts += mut_inc_cpu.to(dev)

    genomes.enforce_mask_consistency_()

    # 6. Haigh irreversible mutational load: Poisson(U) hits across the 64 permanently active
    # Mendelian I/O transduction subunits (zero hidden back-mutation via edge/node pruning!).
    if ratchet_enabled and cfg.ratchet_u_per_offspring > 0.0:
        n_loci = int(genomes.d_loci.shape[1])
        lam = torch.full((n,), cfg.ratchet_u_per_offspring, dtype=torch.float32)
        n_hits = torch.poisson(lam, generator=rng).to(torch.int64)
        hit_rows = (n_hits > 0).nonzero(as_tuple=False).view(-1)
        if hit_rows.numel() > 0:
            d_loci_cpu = genomes.d_loci.cpu()
            mut_rat_cpu = torch.zeros((n,), dtype=torch.float32)
            for i in hit_rows.tolist():
                hits = int(n_hits[i].item())
                locs = torch.randint(0, n_loci, (hits,), generator=rng)
                d_loci_cpu[i].scatter_add_(0, locs, torch.ones((hits,), dtype=torch.int32))
                mut_rat_cpu[i] = float(hits)
            genomes.d_loci = d_loci_cpu.to(dev)
            mut_counts += mut_rat_cpu.to(dev)

    cap_frac = float(cap_hits) / float(max(1, dup_attempts))
    return float(mut_counts.mean().item()), cap_frac


@torch.no_grad()
def reproduce_worlds_generation(
    genomes: GenomeBatch,
    end_energies: torch.Tensor,      # (W, B) float32 net energy at generation end
    behav_profiles: torch.Tensor,    # (W, B, 4) float32 observable spatial/activity summary
    num_worlds: int,
    arm_name: str,
    probe_seq: torch.Tensor,
    rng: torch.Generator,
) -> tuple[GenomeBatch, ReproductionDiagnostics]:
    """Executes dynamic variable-N Beverton-Holt demography, local migration, parent selection,
    crossover/cloning, and mutation across all `W` worlds for one generation.
    """
    cfg = genomes.cfg
    b_max = cfg.max_pop_per_world
    dev = genomes.device

    is_e2 = "_E2_" in arm_name
    is_ratchet = "_rat_" in arm_name
    is_hebb = "_hebb_" in arm_name
    is_clonal = arm_name.endswith("_clonal")
    is_headless = arm_name.endswith("_headless")
    is_unaligned = arm_name.endswith("_unaligned")
    is_blend = arm_name.endswith("_blend")
    is_anisogamous = any(tag in arm_name for tag in ("_aniso_", "_mate_"))
    is_mate_choice = "_mate_" in arm_name
    is_mate_nosex = arm_name.endswith("_mate_nosex")
    is_2x_male_cost = arm_name.endswith("_mate_2x")

    n_regions = cfg.num_regions if is_e2 else 1
    k_reg_cap = b_max // n_regions

    alive_wb = genomes.alive.view(num_worlds, b_max).cpu().numpy()
    energy_wb = end_energies.view(num_worlds, b_max).cpu().numpy()
    sex_wb = genomes.sex.view(num_worlds, b_max).cpu().numpy()
    reg_wb = genomes.region.view(num_worlds, b_max).cpu().numpy().copy()
    anc_wb = genomes.ancestry_sig.view(num_worlds, b_max, 32).cpu().numpy()
    beh_wb = behav_profiles.view(num_worlds, b_max, -1).cpu().numpy()

    np_rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,), generator=rng).item()))

    # 1. Pre-mating regional migration in E2 (identical rate `m` for clonal and sexual -> equal gene flow!)
    if is_e2 and cfg.migration_rate > 0.0:
        mig_draw = np_rng.random((num_worlds, b_max))
        shift = np_rng.choice([-1, 1], size=(num_worlds, b_max))
        moved = alive_wb & (mig_draw < cfg.migration_rate)
        reg_wb[moved] = (reg_wb[moved] + shift[moved]) % n_regions

    p1_global_indices: list[int] = []
    p2_global_indices: list[int] = []
    child_slot_targets: list[tuple[int, int, int]] = []  # (world_w, slot_s, region_r)
    ne_list: list[float] = []
    alive_next_counts = np.zeros(num_worlds, dtype=np.int64)

    for w in range(num_worlds):
        next_slot = 0
        parent_contrib_counts = np.zeros(b_max, dtype=np.int64)

        for r in range(n_regions):
            if is_e2:
                elig = np.flatnonzero(alive_wb[w] & (reg_wb[w] == r) & (energy_wb[w] >= cfg.repro_energy_threshold))
            else:
                elig = np.flatnonzero(alive_wb[w] & (energy_wb[w] >= cfg.repro_energy_threshold))

            if elig.size == 0 or next_slot >= b_max:
                continue

            # Dynamic Beverton-Holt energy-regulated offspring count `N_next(r) in [0, k_reg_cap]`
            surplus = np.maximum(0.0, energy_wb[w, elig] - cfg.repro_energy_threshold)
            mean_surplus_factor = float(np.mean(np.minimum(2.0, 0.55 + 1.35 * surplus)))

            if is_anisogamous:
                females = elig[sex_wb[w, elig] == 0]
                males = elig[sex_wb[w, elig] == 1]
                if females.size == 0 or males.size == 0:
                    continue
                if is_2x_male_cost:
                    # REAL twofold demographic cost of males: ONLY females bear young at single-bearer f0!
                    raw_births = females.size * cfg.base_fecundity_f0 * mean_surplus_factor
                else:
                    # 1x demographic parity: each female bears 2x clutch (= elig.size * f0 at 50:50 sex ratio)
                    raw_births = (2.0 * females.size) * cfg.base_fecundity_f0 * mean_surplus_factor
            else:
                if not is_clonal and elig.size < 2:
                    continue
                raw_births = elig.size * cfg.base_fecundity_f0 * mean_surplus_factor

            # Beverton-Holt saturating regulation: approaches k_reg_cap smoothly when healthy, collapses when low!
            expected_n = (raw_births * k_reg_cap) / (k_reg_cap + max(1e-6, raw_births - 0.35 * k_reg_cap))
            n_births_r = int(min(k_reg_cap, b_max - next_slot, np_rng.poisson(max(0.0, expected_n))))
            if n_births_r <= 0:
                continue

            # Identical per-individual reproductive cap across clonal and sexual arms
            max_cap = cfg.max_offspring_per_parent

            for _ in range(n_births_r):
                if is_anisogamous:
                    avail_f = females[parent_contrib_counts[females] < max_cap]
                    avail_m = males[parent_contrib_counts[males] < max_cap]
                    if avail_f.size == 0:
                        avail_f = females
                    if avail_m.size == 0:
                        avail_m = males

                    p1_loc = _tournament_pick(avail_f, energy_wb[w], cfg.tournament_k, np_rng)
                    if is_mate_choice:
                        p2_loc = _observable_mate_choice(
                            p1_loc, avail_m, energy_wb[w], anc_wb[w], beh_wb[w], cfg.tournament_k, np_rng
                        )
                    else:
                        p2_loc = _tournament_pick(avail_m, energy_wb[w], cfg.tournament_k, np_rng)

                    if is_mate_nosex:
                        # 50% pure maternal clone / 50% pure paternal clone (matches exact parental gene pool!)
                        chosen = p1_loc if np_rng.random() < 0.5 else p2_loc
                        p1_loc = chosen
                        p2_loc = chosen
                        parent_contrib_counts[chosen] += 1
                    else:
                        parent_contrib_counts[p1_loc] += 1
                        parent_contrib_counts[p2_loc] += 1
                else:
                    avail = elig[parent_contrib_counts[elig] < max_cap]
                    if avail.size < (1 if is_clonal else 2):
                        avail = elig
                    p1_loc = _tournament_pick(avail, energy_wb[w], cfg.tournament_k, np_rng)
                    if is_clonal or avail.size < 2:
                        p2_loc = p1_loc
                        parent_contrib_counts[p1_loc] += 1
                    else:
                        avail2 = avail[avail != p1_loc]
                        p2_loc = _tournament_pick(avail2, energy_wb[w], cfg.tournament_k, np_rng)
                        parent_contrib_counts[p1_loc] += 1
                        parent_contrib_counts[p2_loc] += 1

                base_off = w * b_max
                p1_global_indices.append(base_off + int(p1_loc))
                p2_global_indices.append(base_off + int(p2_loc))
                # In panmictic E0/E1 (`not is_e2`), disperse offspring evenly across the 4 uniform
                # habitat cells so local spatial crowding density (32/cell) matches E2 identically!
                assigned_cell = r if is_e2 else (next_slot % cfg.num_regions)
                child_slot_targets.append((w, next_slot, assigned_cell))
                next_slot += 1

        alive_next_counts[w] = next_slot
        if next_slot > 0:
            k_vec = parent_contrib_counts[alive_wb[w]]
            n_par = max(1, k_vec.size)
            k_bar = float(np.mean(k_vec))
            v_k = float(np.var(k_vec, ddof=1)) if n_par > 1 else 0.0
            denom = max(1e-6, k_bar + (v_k / max(1e-6, k_bar)) - 1.0)
            ne_w = float((n_par * k_bar) / denom)
            ne_list.append(min(float(b_max * 2), max(0.0, ne_w)))
        else:
            ne_list.append(0.0)

    # Assemble next generation GenomeBatch (dead/unfilled slots masked with alive=False)
    next_gen = genomes.clone()
    next_gen.alive.zero_()

    total_births = len(child_slot_targets)
    if total_births == 0:
        diag = ReproductionDiagnostics(
            mean_alive_next=0.0,
            extinct_worlds=num_worlds,
            effective_ne_mean=0.0,
            mean_delta_nodes=0.0,
            mean_delta_edges=0.0,
            cap_hit_fraction=0.0,
            mean_mutations_per_child=0.0,
            least_loaded_kmin_mean=0.0,
        )
        return next_gen, diag

    idx1_t = torch.tensor(p1_global_indices, dtype=torch.int64, device=dev)
    idx2_t = torch.tensor(p2_global_indices, dtype=torch.int64, device=dev)
    p1_sub = _gather_genomes(genomes, idx1_t)
    p2_sub = _gather_genomes(genomes, idx2_t)

    if is_clonal or is_mate_nosex:
        children_sub = p1_sub
        dn, de = 0.0, 0.0
    elif is_headless:
        hc_partners = build_headless_chicken_partners(p2_sub, rng)
        children_sub, dn, de = recombine_parent_pairs(
            p1_sub, hc_partners, probe_seq, rng, mode="aligned_fiedler", crossover_prob=cfg.crossover_prob
        )
    elif is_unaligned:
        children_sub, dn, de = recombine_parent_pairs(
            p1_sub, p2_sub, probe_seq, rng, mode="unaligned_index", crossover_prob=cfg.crossover_prob
        )
    elif is_blend:
        all_sigs = compute_functional_signatures(genomes, probe_seq)
        children_sub, dn, de = recombine_parent_pairs(
            p1_sub,
            p2_sub,
            probe_seq,
            rng,
            mode="aligned_blend",
            crossover_prob=cfg.crossover_prob,
            precomputed_sigs=(all_sigs[idx1_t], all_sigs[idx2_t]),
        )
    else:
        all_sigs = compute_functional_signatures(genomes, probe_seq)
        children_sub, dn, de = recombine_parent_pairs(
            p1_sub,
            p2_sub,
            probe_seq,
            rng,
            mode="aligned_fiedler",
            crossover_prob=cfg.crossover_prob,
            precomputed_sigs=(all_sigs[idx1_t], all_sigs[idx2_t]),
        )

    # Assign 50:50 Mendelian sex in anisogamous arms & target region
    if is_anisogamous:
        children_sub.sex = (torch.rand((total_births,), generator=rng) < 0.5).to(torch.int8).to(dev)
    else:
        children_sub.sex = torch.full((total_births,), -1, dtype=torch.int8, device=dev)

    reg_targets = torch.tensor([t[2] for t in child_slot_targets], dtype=torch.int64, device=dev)
    children_sub.region = reg_targets
    children_sub.alive = torch.ones((total_births,), dtype=torch.bool, device=dev)

    mean_muts, cap_frac = mutate_offspring_batch_(
        children_sub, rng, ratchet_enabled=is_ratchet, hebb_enabled=is_hebb
    )

    dst_global = torch.tensor([w * b_max + s for (w, s, _) in child_slot_targets], dtype=torch.int64, device=dev)
    _scatter_genomes_(next_gen, dst_global, children_sub)

    # Compute least-loaded active class k_min across living worlds
    loads_wb = next_gen.active_ratchet_load().view(num_worlds, b_max).cpu().numpy()
    alive_next_wb = next_gen.alive.view(num_worlds, b_max).cpu().numpy()
    kmins = [float(loads_wb[w, alive_next_wb[w]].min()) for w in range(num_worlds) if alive_next_wb[w].any()]
    kmin_mean = float(np.mean(kmins)) if kmins else 0.0

    diag = ReproductionDiagnostics(
        mean_alive_next=float(np.mean(alive_next_counts)),
        extinct_worlds=int(np.sum(alive_next_counts == 0)),
        effective_ne_mean=float(np.mean(ne_list)),
        mean_delta_nodes=dn,
        mean_delta_edges=de,
        cap_hit_fraction=cap_frac,
        mean_mutations_per_child=mean_muts,
        least_loaded_kmin_mean=kmin_mean,
    )
    return next_gen, diag


def _tournament_pick(
    candidates: np.ndarray, energies: np.ndarray, k_tour: int, np_rng: np.random.Generator
) -> int:
    n_c = int(candidates.size)
    if n_c == 1:
        return int(candidates[0])
    picks = candidates[np_rng.integers(0, n_c, size=min(k_tour, n_c))]
    return int(picks[int(np.argmax(energies[picks]))])


def _observable_mate_choice(
    female_idx: int,
    avail_males: np.ndarray,
    energies: np.ndarray,
    anc_mat: np.ndarray,
    beh_mat: np.ndarray,
    k_tour: int,
    np_rng: np.random.Generator,
) -> int:
    """Observable-only mate choice (zero hidden task-score oracle!):
    Combines male observable energy, continuous multi-generational kinship avoidance
    `1 - cos(anc_f, anc_m)`, and observable behavioral trajectory difference `||beh_f - beh_m||_2`.
    """
    n_m = int(avail_males.size)
    if n_m == 1:
        return int(avail_males[0])
    k = min(max(k_tour, 4), n_m)
    pool = avail_males[np_rng.integers(0, n_m, size=k)]

    e_vals = energies[pool]
    e_norm = (e_vals - e_vals.min()) / max(1e-6, float(e_vals.max() - e_vals.min()))

    # Continuous multi-generation kinship distance in [0, 2]
    kin_sim = anc_mat[pool] @ anc_mat[female_idx]
    kin_dist = np.clip(1.0 - kin_sim, 0.0, 2.0) * 0.5  # [0, 1]

    # In-world observable movement/activity difference (no task oracle!)
    beh_diff = np.linalg.norm(beh_mat[pool] - beh_mat[female_idx], axis=-1)
    beh_norm = beh_diff / max(1e-6, float(beh_diff.max()))

    score = 0.50 * e_norm + 0.30 * kin_dist + 0.20 * beh_norm
    return int(pool[int(np.argmax(score))])


def compute_graph_modularity_zscore(
    m_hh: np.ndarray, n_null: int = 12, seed: int = 42
) -> float:
    """Computes degree-sequence-preserving Maslov-Sneppen null-model z-score of undirected Newman Q
    on active hidden graph `m_hh` (independent of Fiedler cut to avoid operator circularity).
    """
    adj = ((m_hh + m_hh.T) > 0.5).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    deg = adj.sum(axis=1)
    act = deg > 0
    if int(act.sum()) < 4:
        return 0.0
    sub = adj[np.ix_(act, act)]
    m2 = float(sub.sum())
    if m2 < 4.0:
        return 0.0

    q_obs = _greedy_louvain_like_q(sub)
    rng = np.random.default_rng(seed)
    null_qs = []
    for _ in range(n_null):
        rew = _maslov_sneppen_rewire(sub, rng)
        null_qs.append(_greedy_louvain_like_q(rew))
    sd = float(np.std(null_qs))
    if sd < 1e-6:
        return 0.0
    return float((q_obs - float(np.mean(null_qs))) / sd)


def _greedy_louvain_like_q(adj: np.ndarray) -> float:
    n = adj.shape[0]
    m2 = float(adj.sum())
    if m2 <= 0.0:
        return 0.0
    deg = adj.sum(axis=1)
    comm = np.arange(n, dtype=np.int64)
    for _ in range(3):
        moved = False
        for u in range(n):
            best_c = comm[u]
            best_gain = 0.0
            for c in np.unique(comm):
                if c == comm[u]:
                    continue
                in_new = float(adj[u, comm == c].sum())
                in_old = float(adj[u, (comm == comm[u]) & (np.arange(n) != u)].sum())
                tot_new = float(deg[comm == c].sum())
                tot_old = float(deg[(comm == comm[u]) & (np.arange(n) != u)].sum())
                gain = (in_new - in_old) - (deg[u] * (tot_new - tot_old) / m2)
                if gain > best_gain + 1e-9:
                    best_gain = gain
                    best_c = c
            if best_c != comm[u]:
                comm[u] = best_c
                moved = True
        if not moved:
            break
    same = (comm[:, None] == comm[None, :]).astype(np.float64)
    b_mat = adj - np.outer(deg, deg) / m2
    return float((b_mat * same).sum() / m2)


def _maslov_sneppen_rewire(adj: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    rew = adj.copy()
    us, vs = np.nonzero(np.triu(rew, k=1))
    edges = list(zip(us.tolist(), vs.tolist()))
    if len(edges) < 2:
        return rew
    n_swaps = 3 * len(edges)
    for _ in range(n_swaps):
        i1, i2 = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[i1]
        c, d = edges[i2]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        if rew[a, d] == 0 and rew[c, b] == 0:
            rew[a, b] = rew[b, a] = 0.0
            rew[c, d] = rew[d, c] = 0.0
            rew[a, d] = rew[d, a] = 1.0
            rew[c, b] = rew[b, c] = 1.0
            edges[i1] = (min(a, d), max(a, d))
            edges[i2] = (min(c, b), max(c, b))
    return rew


def _gather_genomes(src: GenomeBatch, idx: torch.Tensor) -> GenomeBatch:
    return GenomeBatch(
        cfg=src.cfg,
        node_mask=src.node_mask[idx].clone(),
        m_in=src.m_in[idx].clone(),
        m_hh=src.m_hh[idx].clone(),
        m_out=src.m_out[idx].clone(),
        w_in=src.w_in[idx].clone(),
        w_hh=src.w_hh[idx].clone(),
        w_out=src.w_out[idx].clone(),
        b_hid=src.b_hid[idx].clone(),
        b_out=src.b_out[idx].clone(),
        eta_in=src.eta_in[idx].clone(),
        eta_hh=src.eta_hh[idx].clone(),
        eta_out=src.eta_out[idx].clone(),
        d_hid=src.d_hid[idx].clone(),
        d_loci=src.d_loci[idx].clone(),
        alive=src.alive[idx].clone(),
        sex=src.sex[idx].clone(),
        region=src.region[idx].clone(),
        ancestry_sig=src.ancestry_sig[idx].clone(),
    )


def _gather_to_device(src: GenomeBatch, dev: torch.device) -> GenomeBatch:
    return GenomeBatch(
        cfg=src.cfg,
        node_mask=src.node_mask.to(dev),
        m_in=src.m_in.to(dev),
        m_hh=src.m_hh.to(dev),
        m_out=src.m_out.to(dev),
        w_in=src.w_in.to(dev),
        w_hh=src.w_hh.to(dev),
        w_out=src.w_out.to(dev),
        b_hid=src.b_hid.to(dev),
        b_out=src.b_out.to(dev),
        eta_in=src.eta_in.to(dev),
        eta_hh=src.eta_hh.to(dev),
        eta_out=src.eta_out.to(dev),
        d_hid=src.d_hid.to(dev),
        d_loci=src.d_loci.to(dev),
        alive=src.alive.to(dev),
        sex=src.sex.to(dev),
        region=src.region.to(dev),
        ancestry_sig=src.ancestry_sig.to(dev),
    )


def _scatter_genomes_(dst: GenomeBatch, dst_idx: torch.Tensor, src: GenomeBatch) -> None:
    dst.node_mask[dst_idx] = src.node_mask
    dst.m_in[dst_idx] = src.m_in
    dst.m_hh[dst_idx] = src.m_hh
    dst.m_out[dst_idx] = src.m_out
    dst.w_in[dst_idx] = src.w_in
    dst.w_hh[dst_idx] = src.w_hh
    dst.w_out[dst_idx] = src.w_out
    dst.b_hid[dst_idx] = src.b_hid
    dst.b_out[dst_idx] = src.b_out
    dst.eta_in[dst_idx] = src.eta_in
    dst.eta_hh[dst_idx] = src.eta_hh
    dst.eta_out[dst_idx] = src.eta_out
    dst.d_hid[dst_idx] = src.d_hid
    dst.d_loci[dst_idx] = src.d_loci
    dst.alive[dst_idx] = src.alive
    dst.sex[dst_idx] = src.sex
    dst.region[dst_idx] = src.region
    dst.ancestry_sig[dst_idx] = src.ancestry_sig


def _copy_single_genome_(dst: GenomeBatch, di: int, src: GenomeBatch, si: int) -> None:
    dst.node_mask[di] = src.node_mask[si]
    dst.m_in[di] = src.m_in[si]
    dst.m_hh[di] = src.m_hh[si]
    dst.m_out[di] = src.m_out[si]
    dst.w_in[di] = src.w_in[si]
    dst.w_hh[di] = src.w_hh[si]
    dst.w_out[di] = src.w_out[si]
    dst.b_hid[di] = src.b_hid[si]
    dst.b_out[di] = src.b_out[si]
    dst.eta_in[di] = src.eta_in[si]
    dst.eta_hh[di] = src.eta_hh[si]
    dst.eta_out[di] = src.eta_out[si]
    dst.d_hid[di] = src.d_hid[si]
    dst.d_loci[di] = src.d_loci[si]
    dst.alive[di] = src.alive[si]
    dst.sex[di] = src.sex[si]
    dst.region[di] = src.region[si]
    dst.ancestry_sig[di] = src.ancestry_sig[si]


def _to_numpy_dict_sliced(g: GenomeBatch, k_src: int, has_eta: bool) -> dict[str, np.ndarray]:
    d: dict[str, np.ndarray] = {
        "node_mask": g.node_mask[:, :k_src].cpu().numpy(),
        "m_in": g.m_in[:, :, :k_src].cpu().numpy(),
        "m_hh": g.m_hh[:, :k_src, :k_src].cpu().numpy(),
        "m_out": g.m_out[:, :k_src, :].cpu().numpy(),
        "w_in": g.w_in[:, :, :k_src].cpu().numpy(),
        "w_hh": g.w_hh[:, :k_src, :k_src].cpu().numpy(),
        "w_out": g.w_out[:, :k_src, :].cpu().numpy(),
        "b_hid": g.b_hid[:, :k_src].cpu().numpy(),
        "b_out": g.b_out.cpu().numpy(),
        "d_hid": g.d_hid[:, :k_src].cpu().numpy(),
        "d_loci": g.d_loci.cpu().numpy(),
        "alive": g.alive.cpu().numpy(),
        "sex": g.sex.cpu().numpy(),
        "region": g.region.cpu().numpy(),
        "ancestry_sig": g.ancestry_sig.cpu().numpy(),
    }
    if has_eta:
        d["eta_in"] = g.eta_in[:, :, :k_src].cpu().numpy()
        d["eta_hh"] = g.eta_hh[:, :k_src, :k_src].cpu().numpy()
        d["eta_out"] = g.eta_out[:, :k_src, :].cpu().numpy()
    return d


def _empty_numpy_dict_sliced(cfg: ChiasmaConfig, m: int, k_dst: int, has_eta: bool) -> dict[str, np.ndarray]:
    d_in, d_out = cfg.obs_dim, cfg.act_dim
    d: dict[str, np.ndarray] = {
        "node_mask": np.zeros((m, k_dst), dtype=np.float32),
        "m_in": np.zeros((m, d_in, k_dst), dtype=np.float32),
        "m_hh": np.zeros((m, k_dst, k_dst), dtype=np.float32),
        "m_out": np.zeros((m, k_dst, d_out), dtype=np.float32),
        "w_in": np.zeros((m, d_in, k_dst), dtype=np.float32),
        "w_hh": np.zeros((m, k_dst, k_dst), dtype=np.float32),
        "w_out": np.zeros((m, k_dst, d_out), dtype=np.float32),
        "b_hid": np.zeros((m, k_dst), dtype=np.float32),
        "b_out": np.zeros((m, d_out), dtype=np.float32),
        "d_hid": np.zeros((m, k_dst), dtype=np.int32),
        "d_loci": np.zeros((m, 4 * (d_in + d_out)), dtype=np.int32),
        "alive": np.ones((m,), dtype=bool),
        "sex": np.full((m,), -1, dtype=np.int8),
        "region": np.zeros((m,), dtype=np.int64),
        "ancestry_sig": np.zeros((m, 32), dtype=np.float32),
    }
    if has_eta:
        d["eta_in"] = np.zeros((m, d_in, k_dst), dtype=np.float32)
        d["eta_hh"] = np.zeros((m, k_dst, k_dst), dtype=np.float32)
        d["eta_out"] = np.zeros((m, k_dst, d_out), dtype=np.float32)
    return d


def _copy_np_row_sliced(
    dst: dict[str, np.ndarray], di: int, src: dict[str, np.ndarray], si: int, k_src: int, has_eta: bool
) -> None:
    dst["node_mask"][di, :k_src] = src["node_mask"][si]
    dst["m_in"][di, :, :k_src] = src["m_in"][si]
    dst["m_hh"][di, :k_src, :k_src] = src["m_hh"][si]
    dst["m_out"][di, :k_src, :] = src["m_out"][si]
    dst["w_in"][di, :, :k_src] = src["w_in"][si]
    dst["w_hh"][di, :k_src, :k_src] = src["w_hh"][si]
    dst["w_out"][di, :k_src, :] = src["w_out"][si]
    dst["b_hid"][di, :k_src] = src["b_hid"][si]
    dst["b_out"][di] = src["b_out"][si]
    dst["d_hid"][di, :k_src] = src["d_hid"][si]
    dst["d_loci"][di] = src["d_loci"][si]
    dst["alive"][di] = src["alive"][si]
    dst["sex"][di] = src["sex"][si]
    dst["region"][di] = src["region"][si]
    dst["ancestry_sig"][di] = src["ancestry_sig"][si]
    if has_eta:
        dst["eta_in"][di, :, :k_src] = src["eta_in"][si]
        dst["eta_hh"][di, :k_src, :k_src] = src["eta_hh"][si]
        dst["eta_out"][di, :k_src, :] = src["eta_out"][si]


def _from_numpy_dict_sliced(
    cfg: ChiasmaConfig, d: dict[str, np.ndarray], k_dst: int, has_eta: bool, dev: torch.device
) -> GenomeBatch:
    m = int(d["node_mask"].shape[0])
    h, d_in, d_out = cfg.max_hidden, cfg.obs_dim, cfg.act_dim

    def _pad1(arr: np.ndarray, dt: torch.dtype) -> torch.Tensor:
        out = torch.zeros((m, h), dtype=dt, device=dev)
        out[:, :k_dst] = torch.from_numpy(arr).to(device=dev, dtype=dt)
        return out

    def _pad_in(arr: np.ndarray) -> torch.Tensor:
        out = torch.zeros((m, d_in, h), dtype=torch.float32, device=dev)
        out[:, :, :k_dst] = torch.from_numpy(arr).to(dev)
        return out

    def _pad_hh(arr: np.ndarray) -> torch.Tensor:
        out = torch.zeros((m, h, h), dtype=torch.float32, device=dev)
        out[:, :k_dst, :k_dst] = torch.from_numpy(arr).to(dev)
        return out

    def _pad_out(arr: np.ndarray) -> torch.Tensor:
        out = torch.zeros((m, h, d_out), dtype=torch.float32, device=dev)
        out[:, :k_dst, :] = torch.from_numpy(arr).to(dev)
        return out

    if has_eta:
        eta_in = _pad_in(d["eta_in"])
        eta_hh = _pad_hh(d["eta_hh"])
        eta_out = _pad_out(d["eta_out"])
    else:
        eta_in = torch.zeros((m, d_in, h), dtype=torch.float32, device=dev)
        eta_hh = torch.zeros((m, h, h), dtype=torch.float32, device=dev)
        eta_out = torch.zeros((m, h, d_out), dtype=torch.float32, device=dev)

    return GenomeBatch(
        cfg=cfg,
        node_mask=_pad1(d["node_mask"], torch.float32),
        m_in=_pad_in(d["m_in"]),
        m_hh=_pad_hh(d["m_hh"]),
        m_out=_pad_out(d["m_out"]),
        w_in=_pad_in(d["w_in"]),
        w_hh=_pad_hh(d["w_hh"]),
        w_out=_pad_out(d["w_out"]),
        b_hid=_pad1(d["b_hid"], torch.float32),
        b_out=torch.from_numpy(d["b_out"]).to(dev),
        eta_in=eta_in,
        eta_hh=eta_hh,
        eta_out=eta_out,
        d_hid=_pad1(d["d_hid"], torch.int32),
        d_loci=torch.from_numpy(d["d_loci"]).to(dev),
        alive=torch.from_numpy(d["alive"]).to(dev),
        sex=torch.from_numpy(d["sex"]).to(dev),
        region=torch.from_numpy(d["region"]).to(dev),
        ancestry_sig=torch.from_numpy(d["ancestry_sig"]).to(dev),
    )
