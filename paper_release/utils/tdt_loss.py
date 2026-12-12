"""Token-and-Duration Transducer (TDT) Forward-Backward Loss with Fused Triton CUDA Kernel
and Seamless Pure-PyTorch Fallback for CPU / macOS Testing."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _tdt_fwd_bwd_kernel(
        blank_lp_ptr,
        label_lp_ptr,
        dur_lp_ptr,
        alpha_ptr,
        beta_ptr,
        g_blank_ptr,
        g_label_ptr,
        g_dur_ptr,
        loss_ptr,
        logit_lens_ptr,
        targ_lens_ptr,
        T_max: tl.constexpr,
        U1_max: tl.constexpr,
        U_max: tl.constexpr,
        BLOCK_U: tl.constexpr,
    ):
        b = tl.program_id(0)
        T_b = tl.load(logit_lens_ptr + b).to(tl.int32)
        U_b = tl.load(targ_lens_ptr + b).to(tl.int32)
        U1_b = U_b + 1

        neg_inf = -1.0e30
        u_offs = tl.arange(0, BLOCK_U)

        base_tu1 = b * T_max * U1_max
        base_tu = b * T_max * U_max
        base_dur = b * T_max * U1_max * 5

        for t in range(0, T_max):
            m_u1 = u_offs < U1_max
            val = tl.where((t == 0) & (u_offs == 0), 0.0, neg_inf)
            tl.store(alpha_ptr + base_tu1 + t * U1_max + u_offs, val, mask=m_u1)
            tl.store(beta_ptr + base_tu1 + t * U1_max + u_offs, neg_inf, mask=m_u1)
        tl.debug_barrier()

        max_n = T_b + U_b - 1
        for n in range(1, T_max + U1_max - 1):
            t_idx = n - u_offs
            valid_cell = (n <= max_n) & (u_offs < U1_b) & (t_idx >= 0) & (t_idx < T_b)

            m_val = tl.full([BLOCK_U], neg_inf, dtype=tl.float32)
            for d in tl.static_range(0, 5):
                t_src = t_idx - d
                if d > 0:
                    v_b = valid_cell & (t_src >= 0)
                    ts_safe = tl.maximum(t_src, 0)
                    us_safe = tl.minimum(u_offs, U1_max - 1)
                    idx_src = base_tu1 + ts_safe * U1_max + us_safe
                    a_s = tl.load(alpha_ptr + idx_src, mask=v_b, other=neg_inf)
                    bl_s = tl.load(blank_lp_ptr + idx_src, mask=v_b, other=neg_inf)
                    du_s = tl.load(dur_lp_ptr + base_dur + (ts_safe * U1_max + us_safe) * 5 + d, mask=v_b, other=neg_inf)
                    c_b = tl.where(v_b, a_s + bl_s + du_s, neg_inf)
                    m_val = tl.maximum(m_val, c_b)

                v_l = valid_cell & (u_offs >= 1) & (t_src >= 0)
                ts_l = tl.maximum(t_src, 0)
                ul_s = tl.maximum(u_offs - 1, 0)
                ul_safe = tl.minimum(ul_s, U_max - 1)
                a_l = tl.load(alpha_ptr + base_tu1 + ts_l * U1_max + ul_s, mask=v_l, other=neg_inf)
                lb_l = tl.load(label_lp_ptr + base_tu + ts_l * U_max + ul_safe, mask=v_l, other=neg_inf)
                du_l = tl.load(dur_lp_ptr + base_dur + (ts_l * U1_max + ul_s) * 5 + d, mask=v_l, other=neg_inf)
                c_l = tl.where(v_l, a_l + lb_l + du_l, neg_inf)
                m_val = tl.maximum(m_val, c_l)

            m_safe = tl.where(m_val > -1.0e20, m_val, 0.0)
            s_exp = tl.zeros([BLOCK_U], dtype=tl.float32)
            for d in tl.static_range(0, 5):
                t_src = t_idx - d
                if d > 0:
                    v_b = valid_cell & (t_src >= 0)
                    ts_safe = tl.maximum(t_src, 0)
                    us_safe = tl.minimum(u_offs, U1_max - 1)
                    idx_src = base_tu1 + ts_safe * U1_max + us_safe
                    a_s = tl.load(alpha_ptr + idx_src, mask=v_b, other=neg_inf)
                    bl_s = tl.load(blank_lp_ptr + idx_src, mask=v_b, other=neg_inf)
                    du_s = tl.load(dur_lp_ptr + base_dur + (ts_safe * U1_max + us_safe) * 5 + d, mask=v_b, other=neg_inf)
                    s_exp += tl.where(v_b, tl.exp(a_s + bl_s + du_s - m_safe), 0.0)

                v_l = valid_cell & (u_offs >= 1) & (t_src >= 0)
                ts_l = tl.maximum(t_src, 0)
                ul_s = tl.maximum(u_offs - 1, 0)
                ul_safe = tl.minimum(ul_s, U_max - 1)
                a_l = tl.load(alpha_ptr + base_tu1 + ts_l * U1_max + ul_s, mask=v_l, other=neg_inf)
                lb_l = tl.load(label_lp_ptr + base_tu + ts_l * U_max + ul_safe, mask=v_l, other=neg_inf)
                du_l = tl.load(dur_lp_ptr + base_dur + (ts_l * U1_max + ul_s) * 5 + d, mask=v_l, other=neg_inf)
                s_exp += tl.where(v_l, tl.exp(a_l + lb_l + du_l - m_safe), 0.0)

            out_a = tl.where(valid_cell & (s_exp > 0.0), m_safe + tl.log(s_exp), neg_inf)
            t_safe = tl.minimum(tl.maximum(t_idx, 0), T_max - 1)
            us_safe = tl.minimum(u_offs, U1_max - 1)
            tl.store(alpha_ptr + base_tu1 + t_safe * U1_max + us_safe, out_a, mask=valid_cell)
            tl.debug_barrier()

        term_m = neg_inf
        for d in tl.static_range(1, 5):
            t_term = T_b - d
            if t_term >= 0:
                idx_tm = base_tu1 + t_term * U1_max + U_b
                at = tl.load(alpha_ptr + idx_tm)
                bt = tl.load(blank_lp_ptr + idx_tm)
                dt = tl.load(dur_lp_ptr + base_dur + (t_term * U1_max + U_b) * 5 + d)
                term_m = tl.maximum(term_m, at + bt + dt)
        term_msafe = tl.where(term_m > -1.0e20, term_m, 0.0)
        term_s = 0.0
        for d in tl.static_range(1, 5):
            t_term = T_b - d
            if t_term >= 0:
                idx_tm = base_tu1 + t_term * U1_max + U_b
                at = tl.load(alpha_ptr + idx_tm)
                bt = tl.load(blank_lp_ptr + idx_tm)
                dt = tl.load(dur_lp_ptr + base_dur + (t_term * U1_max + U_b) * 5 + d)
                term_s += tl.exp(at + bt + dt - term_msafe)
        log_z = tl.where(term_s > 0.0, term_msafe + tl.log(term_s), neg_inf)
        inv_u = 1.0 / tl.maximum(U_b.to(tl.float32), 1.0)
        tl.store(loss_ptr + b, -log_z * inv_u)
        tl.debug_barrier()

        for n in range(T_max + U1_max - 2, -1, -1):
            t_idx = n - u_offs
            valid_cell = (n <= max_n) & (u_offs < U1_b) & (t_idx >= 0) & (t_idx < T_b)
            t_safe = tl.minimum(tl.maximum(t_idx, 0), T_max - 1)
            us_safe = tl.minimum(u_offs, U1_max - 1)
            idx_cur = base_tu1 + t_safe * U1_max + us_safe

            a_cur = tl.load(alpha_ptr + idx_cur, mask=valid_cell, other=neg_inf)
            bl_cur = tl.load(blank_lp_ptr + idx_cur, mask=valid_cell, other=neg_inf)
            ul_cur_safe = tl.minimum(u_offs, U_max - 1)
            lb_cur = tl.load(label_lp_ptr + base_tu + t_safe * U_max + ul_cur_safe, mask=valid_cell & (u_offs < U_b), other=neg_inf)

            b_m = tl.full([BLOCK_U], neg_inf, dtype=tl.float32)
            for d in tl.static_range(0, 5):
                du_cur = tl.load(dur_lp_ptr + base_dur + (t_safe * U1_max + us_safe) * 5 + d, mask=valid_cell, other=neg_inf)
                t_dst = t_idx + d
                if d > 0:
                    is_term = valid_cell & (u_offs == U_b) & (t_dst == T_b)
                    is_in_b = valid_cell & (t_dst < T_b)
                    td_safe = tl.minimum(tl.maximum(t_dst, 0), T_max - 1)
                    beta_next_b = tl.load(beta_ptr + base_tu1 + td_safe * U1_max + us_safe, mask=is_in_b, other=neg_inf)
                    beta_eff_b = tl.where(is_term, 0.0, tl.where(is_in_b, beta_next_b, neg_inf))
                    b_m = tl.maximum(b_m, bl_cur + du_cur + beta_eff_b)

                is_in_l = valid_cell & (u_offs < U_b) & (t_dst < T_b)
                td_l = tl.minimum(tl.maximum(t_dst, 0), T_max - 1)
                un_l = tl.minimum(u_offs + 1, U1_max - 1)
                beta_next_l = tl.load(beta_ptr + base_tu1 + td_l * U1_max + un_l, mask=is_in_l, other=neg_inf)
                b_m = tl.maximum(b_m, tl.where(is_in_l, lb_cur + du_cur + beta_next_l, neg_inf))

            b_msafe = tl.where(b_m > -1.0e20, b_m, 0.0)
            b_sum = tl.zeros([BLOCK_U], dtype=tl.float32)
            g_bl_acc = tl.zeros([BLOCK_U], dtype=tl.float32)
            g_lb_acc = tl.zeros([BLOCK_U], dtype=tl.float32)

            for d in tl.static_range(0, 5):
                du_cur = tl.load(dur_lp_ptr + base_dur + (t_safe * U1_max + us_safe) * 5 + d, mask=valid_cell, other=neg_inf)
                t_dst = t_idx + d
                gamma_b = tl.zeros([BLOCK_U], dtype=tl.float32)
                if d > 0:
                    is_term = valid_cell & (u_offs == U_b) & (t_dst == T_b)
                    is_in_b = valid_cell & (t_dst < T_b)
                    td_safe = tl.minimum(tl.maximum(t_dst, 0), T_max - 1)
                    beta_next_b = tl.load(beta_ptr + base_tu1 + td_safe * U1_max + us_safe, mask=is_in_b, other=neg_inf)
                    beta_eff_b = tl.where(is_term, 0.0, tl.where(is_in_b, beta_next_b, neg_inf))
                    vb_ok = is_term | is_in_b
                    b_sum += tl.where(vb_ok, tl.exp(bl_cur + du_cur + beta_eff_b - b_msafe), 0.0)
                    gamma_b = tl.where(vb_ok, tl.exp(a_cur + bl_cur + du_cur + beta_eff_b - log_z), 0.0)
                    g_bl_acc += gamma_b

                is_in_l = valid_cell & (u_offs < U_b) & (t_dst < T_b)
                td_l = tl.minimum(tl.maximum(t_dst, 0), T_max - 1)
                un_l = tl.minimum(u_offs + 1, U1_max - 1)
                beta_next_l = tl.load(beta_ptr + base_tu1 + td_l * U1_max + un_l, mask=is_in_l, other=neg_inf)
                b_sum += tl.where(is_in_l, tl.exp(lb_cur + du_cur + beta_next_l - b_msafe), 0.0)
                gamma_l = tl.where(is_in_l, tl.exp(a_cur + lb_cur + du_cur + beta_next_l - log_z), 0.0)
                g_lb_acc += gamma_l

                g_d_val = -(gamma_b + gamma_l) * inv_u
                tl.store(g_dur_ptr + base_dur + (t_safe * U1_max + us_safe) * 5 + d, g_d_val, mask=valid_cell)

            out_beta = tl.where(valid_cell & (b_sum > 0.0), b_msafe + tl.log(b_sum), neg_inf)
            tl.store(beta_ptr + idx_cur, out_beta, mask=valid_cell)
            tl.store(g_blank_ptr + idx_cur, -g_bl_acc * inv_u, mask=valid_cell)
            tl.store(
                g_label_ptr + base_tu + t_safe * U_max + ul_cur_safe,
                -g_lb_acc * inv_u,
                mask=valid_cell & (u_offs < U_b),
            )
            tl.debug_barrier()


def _pytorch_tdt_loss_fallback(
    blank_lp: torch.Tensor,
    label_lp: torch.Tensor,
    dur_lp: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    """Exact differentiable PyTorch TDT Baum-Welch DP fallback for CPU / macOS testing."""
    B = blank_lp.size(0)
    neg_inf = -1.0e30
    losses = []
    for b in range(B):
        Tb = int(logit_lengths[b].item())
        Ub = int(target_lengths[b].item())
        alpha = [[torch.tensor(neg_inf, device=blank_lp.device, dtype=torch.float32) for _ in range(Ub + 1)] for _ in range(Tb)]
        alpha[0][0] = torch.zeros((), device=blank_lp.device, dtype=torch.float32)
        for t in range(Tb):
            for u in range(Ub + 1):
                if t == 0 and u == 0:
                    continue
                terms = []
                for d in range(5):
                    ts = t - d
                    if ts < 0:
                        continue
                    if d > 0:
                        terms.append(alpha[ts][u] + blank_lp[b, ts, u].float() + dur_lp[b, ts, u, d].float())
                    if u >= 1:
                        terms.append(alpha[ts][u - 1] + label_lp[b, ts, u - 1].float() + dur_lp[b, ts, u - 1, d].float())
                if terms:
                    alpha[t][u] = torch.logsumexp(torch.stack(terms), dim=0)
        term_terms = []
        for d in range(1, 5):
            tt = Tb - d
            if tt >= 0:
                term_terms.append(alpha[tt][Ub] + blank_lp[b, tt, Ub].float() + dur_lp[b, tt, Ub, d].float())
        log_z = torch.logsumexp(torch.stack(term_terms), dim=0) if term_terms else torch.zeros((), device=blank_lp.device)
        losses.append(-log_z / float(max(1, Ub)))
    return torch.stack(losses, dim=0)


class _TritonTDTLossFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blank_lp, label_lp, dur_lp, logit_lengths, target_lengths):
        if (not HAS_TRITON) or (not blank_lp.is_cuda):
            raise RuntimeError("Use _pytorch_tdt_loss_fallback on CPU / non-Triton hosts.")
        blank_lp_c = blank_lp.contiguous().float()
        label_lp_c = label_lp.contiguous().float()
        dur_lp_c = dur_lp.contiguous().float()
        ll_c = logit_lengths.contiguous().long()
        tl_c = target_lengths.contiguous().long()

        B, T_max, U1_max = blank_lp_c.shape
        U_max = max(1, label_lp_c.size(2))
        if label_lp_c.size(2) == 0:
            label_lp_c = torch.zeros((B, T_max, 1), device=blank_lp_c.device, dtype=torch.float32)

        alpha = torch.empty_like(blank_lp_c)
        beta = torch.empty_like(blank_lp_c)
        g_blank = torch.zeros_like(blank_lp_c)
        g_label = torch.zeros_like(label_lp_c)
        g_dur = torch.zeros_like(dur_lp_c)
        losses = torch.zeros((B,), device=blank_lp_c.device, dtype=torch.float32)

        block_u = triton.next_power_of_2(max(16, U1_max))
        _tdt_fwd_bwd_kernel[(B,)](
            blank_lp_c,
            label_lp_c,
            dur_lp_c,
            alpha,
            beta,
            g_blank,
            g_label,
            g_dur,
            losses,
            ll_c,
            tl_c,
            T_max=T_max,
            U1_max=U1_max,
            U_max=U_max,
            BLOCK_U=block_u,
            num_warps=4 if block_u <= 128 else 8,
        )
        if blank_lp.size(2) - 1 == 0:
            g_label = g_label[:, :, :0]
        ctx.save_for_backward(g_blank, g_label, g_dur)
        return losses

    @staticmethod
    def backward(ctx, grad_out):
        g_blank, g_label, g_dur = ctx.saved_tensors
        go = grad_out.float()
        return (
            g_blank * go.view(-1, 1, 1),
            g_label * go.view(-1, 1, 1),
            g_dur * go.view(-1, 1, 1, 1),
            None,
            None,
        )


def apply_tdt_loss(blank_lp, label_lp, dur_lp, logit_lengths, target_lengths) -> torch.Tensor:
    if HAS_TRITON and blank_lp.is_cuda:
        return _TritonTDTLossFn.apply(blank_lp, label_lp, dur_lp, logit_lengths, target_lengths)
    return _pytorch_tdt_loss_fallback(blank_lp, label_lp, dur_lp, logit_lengths, target_lengths)


def fast_chunked_tdt_loss(
    joint_net: torch.nn.Module,
    enc_proj: torch.Tensor,
    dec_proj: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_token_id: int = 8192,
    chunk_t: int = 48,
    reduction: str = "mean",
) -> torch.Tensor:
    T = int(logit_lengths.max().item())
    enc_proj = enc_proj[:, :T]
    U = targets.size(1)
    vocab_size = blank_token_id + 1

    def _chunk_lp(e_chunk: torch.Tensor, d_all: torch.Tensor, tgt: torch.Tensor):
        lg = joint_net(encoder_hidden_states=e_chunk[:, :, None, :], decoder_hidden_states=d_all[:, None, :, :]).squeeze(2)
        tok_lg = lg[..., :vocab_size].float()
        dur_lg = lg[..., vocab_size:].float()
        lse = torch.logsumexp(tok_lg, dim=-1)
        b_lp = tok_lg[..., blank_token_id] - lse
        if U > 0:
            tgt_exp = tgt.unsqueeze(1).expand(-1, e_chunk.size(1), -1).clamp(min=0, max=vocab_size - 1)
            t_g = torch.gather(tok_lg[:, :, :U, :], dim=-1, index=tgt_exp.unsqueeze(-1)).squeeze(-1)
            l_lp = t_g - lse[:, :, :U]
        else:
            l_lp = b_lp[:, :, :0]
        d_lp = torch.log_softmax(dur_lg, dim=-1)
        return b_lp, l_lp, d_lp

    b_list, l_list, d_list = [], [], []
    for t0 in range(0, T, chunk_t):
        ec = enc_proj[:, t0 : t0 + chunk_t]
        if torch.is_grad_enabled() and (ec.requires_grad or dec_proj.requires_grad):
            bp, lp, dp = grad_ckpt(_chunk_lp, ec, dec_proj, targets, use_reentrant=False)
        else:
            bp, lp, dp = _chunk_lp(ec, dec_proj, targets)
        b_list.append(bp)
        l_list.append(lp)
        d_list.append(dp)

    blank_lp = torch.cat(b_list, dim=1)
    label_lp = torch.cat(l_list, dim=1)
    dur_lp = torch.cat(d_list, dim=1)
    per_sample = apply_tdt_loss(blank_lp, label_lp, dur_lp, logit_lengths, target_lengths)
    if reduction == "none":
        return per_sample
    if reduction == "sum":
        return per_sample.sum()
    return per_sample.mean()
