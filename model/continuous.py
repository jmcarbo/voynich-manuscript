"""Stochastic hierarchical generator with frozen parameters from V12 r7."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from . import HERE, layout, tokenize_merged_glyphs

HANDS4 = ("1", "2", "3", "4")
HANDS3 = ("1", "2", "3")
SECTIONS6 = ("H", "B", "S", "P", "C", "T")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(40.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-40.0, x))
    return z / (1.0 + z)


def _logit(p: float) -> float:
    p = max(1e-5, min(1.0 - 1e-5, p))
    return math.log(p / (1.0 - p))


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(x, hi))


def _sinkhorn_preserve_marginal(
    ratio_mat: np.ndarray, target_pi: np.ndarray, n_iter: int = 24
) -> np.ndarray:
    col_sc = np.ones(len(target_pi), dtype=float)
    M = np.maximum(1e-9, ratio_mat) * target_pi[None, :]
    for _ in range(n_iter):
        K = M * col_sc[None, :]
        K /= np.maximum(1e-12, K.sum(axis=1, keepdims=True))
        cur_pi = target_pi @ K
        col_sc *= target_pi / np.maximum(1e-9, cur_pi)
    K = M * col_sc[None, :]
    K /= np.maximum(1e-12, K.sum(axis=1, keepdims=True))
    return K


def _is_tail_ditto(w: str, p: str) -> bool:
    for a in (1, 2):
        for b in (1, 2):
            if len(w) - a >= 2 and w[a:] == p[b:]:
                return True
    return False


def _build_block_next(
    o1_sh: dict[str, dict[str, float]], all_init_g: list[str]
) -> dict[str, set[str]]:
    all_chars = sorted(
        (set(o1_sh.keys()) | {ch for d in o1_sh.values() for ch in d}) - {"^", "$"}
    )
    block_next: dict[str, set[str]] = {}
    for g0 in all_init_g:
        blk = set()
        for ch in all_chars:
            gs = tokenize_merged_glyphs(g0 + ch)
            if not gs or gs[0] != g0:
                blk.add(ch)
        if g0 == "c":
            blk.update(("h", "t", "k", "p", "f"))
        block_next[g0] = blk
    return block_next


def _raw_step_probs_static(
    o1_sh: dict[str, dict[str, float]],
    d2_sh: dict[str, dict[str, float]],
    d3_sh: dict[str, dict[str, float]],
    d4_sh: dict[str, dict[str, float]],
    cur_res: dict[str, dict[str, dict[str, dict[str, float]]]],
    dist_cache: dict[tuple[str, str], dict[str, float]],
    cur: str,
    ctx4: str,
) -> dict[str, float]:
    key = (cur, ctx4)
    if key in dist_cache:
        return dist_cache[key]

    p1 = o1_sh.get(ctx4[-1], o1_sh.get("^", {"$": 1.0}))
    sp1 = sum(p1.values()) or 1.0
    m2 = d2_sh.get(ctx4[-2:], {})
    m3 = d3_sh.get(ctx4[-3:], {})
    m4 = d4_sh.get(ctx4, {})
    cands = set(p1.keys()) | set(m2.keys()) | set(m3.keys()) | set(m4.keys())

    if cur in ("A", "B"):
        cr = cur_res[cur]
        c1 = cr["o1"].get(ctx4[-1], {})
        c2 = cr["o2"].get(ctx4[-2:], {})
        c3 = cr["o3"].get(ctx4[-3:], {})
        c4 = cr["o4"].get(ctx4, {})
        cands |= set(c1.keys()) | set(c2.keys()) | set(c3.keys()) | set(c4.keys())
    else:
        c1 = c2 = c3 = c4 = {}

    logits = {
        ch: math.log(max(5e-5, p1.get(ch, 5e-5) / sp1))
        + m2.get(ch, 0.0)
        + m3.get(ch, 0.0)
        + m4.get(ch, 0.0)
        + c1.get(ch, 0.0)
        + c2.get(ch, 0.0)
        + c3.get(ch, 0.0)
        + c4.get(ch, 0.0)
        for ch in sorted(cands)
    }
    mx = max(logits.values())
    exps = {ch: math.exp(lg - mx) for ch, lg in logits.items()}
    z = sum(exps.values()) or 1.0
    out = {ch: v / z for ch, v in exps.items()}
    dist_cache[key] = out
    return out


def _build_init_g0_base(
    o1_sh: dict[str, dict[str, float]],
    d2_sh: dict[str, dict[str, float]],
    d3_sh: dict[str, dict[str, float]],
    d4_sh: dict[str, dict[str, float]],
    cur_res: dict[str, dict[str, dict[str, dict[str, float]]]],
    all_init_g: list[str],
    block_next: dict[str, set[str]],
    dist_cache: dict[tuple[str, str], dict[str, float]],
) -> dict[str, dict[str, float]]:
    init_g0_base: dict[str, dict[str, float]] = {}
    for cur in ("A", "B", "G"):
        raw_p: dict[str, float] = {}
        for g0 in all_init_g:
            ctx = "^^^^"
            pc = 1.0
            for ch in g0:
                d = _raw_step_probs_static(
                    o1_sh, d2_sh, d3_sh, d4_sh, cur_res, dist_cache, cur, ctx
                )
                pc *= max(1e-5, d.get(ch, 1e-5))
                ctx = (ctx + ch)[-4:]
            d_af = _raw_step_probs_static(
                o1_sh, d2_sh, d3_sh, d4_sh, cur_res, dist_cache, cur, ctx
            )
            blk = block_next.get(g0, set())
            p_surv = max(0.02, 1.0 - sum(d_af.get(b, 0.0) for b in blk))
            raw_p[g0] = pc * p_surv
        tot = sum(raw_p.values()) or 1.0
        init_g0_base[cur] = {g0: p / tot for g0, p in raw_p.items()}
    return init_g0_base


class V12R7Engine:
    """Sample glyphs and words with the frozen R7 parameters."""

    def __init__(self, params: dict[str, Any], seed: int):
        self.params = params
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed + 1)

        mb = params["modules"]["morphology_o3_backoff"]
        self.o1_sh = mb["o1_sh"]
        self.d2_sh = mb["d2_sh"]
        self.d3_sh = mb["d3_sh"]
        self.d4_sh = mb["d4_sh"]
        self.cur_res = mb["cur_res"]
        self.mb_sc = mb["scalars"]
        self.max_chars = int(self.mb_sc["max_chars"])

        dt = params["modules"]["dialect_tilts"]
        self.all_init_g: list[str] = dt["all_init_g"]
        self.hand_g0_sparse = dt["hand_g0_sparse"]
        self.hand_fc_sparse = dt["hand_fc_sparse"]
        self.hand_tilts = dt["hand_tilts"]
        self.sec_g0_sparse = dt["sec_g0_sparse"]
        self.sec_c_sparse = dt["sec_c_sparse"]
        self.dt_sc = dt["scalars"]

        ls = params["modules"]["laafu_and_sandhi"]
        self.lf_13_labels = ls["lf_13_labels"]
        self.top_12_lf = self.lf_13_labels[:12]
        self.lf_idx_map = {g: i for i, g in enumerate(self.top_12_lf)}
        lf_sh = ls["lf_shared_13"]
        lf_h_sp = ls["lf_hand_sparse"]
        self.line_first_probs_13: dict[str, list[float]] = {}
        for h3 in HANDS3:
            hd = lf_h_sp.get(h3, {})
            raw_p = [
                float(lf_sh[i]) * math.exp(float(hd.get(lb, 0.0)))
                for i, lb in enumerate(self.lf_13_labels)
            ]
            sp_h = sum(raw_p) or 1.0
            self.line_first_probs_13[h3] = [x / sp_h for x in raw_p]

        self.ps_top6_labels = ls["ps_top6_labels"]
        self.ps_top6_shared_probs = ls["ps_top6_shared_probs"]
        self.ps_p_rate_h = ls["ps_p_rate_h"]
        self.vert_res_sparse = ls["vert_res_sparse"]
        self.pos1_g0_sparse = ls["pos1_g0_sparse"]
        self.cw_shared_sparse = ls["cw_shared_sparse"]
        self.cw_ab_sparse = ls["cw_ab_sparse"]
        self.cw2_sparse = ls["cw2_sparse"]
        self.cw_g1_sparse = ls["cw_g1_sparse"]
        self.cw_col_bal = ls["cw_col_bal"]
        self.med_mean_h = ls["med_mean_h"]
        self.ls_sc = ls["scalars"]

        # Rank-1 + Top-8 G-gated off-diagonal vertical line-turn Sinkhorn kernels
        u12 = np.array(ls["vert_u_12"], dtype=float)
        v12 = np.array(ls["vert_v_12"], dtype=float)
        ratio_mat = np.exp(np.outer(u12, v12))
        for ga, row_v in self.vert_res_sparse.items():
            ia = self.lf_idx_map.get(ga)
            if ia is None:
                continue
            for gb, dv in row_v.items():
                jb = self.lf_idx_map.get(gb)
                if jb is not None and ia != jb:
                    ratio_mat[ia, jb] *= math.exp(float(dv))
        np.fill_diagonal(ratio_mat, float(self.ls_sc["vert_diag_damp"]))
        ratio_pow = np.power(ratio_mat, float(self.ls_sc["vert_turn_alpha"]))
        self.vert_kernels: dict[str, np.ndarray] = {}
        for h3 in HANDS3:
            pi12 = np.array(self.line_first_probs_13[h3][:12], dtype=float)
            pi12 /= max(1e-9, pi12.sum())
            self.vert_kernels[h3] = _sinkhorn_preserve_marginal(ratio_pow, pi12)

        mc = params["modules"]["margin_and_closing"]
        self.stop_logit_params = mc["stop_logit_params"]
        self.stop_tail_ab = mc["stop_tail_ab"]
        self.step_len_params = mc["step_len_params"]
        self.med_len_prior = np.array(mc["med_len_prior_8"], dtype=float)
        self.cls_hand_10c = mc["cls_hand_10c"]
        self.c10_idx = {g: i for i, g in enumerate(self.cls_hand_10c)}
        self.closing_fin_glob = mc["closing_fin_glob"]
        self.closing_fin_h_sparse = mc["closing_fin_h_sparse"]
        self.closing_m_rate = mc["closing_m_rate"]
        self.closing_para_last_m_rate = mc["closing_para_last_m_rate"]
        self.closing_g_rate = mc["closing_g_rate"]
        self.mc_sc = mc["scalars"]

        hp = params["modules"]["hierarchical_pools"]
        n_anch = len(hp["anch_g0_7"])
        self.anch_g0_idx = {g: i for i, g in enumerate(hp["anch_g0_7"])}
        self.topic_char_idx = {
            ch: i for i, ch in enumerate(hp["topic_chars_8"], start=n_anch)
        }
        dim_t = n_anch + len(hp["topic_chars_8"])
        tw_sp = hp["topic_w_sparse"]
        K_t = max(5, max((int(k) for k in tw_sp), default=0) + 1)
        self.topic_w = np.zeros((K_t, dim_t), dtype=float)
        for ks, row_d in tw_sp.items():
            for js, wv in row_d.items():
                self.topic_w[int(ks), int(js)] = float(wv)
        self.hp_sc = hp["scalars"]

        self.block_next = _build_block_next(self.o1_sh, self.all_init_g)
        self._dist_cache: dict[tuple[str, str], dict[str, float]] = {}
        self._init_g0_base = _build_init_g0_base(
            self.o1_sh,
            self.d2_sh,
            self.d3_sh,
            self.d4_sh,
            self.cur_res,
            self.all_init_g,
            self.block_next,
            self._dist_cache,
        )

        self.ditto_1c_prefs = [g for g in self.all_init_g if len(g) == 1]
        self.ditto_2c_prefs = [g for g in self.all_init_g if len(g) == 2]
        self.other_lf_pool = [g for g in self.all_init_g if g not in self.lf_idx_map]

    def _raw_step_probs(self, cur: str, ctx4: str) -> dict[str, float]:
        return _raw_step_probs_static(
            self.o1_sh,
            self.d2_sh,
            self.d3_sh,
            self.d4_sh,
            self.cur_res,
            self._dist_cache,
            cur,
            ctx4,
        )

    def _pick_dict(self, d: dict[str, float]) -> str:
        tot = sum(d.values())
        if tot <= 0.0:
            return "$"
        r = self.rng.random() * tot
        cum = 0.0
        for c, p in d.items():
            cum += p
            if r <= cum:
                return c
        return next(reversed(d))

    def _stop_hazard(self, h3: str, s: int) -> float:
        if s <= 1:
            return 1.0
        if s <= 9:
            a, b, c2, c3, c4 = self.stop_logit_params[h3]
            return _sigmoid(
                a
                - b * float(s)
                + (c2 if s == 2 else 0.0)
                + (c3 if s == 3 else 0.0)
                + (c4 if s == 4 else 0.0)
            )
        p_bg, p10 = self.stop_tail_ab[h3]
        lam = float(self.mc_sc["stop_tail_lam"])
        return _clip(p_bg + p10 * math.exp(-lam * float(s - 10)), 0.0, 1.0)

    def _sample_step_target_len(self, h3: str, r: int) -> int:
        rm_c = max(1, min(7, r))
        prior = self.med_len_prior[:rm_c]
        ar, bt, b1 = self.step_len_params[h3]
        ells = np.arange(1, rm_c + 1, dtype=float)
        logits = (
            np.log(np.maximum(1e-4, prior))
            + ar * (ells - 3.5)
            + bt * (ells == rm_c)
            + b1 * (ells == rm_c - 1)
        )
        logits -= logits.max()
        return int(self.rng.choices(range(1, rm_c + 1), weights=np.exp(logits), k=1)[0])

    def _closing_coda_log_odds(self, h3: str, g: str) -> float:
        idx = self.c10_idx.get(g)
        if idx is None:
            return float(self.mc_sc["closing_default_coda_lo"])
        return float(self.closing_fin_glob[idx]) + float(
            self.closing_fin_h_sparse.get(h3, {}).get(g, 0.0)
        )

    def _sample_g0(
        self,
        hand: str,
        currier: str,
        section: str,
        role: str,
        line_type: str,
        prev_word: str,
        prev_line_g0: str | None,
        topic_shifts: np.ndarray | None,
    ) -> str:
        h3 = hand if hand in HANDS3 else "1"
        h4 = hand if hand in HANDS4 else None
        cur = currier if currier in ("A", "B") else "G"

        if role in ("para_start", "line_first"):
            base_13 = self.line_first_probs_13[h3]
            if role == "para_start":
                if hand == "4":
                    p_eff = float(self.ls_sc["ps_h4_p_rate"])
                elif h3 == "1":
                    p_eff = float(self.ps_p_rate_h["1"])
                else:
                    p_h = float(self.ps_p_rate_h[h3])
                    is_mid_p = line_type != "start"
                    mid_shift = float(self.ls_sc["ps_mid_p_shift"])
                    frac_st = float(self.ls_sc["ps_frac_start"])
                    sh_p = (
                        mid_shift * frac_st
                        if is_mid_p
                        else -mid_shift * (1.0 - frac_st)
                    )
                    p_eff = _sigmoid(_logit(p_h) + sh_p)
                rem_sh = max(1e-5, 1.0 - self.ps_top6_shared_probs[0])
                p7 = [p_eff] + [
                    (1.0 - p_eff) * (x / rem_sh) for x in self.ps_top6_shared_probs[1:]
                ]
                pick6 = self.rng.choices(
                    self.ps_top6_labels + ["REST"], weights=p7, k=1
                )[0]
                if pick6 != "REST":
                    pick = pick6
                else:
                    rest_labs = [
                        lb for lb in self.lf_13_labels if lb not in self.ps_top6_labels
                    ]
                    rest_w = [base_13[self.lf_13_labels.index(lb)] for lb in rest_labs]
                    pick = self.rng.choices(rest_labs, weights=rest_w, k=1)[0]
            else:
                if self.rng.random() < float(base_13[12]) and self.other_lf_pool:
                    pick = "OTHER"
                elif prev_line_g0 is not None and prev_line_g0 in self.lf_idx_map:
                    probs = self.vert_kernels[h3][self.lf_idx_map[prev_line_g0]]
                    pick = self.rng.choices(self.top_12_lf, weights=probs, k=1)[0]
                else:
                    pick = self.rng.choices(self.top_12_lf, weights=base_13[:12], k=1)[
                        0
                    ]

            if pick == "OTHER" and self.other_lf_pool:
                bm = self._init_g0_base[cur]
                return self.rng.choices(
                    self.other_lf_pool,
                    weights=[bm.get(g, 1e-4) for g in self.other_lf_pool],
                    k=1,
                )[0]
            return pick

        bm = self._init_g0_base[cur]
        hg0_d = self.hand_g0_sparse.get(h4, {}) if h4 is not None else {}
        g0_sc = float(self.dt_sc["g0_lo_scale"])
        sg_d = self.sec_g0_sparse.get(section, {})
        sg_sc = float(self.dt_sc["sec_g0_scale"]) * (
            float(self.dt_sc["closing_sec_g0_damp"]) if role == "closing" else 1.0
        )

        use_sandhi = bool(prev_word)
        lc = prev_word[-1] if prev_word else ""
        lc2 = prev_word[-2:] if len(prev_word) >= 2 else ""
        row_sh = self.cw_shared_sparse.get(lc, {}) if use_sandhi else {}
        row_ab = (
            self.cw_ab_sparse.get(lc, {}) if (use_sandhi and cur in ("A", "B")) else {}
        )
        row_c2 = self.cw2_sparse.get(lc2, {}) if use_sandhi else {}
        bal_d = (
            self.cw_col_bal.get(cur, {})
            if (use_sandhi and cur in ("A", "B") and role != "pos1")
            else {}
        )
        cw_temp = float(self.ls_sc["cw_temp_h"][int(h3) - 1])
        ab_sgn = 0.5 if cur == "B" else (-0.5 if cur == "A" else 0.0)

        prev_gs = tokenize_merged_glyphs(prev_word) if prev_word else []
        prev_g0 = prev_gs[0] if prev_gs else ""
        beg1_mult = float(self.ls_sc["beg1_mult_h"][int(h3) - 1])
        pos1_temp = float(self.ls_sc["pos1_temp"])
        pos1_g_sc = float(self.ls_sc["pos1_g0_scale"])
        t_g0_sc = float(self.hp_sc["topic_g0_scale"]) * (
            float(self.hp_sc["closing_topic_g0_damp"]) if role == "closing" else 1.0
        )

        ws: list[float] = []
        for g0 in self.all_init_g:
            w = max(1e-5, bm.get(g0, 1e-5))
            if role == "pos1":
                w = w ** (1.0 / pos1_temp)
            if g0 in hg0_d:
                w *= math.exp(g0_sc * float(hg0_d[g0]))
            if role == "pos1" and g0 in self.pos1_g0_sparse:
                w *= math.exp(pos1_g_sc * float(self.pos1_g0_sparse[g0]))
            if g0 in sg_d:
                w *= math.exp(sg_sc * float(sg_d[g0]))
            if use_sandhi:
                lr = (
                    row_sh.get(g0, 0.0)
                    + ab_sgn * row_ab.get(g0, 0.0)
                    + row_c2.get(g0, 0.0)
                )
                if lr != 0.0:
                    w *= math.exp(_clip(lr * cw_temp, -2.6, 2.6))
                if bal_d and g0 in bal_d:
                    w *= float(bal_d[g0])
            if prev_g0 and g0 == prev_g0:
                w *= beg1_mult
            if topic_shifts is not None and g0 in self.anch_g0_idx:
                w *= math.exp(
                    _clip(
                        t_g0_sc * float(topic_shifts[self.anch_g0_idx[g0]]), -1.5, 1.5
                    )
                )
            ws.append(w)

        return self.rng.choices(self.all_init_g, weights=ws, k=1)[0]

    def _apply_morph_temp(
        self, d: dict[str, float], cur: str, m_len: int, role: str
    ) -> dict[str, float]:
        min_ml = int(self.mb_sc["morph_temp_min_mlen"])
        if role == "closing":
            tm = float(self.mc_sc["closing_morph_temp"])
        elif role == "pos1":
            if m_len < min_ml:
                return d  # Preserve odds for k or t after qo at length one.
            tm_b = float(self.mb_sc["morph_temp_B" if cur == "B" else "morph_temp_A"])
            tm = 0.5 * (float(self.ls_sc["pos1_temp"]) + tm_b)
        elif m_len >= min_ml:
            tm = (
                float(self.mb_sc["morph_temp_B" if cur == "B" else "morph_temp_A"])
                if cur in ("A", "B")
                else 0.5
                * (
                    float(self.mb_sc["morph_temp_A"])
                    + float(self.mb_sc["morph_temp_B"])
                )
            )
        else:
            return d
        if abs(tm - 1.0) < 1e-4:
            return d
        return {ch: max(1e-9, p) ** (1.0 / tm) for ch, p in d.items()}

    def sample_raw_word(
        self,
        hand: str,
        currier: str,
        section: str,
        topic_shifts: np.ndarray | None,
        role: str = "medial",
        line_type: str = "body",
        prev_word: str = "",
        prev_line_g0: str | None = None,
        prev_len: int = 3,
        fol_len_z: float = 0.0,
        want_m: bool = False,
        want_g: bool = False,
        target_len: int | None = None,
        strict_target: bool = False,
        forced_g0: str | None = None,
        is_para_last: bool = False,
    ) -> tuple[str, str]:
        h3 = hand if hand in HANDS3 else "1"
        h4 = hand if hand in HANDS4 else None
        cur = currier if currier in ("A", "B") else "G"

        g0 = (
            forced_g0
            if forced_g0 is not None
            else self._sample_g0(
                hand,
                cur,
                section,
                role,
                line_type,
                prev_word,
                prev_line_g0,
                topic_shifts,
            )
        )
        s = "^^^^" + g0

        prev_gs = tokenize_merged_glyphs(prev_word) if prev_word else []
        prev_g0 = prev_gs[0] if len(prev_gs) >= 1 else ""
        prev_g1 = prev_gs[1] if len(prev_gs) >= 2 else ""
        beg2_exp = math.exp(float(self.ls_sc["beg2_boost_h"][int(h3) - 1]))
        beg2_pow = float(self.ls_sc["beg2_step2_pow"])
        len_haz = self.hand_tilts[h4]["len_haz"] if h4 is not None else [0.0] * 9
        hfc_d = self.hand_fc_sparse.get(h4, {}) if h4 is not None else {}
        fc_sc = float(self.dt_sc["fc_lo_scale"])
        sc_d = self.sec_c_sparse.get(section, {})
        sc_c_sc = float(self.dt_sc["sec_c_scale"]) * (
            float(self.dt_sc["closing_sec_c_damp"]) if role == "closing" else 1.0
        )
        med_mean = float(self.med_mean_h[int(h3) - 1])
        adj_beta = float(self.ls_sc["adj_len_beta"])
        lf_thr = int(self.ls_sc["lf_thresh"])
        lf_tf = float(self.ls_sc["lf_tail_frac"])
        t_c_sc = float(self.hp_sc["topic_c_B" if cur == "B" else "topic_c_A"]) * (
            float(self.hp_sc["closing_topic_c_damp"]) if role == "closing" else 1.0
        )
        th_st = float(self.mc_sc["step_thresh_st" if strict_target else "thresh_st"])
        pre_damp = float(
            self.mc_sc["step_pre_damp" if strict_target else "closing_pre_damp"]
        )
        st_boost = float(
            self.mc_sc["step_st_boost" if strict_target else "closing_st_boost"]
        )
        noncls_m_damp = float(self.mc_sc["noncls_m_damp"])
        pos1_sb = float(self.ls_sc["pos1_short_boost"])
        pos1_m3_mult = float(self.ls_sc["pos1_m3_mult"])

        g1_key = f"{prev_word[-1]}|{g0}" if (prev_word and role != "closing") else ""
        g1_map = self.cw_g1_sparse.get(g1_key, {}) if g1_key else {}
        g1_sc = float(self.ls_sc["cw_g1_scale"])

        step = 0
        while len(s) < 4 + self.max_chars:
            cur_word = s[4:]
            cur_mg = tokenize_merged_glyphs(cur_word)
            m_len = len(cur_mg)

            raw_d = self._raw_step_probs(cur, s[-4:])
            d = dict(self._apply_morph_temp(raw_d, cur, m_len, role))

            if step == 0:
                blk = self.block_next.get(g0, set())
                if blk:
                    d_f = {ch: p for ch, p in d.items() if ch not in blk}
                    if d_f:
                        d = d_f
                if g1_map:
                    for n1c, dv in g1_map.items():
                        if n1c in d:
                            d[n1c] *= math.exp(g1_sc * float(dv))

            if role != "closing" and len(cur_word) >= 1 and "m" in d:
                d["m"] *= noncls_m_damp

            st_p = float(d.get("$", 0.0))
            if (
                st_p > 0.0
                or (target_len is not None and m_len >= target_len)
                or m_len >= 7
            ):
                st_p = max(1e-4, st_p)
                lc = cur_word[-1]
                lg_last = cur_mg[-1]

                if len(len_haz) >= 9:
                    dh_m = (
                        len_haz[0]
                        + (len_haz[1] if m_len == 1 else 0.0)
                        + (len_haz[2] if m_len == 2 else 0.0)
                        + (len_haz[3] if m_len == 3 else 0.0)
                        + (len_haz[4] if m_len == 4 else 0.0)
                        + len_haz[5] * (float(m_len) - 3.0)
                        + len_haz[6] * max(0.0, float(m_len) - 5.0)
                        + (len_haz[7] if m_len == 5 else 0.0)
                        + (len_haz[8] if m_len == 6 else 0.0)
                    )
                elif len(len_haz) >= 7:
                    dh_m = (
                        len_haz[0]
                        + (len_haz[1] if m_len == 1 else 0.0)
                        + (len_haz[2] if m_len == 2 else 0.0)
                        + (len_haz[3] if m_len == 3 else 0.0)
                        + (len_haz[4] if m_len == 4 else 0.0)
                        + len_haz[5] * (float(m_len) - 3.0)
                        + len_haz[6] * max(0.0, float(m_len) - 5.0)
                    )
                else:
                    dh_m = (
                        len_haz[0]
                        + (len_haz[1] if m_len == 1 else 0.0)
                        + (len_haz[2] if m_len == 2 else 0.0)
                        + len_haz[3] * (float(m_len) - 3.0)
                    )
                st_p *= math.exp(_clip(dh_m, -2.5, 2.5))

                if role != "closing" and lc in hfc_d:
                    st_p *= math.exp(fc_sc * float(hfc_d[lc]))

                if role == "line_first":
                    st_p *= math.exp(
                        -float(self.ls_sc["lf_len_shift"][int(h3) - 1])
                        * (1.0 if m_len <= lf_thr else lf_tf)
                    )
                elif role == "para_start":
                    st_p *= math.exp(
                        -(
                            float(self.ls_sc["lf_len_shift"][int(h3) - 1])
                            + float(self.ls_sc["ps_len_shift"])
                        )
                        * (1.0 if m_len <= lf_thr else lf_tf)
                    )
                elif role == "pos1":
                    if m_len <= 2:
                        st_p *= 1.0 + pos1_sb
                    elif m_len == 3:
                        st_p *= 1.0 + pos1_m3_mult * pos1_sb

                # Apply length adjustments to medial words.
                if role == "medial":
                    st_p *= math.exp(
                        _clip(
                            -adj_beta * (float(prev_len) - med_mean) - fol_len_z,
                            -1.2,
                            1.2,
                        )
                    )

                if target_len is not None:
                    if m_len < target_len:
                        st_p *= pre_damp
                    elif raw_d.get("$", 0.0) >= th_st or m_len > target_len:
                        st_p *= st_boost

                if role == "closing":
                    if lg_last == "m":
                        st_p *= (
                            float(self.mc_sc["closing_m_st_boost"])
                            if want_m
                            else float(self.mc_sc["closing_mg_st_damp"])
                        )
                    elif lg_last == "g":
                        st_p *= (
                            float(self.mc_sc["closing_mg_st_boost"])
                            if want_g
                            else float(self.mc_sc["closing_mg_st_damp"])
                        )
                    else:
                        if is_para_last and lg_last == "y":
                            st_p *= math.exp(float(self.mc_sc["para_last_y_shift"]))
                        elif is_para_last and lg_last == "in":
                            st_p *= math.exp(float(self.mc_sc["para_last_in_shift"]))
                        st_p *= math.exp(
                            _clip(
                                float(self.mc_sc["coda_lo_gen_sc"])
                                * self._closing_coda_log_odds(h3, lg_last),
                                -2.2,
                                2.6,
                            )
                        )

                tot_non = sum(p for k, p in d.items() if k != "$")
                old_s = d.get("$", 0.0)
                if tot_non > 0:
                    ratio_s = st_p / max(1e-6, old_s if old_s > 0 else 1e-4)
                    p_old = _clip(old_s / (old_s + tot_non), 1e-4, 0.995)
                    odds_new = (p_old / (1.0 - p_old)) * max(1e-3, ratio_s)
                    p_new = odds_new / (1.0 + odds_new)
                    d["$"] = p_new * tot_non / max(1e-6, 1.0 - p_new)

            if (
                role not in ("para_start", "line_first", "closing")
                and g0 == prev_g0
                and prev_g1
            ):
                if m_len == 1 and prev_g1[0] in d:
                    d[prev_g1[0]] *= beg2_exp
                elif (
                    m_len == 2
                    and len(cur_mg[1]) == 1
                    and len(prev_g1) >= 2
                    and cur_mg[1] == prev_g1[0]
                    and prev_g1[1] in d
                ):
                    d[prev_g1[1]] *= beg2_exp**beg2_pow

            min_mg_len = 1 if (target_len is not None and target_len <= 2) else 2
            if want_m and m_len >= min_mg_len and cur_word[-1] in "aoeiylrd":
                d["m"] = max(
                    d.get("m", 0.0),
                    float(self.mc_sc["closing_mg_m_floor"]) * sum(d.values()),
                )
            elif want_g and m_len >= min_mg_len and cur_word[-1] in "aoeilrd":
                d["g"] = max(
                    d.get("g", 0.0),
                    float(self.mc_sc["closing_mg_g_floor"]) * sum(d.values()),
                )

            # Preserve stop odds across section and page shifts.
            if m_len >= 1 and (sc_d or (topic_shifts is not None)):
                non_before = sum(p for k, p in d.items() if k != "$")
                if sc_d:
                    for ch_s, val_s in sc_d.items():
                        if ch_s in d:
                            d[ch_s] *= math.exp(sc_c_sc * float(val_s))
                if topic_shifts is not None:
                    for ch_t, idx_t in self.topic_char_idx.items():
                        if ch_t in d:
                            d[ch_t] *= math.exp(
                                _clip(t_c_sc * float(topic_shifts[idx_t]), -1.1, 1.1)
                            )
                non_after = sum(p for k, p in d.items() if k != "$")
                if non_before > 0.0 and non_after > 0.0:
                    sc_non = non_before / non_after
                    for k_ch in list(d.keys()):
                        if k_ch != "$":
                            d[k_ch] *= sc_non

            ch = self._pick_dict(d)
            if ch == "$":
                return cur_word, g0
            s += ch
            step += 1
            if ((want_m and ch == "m") or (want_g and ch == "g")) and (
                len(tokenize_merged_glyphs(s[4:])) >= min_mg_len + 1 or min_mg_len == 1
            ):
                return s[4:], g0

        return s[4:], g0

    def sample_closing_word(
        self,
        hand: str,
        currier: str,
        section: str | None,
        topic_shifts: np.ndarray | None,
        prev_word: str,
        rem_room: int,
        want_m: bool,
        want_g: bool,
        target_len: int | None = None,
        is_para_last: bool = False,
        preserve_len_exact: bool = False,
        fallback_old: str = "",
    ) -> str:
        """Sample complete natural-STOP closing word with the hazard rule, prioritizing -m/-g."""
        h3 = hand if hand in HANDS3 else "1"
        sec = section if section in SECTIONS6 else "H"
        n_draws = int(self.mc_sc["n_closing_draws"])
        fw = self.mc_sc["forced_g0_w"]
        rr_sc = float(self.mc_sc["coda_lo_rerank_sc"])
        len_dec = float(self.mc_sc["len_err_decay"])
        fg0_p = float(self.mc_sc["closing_forced_g0_prob"])
        mg_boost = float(self.mc_sc["closing_mg_rerank_boost"])
        mg_damp = float(self.mc_sc["closing_mg_rerank_damp"])

        forced_g0 = None
        if (want_m or want_g) and (
            (target_len is not None and target_len <= 2) or rem_room <= 2
        ):
            forced_g0 = self.rng.choices(["a", "o", "ai"], weights=fw, k=1)[0]

        cands: list[tuple[str, float]] = []
        exact_cands: list[tuple[str, float]] = []
        for _ in range(n_draws):
            cw, _ = self.sample_raw_word(
                hand,
                currier,
                sec,
                topic_shifts,
                role="closing",
                prev_word=prev_word,
                want_m=want_m,
                want_g=want_g,
                target_len=target_len,
                forced_g0=forced_g0 if (self.rng.random() < fg0_p) else None,
                is_para_last=is_para_last,
            )
            lcw = len(tokenize_merged_glyphs(cw))
            if 1 <= lcw <= rem_room and (not prev_word or cw != prev_word):
                lg = tokenize_merged_glyphs(cw)[-1]
                wt = math.exp(
                    _clip(rr_sc * self._closing_coda_log_odds(h3, lg), -1.5, 1.8)
                )
                if target_len is not None:
                    wt *= math.exp(-len_dec * abs(lcw - target_len))
                if is_para_last and lg == "y":
                    wt *= math.exp(0.5 * float(self.mc_sc["para_last_y_shift"]))
                elif is_para_last and lg == "in":
                    wt *= math.exp(0.5 * float(self.mc_sc["para_last_in_shift"]))
                if want_m:
                    wt *= mg_boost if cw.endswith("m") else mg_damp
                elif want_g:
                    wt *= mg_boost if cw.endswith("g") else mg_damp
                elif cw.endswith(("m", "g")):
                    wt *= mg_damp
                if preserve_len_exact and target_len is not None and lcw == target_len:
                    exact_cands.append((cw, wt))
                cands.append((cw, wt))

        if want_m or want_g:
            sfx = "m" if want_m else "g"
            sfx_exact = [x for x in exact_cands if x[0].endswith(sfx)]
            sfx_any = [x for x in cands if x[0].endswith(sfx)]
            pool_pick = sfx_exact or sfx_any or exact_cands or cands
        else:
            pool_pick = exact_cands or cands

        if pool_pick:
            return self.rng.choices(
                [x[0] for x in pool_pick], weights=[x[1] for x in pool_pick], k=1
            )[0]
        if fallback_old and not (fallback_old.endswith(("m", "g"))):
            return fallback_old
        short_cands = []
        for _ in range(10):
            cw, _ = self.sample_raw_word(
                hand,
                currier,
                sec,
                topic_shifts,
                role="closing",
                prev_word=prev_word,
                target_len=1,
                is_para_last=is_para_last,
            )
            lcw = len(tokenize_merged_glyphs(cw))
            short_cands.append((cw, lcw))
            if 1 <= lcw <= rem_room:
                return cw
        short_cands.sort(key=lambda x: x[1])
        return short_cands[0][0]

    def try_ditto_word(
        self,
        pw: str,
        hand: str,
        currier: str,
        m_cap: int,
        para_head_words: set[str],
    ) -> str | None:
        if len(pw) < 3:
            return None
        cur = currier if currier in ("A", "B") else "G"
        h4 = hand if hand in HANDS4 else None
        gs = tokenize_merged_glyphs(pw)
        if not gs:
            return None
        old_g0 = gs[0]
        if len(old_g0) == 1:
            tail = pw[1:]
            pool_p = [p for p in self.ditto_1c_prefs if p != old_g0 and p[0] != pw[0]]
        elif len(old_g0) == 2 and len(pw) >= 4:
            tail = pw[2:]
            pool_p = [p for p in self.ditto_2c_prefs if p != old_g0 and p[0] != pw[0]]
        else:
            return None
        if len(tail) < 2 or not pool_p:
            return None

        lc = pw[-1]
        row_sh = self.cw_shared_sparse.get(lc, {})
        bm = self._init_g0_base[cur]
        hg0_d = self.hand_g0_sparse.get(h4, {}) if h4 is not None else {}
        seam_min = float(self.ls_sc["seam_min_p"])
        cands: list[tuple[str, float]] = []

        for pref in sorted(pool_p):
            w_cand = pref + tail
            if w_cand == pw or w_cand in para_head_words:
                continue
            cg = tokenize_merged_glyphs(w_cand)
            if not cg or cg[0] != pref or len(cg) > m_cap:
                continue
            seam_p = self._raw_step_probs(cur, ("^^^^" + pref)[-4:]).get(tail[0], 0.0)
            if seam_p < seam_min:
                continue
            wt = (
                max(1e-4, bm.get(pref, 1e-4)) * seam_p * math.exp(row_sh.get(pref, 0.0))
            )
            if pref in hg0_d:
                wt *= math.exp(float(self.dt_sc["g0_lo_scale"]) * float(hg0_d[pref]))
            cands.append((w_cand, wt))

        if not cands:
            return None
        return self.rng.choices(
            [x[0] for x in cands], weights=[x[1] for x in cands], k=1
        )[0]


def generate_manuscript_r7(
    params: dict[str, Any],
    layout: list[dict[str, Any]],
    seed: int = 20261202,
) -> list[dict[str, Any]]:
    """Sample sheet factors, then generate lines in layout order."""
    eng = V12R7Engine(params, seed=seed)
    rng = eng.rng
    hp_sc = eng.hp_sc
    ls_sc = eng.ls_sc
    mc_sc = eng.mc_sc
    K = eng.topic_w.shape[0]

    rho_m = float(hp_sc["rho_macro"])
    w_arc = float(hp_sc["macro_arc_w"])
    lin_w = float(hp_sc["macro_arc_lin_w"])
    sq_sc = float(hp_sc["sq_macro_scale"])
    sig_m_A = float(hp_sc["sigma_macro_A"])
    sig_m_B = float(hp_sc["sigma_macro_B"])
    sig_q = float(hp_sc["sigma_q"])
    sig_b = float(hp_sc["sigma_bif"])
    sig_b_B = float(hp_sc["sigma_bif_B"])
    sig_l = float(hp_sc["sigma_leaf"])

    # Reassign text-only pages to the most frequent other section in the quire.
    q_non_t: dict[str, Counter] = defaultdict(Counter)
    for f in layout:
        if f["section"] != "T":
            q_non_t[f["quire"]][f["section"]] += 1
    quire_sec_maj = {
        q: min(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        for q, cnt in q_non_t.items()
        if cnt
    }

    qb_info: dict[tuple[str, str], dict[str, Any]] = {}
    for f in sorted(layout, key=lambda x: (x["sheet"], x["folio"])):
        qb = (f["quire"], f["bifolium"])
        if qb not in qb_info:
            sec = f["section"]
            sec_eff = quire_sec_maj.get(f["quire"], sec) if sec == "T" else sec
            sec2 = sec_eff if sec_eff in ("H", "S", "B") else "O"
            qb_info[qb] = {
                "sheet": int(f["sheet"]),
                "quire": f["quire"],
                "hand": f["hand"],
                "currier": f["currier"],
                "section": sec,
                "stratum": (f["hand"], f["currier"], sec2),
            }

    # Group bifolia by stratum, sorted by sheet; split multi-quire Legendre vs single-quire Haar contrasts
    by_stratum: dict[
        tuple[str, str, str], list[tuple[tuple[str, str], dict[str, Any]]]
    ] = defaultdict(list)
    for qb, info in sorted(
        qb_info.items(), key=lambda kv: (kv[1]["stratum"], kv[1]["sheet"], kv[0])
    ):
        by_stratum[info["stratum"]].append((qb, info))

    aw_raw_b = list(hp_sc["aw_base"])
    aw_base = np.array((aw_raw_b + [aw_raw_b[-1]] * K)[:K], dtype=float)
    aw_base *= math.sqrt(K) / max(1e-9, float(np.linalg.norm(aw_base)))

    aw_raw_s = list(hp_sc["aw_sq"])
    aw_sq = np.array((aw_raw_s + [aw_raw_s[-1]] * K)[:K], dtype=float)
    aw_sq *= math.sqrt(K) / max(1e-9, float(np.linalg.norm(aw_sq)))

    z_mac_map: dict[tuple[str, str], np.ndarray] = {}
    for st, items in sorted(by_stratum.items()):
        n_b = len(items)

        n_q = len({info["quire"] for _, info in items})
        ou_mat = np.zeros((n_b, K), dtype=float)
        prev_sh = None
        for idx_b, (_, info) in enumerate(items):
            sh = info["sheet"]
            if idx_b == 0:
                ou_mat[idx_b] = eng.np_rng.normal(0.0, 1.0, size=K)
            else:
                ds = max(1, sh - int(prev_sh))
                r_pow = rho_m**ds
                inn_sd = math.sqrt(max(0.0, 1.0 - r_pow * r_pow))
                ou_mat[idx_b] = r_pow * ou_mat[idx_b - 1] + eng.np_rng.normal(
                    0.0, inn_sd, size=K
                )
            prev_sh = sh

        sh_arr = np.array([info["sheet"] for _, info in items], dtype=float)
        ptp = float(sh_arr.max() - sh_arr.min())
        mult_scale = 1.0
        if n_q >= 2 and n_b >= 3 and ptp > 0.0:
            u = (sh_arr - sh_arr.min()) / ptp - 0.5
            u_sd = float(u.std())
            if u_sd > 1e-8:
                c1 = (u - float(u.mean())) / u_sd
                c2_raw = u * u - float(np.mean(u * u))
                c2_raw = (
                    c2_raw
                    - (float(np.dot(c2_raw, c1)) / max(1e-9, float(np.dot(c1, c1))))
                    * c1
                )
                c2_sd = float(c2_raw.std())
                c2 = (c2_raw / c2_sd) if c2_sd > 1e-8 else np.zeros_like(c1)

                e1 = (
                    np.where(eng.np_rng.normal(0.0, 1.0, size=K) >= 0.0, 1.0, -1.0)
                    * aw_base
                )
                e1 = (e1 / max(1e-9, float(np.linalg.norm(e1)))) * math.sqrt(K)
                e2 = eng.np_rng.normal(0.0, 1.0, size=K) * aw_base
                e2 = (
                    e2 - (float(np.dot(e2, e1)) / max(1e-9, float(np.dot(e1, e1)))) * e1
                )
                e2 = (e2 / max(1e-9, float(np.linalg.norm(e2)))) * math.sqrt(K)

                arc_mat = math.sqrt(lin_w) * np.outer(c1, e1) + math.sqrt(
                    max(0.0, 1.0 - lin_w)
                ) * np.outer(c2, e2)

                ou_orth = ou_mat - ou_mat.mean(axis=0, keepdims=True)
                ou_orth -= np.outer(c1, c1 @ ou_orth) / max(1e-9, float(np.dot(c1, c1)))
                c2_n = float(np.dot(c2, c2))
                if c2_n > 1e-8:
                    ou_orth -= np.outer(c2, c2 @ ou_orth) / c2_n

                z_block = (
                    math.sqrt(w_arc) * arc_mat
                    + math.sqrt(max(0.0, 1.0 - w_arc)) * ou_orth
                )
            else:
                z_block = ou_mat
        elif n_q <= 1 and n_b >= 2:
            # Exchangeable full-rank Haar orthonormal contrasts on 1_perp for single-quire strata (M, T)
            G_sq = eng.np_rng.normal(0.0, 1.0, size=(n_b, K))
            G_sq = G_sq - G_sq.mean(axis=0, keepdims=True)
            r_rk = min(n_b - 1, K)
            Q_sq, R_sq = np.linalg.qr(G_sq[:, :r_rk])
            signs_sq = np.where(np.diag(R_sq) >= 0.0, 1.0, -1.0)
            Z_sq = np.zeros((n_b, K), dtype=float)
            Z_sq[:, :r_rk] = (Q_sq * signs_sq[None, :]) * math.sqrt(n_b)
            for j_rem in range(r_rk, K):
                col_rem = G_sq[:, j_rem]
                Z_sq[:, j_rem] = col_rem / max(0.45, float(col_rem.std()))
            z_block = Z_sq * aw_sq[None, :]
            mult_scale = sq_sc
        else:
            z_block = ou_mat

        for idx_b, (qb, info) in enumerate(items):
            sm = sig_m_B if info["currier"] == "B" else sig_m_A
            z_mac_map[qb] = sm * mult_scale * z_block[idx_b]

    quire_shocks: dict[tuple[str, tuple[str, str, str]], np.ndarray] = {}
    sheet_latents: dict[tuple[str, str], np.ndarray] = {}
    sheet_pools: dict[tuple[str, str], list[str]] = {}
    sheet_pool_wts: dict[tuple[str, str], list[float]] = {}
    sheet_bg_pools: dict[tuple[str, str], dict[str, list[str]]] = {}

    ker_size = int(hp_sc["sheet_kernel_size"])
    sbg_n = int(hp_sc["sheet_bigram_n"])
    zipf_pow = float(hp_sc["sheet_zipf_pow"])
    zipf_shift = float(hp_sc["sheet_zipf_shift"])

    for qb, info in sorted(
        qb_info.items(), key=lambda kv: (kv[1]["stratum"], kv[1]["sheet"], kv[0])
    ):
        st = info["stratum"]
        z_mac = z_mac_map[qb]
        qk = (info["quire"], st)
        if qk not in quire_shocks:
            quire_shocks[qk] = eng.np_rng.normal(0.0, sig_q, size=K)
        sig_b_eff = sig_b_B if info["currier"] == "B" else sig_b
        eta_bif = eng.np_rng.normal(0.0, sig_b_eff, size=K)
        sh_vec = z_mac + quire_shocks[qk] + eta_bif
        sheet_latents[qb] = sh_vec

        sh_shifts = sh_vec @ eng.topic_w
        kern_words: list[str] = []
        seen_k: set[str] = set()
        for _ in range(ker_size * 4):
            w, _ = eng.sample_raw_word(
                info["hand"], info["currier"], info["section"], sh_shifts, role="medial"
            )
            lg = len(tokenize_merged_glyphs(w))
            if 1 <= lg <= 6 and w not in seen_k:
                seen_k.add(w)
                kern_words.append(w)
                if len(kern_words) >= ker_size:
                    break

        sheet_pools[qb] = kern_words
        sheet_pool_wts[qb] = [
            1.0 / ((j + zipf_shift) ** zipf_pow) for j in range(len(kern_words))
        ]

        # Salient Zipf-seeded bifolium bigram kernel (half seeded from kern_words <= 6, max 2 targets/key)
        sbg: dict[str, list[str]] = defaultdict(list)
        sbg_total = 0
        sbg_seed_cap = sbg_n // 2
        if kern_words:
            for pass_k in range(3):
                for wa in kern_words:
                    if sbg_total >= sbg_seed_cap:
                        break
                    wb, _ = eng.sample_raw_word(
                        info["hand"],
                        info["currier"],
                        info["section"],
                        sh_shifts,
                        role="medial",
                        prev_word=wa,
                    )
                    if (wb != wa and (1 <= len(tokenize_merged_glyphs(wb)) <= 6)) and (
                        wb not in sbg[wa] and len(sbg[wa]) < 2
                    ):
                        sbg[wa].append(wb)
                        sbg_total += 1
                if sbg_total >= sbg_seed_cap:
                    break

        for _ in range(sbg_n * 2):
            if sbg_total >= sbg_n:
                break
            wa, _ = eng.sample_raw_word(
                info["hand"], info["currier"], info["section"], sh_shifts, role="medial"
            )
            if not (1 <= len(tokenize_merged_glyphs(wa)) <= 6):
                continue
            wb, _ = eng.sample_raw_word(
                info["hand"],
                info["currier"],
                info["section"],
                sh_shifts,
                role="medial",
                prev_word=wa,
            )
            if (wb != wa and (1 <= len(tokenize_merged_glyphs(wb)) <= 6)) and (
                wb not in sbg[wa] and len(sbg[wa]) < 3
            ):
                sbg[wa].append(wb)
                sbg_total += 1
        sheet_bg_pools[qb] = dict(sbg)

    def generate_page(f: dict[str, Any]) -> list[dict[str, Any]]:
        """Give each page its own word pools and line context."""
        records: list[dict[str, Any]] = []
        fid = f["folio"]
        qb = (f["quire"], f["bifolium"])
        h = f["hand"] if f["hand"] in HANDS4 else "1"
        h3 = h if h in HANDS3 else "1"
        hi = int(h3) - 1
        cur = f["currier"] if f["currier"] in ("A", "B") else "G"
        ab_sgn = 0.5 if cur == "B" else (-0.5 if cur == "A" else 0.0)
        sec = f["section"]

        fol_vec = sheet_latents[qb] + eng.np_rng.normal(0.0, sig_l, size=K)
        fol_shifts = fol_vec @ eng.topic_w
        fol_sd = float(ls_sc["fol_len_sd_2"][0 if h3 == "1" else 1])
        fol_len_z = float(eng.np_rng.normal(0.0, fol_sd))

        sp_pool = sheet_pools[qb]
        sp_wts = sheet_pool_wts[qb]
        sbg_pool = sheet_bg_pools[qb]
        page_pool: list[str] = []
        page_bigram_pool: dict[str, list[str]] = {}
        para_pool: list[str] = []
        para_head_words: set[str] = set()
        para_head_set = False
        cur_para = None
        prev_line_g0: str | None = None
        prev_line_last_w = ""

        p_pa = float(hp_sc["p_cache_para_h"][hi])
        p_pg = float(hp_sc["p_cache_page_h"][hi])
        p_sh = float(hp_sc["p_cache_sheet_h"][hi])
        p_bg = float(hp_sc["p_cache_bigram_h"][hi])
        p_sbg = float(hp_sc["p_cache_sbg_h"][hi])
        cw_c_temp = float(hp_sc["cache_cw_temp"])
        pool_g1_sc = float(hp_sc["pool_g1_scale"]) * float(ls_sc["cw_g1_scale"])
        ditto_boost = float(hp_sc["ditto_pool_boost"])
        len_dec_p = float(hp_sc["pool_len_decay"])
        pg_admit_p = float(hp_sc["page_pool_admit_p"])
        p_rep_med = float(ls_sc["p_adj_repeat_med_h"][hi])
        p_ditto = float(ls_sc["p_tail_ditto_h"][hi])
        pos1_csc = float(ls_sc["pos1_cache_scale"])
        bg_pos1_sc = float(ls_sc["bigram_pos1_scale"])
        m_cap_cls = float(mc_sc["closing_m_cap"])

        def pick_from_pool(
            pool: list[str],
            prev_w: str,
            prev_len: int,
            forb: set[str],
            max_g: int,
            base_wts: list[float] | None = None,
            damp_phead: bool = False,
        ) -> str | None:
            if not pool:
                return None
            idx_cands = [
                (i, w)
                for i, w in enumerate(pool)
                if w != prev_w
                and w not in forb
                and len(tokenize_merged_glyphs(w)) <= max_g
            ]
            if not idx_cands:
                return None
            use_sd = bool(prev_w)
            lc = prev_w[-1] if prev_w else ""
            lc2 = prev_w[-2:] if len(prev_w) >= 2 else ""
            row_sh = eng.cw_shared_sparse.get(lc, {}) if use_sd else {}
            row_ab = (
                eng.cw_ab_sparse.get(lc, {}) if (use_sd and cur in ("A", "B")) else {}
            )
            row_c2 = eng.cw2_sparse.get(lc2, {}) if use_sd else {}
            prev_g0 = tokenize_merged_glyphs(prev_w)[0] if prev_w else ""
            ph_damp = float(hp_sc["phead_h1_page_damp"])
            ws: list[float] = []
            for idx_w, w in idx_cands:
                wt = base_wts[idx_w] if base_wts is not None else 1.0
                if damp_phead and w in para_head_words:
                    wt *= ph_damp
                gs_w = tokenize_merged_glyphs(w)
                if use_sd and gs_w:
                    g0_w = gs_w[0]
                    lr = (
                        row_sh.get(g0_w, 0.0)
                        + ab_sgn * row_ab.get(g0_w, 0.0)
                        + row_c2.get(g0_w, 0.0)
                    )
                    if lr != 0.0:
                        wt *= math.exp(_clip(lr * cw_c_temp, -2.2, 2.2))
                    if len(gs_w) >= 2:
                        g1_d = eng.cw_g1_sparse.get(f"{lc}|{g0_w}", {})
                        if g1_d:
                            wt *= math.exp(
                                _clip(
                                    pool_g1_sc * float(g1_d.get(gs_w[1][0], 0.0)),
                                    -1.8,
                                    1.8,
                                )
                            )
                if len(gs_w) >= 2:
                    wt *= math.exp(-len_dec_p * abs(len(gs_w) - prev_len))
                if prev_w and gs_w and gs_w[0] != prev_g0 and _is_tail_ditto(w, prev_w):
                    wt *= ditto_boost
                ws.append(wt)
            return idx_cands[rng.choices(range(len(idx_cands)), weights=ws, k=1)[0]][1]

        def draw_candidate_word(
            role: str,
            pw: str,
            prev_len: int,
            m_cap: int,
            is_p_head: bool,
            allow_med_rep: bool,
            target_len: int | None = None,
        ) -> tuple[str, bool]:
            if (allow_med_rep and not is_p_head and pw not in para_head_words) and (
                len(tokenize_merged_glyphs(pw)) <= m_cap and rng.random() < p_rep_med
            ):
                return pw, False

            if not is_p_head and rng.random() < p_ditto:
                dw = eng.try_ditto_word(pw, h, cur, m_cap, para_head_words)
                if dw is not None:
                    return dw, False

            if not is_p_head:
                forb_non_para = {pw}
                forb_para = para_head_words | {pw}
                bg_sc = bg_pos1_sc if role == "pos1" else 1.0
                if pw in page_bigram_pool and rng.random() < p_bg * bg_sc:
                    bg_c = [
                        w
                        for w in page_bigram_pool[pw]
                        if w not in forb_non_para
                        and len(tokenize_merged_glyphs(w)) <= m_cap
                    ]
                    if bg_c:
                        return rng.choice(bg_c), False
                if pw in sbg_pool and rng.random() < p_sbg * bg_sc:
                    sbg_c = [
                        w
                        for w in sbg_pool[pw]
                        if w not in forb_non_para
                        and len(tokenize_merged_glyphs(w)) <= m_cap
                    ]
                    if sbg_c:
                        return rng.choice(sbg_c), False

                csc = pos1_csc if role == "pos1" else 1.0
                u = rng.random()
                if u < csc * p_pa:
                    ch = pick_from_pool(para_pool, pw, prev_len, forb_para, m_cap)
                    if ch is not None:
                        return ch, False
                elif u < csc * (p_pa + p_pg):
                    ch = pick_from_pool(
                        page_pool,
                        pw,
                        prev_len,
                        forb_non_para,
                        m_cap,
                        damp_phead=(h3 == "1"),
                    )
                    if ch is not None:
                        return ch, False
                elif u < csc * (p_pa + p_pg + p_sh):
                    ch = pick_from_pool(
                        sp_pool, pw, prev_len, forb_non_para, m_cap, base_wts=sp_wts
                    )
                    if ch is not None:
                        return ch, False

            w, _ = eng.sample_raw_word(
                h,
                cur,
                sec,
                fol_shifts,
                role=role,
                prev_word=pw,
                prev_len=prev_len,
                fol_len_z=fol_len_z,
                target_len=target_len,
                strict_target=(target_len is not None),
            )
            return w, True

        for ln in f["lines"]:
            lt = ln["line_type"]
            para = ln["para"]
            if para is None:
                nw = ln["n_words"] or 1
                toks = []
                pw = ""
                for _ in range(nw):
                    w, _ = eng.sample_raw_word(
                        h, cur, sec, fol_shifts, role="medial", prev_word=pw
                    )
                    toks.append(w)
                    pw = w
                records.append(
                    {
                        "folio": fid,
                        "section": f["section"],
                        "currier": f["currier"],
                        "hand": f["hand"],
                        "line_type": lt,
                        "tokens": toks,
                    }
                )
                continue

            if para != cur_para:
                para_pool = []
                para_head_words = set()
                para_head_set = False
                cur_para = para

            is_para_head_line = bool(ln["is_true_para_start"])
            is_para_last = bool(ln["para_last_line"])
            limit = int(ln["w_glyph"]) if is_para_last else int(ln["avail_glyph"])

            best_w0, best_g0, best_l0 = "", "", 999
            for _ in range(8):
                cw0, cg0 = eng.sample_raw_word(
                    h,
                    cur,
                    sec,
                    fol_shifts,
                    role="para_start" if is_para_head_line else "line_first",
                    line_type=lt,
                    prev_word="",
                    prev_line_g0=prev_line_g0,
                )
                cl0 = len(tokenize_merged_glyphs(cw0))
                if cl0 < best_l0:
                    best_w0, best_g0, best_l0 = cw0, cg0, cl0
                if cl0 <= max(1, limit):
                    best_w0, best_g0, best_l0 = cw0, cg0, cl0
                    break
            w0, g0_first = best_w0, best_g0
            if (
                prev_line_last_w
                and w0 == prev_line_last_w
                and rng.random() > float(ls_sc["line_rep_keep_p"])
            ):
                w0, g0_first = eng.sample_raw_word(
                    h,
                    cur,
                    sec,
                    fol_shifts,
                    role="para_start" if is_para_head_line else "line_first",
                    line_type=lt,
                    prev_word="",
                    prev_line_g0=prev_line_g0,
                )

            row: list[str] = [w0]
            written_w = len(tokenize_merged_glyphs(w0))
            prev_len = written_w
            prev_line_g0 = g0_first

            # Single-pass sequential margin loop with decoupled strict_target retries at pos_idx >= 1
            while True:
                cur_s = limit - written_w
                if cur_s <= 1:
                    break
                if (not is_para_last) and (rng.random() < eng._stop_hazard(h3, cur_s)):
                    break

                r = cur_s - 1
                pos_idx = len(row)
                pw = row[-1]
                role = "pos1" if pos_idx == 1 else "medial"

                step_t_len = None
                if (not is_para_last) and r <= 7 and pos_idx >= 1:
                    step_t_len = eng._sample_step_target_len(h3, r)

                cand, _ = draw_candidate_word(
                    role,
                    pw,
                    prev_len,
                    r,
                    is_para_head_line,
                    allow_med_rep=(pos_idx >= 2),
                    target_len=step_t_len,
                )
                clen = len(tokenize_merged_glyphs(cand))
                if clen > r:
                    n_retries = (6 if r <= 3 else 4) if r <= 7 else 2
                    accepted = False
                    for ret_i in range(n_retries):
                        tl_use = (
                            max(1, r - 1)
                            if (ret_i == 5 and r <= 3 and step_t_len is not None)
                            else step_t_len
                        )
                        cand2, _ = eng.sample_raw_word(
                            h,
                            cur,
                            sec,
                            fol_shifts,
                            role=role,
                            prev_word=pw,
                            prev_len=prev_len,
                            fol_len_z=fol_len_z,
                            target_len=tl_use,
                            strict_target=(tl_use is not None),
                        )
                        c2l = len(tokenize_merged_glyphs(cand2))
                        if c2l <= r:
                            cand, clen = cand2, c2l
                            accepted = True
                            break
                    if not accepted:
                        break
                row.append(cand)
                written_w += 1 + clen
                prev_len = clen

            # Resample the ending on paragraph lines with three or more words.
            if len(row) >= 3:
                old_last = row[-1]
                L_old = len(tokenize_merged_glyphs(old_last))
                pw_last = row[-2]
                written_before = written_w - (1 + L_old)
                rem_last = max(L_old, limit - written_before - 1)
                sl_after = rem_last - L_old
                pm_base = (
                    eng.closing_para_last_m_rate[h3]
                    if is_para_last
                    else eng.closing_m_rate[h3]
                )
                if h3 == "2" and not is_para_last:
                    pm_eff = pm_base * math.exp(
                        float(eng.mc_sc["m_slack_beta_h2"])
                        * (1.0 if sl_after <= 1 else 0.0)
                    )
                else:
                    pm_eff = pm_base
                want_m = (rem_last >= 2) and (
                    rng.random() < _clip(pm_eff, 0.0, m_cap_cls)
                )
                want_g = (
                    (rem_last >= 2)
                    and (not is_para_last)
                    and (not want_m)
                    and (rng.random() < eng.closing_g_rate[h3])
                )
                row[-1] = eng.sample_closing_word(
                    h,
                    cur,
                    sec,
                    fol_shifts,
                    pw_last,
                    rem_room=rem_last,
                    want_m=want_m,
                    want_g=want_g,
                    target_len=L_old,
                    is_para_last=is_para_last,
                    preserve_len_exact=True,
                    fallback_old=old_last,
                )

            prev_line_last_w = row[-1]

            if (not para_head_set) and len(row) >= 4:
                para_head_words.update(row[:12])
                para_head_set = True
            elif not is_para_head_line:
                for pos_idx in range(1, len(row)):
                    tok = row[pos_idx]
                    if pos_idx == len(row) - 1 and not is_para_last:
                        continue
                    tl = len(tokenize_merged_glyphs(tok))
                    if pos_idx >= 1 and tok != row[pos_idx - 1] and tl <= 7:
                        pw_b = row[pos_idx - 1]
                        if pw_b not in page_bigram_pool and len(page_bigram_pool) < int(
                            hp_sc["bigram_pool_keys"]
                        ):
                            page_bigram_pool[pw_b] = [tok]
                        elif (
                            pw_b in page_bigram_pool
                            and tok not in page_bigram_pool[pw_b]
                        ) and (
                            len(page_bigram_pool[pw_b]) < int(hp_sc["bigram_pool_vals"])
                        ):
                            page_bigram_pool[pw_b].append(tok)
                    if 1 <= tl <= 7:
                        if tok not in para_head_words and tok not in para_pool:
                            if len(para_pool) >= int(hp_sc["para_pool_cap"]):
                                para_pool.pop(0)
                            para_pool.append(tok)
                        if tok not in page_pool and rng.random() < pg_admit_p:
                            if len(page_pool) >= int(hp_sc["page_pool_cap"]):
                                page_pool.pop(0)
                            page_pool.append(tok)

            records.append(
                {
                    "folio": fid,
                    "section": f["section"],
                    "currier": f["currier"],
                    "hand": f["hand"],
                    "line_type": lt,
                    "tokens": row,
                }
            )

        return records

    return [record for page in layout for record in generate_page(page)]


def generate(seed: int) -> list[dict]:
    """Return generated lines for one random seed, with all modules enabled."""
    params = json.loads((HERE / "parameters.json").read_text(encoding="utf-8"))
    return generate_manuscript_r7(params, layout(), seed=seed)
