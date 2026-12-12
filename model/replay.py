"""Integer table generator with explicit counters for the replayed operations."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from . import HERE, layout
from . import tokenize_merged_glyphs as _split_glyphs

HANDS3 = ("1", "2", "3")
G2_A_SET = frozenset({"G_kt", "G_e", "G_cho", "G_ch", "G_pf"})
C3_A_SET = frozenset({"C_ktpf", "C_chsh", "C_e", "C_o"})


def _glyph_len(word: str) -> int:
    return len(_split_glyphs(word))


def _first_glyph(word: str) -> str:
    gs = _split_glyphs(word)
    return gs[0] if gs else ""


def _onset_group(on: str) -> str:
    if on in ("qok", "qot", "ok", "ot", "olk", "yk", "yt", "k", "t"):
        return "G_kt"
    if on in ("p", "f"):
        return "G_pf"
    if on in ("che", "she", "ee", "e"):
        return "G_e"
    if on in ("cho", "sho"):
        return "G_cho"
    if on in (
        "ch",
        "sh",
        "cth",
        "ckh",
        "cph",
        "cfh",
        "lch",
        "kch",
        "tch",
        "pch",
        "fch",
    ):
        return "G_ch"
    if on in ("qo", "o"):
        return "G_o"
    if on == "d":
        return "G_d"
    if on in ("ol", "al", "l"):
        return "G_l"
    if on in ("s", "r", "ar", "or"):
        return "G_sr"
    return "G_ya"


def _core_group(core: str) -> str:
    if core.endswith(("k", "t", "p", "f")):
        return "C_ktpf"
    if core.endswith(("ch", "sh", "cth", "ckh", "cph", "cfh")):
        return "C_chsh"
    if core.endswith("e"):
        return "C_e"
    if core.endswith("o"):
        return "C_o"
    if core.endswith(("a", "ai")):
        return "C_a"
    if core.endswith(("l", "r")):
        return "C_lr"
    return "C_ds"


def _sandhi_key(prev_word: str) -> str:
    if not prev_word:
        return "*"
    lc = prev_word[-1]
    if lc == "y":
        return "y"
    if lc == "n":
        return "n"
    if lc in ("l", "r"):
        return "lr"
    return "*"


def _join_stem_coda(stem: str, coda: str) -> str:
    if not coda:
        return stem
    if coda == "m" and not stem.endswith(("a", "o", "i", "e")):
        coda = "am"
    if stem.endswith("a") and coda == "am":
        return stem + "m"
    if stem.endswith("o") and coda == "om":
        return stem + "m"
    if stem.endswith("e") and coda.startswith("e"):
        return stem[:-1] + coda
    return stem + coda


class Scribe:
    """Maintain a separate table position and memory state per hand."""

    def __init__(self, cards_doc: dict[str, Any]) -> None:
        self.cards = cards_doc["cards"]
        self.widths = cards_doc["widths"]
        self.start_card = self.cards["start_sandhi_card"]
        self.turn_ring = self.cards["line_turn_ring"]
        self.core_card = self.cards["core_rhyme_card"]
        self.coda_card = self.cards["coda_closing_card"]
        self.ctrl = self.cards["margin_and_quire_card"]
        self.top8_set = set(self.turn_ring["top_8_lf"])

        self.p_start = 0
        self.p_ps = 0
        self.p_turn = 0
        self.p_2a = 0
        self.p_2b = 0
        self.p_3a = 0
        self.p_3b = 0
        self.p_cls = 0
        self.p_marg = 0
        self.p_quire = 0
        self.p_wax_sh = 6
        self.p_wax_pg = 4
        self.p_wax_rd = 0

        self.cur_pile: tuple[str, str] | None = None
        self.cur_bifolium: tuple[str, str] | None = None
        self.wax_sh: list[str] = []
        self.wax_pg: list[str] = []
        self.active_sector: list[str] | None = None

        self.table_lookups = 0
        self.words_written = 0
        self.wax_glances = 0
        self.marker_moves = 0

    def _odometer_carry(self, wrapped_attr: str) -> None:
        w = self.widths
        if wrapped_attr == "p_start":
            nxt = self.p_2a + 1
            if nxt >= int(w["w_2a"]):
                nxt = 0
                self._odometer_carry("p_2a")
            self.p_2a = nxt
            self.marker_moves += 1
        elif wrapped_attr == "p_2a":
            nxt = self.p_2b + 1
            if nxt >= int(w["w_2b"]):
                nxt = 0
                self._odometer_carry("p_2b")
            self.p_2b = nxt
            self.marker_moves += 1
        elif wrapped_attr == "p_2b":
            nxt = self.p_3a + 1
            if nxt >= int(w["w_3a"]):
                nxt = 0
                self._odometer_carry("p_3a")
            self.p_3a = nxt
            self.marker_moves += 1
        elif wrapped_attr == "p_3a":
            nxt = self.p_3b + 1
            if nxt >= int(w["w_3b"]):
                nxt = 0
                self._odometer_carry("p_3b")
            self.p_3b = nxt
            self.marker_moves += 1
        elif wrapped_attr == "p_3b":
            nxt = self.p_start + 1
            if nxt >= int(w["w_start"]):
                nxt = 0
            self.p_start = nxt
            self.marker_moves += 1

    def _advance_quadrant(
        self,
        ptr_attr: str,
        width: int,
        comp_val: int,
        q1: int,
        q2: int,
        q3: int,
        allow_carry: bool,
    ) -> None:
        if comp_val < q1:
            step = 1
        elif comp_val < q2:
            step = 2
        elif comp_val < q3:
            step = 3
        else:
            step = 4
        nxt = getattr(self, ptr_attr) + step
        wrapped = False
        if nxt >= width:
            nxt -= width
            wrapped = True
        setattr(self, ptr_attr, nxt)
        self.marker_moves += 1
        if wrapped and allow_carry:
            self._odometer_carry(ptr_attr)

    def _advance_one(self, ptr_attr: str, width: int) -> None:
        nxt = getattr(self, ptr_attr) + 1
        if nxt >= width:
            nxt = 0
        setattr(self, ptr_attr, nxt)
        self.marker_moves += 1

    def _read_cell_step(self, row: list[str], ptr_attr: str) -> str:
        val = row[getattr(self, ptr_attr)]
        self.table_lookups += 1
        w = self.widths
        if ptr_attr == "p_start":
            self._advance_quadrant(
                "p_start", int(w["w_start"]), self.p_2a, 8, 16, 24, True
            )
        elif ptr_attr == "p_2a":
            self._advance_quadrant("p_2a", int(w["w_2a"]), self.p_3a, 5, 10, 15, True)
        elif ptr_attr == "p_2b":
            self._advance_quadrant(
                "p_2b", int(w["w_2b"]), self.p_start, 7, 15, 22, True
            )
        elif ptr_attr == "p_3a":
            self._advance_quadrant("p_3a", int(w["w_3a"]), self.p_2b, 6, 12, 18, True)
        elif ptr_attr == "p_3b":
            self._advance_quadrant("p_3b", int(w["w_3b"]), self.p_2a, 8, 16, 24, True)
        elif ptr_attr == "p_cls":
            self._advance_quadrant(
                "p_cls", int(w["w_cls"]), self.p_start, 7, 15, 22, False
            )
        elif ptr_attr == "p_ps":
            self._advance_one("p_ps", int(w["w_ps"]))
        elif ptr_attr == "p_turn":
            self._advance_one("p_turn", int(w["w_turn"]))
        return val

    def _read_int(self, row: list[int], ptr_attr: str, width: int) -> int:
        val = int(row[getattr(self, ptr_attr)])
        self.table_lookups += 1
        self._advance_one(ptr_attr, width)
        return val

    def setup_bifolium(
        self, qb: tuple[str, str], cur_ab: str, hand3: str, section: str
    ) -> None:
        sec_eff = "H" if (section == "T" and cur_ab == "A") else section
        sec2 = sec_eff if sec_eff in ("H", "S", "B") else "O"
        pile = (cur_ab, sec2)
        sh_cap = int(self.widths["wax_sh_cap"])
        sh_refresh = int(self.widths["wax_sh_refresh"])
        n_sectors = int(self.widths["n_sectors"])

        new_pile = self.cur_pile != pile
        if new_pile:
            self.cur_pile = pile
            sec_map = self.ctrl["section_start"]
            self.p_quire = int(sec_map.get(section if section in sec_map else sec2, 0))
            if self.p_quire >= n_sectors:
                self.p_quire = 0
            self.p_wax_sh = 6
            self.wax_sh = []
            self.marker_moves += 1
        else:
            step = 1 if sec2 == "H" else 2
            nxt = self.p_quire + step
            if nxt >= n_sectors:
                nxt -= n_sectors
            self.p_quire = nxt
            self.marker_moves += 1

        self.cur_bifolium = qb
        sec_row = self.ctrl["quire_wheel"][cur_ab][self.p_quire]
        self.active_sector = sec_row
        on_s = sec_row[0]
        cd_s = sec_row[1]

        if new_pile or len(self.wax_sh) < sh_cap:
            nxt_q = self.p_quire + 1
            if nxt_q >= n_sectors:
                nxt_q = 0
            sec_next = self.ctrl["quire_wheel"][cur_ab][nxt_q]
            self.wax_sh = [
                sec_row[2],
                sec_row[3],
                sec_row[4],
                sec_row[5],
                _join_stem_coda(on_s, cd_s),
                _join_stem_coda(on_s, "ol" if cur_ab == "A" else "edy"),
                sec_next[2],
                sec_next[3],
                sec_next[4],
                sec_next[5],
                _join_stem_coda(sec_next[0], sec_next[1]),
                _join_stem_coda(sec_next[0], "al" if cur_ab == "A" else "eedy"),
            ]
            self.p_wax_sh = 6
            self.wax_glances += sh_cap
        else:
            w_k1, _, _ = self.compose_word(
                cur_ab, hand3, role="medial", coda_override=cd_s
            )
            w_k2, _, _ = self.compose_word(
                cur_ab, hand3, role="medial", coda_override=cd_s
            )
            self.wax_sh[0] = sec_row[2]
            self.wax_sh[1] = sec_row[3]
            self.wax_sh[2] = sec_row[4]
            self.wax_sh[3] = sec_row[5]
            self.wax_sh[4] = w_k1
            self.wax_sh[5] = w_k2
            b_items = [sec_row[2], sec_row[3]]
            for idx_r in range(sh_refresh):
                if self.p_wax_sh < 6 or self.p_wax_sh >= sh_cap:
                    self.p_wax_sh = 6
                self.wax_sh[self.p_wax_sh] = b_items[idx_r]
                nxt_s = self.p_wax_sh + 1
                if nxt_s >= sh_cap:
                    nxt_s = 6
                self.p_wax_sh = nxt_s
                self.marker_moves += 1
            self.wax_glances += 6

    def _exec_cue(self, cue: str, prev_word: str, para_line1: set[str]) -> str | None:
        if cue == "*AGAIN":
            if prev_word and prev_word not in para_line1:
                self.wax_glances += 1
                return prev_word
            return None

        prev_y = prev_word.endswith("y")
        if cue == "*WAX_PG" and self.wax_pg:
            self.wax_glances += 1
            for _ in range(2):
                if self.p_wax_rd >= len(self.wax_pg):
                    self.p_wax_rd = 0
                cand = self.wax_pg[self.p_wax_rd]
                nxt = self.p_wax_rd + 1
                if nxt >= len(self.wax_pg):
                    nxt = 0
                self.p_wax_rd = nxt
                self.marker_moves += 1
                if cand == prev_word:
                    continue
                if prev_y and not cand.startswith(("qo", "o", "ch", "sh", "d")):
                    continue
                return cand
            return None

        if cue == "*WAX_SH" and self.wax_sh:
            self.wax_glances += 1
            for _ in range(2):
                if self.p_wax_rd >= len(self.wax_sh):
                    self.p_wax_rd = 0
                cand = self.wax_sh[self.p_wax_rd]
                nxt = self.p_wax_rd + 1
                if nxt >= len(self.wax_sh):
                    nxt = 0
                self.p_wax_rd = nxt
                self.marker_moves += 1
                if cand == prev_word:
                    continue
                if prev_y and not cand.startswith(("qo", "o", "ch", "sh", "d")):
                    continue
                return cand
            return None
        return None

    def _read_stage2(self, cur_ab: str, og: str) -> str:
        if og in G2_A_SET:
            return self._read_cell_step(self.core_card["G2_A"][cur_ab][og], "p_2a")
        return self._read_cell_step(self.core_card["G2_B"][cur_ab][og], "p_2b")

    def _read_stage3(self, cur_ab: str, cg: str) -> str:
        if cg in C3_A_SET:
            return self._read_cell_step(self.coda_card["C3_A"][cur_ab][cg], "p_3a")
        return self._read_cell_step(self.coda_card["C3_B"][cur_ab][cg], "p_3b")

    def compose_word(
        self,
        cur_ab: str,
        hand3: str,
        role: str,
        prev_word: str = "",
        prev_len: int = 3,
        prev_line_g0: str = "",
        coda_override: str | None = None,
        para_line1: set[str] | None = None,
        is_closing_zone: bool = False,
        is_para_last: bool = False,
    ) -> tuple[str, str, str]:
        pl1 = para_line1 or set()
        raw_s1 = ""
        if role == "para_start":
            row_s1 = self.start_card["para_start"][hand3]
            raw_s1 = self._read_cell_step(row_s1, "p_ps")
            if raw_s1.endswith(".") and _glyph_len(raw_s1[:-1]) <= 3:
                nxt_s1 = self._read_cell_step(row_s1, "p_ps")
                if not nxt_s1.endswith("."):
                    raw_s1 = nxt_s1
        elif role == "line_first":
            row_lf = self.start_card["line_first"][hand3]
            if prev_line_g0 in self.top8_set:
                rc = self._read_cell_step(
                    self.turn_ring["rows"][prev_line_g0], "p_turn"
                )
                raw_s1 = self._read_cell_step(row_lf, "p_start") if rc == "*LF" else rc
            else:
                raw_s1 = self._read_cell_step(row_lf, "p_start")
            if raw_s1.endswith(".") and _glyph_len(raw_s1[:-1]) <= 3:
                nxt_s1 = self._read_cell_step(row_lf, "p_start")
                if not nxt_s1.endswith("."):
                    raw_s1 = nxt_s1
        elif role == "pos1":
            if prev_word.endswith("y"):
                raw_s1 = self._read_cell_step(
                    self.start_card["sandhi"][cur_ab]["y"], "p_start"
                )
            else:
                raw_s1 = self._read_cell_step(
                    self.start_card["pos1"][cur_ab], "p_start"
                )
        else:
            skey = _sandhi_key(prev_word)
            raw_s1 = self._read_cell_step(
                self.start_card["sandhi"][cur_ab][skey], "p_start"
            )

        if raw_s1.startswith("*"):
            if "|" in raw_s1:
                cue_part, fb_part = raw_s1.split("|", 1)
            else:
                cue_part, fb_part = raw_s1, "o"
            if (not is_closing_zone) and (coda_override is None):
                if cue_part == "*DITTO":
                    old_g0 = _first_glyph(prev_word) if prev_word else ""
                    tail = prev_word[len(old_g0) :] if old_g0 else ""
                    if len(tail) >= 2:
                        d_cell = self._read_cell_step(
                            self.start_card["sandhi"][cur_ab]["*"], "p_start"
                        )
                        if "|" in d_cell:
                            d_cell = d_cell.split("|", 1)[1]
                        pref = _first_glyph(d_cell.rstrip(".^!"))
                        if pref and pref != old_g0 and pref[0] != prev_word[0]:
                            cand_d = pref + tail
                            if cand_d not in pl1:
                                return cand_d, pref, _first_glyph(cand_d)
                else:
                    cw = self._exec_cue(cue_part, prev_word, pl1)
                    if cw is not None:
                        return cw, _first_glyph(cw), _first_glyph(cw)
            raw_s1 = fb_part

        has_volv_hat = False
        if raw_s1.endswith("^"):
            raw_s1 = raw_s1[:-1]
            if (
                (not is_closing_zone)
                and (coda_override is None)
                and self.active_sector is not None
            ):
                has_volv_hat = True
                self.wax_glances += 1
                raw_s1 = self.active_sector[0]

        if raw_s1.endswith((".", "!")):
            whole_w = raw_s1[:-1]
            if is_closing_zone:
                raw_s1 = _first_glyph(whole_w) or "d"
            elif coda_override is not None:
                return whole_w, _first_glyph(whole_w), _first_glyph(whole_w)
            else:
                if role == "medial" and whole_w == prev_word and whole_w not in pl1:
                    whole_w = _first_glyph(whole_w)
                g0_w = _first_glyph(whole_w)
                return whole_w, g0_w, g0_w

        on = raw_s1
        if coda_override is not None:
            w_ov = _join_stem_coda(on, coda_override)
            return w_ov, _first_glyph(w_ov), on

        cls_row = (
            self.coda_card["para_last"][hand3]
            if is_para_last
            else self.coda_card["closing"][hand3]
        )
        og = _onset_group(on)
        c2 = self._read_stage2(cur_ab, og)

        if c2.endswith("."):
            short_start = (
                role in ("line_first", "para_start") and _glyph_len(on + c2[:-1]) <= 3
            )
            short_middle = (
                role == "medial"
                and not is_closing_zone
                and prev_len >= 5
                and len(c2) <= 2
            )
            if short_start or short_middle:
                c2 = self._read_stage2(cur_ab, og)

        if c2.endswith("."):
            if is_closing_zone:
                cd_c = self._read_cell_step(cls_row, "p_cls")
                base = (
                    _first_glyph(on)
                    if (_glyph_len(on) >= 3 and cd_c.endswith(("m", "g")))
                    else on
                )
                w_cl = _join_stem_coda(base, cd_c)
                if role == "medial" and w_cl == prev_word:
                    cd_c = self._read_cell_step(cls_row, "p_cls")
                    base = (
                        _first_glyph(on)
                        if (_glyph_len(on) >= 3 and cd_c.endswith(("m", "g")))
                        else on
                    )
                    w_cl = _join_stem_coda(base, cd_c)
                return w_cl, _first_glyph(w_cl), base

            rhyme = c2[:-1]
            if role == "medial" and (on + rhyme) == prev_word:
                c2_b = self._read_stage2(cur_ab, og)
                if c2_b.endswith("."):
                    rhyme = c2_b[:-1]
                else:
                    c2 = c2_b
            if c2.endswith("."):
                w2_out = _join_stem_coda(on, rhyme)
                return w2_out, _first_glyph(w2_out), on

        stem_buf = on
        cur_piece = c2
        if cur_piece.endswith("+"):
            piece1 = cur_piece[:-1]
            if role == "medial" and (not is_closing_zone) and prev_len <= 2:
                cur_piece = piece1
            else:
                stem_buf = _join_stem_coda(stem_buf, piece1)
                og_next = _onset_group(piece1)
                nxt2 = self._read_stage2(cur_ab, og_next)
                if nxt2.endswith("."):
                    if is_closing_zone:
                        cd_c = self._read_cell_step(cls_row, "p_cls")
                        base = (
                            _first_glyph(stem_buf)
                            if (_glyph_len(stem_buf) >= 3 and cd_c.endswith(("m", "g")))
                            else stem_buf
                        )
                        w_cl = _join_stem_coda(base, cd_c)
                        return w_cl, _first_glyph(w_cl), base
                    w_ext = _join_stem_coda(stem_buf, nxt2[:-1])
                    return w_ext, _first_glyph(w_ext), stem_buf
                cur_piece = nxt2.rstrip("+")

        stem_mid = _join_stem_coda(stem_buf, cur_piece)
        cg = _core_group(cur_piece)

        if is_closing_zone:
            cd_c = self._read_cell_step(cls_row, "p_cls")
            base = (
                _first_glyph(stem_mid)
                if (_glyph_len(stem_mid) >= 3 and cd_c.endswith(("m", "g")))
                else stem_mid
            )
            w_cl = _join_stem_coda(base, cd_c)
            if role == "medial" and w_cl == prev_word:
                cd_c = self._read_cell_step(cls_row, "p_cls")
                base = (
                    _first_glyph(stem_mid)
                    if (_glyph_len(stem_mid) >= 3 and cd_c.endswith(("m", "g")))
                    else stem_mid
                )
                w_cl = _join_stem_coda(base, cd_c)
            return w_cl, _first_glyph(w_cl), base

        c3 = self._read_stage3(cur_ab, cg)
        coda3 = c3.removesuffix(".")
        if role == "medial" and _join_stem_coda(stem_mid, coda3) == prev_word:
            c3 = self._read_stage3(cur_ab, cg)
            coda3 = c3.removesuffix(".")

        if (
            has_volv_hat and self.active_sector is not None and not is_closing_zone
        ) and (not coda3.startswith("e")):
            coda3 = self.active_sector[1]

        w_final = _join_stem_coda(stem_mid, coda3)
        return w_final, _first_glyph(w_final), stem_mid

    def close_slate_word(
        self,
        last_stem: str,
        hand3: str,
        prev_word: str,
        rem_room: int,
        is_para_last: bool,
    ) -> str | None:
        row = (
            self.coda_card["para_last"][hand3]
            if is_para_last
            else self.coda_card["closing"][hand3]
        )
        cd = self._read_cell_step(row, "p_cls")
        base = (
            _first_glyph(last_stem)
            if (_glyph_len(last_stem) >= 3 and cd.endswith(("m", "g")))
            else last_stem
        )
        cand = _join_stem_coda(base, cd)
        if _glyph_len(cand) > rem_room:
            cand = _join_stem_coda(_first_glyph(last_stem), cd)
        if cand != prev_word and 1 <= _glyph_len(cand) <= rem_room:
            return cand
        return None


def _simulate(
    cards_doc: dict[str, Any], layout: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    w_cfg = cards_doc["widths"]
    pg_cap = int(w_cfg["wax_pg_cap"])
    pg_pin = int(w_cfg["wax_pg_pin"])
    w_marg = int(w_cfg["w_marg"])

    hand_folios: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in layout:
        h = f["hand"] if f["hand"] in ("1", "2", "3", "4", "5", "@") else "1"
        hand_folios[h].append(f)

    engines: dict[str, Scribe] = {}
    records_by_fid: dict[str, list[dict[str, Any]]] = {}

    for h in sorted(hand_folios.keys()):
        eng = Scribe(cards_doc)
        engines[h] = eng
        h3 = h if h in HANDS3 else "1"

        pile_order: list[tuple[str, str]] = []
        pile_bifolia: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        qb_folios: dict[
            tuple[tuple[str, str], tuple[str, str]], list[dict[str, Any]]
        ] = defaultdict(list)

        for f in hand_folios[h]:
            cur_ab = f["currier"] if f["currier"] in ("A", "B") else "A"
            sec = f["section"]
            sec_eff = "H" if (sec == "T" and cur_ab == "A") else sec
            sec2 = sec_eff if sec_eff in ("H", "S", "B") else "O"
            pile = (cur_ab, sec2)
            qb = (f["quire"], f["bifolium"])
            if pile not in pile_order:
                pile_order.append(pile)
            if qb not in pile_bifolia[pile]:
                pile_bifolia[pile].append(qb)
            qb_folios[(pile, qb)].append(f)

        for pile in pile_order:
            for qb in pile_bifolia[pile]:
                for f in qb_folios[(pile, qb)]:
                    fid = f["folio"]
                    cur_ab = f["currier"] if f["currier"] in ("A", "B") else "A"
                    sec = f["section"]

                    if eng.cur_pile != pile or eng.cur_bifolium != qb:
                        eng.setup_bifolium(qb, cur_ab, h3, sec)

                    eng.wax_pg = []
                    eng.p_wax_pg = pg_pin
                    para_line1_words: set[str] = set()
                    para_head_seen = False
                    cur_para = None
                    prev_line_g0 = ""
                    m_beats = eng.ctrl["margin_beats"][h3]
                    folio_recs: list[dict[str, Any]] = []

                    for ln in f["lines"]:
                        lt = ln["line_type"]
                        para = ln["para"]
                        if para is None:
                            nw = ln["n_words"] or 1
                            toks: list[str] = []
                            pw = ""
                            pl = 3
                            for _ in range(nw):
                                w, _, _ = eng.compose_word(
                                    cur_ab, h3, role="medial", prev_word=pw, prev_len=pl
                                )
                                eng.words_written += 1
                                toks.append(w)
                                pw = w
                                pl = _glyph_len(w)
                            folio_recs.append(
                                {
                                    "folio": fid,
                                    "section": sec,
                                    "currier": f["currier"],
                                    "hand": f["hand"],
                                    "line_type": lt,
                                    "tokens": toks,
                                }
                            )
                            continue

                        if para != cur_para:
                            para_line1_words = set()
                            para_head_seen = False
                            cur_para = para
                            prev_line_g0 = ""

                        is_para_head = bool(ln["is_true_para_start"])
                        is_para_last = bool(ln["para_last_line"])
                        limit = (
                            int(ln["w_glyph"])
                            if is_para_last
                            else int(ln["avail_glyph"])
                        )

                        role0 = "para_start" if is_para_head else "line_first"
                        w0, g0_first, stem0 = eng.compose_word(
                            cur_ab,
                            h3,
                            role=role0,
                            prev_line_g0=prev_line_g0,
                            para_line1=para_line1_words,
                        )
                        if _glyph_len(w0) > max(1, limit):
                            w0 = g0_first
                            stem0 = g0_first
                        row: list[str] = [w0]
                        stems: list[str] = [stem0]
                        was_cls: list[bool] = [False]
                        written_w = _glyph_len(w0)
                        prev_len = written_w
                        prev_line_g0 = g0_first
                        eng.words_written += 1

                        beat = eng._read_int(m_beats, "p_marg", w_marg)

                        while True:
                            cur_s = limit - written_w
                            if cur_s <= 1:
                                break
                            if (not is_para_last) and cur_s <= beat:
                                break

                            r = cur_s - 1
                            pos_idx = len(row)
                            pw = row[-1]
                            role = "pos1" if pos_idx == 1 else "medial"

                            if is_para_last:
                                closing_zone = (pos_idx >= 2) and (cur_s <= 4)
                            else:
                                closing_zone = (pos_idx >= 2) and (cur_s <= beat + 3)

                            cand, _, c_stem = eng.compose_word(
                                cur_ab,
                                h3,
                                role=role,
                                prev_word=pw,
                                prev_len=prev_len,
                                para_line1=para_line1_words,
                                is_closing_zone=closing_zone,
                                is_para_last=is_para_last,
                            )
                            clen = _glyph_len(cand)
                            if clen > r:
                                if is_para_last and pos_idx < 2 and r >= 1:
                                    cand = _first_glyph(cand)
                                    c_stem = cand
                                    clen = 1
                                else:
                                    break

                            row.append(cand)
                            stems.append(c_stem)
                            was_cls.append(closing_zone)
                            written_w += 1 + clen
                            prev_len = clen
                            eng.words_written += 1

                        if len(row) >= 3 and (not was_cls[-1]):
                            old_last = row[-1]
                            L_old = _glyph_len(old_last)
                            written_before = written_w - (1 + L_old)
                            rem_last = max(L_old, limit - written_before - 1)
                            closed = eng.close_slate_word(
                                stems[-1],
                                h3,
                                row[-2],
                                rem_room=rem_last,
                                is_para_last=is_para_last,
                            )
                            if closed is not None:
                                row[-1] = closed

                        if (not para_head_seen) and len(row) >= 4:
                            para_line1_words.update(row[:12])
                            para_head_seen = True
                        elif not is_para_head:
                            admitted_rolling = False
                            for p_i in range(1, len(row)):
                                tok = row[p_i]
                                if (
                                    p_i == len(row) - 1
                                    and not is_para_last
                                    and tok.endswith(("m", "g"))
                                ):
                                    continue
                                if (
                                    _glyph_len(tok) <= 6
                                    and tok not in para_line1_words
                                    and tok not in eng.wax_pg
                                ):
                                    if len(eng.wax_pg) < pg_pin:
                                        eng.wax_pg.append(tok)
                                        eng.wax_glances += 1
                                    elif not admitted_rolling:
                                        if len(eng.wax_pg) < pg_cap:
                                            eng.wax_pg.append(tok)
                                        else:
                                            eng.wax_pg[eng.p_wax_pg] = tok
                                            nxt_pg = eng.p_wax_pg + 1
                                            if nxt_pg >= pg_cap:
                                                nxt_pg = pg_pin
                                            eng.p_wax_pg = nxt_pg
                                            eng.marker_moves += 1
                                        admitted_rolling = True

                        folio_recs.append(
                            {
                                "folio": fid,
                                "section": sec,
                                "currier": f["currier"],
                                "hand": f["hand"],
                                "line_type": lt,
                                "tokens": row,
                            }
                        )

                    records_by_fid[fid] = folio_recs

    records: list[dict[str, Any]] = []
    for f in layout:
        fid = f["folio"]
        records.extend(records_by_fid.get(fid, []))

    counters = {
        "table_lookups": sum(e.table_lookups for e in engines.values()),
        "words_written": sum(e.words_written for e in engines.values()),
        "wax_glances": sum(e.wax_glances for e in engines.values()),
        "marker_moves": sum(e.marker_moves for e in engines.values()),
    }
    return records, counters


def run() -> tuple[list[dict], dict[str, int]]:
    """Return all generated lines and counters, including non-paragraph lines."""
    cards = json.loads((HERE / "cards.json").read_text(encoding="utf-8"))
    return _simulate(cards, layout())


def generate() -> list[dict]:
    """Return lines in page and transcription order."""
    return run()[0]
