#include "ngram_sam.h"
#include <stdlib.h>
#include <string.h>

#define NC_SAM_LINK_WALK_CAP 512
#define NC_SAM_TOPO_BATCH_THRESH 64

static inline uint32_t nc_sam_hash(int32_t state, int32_t tok)
{
    uint64_t k = ((uint64_t)(uint32_t)state << 32) | (uint32_t)tok;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (uint32_t)k;
}

static uint32_t nc_sam_next_pow2(size_t v)
{
    uint32_t p = 1024;
    while ((size_t)p < v && p < (1u << 26)) p <<= 1;
    return p;
}

static void nc_sam_undo_clear(nc_sam_t *s)
{
    s->undo_active = 0;
    s->n_undo_states = 0;
    s->n_undo_edges = 0;
    s->n_undo_ht = 0;
    s->ckpt_seq_len = 0;
    s->ckpt_n_states = 0;
    s->ckpt_n_edges = 0;
    s->ckpt_last = 0;
}

static inline void nc_sam_log_state(nc_sam_t *s, int32_t u)
{
    if (!s->undo_active || u >= s->ckpt_n_states) return;
    if (s->n_undo_states >= s->cap_undo_states) {
        size_t nc = s->cap_undo_states ? s->cap_undo_states * 2 : 1024;
        nc_sam_undo_state_t *p = realloc(s->undo_states, nc * sizeof(nc_sam_undo_state_t));
        if (!p) { nc_sam_undo_clear(s); return; }
        s->undo_states = p;
        s->cap_undo_states = nc;
    }
    s->undo_states[s->n_undo_states].idx = u;
    s->undo_states[s->n_undo_states].prev = s->states[u];
    s->n_undo_states++;
}

static inline void nc_sam_log_edge(nc_sam_t *s, int32_t eidx)
{
    if (!s->undo_active || eidx >= s->ckpt_n_edges) return;
    if (s->n_undo_edges >= s->cap_undo_edges) {
        size_t nc = s->cap_undo_edges ? s->cap_undo_edges * 2 : 1024;
        nc_sam_undo_edge_t *p = realloc(s->undo_edges, nc * sizeof(nc_sam_undo_edge_t));
        if (!p) { nc_sam_undo_clear(s); return; }
        s->undo_edges = p;
        s->cap_undo_edges = nc;
    }
    s->undo_edges[s->n_undo_edges].idx = eidx;
    s->undo_edges[s->n_undo_edges].prev_to = s->edges[eidx].to;
    s->n_undo_edges++;
}

static inline void nc_sam_log_ht(nc_sam_t *s, uint32_t slot)
{
    if (!s->undo_active) return;
    if (s->n_undo_ht >= s->cap_undo_ht) {
        size_t nc = s->cap_undo_ht ? s->cap_undo_ht * 2 : 2048;
        uint32_t *p = realloc(s->undo_ht, nc * sizeof(uint32_t));
        if (!p) { nc_sam_undo_clear(s); return; }
        s->undo_ht = p;
        s->cap_undo_ht = nc;
    }
    s->undo_ht[s->n_undo_ht++] = slot;
}

static int nc_sam_rehash(nc_sam_t *s, uint32_t new_cap)
{
    nc_sam_ht_slot_t *nht = malloc((size_t)new_cap * sizeof(nc_sam_ht_slot_t));
    if (!nht) return -1;
    memset(nht, 0xFF, (size_t)new_cap * sizeof(nc_sam_ht_slot_t));
    uint32_t mask = new_cap - 1;
    for (int32_t st = 0; st < s->n_states; st++) {
        for (int32_t e = s->states[st].first_edge; e != -1; e = s->edges[e].next_in_state) {
            int32_t tok = s->edges[e].tok;
            uint32_t slot = nc_sam_hash(st, tok) & mask;
            while (nht[slot].state != -1) slot = (slot + 1) & mask;
            nht[slot].state = st;
            nht[slot].tok = tok;
            nht[slot].edge_idx = e;
        }
    }
    free(s->ht);
    s->ht = nht;
    s->ht_cap = new_cap;
    s->ht_mask = mask;
    nc_sam_undo_clear(s);
    return 0;
}

static int nc_sam_ensure_cap(nc_sam_t *s, size_t need_seq)
{
    if (need_seq <= s->seq_cap) return 0;
    size_t ncap = s->seq_cap ? s->seq_cap : 1024;
    while (ncap < need_seq) ncap *= 2;
    size_t n_st_cap = 2 * ncap + 8;
    size_t n_ed_cap = 3 * ncap + 16;

    int32_t *nseq = realloc(s->seq, ncap * sizeof(int32_t));
    if (!nseq) return -1;
    s->seq = nseq;
    s->seq_cap = ncap;

    nc_sam_state_t *nst = realloc(s->states, n_st_cap * sizeof(nc_sam_state_t));
    if (!nst) return -1;
    s->states = nst;
    s->state_cap = (int32_t)n_st_cap;

    nc_sam_edge_t *ned = realloc(s->edges, n_ed_cap * sizeof(nc_sam_edge_t));
    if (!ned) return -1;
    s->edges = ned;
    s->edge_cap = (int32_t)n_ed_cap;

    uint32_t need_ht = nc_sam_next_pow2(n_ed_cap * 2 + n_ed_cap / 2);
    if (need_ht > s->ht_cap) {
        if (nc_sam_rehash(s, need_ht) != 0) return -1;
    }
    return 0;
}

static inline int32_t nc_sam_find_edge_idx(const nc_sam_t *s, int32_t state, int32_t tok)
{
    uint32_t slot = nc_sam_hash(state, tok) & s->ht_mask;
    for (;;) {
        int32_t hs = s->ht[slot].state;
        if (hs == -1) return -1;
        if (hs == state && s->ht[slot].tok == tok) return s->ht[slot].edge_idx;
        slot = (slot + 1) & s->ht_mask;
    }
}

static inline int32_t nc_sam_get_edge(const nc_sam_t *s, int32_t state, int32_t tok)
{
    int32_t eidx = nc_sam_find_edge_idx(s, state, tok);
    return eidx >= 0 ? s->edges[eidx].to : -1;
}

static inline int nc_sam_add_edge(nc_sam_t *s, int32_t state, int32_t tok, int32_t to)
{
    if ((uint32_t)(s->n_edges + 1) * 2 >= s->ht_cap) {
        if (nc_sam_rehash(s, s->ht_cap * 2) != 0) return -1;
    }
    nc_sam_log_state(s, state);
    int32_t eidx = s->n_edges++;
    s->edges[eidx].tok = tok;
    s->edges[eidx].to = to;
    s->edges[eidx].next_in_state = s->states[state].first_edge;
    s->states[state].first_edge = eidx;

    uint32_t slot = nc_sam_hash(state, tok) & s->ht_mask;
    while (s->ht[slot].state != -1) slot = (slot + 1) & s->ht_mask;
    nc_sam_log_ht(s, slot);
    s->ht[slot].state = state;
    s->ht[slot].tok = tok;
    s->ht[slot].edge_idx = eidx;
    return 0;
}

static inline void nc_sam_set_edge(nc_sam_t *s, int32_t state, int32_t tok, int32_t to)
{
    int32_t eidx = nc_sam_find_edge_idx(s, state, tok);
    if (eidx >= 0) {
        nc_sam_log_edge(s, eidx);
        s->edges[eidx].to = to;
    }
}

static inline void nc_sam_merge_pos(nc_sam_state_t *st, int32_t pos)
{
    if (pos < 0 || pos == st->end_pos0 || pos == st->end_pos1 || pos == st->end_pos2) return;
    if (pos > st->end_pos0) {
        st->end_pos2 = st->end_pos1;
        st->end_pos1 = st->end_pos0;
        st->end_pos0 = pos;
    } else if (pos > st->end_pos1) {
        st->end_pos2 = st->end_pos1;
        st->end_pos1 = pos;
    } else if (pos > st->end_pos2) {
        st->end_pos2 = pos;
    }
}

static void nc_sam_update_last_match(nc_sam_t *s)
{
    if (s->seq_len == 0 || s->last <= 0) {
        s->last_match_len = 0;
        s->last_match_end = -1;
        s->last_match_state = 0;
        s->last_match_occ = 0;
        return;
    }
    int32_t idx = (int32_t)s->seq_len - 1;
    int32_t u = s->states[s->last].link;
    if (u <= 0) {
        s->last_match_len = 0;
        s->last_match_end = -1;
        s->last_match_state = 0;
        s->last_match_occ = 0;
        return;
    }
    int32_t mlen = s->states[u].len;
    int32_t e1 = (s->states[u].end_pos0 < idx) ? s->states[u].end_pos0 : s->states[u].end_pos1;
    int32_t e2 = (s->states[u].end_pos0 < idx) ? s->states[u].end_pos1 : s->states[u].end_pos2;
    if (e1 == idx - 1 && mlen < 4 && e2 >= 0 && e2 < idx - 1) {
        e1 = e2;
    }
    int32_t occ = s->states[u].occ_count;
    if (s->states[u].end_pos0 == idx && occ > 0) occ--;
    s->last_match_len = mlen;
    s->last_match_end = e1;
    s->last_match_state = u;
    s->last_match_occ = occ;
}

static int nc_sam_propagate_topo(nc_sam_t *s)
{
    int32_t nst = s->n_states;
    if (nst <= 1) {
        nc_sam_update_last_match(s);
        return 0;
    }
    size_t max_len = s->seq_len;
    if (max_len + 1 > s->topo_cnt_cap) {
        size_t nc = max_len + 256;
        int32_t *p = realloc(s->topo_cnt, nc * sizeof(int32_t));
        if (!p) return -1;
        s->topo_cnt = p;
        s->topo_cnt_cap = nc;
    }
    if ((size_t)nst > s->topo_ord_cap) {
        size_t nc = (size_t)nst + 256;
        int32_t *p = realloc(s->topo_ord, nc * sizeof(int32_t));
        if (!p) return -1;
        s->topo_ord = p;
        s->topo_ord_cap = nc;
    }

    memset(s->topo_cnt, 0, (max_len + 1) * sizeof(int32_t));
    for (int32_t i = 0; i < nst; i++) {
        nc_sam_state_t *st = &s->states[i];
        st->end_pos0 = st->orig_pos;
        st->end_pos1 = -1;
        st->end_pos2 = -1;
        st->occ_count = (st->orig_pos >= 0) ? 1 : 0;
        s->topo_cnt[st->len]++;
    }
    for (size_t l = 1; l <= max_len; l++) {
        s->topo_cnt[l] += s->topo_cnt[l - 1];
    }
    for (int32_t i = nst - 1; i >= 0; i--) {
        int32_t pos = --s->topo_cnt[s->states[i].len];
        s->topo_ord[pos] = i;
    }
    for (int32_t i = nst - 1; i >= 1; i--) {
        int32_t u = s->topo_ord[i];
        int32_t p = s->states[u].link;
        if (p <= 0) continue;
        nc_sam_state_t *su = &s->states[u];
        nc_sam_state_t *sp = &s->states[p];
        sp->occ_count += su->occ_count;
        if (su->end_pos0 >= 0) nc_sam_merge_pos(sp, su->end_pos0);
        if (su->end_pos1 >= 0) nc_sam_merge_pos(sp, su->end_pos1);
        if (su->end_pos2 >= 0) nc_sam_merge_pos(sp, su->end_pos2);
    }
    nc_sam_update_last_match(s);
    return 0;
}

static int nc_sam_append_core(nc_sam_t *s, int32_t tok, int walk_links)
{
    if (s->seq_len + 1 > s->seq_cap) {
        if (nc_sam_ensure_cap(s, s->seq_len + 1) != 0) return -1;
    }

    int32_t idx = (int32_t)s->seq_len;
    s->seq[s->seq_len++] = tok;

    int32_t cur = s->n_states++;
    s->states[cur].len = s->states[s->last].len + 1;
    s->states[cur].link = 0;
    s->states[cur].orig_pos = idx;
    s->states[cur].end_pos0 = idx;
    s->states[cur].end_pos1 = -1;
    s->states[cur].end_pos2 = -1;
    s->states[cur].occ_count = 1;
    s->states[cur].first_edge = -1;

    int32_t p = s->last;
    while (p != -1 && nc_sam_get_edge(s, p, tok) == -1) {
        if (nc_sam_add_edge(s, p, tok, cur) != 0) return -1;
        p = s->states[p].link;
    }

    if (p == -1) {
        s->states[cur].link = 0;
    } else {
        int32_t q = nc_sam_get_edge(s, p, tok);
        if (s->states[p].len + 1 == s->states[q].len) {
            s->states[cur].link = q;
        } else {
            int32_t clone = s->n_states++;
            s->states[clone].len = s->states[p].len + 1;
            s->states[clone].link = s->states[q].link;
            s->states[clone].orig_pos = -1;
            if (walk_links) {
                s->states[clone].end_pos0 = s->states[q].end_pos0;
                s->states[clone].end_pos1 = s->states[q].end_pos1;
                s->states[clone].end_pos2 = s->states[q].end_pos2;
                s->states[clone].occ_count = s->states[q].occ_count;
            } else {
                s->states[clone].end_pos0 = -1;
                s->states[clone].end_pos1 = -1;
                s->states[clone].end_pos2 = -1;
                s->states[clone].occ_count = 0;
            }
            s->states[clone].first_edge = -1;
            for (int32_t e = s->states[q].first_edge; e != -1; e = s->edges[e].next_in_state) {
                if (nc_sam_add_edge(s, clone, s->edges[e].tok, s->edges[e].to) != 0) return -1;
            }
            while (p != -1 && nc_sam_get_edge(s, p, tok) == q) {
                nc_sam_set_edge(s, p, tok, clone);
                p = s->states[p].link;
            }
            nc_sam_log_state(s, q);
            s->states[q].link = clone;
            s->states[cur].link = clone;
        }
    }

    s->last = cur;

    if (walk_links) {
        int32_t u = s->states[cur].link;
        for (int steps = 0; u > 0 && steps < NC_SAM_LINK_WALK_CAP; steps++) {
            nc_sam_state_t *su = &s->states[u];
            if (su->end_pos0 != idx) {
                nc_sam_log_state(s, u);
                su = &s->states[u];
                su->end_pos2 = su->end_pos1;
                su->end_pos1 = su->end_pos0;
                su->end_pos0 = idx;
                su->occ_count++;
            }
            u = su->link;
        }
        nc_sam_update_last_match(s);
    }
    return 0;
}

int nc_sam_init(nc_sam_t *s, size_t initial_cap)
{
    memset(s, 0, sizeof(*s));
    if (initial_cap < 1024) initial_cap = 1024;
    return nc_sam_reset(s, initial_cap);
}

void nc_sam_free(nc_sam_t *s)
{
    if (!s) return;
    free(s->seq);
    free(s->states);
    free(s->edges);
    free(s->ht);
    free(s->topo_cnt);
    free(s->topo_ord);
    free(s->undo_states);
    free(s->undo_edges);
    free(s->undo_ht);
    memset(s, 0, sizeof(*s));
}

int nc_sam_reset(nc_sam_t *s, size_t expected_cap)
{
    if (expected_cap < 1024) expected_cap = 1024;
    nc_sam_undo_clear(s);
    s->seq_len = 0;
    s->n_states = 0;
    s->n_edges = 0;
    s->last = 0;
    s->last_match_len = 0;
    s->last_match_end = -1;
    s->last_match_state = 0;
    s->last_match_occ = 0;
    if (nc_sam_ensure_cap(s, expected_cap) != 0) return -1;
    memset(s->ht, 0xFF, (size_t)s->ht_cap * sizeof(nc_sam_ht_slot_t));
    s->n_states = 1;
    s->states[0].len = 0;
    s->states[0].link = -1;
    s->states[0].orig_pos = -1;
    s->states[0].end_pos0 = -1;
    s->states[0].end_pos1 = -1;
    s->states[0].end_pos2 = -1;
    s->states[0].occ_count = 0;
    s->states[0].first_edge = -1;
    return 0;
}

void nc_sam_checkpoint(nc_sam_t *s)
{
    if (!s) return;
    s->n_undo_states = 0;
    s->n_undo_edges = 0;
    s->n_undo_ht = 0;
    s->ckpt_seq_len = s->seq_len;
    s->ckpt_n_states = s->n_states;
    s->ckpt_n_edges = s->n_edges;
    s->ckpt_last = s->last;
    s->undo_active = 1;
}

int nc_sam_rollback(nc_sam_t *s)
{
    if (!s || !s->undo_active) return -1;
    for (size_t i = 0; i < s->n_undo_ht; i++) {
        uint32_t slot = s->undo_ht[i];
        s->ht[slot].state = -1;
        s->ht[slot].tok = -1;
        s->ht[slot].edge_idx = -1;
    }
    for (size_t i = s->n_undo_edges; i > 0; i--) {
        nc_sam_undo_edge_t ue = s->undo_edges[i - 1];
        s->edges[ue.idx].to = ue.prev_to;
    }
    for (size_t i = s->n_undo_states; i > 0; i--) {
        nc_sam_undo_state_t us = s->undo_states[i - 1];
        s->states[us.idx] = us.prev;
    }
    s->seq_len = s->ckpt_seq_len;
    s->n_states = s->ckpt_n_states;
    s->n_edges = s->ckpt_n_edges;
    s->last = s->ckpt_last;
    nc_sam_undo_clear(s);
    nc_sam_update_last_match(s);
    return 0;
}

int nc_sam_append(nc_sam_t *s, int32_t tok)
{
    return nc_sam_append_core(s, tok, 1);
}

int nc_sam_append_batch(nc_sam_t *s, const int32_t *toks, size_t n)
{
    if (n == 0) return 0;
    if (s->seq_len + n > s->seq_cap) {
        if (nc_sam_ensure_cap(s, s->seq_len + n) != 0) return -1;
    }
    if (s->undo_active || n <= NC_SAM_TOPO_BATCH_THRESH) {
        for (size_t i = 0; i < n; i++) {
            if (nc_sam_append_core(s, toks[i], 1) != 0) return -1;
        }
        return 0;
    }
    for (size_t i = 0; i < n; i++) {
        if (nc_sam_append_core(s, toks[i], 0) != 0) return -1;
    }
    return nc_sam_propagate_topo(s);
}

int nc_sam_sync_prompt(nc_sam_t *s, const int32_t *prompt_ids, size_t n_prompt)
{
    if (!s || !prompt_ids) return -1;
    if (s->seq_len > 0 && s->seq_len <= n_prompt &&
        memcmp(s->seq, prompt_ids, s->seq_len * sizeof(int32_t)) == 0) {
        nc_sam_undo_clear(s);
        size_t delta = n_prompt - s->seq_len;
        if (delta > 0) {
            if (nc_sam_ensure_cap(s, n_prompt + 4096) != 0) return -1;
            if (nc_sam_append_batch(s, prompt_ids + s->seq_len, delta) != 0) return -1;
        }
        nc_sam_checkpoint(s);
        return 0;
    }
    if (s->undo_active && s->ckpt_seq_len > 0 && s->ckpt_seq_len <= n_prompt &&
        memcmp(s->seq, prompt_ids, s->ckpt_seq_len * sizeof(int32_t)) == 0) {
        if (nc_sam_rollback(s) == 0) {
            size_t delta = n_prompt - s->seq_len;
            if (delta > 0) {
                if (nc_sam_ensure_cap(s, n_prompt + 4096) != 0) return -1;
                if (delta <= 1024) {
                    for (size_t i = 0; i < delta; i++) {
                        if (nc_sam_append_core(s, prompt_ids[s->seq_len], 1) != 0) return -1;
                    }
                } else {
                    if (nc_sam_append_batch(s, prompt_ids + s->seq_len, delta) != 0) return -1;
                }
            }
            nc_sam_checkpoint(s);
            return 0;
        }
    }
    if (nc_sam_reset(s, n_prompt + 4096) != 0) return -1;
    if (nc_sam_append_batch(s, prompt_ids, n_prompt) != 0) return -1;
    nc_sam_checkpoint(s);
    return 0;
}

static int nc_sam_extract(const nc_sam_t *s, int32_t match_end, int32_t match_len,
                          int allow_periodic, int max_draft, int32_t *out_draft)
{
    if (match_end < 0 || max_draft <= 0) return 0;
    int32_t seq_n = (int32_t)s->seq_len;
    if (match_end >= seq_n - 1) return 0;
    int32_t period = (seq_n - 1) - match_end;
    int n = 0;
    for (int j = 0; j < max_draft; j++) {
        int32_t pos = match_end + 1 + j;
        if (pos < seq_n) {
            out_draft[n++] = s->seq[pos];
        } else if (allow_periodic && match_len >= 4 && period >= 2) {
            out_draft[n] = out_draft[n - period];
            n++;
        } else {
            break;
        }
    }
    return n;
}

static void nc_sam_pick_ends(const nc_sam_state_t *st, int32_t limit_excl,
                             int32_t *out_e1, int32_t *out_e2, int32_t *out_occ)
{
    int32_t e1 = -1, e2 = -1;
    int32_t arr[3] = { st->end_pos0, st->end_pos1, st->end_pos2 };
    int excluded = 0;
    for (int i = 0; i < 3; i++) {
        int32_t v = arr[i];
        if (v < 0) continue;
        if (v >= limit_excl) {
            excluded++;
            continue;
        }
        if (e1 < 0) e1 = v;
        else if (e2 < 0) e2 = v;
    }
    int32_t occ = st->occ_count - excluded;
    if (occ < 0) occ = 0;
    *out_e1 = e1;
    *out_e2 = e2;
    *out_occ = occ;
}

nc_sam_match_t nc_sam_draft_direct(const nc_sam_t *s, int min_match, int max_draft, int32_t *out_draft)
{
    nc_sam_match_t r = { 0, -1, 0, 0, 0 };
    if (!s || s->seq_len < 2 || max_draft <= 0) return r;
    int32_t idx = (int32_t)s->seq_len - 1;
    int32_t u = s->last_match_state;
    while (u > 0) {
        int32_t mlen = s->states[u].len;
        if (mlen < min_match) break;
        int32_t e1 = -1, e2 = -1, occ = 0;
        nc_sam_pick_ends(&s->states[u], idx, &e1, &e2, &occ);
        int32_t mend = e1;
        if (mend == idx - 1 && mlen < 4) {
            if (e2 >= 0 && e2 < idx - 1) {
                mend = e2;
            } else {
                u = s->states[u].link;
                continue;
            }
        }
        if (mend >= 0 && mend < idx) {
            int nd = nc_sam_extract(s, mend, mlen, 1, max_draft, out_draft);
            if (nd > 0) {
                int cons = 1;
                if (occ >= 2 && e1 >= 0 && e2 >= 0 && e1 < idx && e2 < idx) {
                    cons = (s->seq[e1 + 1] == s->seq[e2 + 1]) ? 1 : 0;
                }
                r.match_len = mlen;
                r.match_end = mend;
                r.occ_count = occ;
                r.consistent = cons;
                r.n_draft = nd;
                return r;
            }
        }
        u = s->states[u].link;
    }
    return r;
}

nc_sam_match_t nc_sam_draft_after(const nc_sam_t *s, const int32_t *extra, int n_extra,
                                  int min_match, int max_draft, int32_t *out_draft)
{
    nc_sam_match_t r = { 0, -1, 0, 0, 0 };
    if (!s || !extra || n_extra <= 0 || s->seq_len < 2 || max_draft <= 0) return r;

    int32_t u = s->last;
    int32_t cur_len = s->states[u].len;
    for (int i = 0; i < n_extra; i++) {
        int32_t t = extra[i];
        while (u != -1 && nc_sam_get_edge(s, u, t) == -1) {
            u = s->states[u].link;
            cur_len = (u != -1) ? s->states[u].len : 0;
        }
        if (u != -1) {
            u = nc_sam_get_edge(s, u, t);
            cur_len += 1;
        } else {
            u = 0;
            cur_len = 0;
        }
    }

    int32_t seq_n = (int32_t)s->seq_len;
    while (u > 0 && cur_len >= min_match) {
        int32_t e1 = -1, e2 = -1, occ = 0;
        nc_sam_pick_ends(&s->states[u], seq_n - 1, &e1, &e2, &occ);
        if (e1 >= 0 && e1 < seq_n - 1) {
            int nd = nc_sam_extract(s, e1, cur_len, 0, max_draft, out_draft);
            if (nd > 0) {
                int cons = 1;
                if (occ >= 2 && e2 >= 0 && e2 < seq_n - 1) {
                    cons = (s->seq[e1 + 1] == s->seq[e2 + 1]) ? 1 : 0;
                }
                r.match_len = cur_len;
                r.match_end = e1;
                r.occ_count = occ;
                r.consistent = cons;
                r.n_draft = nd;
                return r;
            }
        }
        u = s->states[u].link;
        cur_len = (u > 0) ? s->states[u].len : 0;
    }
    return r;
}
