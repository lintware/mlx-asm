#include "metal/nc_radix_cache.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define T_MAX_CTX    2048
#define T_MAIN_BUFS  4
#define T_MTP_BUFS   2
#define T_KV_BUFS    (T_MAIN_BUFS + T_MTP_BUFS)
#define T_KV_STRIDE  32
#define T_N_GDP      4
#define T_GDP_S_B    128
#define T_GDP_C_B    64
#define T_H_DIM      16

static uint64_t t_rng = 0x123456789abcdef1ULL;

static uint64_t next_u64(void)
{
    uint64_t x = t_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    t_rng = x;
    return x * 2685821657736338717ULL;
}

static uint64_t prefix_hash(const int32_t *toks, size_t len, uint64_t salt)
{
    uint64_t h = 0xcbf29ce484222325ULL ^ salt;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(uint32_t)toks[i] + 0x9e3779b97f4a7c15ULL;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static void fill_pattern(void *dst, size_t nbytes, uint64_t seed)
{
    uint8_t *p = (uint8_t *)dst;
    uint64_t x = seed ? seed : 1;
    for (size_t i = 0; i < nbytes; i++) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        p[i] = (uint8_t)((x * 2685821657736338717ULL) >> 56);
    }
}

typedef struct {
    uint8_t *kv[T_KV_BUFS];
    uint8_t *gdp_S[T_N_GDP];
    uint8_t *gdp_C[T_N_GDP];
    float    h_final[T_H_DIM];
} mock_gpu_t;

static void mock_gpu_init(mock_gpu_t *g, nc_radix_hw_t *hw, size_t max_kv_bytes, int max_gdn)
{
    memset(hw, 0, sizeof(*hw));
    hw->max_ctx = T_MAX_CTX;
    hw->n_kv_bufs = T_KV_BUFS;
    for (int b = 0; b < T_KV_BUFS; b++) {
        g->kv[b] = (uint8_t *)calloc(T_MAX_CTX, T_KV_STRIDE);
        hw->kv_bufs[b].ptr = g->kv[b];
        hw->kv_bufs[b].stride = T_KV_STRIDE;
        hw->kv_bufs[b].is_mtp = (b >= T_MAIN_BUFS) ? 1 : 0;
    }
    hw->n_gdp = T_N_GDP;
    hw->gdp_s_bytes = T_GDP_S_B;
    hw->gdp_c_bytes = T_GDP_C_B;
    hw->h_final_bytes = T_H_DIM * sizeof(float);
    for (int i = 0; i < T_N_GDP; i++) {
        g->gdp_S[i] = (uint8_t *)calloc(1, T_GDP_S_B);
        g->gdp_C[i] = (uint8_t *)calloc(1, T_GDP_C_B);
        hw->gdp_S[i] = g->gdp_S[i];
        hw->gdp_conv[i] = g->gdp_C[i];
    }
    hw->max_kv_bytes = max_kv_bytes;
    hw->max_gdn_slots = max_gdn;
}

static void mock_gpu_free(mock_gpu_t *g)
{
    for (int b = 0; b < T_KV_BUFS; b++) free(g->kv[b]);
    for (int i = 0; i < T_N_GDP; i++) {
        free(g->gdp_S[i]);
        free(g->gdp_C[i]);
    }
}

static void mock_gpu_trash(mock_gpu_t *g, nc_radix_cache_t *rc)
{
    for (int b = 0; b < T_KV_BUFS; b++) memset(g->kv[b], 0xDD, T_MAX_CTX * T_KV_STRIDE);
    for (int i = 0; i < T_N_GDP; i++) {
        memset(g->gdp_S[i], 0xEE, T_GDP_S_B);
        memset(g->gdp_C[i], 0xEE, T_GDP_C_B);
    }
    nc_radix_mark_dirty_main(rc, 0, T_MAX_CTX);
    nc_radix_mark_dirty_mtp(rc, 0, T_MAX_CTX);
}

static void mock_compute_range(mock_gpu_t *g, nc_radix_cache_t *rc,
                               const int32_t *toks, size_t start, size_t end)
{
    assert(end > start && end <= T_MAX_CTX);
    nc_radix_mark_dirty_main(rc, start, end - start);
    for (size_t p = start; p < end; p++) {
        for (int b = 0; b < T_MAIN_BUFS; b++) {
            uint64_t h = prefix_hash(toks, p + 1, 0x1000ULL + (uint64_t)b);
            fill_pattern(g->kv[b] + p * T_KV_STRIDE, T_KV_STRIDE, h);
        }
    }
    size_t mtp_start = (start > 0) ? (start - 1) : 0;
    size_t mtp_end = (end > 1) ? (end - 1) : 0;
    if (mtp_end > mtp_start) {
        nc_radix_mark_dirty_mtp(rc, mtp_start, mtp_end - mtp_start);
        for (size_t p = mtp_start; p < mtp_end; p++) {
            for (int b = T_MAIN_BUFS; b < T_KV_BUFS; b++) {
                uint64_t h = prefix_hash(toks, p + 2, 0x2000ULL + (uint64_t)b);
                fill_pattern(g->kv[b] + p * T_KV_STRIDE, T_KV_STRIDE, h);
            }
        }
    }
    for (int i = 0; i < T_N_GDP; i++) {
        fill_pattern(g->gdp_S[i], T_GDP_S_B, prefix_hash(toks, end, 0x3000ULL + (uint64_t)i));
        fill_pattern(g->gdp_C[i], T_GDP_C_B, prefix_hash(toks, end, 0x4000ULL + (uint64_t)i));
    }
    uint64_t hh = prefix_hash(toks, end, 0x5000ULL);
    for (int d = 0; d < T_H_DIM; d++) {
        g->h_final[d] = (float)((hh ^ ((uint64_t)d * 2654435761ULL)) & 0xffffULL) * 0.001f;
    }
}

static void verify_gpu_state(const mock_gpu_t *g, const int32_t *toks, size_t len, const float *got_h)
{
    uint8_t exp[T_GDP_S_B];
    for (size_t p = 0; p < len; p++) {
        for (int b = 0; b < T_MAIN_BUFS; b++) {
            uint64_t h = prefix_hash(toks, p + 1, 0x1000ULL + (uint64_t)b);
            fill_pattern(exp, T_KV_STRIDE, h);
            if (memcmp(g->kv[b] + p * T_KV_STRIDE, exp, T_KV_STRIDE) != 0) {
                fprintf(stderr, "FAIL main KV mismatch at pos=%zu buf=%d len=%zu\n", p, b, len);
                exit(1);
            }
        }
    }
    for (size_t p = 0; p + 1 < len; p++) {
        for (int b = T_MAIN_BUFS; b < T_KV_BUFS; b++) {
            uint64_t h = prefix_hash(toks, p + 2, 0x2000ULL + (uint64_t)b);
            fill_pattern(exp, T_KV_STRIDE, h);
            if (memcmp(g->kv[b] + p * T_KV_STRIDE, exp, T_KV_STRIDE) != 0) {
                fprintf(stderr, "FAIL mtp KV mismatch at pos=%zu buf=%d len=%zu\n", p, b, len);
                exit(1);
            }
        }
    }
    for (int i = 0; i < T_N_GDP; i++) {
        fill_pattern(exp, T_GDP_S_B, prefix_hash(toks, len, 0x3000ULL + (uint64_t)i));
        if (memcmp(g->gdp_S[i], exp, T_GDP_S_B) != 0) {
            fprintf(stderr, "FAIL gdp_S mismatch at layer=%d len=%zu\n", i, len);
            exit(1);
        }
        fill_pattern(exp, T_GDP_C_B, prefix_hash(toks, len, 0x4000ULL + (uint64_t)i));
        if (memcmp(g->gdp_C[i], exp, T_GDP_C_B) != 0) {
            fprintf(stderr, "FAIL gdp_conv mismatch at layer=%d len=%zu\n", i, len);
            exit(1);
        }
    }
    uint64_t hh = prefix_hash(toks, len, 0x5000ULL);
    for (int d = 0; d < T_H_DIM; d++) {
        float ev = (float)((hh ^ ((uint64_t)d * 2654435761ULL)) & 0xffffULL) * 0.001f;
        if (got_h[d] != ev) {
            fprintf(stderr, "FAIL h_final mismatch at d=%d len=%zu\n", d, len);
            exit(1);
        }
    }
}

static void test_interleaved_and_branching(void)
{
    mock_gpu_t g;
    nc_radix_hw_t hw;
    mock_gpu_init(&g, &hw, 2 * 1024 * 1024, 16);
    nc_radix_cache_t *rc = nc_radix_create(&hw);
    assert(rc != NULL);

    int32_t seqA[1024], seqB[1024], helper[64];
    for (int i = 0; i < 300; i++) { seqA[i] = 100 + i; seqB[i] = 100 + i; }
    for (int i = 300; i < 700; i++) { seqA[i] = 10000 + i; seqB[i] = 20000 + i; }
    for (int i = 0; i < 40; i++) helper[i] = 90000 + i;

    mock_compute_range(&g, rc, seqA, 0, 300);
    assert(nc_radix_insert(rc, seqA, 300, g.h_final, NC_RADIX_PRIO_SYSTEM) != NULL);
    mock_compute_range(&g, rc, seqA, 300, 600);
    assert(nc_radix_insert(rc, seqA, 600, g.h_final, NC_RADIX_PRIO_PROMPT) != NULL);

    mock_compute_range(&g, rc, helper, 0, 40);
    assert(nc_radix_insert(rc, helper, 40, g.h_final, NC_RADIX_PRIO_STRIDE) != NULL);

    nc_radix_match_t m = nc_radix_match(rc, seqA, 700);
    assert(m.cached_len == 600 && m.best_node != NULL);
    nc_radix_restore_stats_t rs = {0};
    float got_h[T_H_DIM];
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    assert(rs.copied_kv_tokens == 40);
    assert(rs.skipped_kv_tokens == 560);
    assert(rs.copied_gdn == 1);
    verify_gpu_state(&g, seqA, 600, got_h);

    m = nc_radix_match(rc, seqA, 600);
    assert(m.cached_len == 600);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    assert(rs.copied_kv_tokens == 0);
    assert(rs.skipped_kv_tokens == 600);
    assert(rs.copied_gdn == 0);
    verify_gpu_state(&g, seqA, 600, got_h);

    m = nc_radix_match(rc, seqB, 550);
    assert(m.cached_len == 300 && m.lcp_len == 300);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    assert(rs.copied_kv_tokens == 0);
    verify_gpu_state(&g, seqB, 300, got_h);
    mock_compute_range(&g, rc, seqB, 300, 550);
    assert(nc_radix_insert(rc, seqB, 550, g.h_final, NC_RADIX_PRIO_PROMPT) != NULL);

    mock_gpu_trash(&g, rc);
    m = nc_radix_match(rc, seqA, 600);
    assert(m.cached_len == 600);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    assert(rs.copied_kv_tokens == 600);
    verify_gpu_state(&g, seqA, 600, got_h);

    mock_gpu_trash(&g, rc);
    m = nc_radix_match(rc, seqB, 550);
    assert(m.cached_len == 550);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    assert(rs.copied_kv_tokens == 550);
    verify_gpu_state(&g, seqB, 550, got_h);

    int32_t seqA_split[700];
    memcpy(seqA_split, seqA, 450 * sizeof(int32_t));
    for (int i = 450; i < 650; i++) seqA_split[i] = 77000 + i;
    m = nc_radix_match(rc, seqA_split, 650);
    assert(m.cached_len == 300 && m.lcp_len == 450);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    mock_compute_range(&g, rc, seqA_split, 300, 450);
    assert(nc_radix_insert(rc, seqA_split, 450, g.h_final, NC_RADIX_PRIO_BRANCH) != NULL);
    mock_compute_range(&g, rc, seqA_split, 450, 650);
    assert(nc_radix_insert(rc, seqA_split, 650, g.h_final, NC_RADIX_PRIO_PROMPT) != NULL);

    mock_gpu_trash(&g, rc);
    m = nc_radix_match(rc, seqA_split, 450);
    assert(m.cached_len == 450);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    verify_gpu_state(&g, seqA_split, 450, got_h);

    mock_gpu_trash(&g, rc);
    m = nc_radix_match(rc, seqA, 600);
    assert(m.cached_len == 600);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    verify_gpu_state(&g, seqA, 600, got_h);

    mock_gpu_trash(&g, rc);
    m = nc_radix_match(rc, seqA_split, 650);
    assert(m.cached_len == 650);
    assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
    verify_gpu_state(&g, seqA_split, 650, got_h);

    nc_radix_destroy(rc);
    mock_gpu_free(&g);
    printf("PASS test_interleaved_and_branching\n");
}

static void test_split_boundaries_and_eviction_fuzz(void)
{
    mock_gpu_t g;
    nc_radix_hw_t hw;
    size_t page_bytes = T_KV_BUFS * 64 * T_KV_STRIDE;
    mock_gpu_init(&g, &hw, 28 * page_bytes, 8);
    nc_radix_cache_t *rc = nc_radix_create(&hw);
    assert(rc != NULL);

    int32_t sys_toks[150];
    for (int i = 0; i < 150; i++) sys_toks[i] = 500 + i;
    mock_compute_range(&g, rc, sys_toks, 0, 150);
    assert(nc_radix_insert(rc, sys_toks, 150, g.h_final, NC_RADIX_PRIO_SYSTEM) != NULL);

    int32_t pool_seqs[16][700];
    size_t pool_lens[16];
    for (int s = 0; s < 16; s++) {
        size_t base = (s < 12) ? 150 : 0;
        if (base > 0) memcpy(pool_seqs[s], sys_toks, base * sizeof(int32_t));
        size_t extra = 1 + (size_t)(next_u64() % 400);
        if (s > 0 && s < 12 && (s % 3 == 0)) {
            size_t parent_s = (size_t)(s - 1);
            size_t split_at = base + 1 + (size_t)(next_u64() % (pool_lens[parent_s] - base));
            memcpy(pool_seqs[s], pool_seqs[parent_s], split_at * sizeof(int32_t));
            for (size_t i = split_at; i < split_at + 100 && i < 700; i++) {
                pool_seqs[s][i] = (int32_t)(100000 + s * 1000 + i);
            }
            pool_lens[s] = (split_at + 100 < 700) ? (split_at + 100) : 700;
        } else {
            for (size_t i = base; i < base + extra; i++) {
                pool_seqs[s][i] = (int32_t)(30000 + s * 1000 + i);
            }
            pool_lens[s] = base + extra;
        }
    }

    size_t hits = 0, exact_hits = 0;
    for (int it = 0; it < 2000; it++) {
        int s = (int)(next_u64() % 16);
        size_t len = pool_lens[s];
        if (next_u64() % 5 == 0 && len > 2) {
            len = 1 + (size_t)(next_u64() % len);
        }
        const int32_t *seq = pool_seqs[s];
        if (next_u64() % 4 == 0) {
            mock_gpu_trash(&g, rc);
        }
        nc_radix_match_t m = nc_radix_match(rc, seq, len);
        float got_h[T_H_DIM];
        nc_radix_restore_stats_t rs = {0};
        if (m.best_node) {
            nc_radix_pin_path(m.best_node);
            assert(nc_radix_restore(rc, m.best_node, got_h, &rs) == 0);
            verify_gpu_state(&g, seq, m.cached_len, got_h);
            hits++;
            if (m.cached_len == len) exact_hits++;
        }
        size_t pos = m.cached_len;
        if (pos < len) {
            if (m.lcp_len > pos && m.lcp_len < len) {
                mock_compute_range(&g, rc, seq, pos, m.lcp_len);
                nc_radix_insert(rc, seq, m.lcp_len, g.h_final, NC_RADIX_PRIO_BRANCH);
                pos = m.lcp_len;
            }
            while (pos < len) {
                size_t step = 64 + (size_t)(next_u64() % 128);
                size_t nxt = pos + step;
                if (nxt > len) nxt = len;
                mock_compute_range(&g, rc, seq, pos, nxt);
                int prio = (nxt == len) ? NC_RADIX_PRIO_PROMPT : NC_RADIX_PRIO_STRIDE;
                nc_radix_insert(rc, seq, nxt, g.h_final, prio);
                pos = nxt;
            }
        }
        if (m.best_node) {
            nc_radix_unpin_path(m.best_node);
        }
        nc_radix_info_t info;
        nc_radix_get_info(rc, &info);
        assert(info.used_kv_pages <= info.total_kv_pages);
        assert(info.used_gdn_slots <= info.max_gdn_slots);
    }

    nc_radix_info_t info;
    nc_radix_get_info(rc, &info);
    assert(info.evict_leaves > 0);
    assert(info.evict_gdn > 0);
    printf("PASS test_split_boundaries_and_eviction_fuzz (hits=%zu exact=%zu evict_leaves=%llu evict_gdn=%llu)\n",
           hits, exact_hits, (unsigned long long)info.evict_leaves, (unsigned long long)info.evict_gdn);

    nc_radix_destroy(rc);
    mock_gpu_free(&g);
}

static void test_corner_cases(void)
{
    mock_gpu_t g;
    nc_radix_hw_t hw;
    size_t page_bytes = T_KV_BUFS * 64 * T_KV_STRIDE;
    mock_gpu_init(&g, &hw, 16 * page_bytes, 4);
    nc_radix_cache_t *rc = nc_radix_create(&hw);
    assert(rc != NULL);

    int32_t s1[1] = { 42 };
    mock_compute_range(&g, rc, s1, 0, 1);
    assert(nc_radix_insert(rc, s1, 1, g.h_final, NC_RADIX_PRIO_PROMPT) != NULL);
    mock_gpu_trash(&g, rc);
    nc_radix_match_t m = nc_radix_match(rc, s1, 1);
    assert(m.cached_len == 1);
    float got_h[T_H_DIM];
    assert(nc_radix_restore(rc, m.best_node, got_h, NULL) == 0);
    verify_gpu_state(&g, s1, 1, got_h);

    int32_t base[200];
    for (int i = 0; i < 200; i++) base[i] = 1000 + i;
    mock_compute_range(&g, rc, base, 0, 200);
    nc_radix_node_t *bn = nc_radix_insert(rc, base, 200, g.h_final, NC_RADIX_PRIO_SYSTEM);
    assert(bn != NULL);

    nc_radix_pin_path(bn);
    size_t splits[7] = { 1, 63, 64, 65, 127, 128, 129 };
    for (int si = 0; si < 7; si++) {
        size_t sp = splits[si];
        int32_t br[200];
        memcpy(br, base, sp * sizeof(int32_t));
        for (size_t i = sp; i < sp + 10; i++) br[i] = 50000 + si * 100 + (int32_t)i;
        mock_compute_range(&g, rc, br, 0, sp);
        nc_radix_insert(rc, br, sp, g.h_final, NC_RADIX_PRIO_BRANCH);
        mock_compute_range(&g, rc, br, sp, sp + 10);
        nc_radix_insert(rc, br, sp + 10, g.h_final, NC_RADIX_PRIO_PROMPT);
    }
    nc_radix_unpin_path(bn);

    mock_gpu_trash(&g, rc);
    m = nc_radix_match(rc, base, 200);
    assert(m.cached_len == 200);
    assert(nc_radix_restore(rc, m.best_node, got_h, NULL) == 0);
    verify_gpu_state(&g, base, 200, got_h);

    for (int k = 0; k < 20; k++) {
        int32_t noise[100];
        for (int i = 0; i < 100; i++) noise[i] = 800000 + k * 1000 + i;
        mock_compute_range(&g, rc, noise, 0, 100);
        nc_radix_insert(rc, noise, 100, g.h_final, NC_RADIX_PRIO_STRIDE);
    }
    m = nc_radix_match(rc, base, 200);
    assert(m.cached_len == 200);

    int32_t huge[T_MAX_CTX];
    for (int i = 0; i < T_MAX_CTX; i++) huge[i] = 900000 + i;
    mock_compute_range(&g, rc, huge, 0, T_MAX_CTX);
    assert(nc_radix_insert(rc, huge, T_MAX_CTX, g.h_final, NC_RADIX_PRIO_PROMPT) == NULL);

    nc_radix_destroy(rc);
    mock_gpu_free(&g);
    printf("PASS test_corner_cases\n");
}

static void test_pinned_ancestor_evicts_unpinned_siblings(void)
{
    mock_gpu_t g;
    nc_radix_hw_t hw;
    size_t page_bytes = T_KV_BUFS * 64 * T_KV_STRIDE;
    mock_gpu_init(&g, &hw, 12 * page_bytes, 8);
    nc_radix_cache_t *rc = nc_radix_create(&hw);
    assert(rc != NULL);

    int32_t sys[128];
    for (int i = 0; i < 128; i++) sys[i] = 100 + i;
    mock_compute_range(&g, rc, sys, 0, 128);
    nc_radix_node_t *sn = nc_radix_insert(rc, sys, 128, g.h_final, NC_RADIX_PRIO_SYSTEM);
    assert(sn != NULL);

    int32_t seq[512];
    memcpy(seq, sys, 128 * sizeof(int32_t));
    for (int s = 0; s < 4; s++) {
        for (int i = 128; i < 512; i++) seq[i] = 10000 + s * 1000 + i;
        nc_radix_match_t m = nc_radix_match(rc, seq, 512);
        assert(m.best_node != NULL && m.cached_len == 128);
        nc_radix_pin_path(m.best_node);
        float got_h[T_H_DIM];
        assert(nc_radix_restore(rc, m.best_node, got_h, NULL) == 0);
        verify_gpu_state(&g, seq, 128, got_h);
        mock_compute_range(&g, rc, seq, 128, 512);
        nc_radix_node_t *ins = nc_radix_insert(rc, seq, 512, g.h_final, NC_RADIX_PRIO_PROMPT);
        nc_radix_unpin_path(m.best_node);
        assert(ins != NULL);
    }

    nc_radix_info_t info;
    nc_radix_get_info(rc, &info);
    assert(info.evict_leaves > 0);

    mock_gpu_trash(&g, rc);
    nc_radix_match_t m_last = nc_radix_match(rc, seq, 512);
    assert(m_last.best_node != NULL && m_last.cached_len == 512);
    float got_h[T_H_DIM];
    assert(nc_radix_restore(rc, m_last.best_node, got_h, NULL) == 0);
    verify_gpu_state(&g, seq, 512, got_h);

    nc_radix_destroy(rc);
    mock_gpu_free(&g);
    printf("PASS test_pinned_ancestor_evicts_unpinned_siblings (evict_leaves=%llu)\n",
           (unsigned long long)info.evict_leaves);
}

int main(void)
{
    test_interleaved_and_branching();
    test_split_boundaries_and_eviction_fuzz();
    test_corner_cases();
    test_pinned_ancestor_evicts_unpinned_siblings();
    return 0;
}
