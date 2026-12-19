#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ngram_sam.h"

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void check_exact(const int32_t *seq, int n)
{
    nc_sam_t sam;
    assert(nc_sam_init(&sam, 1024) == 0);
    for (int i = 0; i < n; i++) {
        assert(nc_sam_append(&sam, seq[i]) == 0);
        int best_len = 0;
        int best_end = -1;
        int occ_cnt = 0;
        for (int e = i - 1; e >= 0; e--) {
            int l = 0;
            while (e - l >= 0 && seq[e - l] == seq[i - l]) l++;
            if (l > best_len) {
                best_len = l;
                best_end = e;
            }
        }
        if (best_len >= 1) {
            for (int e = i - 1; e >= 0; e--) {
                int ok = 1;
                for (int k = 0; k < best_len; k++) {
                    if (e - k < 0 || seq[e - k] != seq[i - k]) { ok = 0; break; }
                }
                if (ok) occ_cnt++;
            }
        }
        assert(sam.last_match_len == best_len);
        assert(sam.last_match_occ == occ_cnt);
        if (best_len >= 1) {
            int32_t mend = sam.last_match_end;
            assert(mend >= 0 && mend < i);
            for (int k = 0; k < best_len; k++) {
                assert(seq[mend - k] == seq[i - k]);
            }
            if (!(best_end == i - 1 && best_len < 4)) {
                assert(mend == best_end);
            }
        }
        if (i + 2 < n) {
            int32_t probe_tok = seq[i + 1];
            int32_t out[16];
            nc_sam_match_t m = nc_sam_draft_after(&sam, &probe_tok, 1, 1, 16, out);
            int p_best_len = 0;
            int p_best_end = -1;
            for (int e = i - 1; e >= 0; e--) {
                if (seq[e] != probe_tok) continue;
                int l = 1;
                while (e - l >= 0 && i - (l - 1) >= 0 && seq[e - l] == seq[i - (l - 1)]) l++;
                if (l > p_best_len) {
                    p_best_len = l;
                    p_best_end = e;
                }
            }
            if (p_best_len >= 1) {
                assert(m.match_len == p_best_len);
                assert(m.match_end == p_best_end);
                assert(m.n_draft > 0);
                assert(out[0] == seq[p_best_end + 1]);
            } else {
                assert(m.n_draft == 0);
            }
        }
    }

    nc_sam_t batch_sam;
    assert(nc_sam_init(&batch_sam, 1024) == 0);
    assert(nc_sam_append_batch(&batch_sam, seq, (size_t)n) == 0);
    assert(batch_sam.last_match_len == sam.last_match_len);
    assert(batch_sam.last_match_end == sam.last_match_end);
    assert(batch_sam.last_match_occ == sam.last_match_occ);

    int32_t d1[16], d2[16];
    nc_sam_match_t m1 = nc_sam_draft_direct(&sam, 1, 16, d1);
    nc_sam_match_t m2 = nc_sam_draft_direct(&batch_sam, 1, 16, d2);
    assert(m1.match_len == m2.match_len);
    assert(m1.match_end == m2.match_end);
    assert(m1.occ_count == m2.occ_count);
    assert(m1.consistent == m2.consistent);
    assert(m1.n_draft == m2.n_draft);
    for (int j = 0; j < m1.n_draft; j++) assert(d1[j] == d2[j]);

    int half = n / 2;
    nc_sam_t sync_sam;
    assert(nc_sam_init(&sync_sam, 1024) == 0);
    assert(nc_sam_sync_prompt(&sync_sam, seq, (size_t)half) == 0);
    assert(nc_sam_sync_prompt(&sync_sam, seq, (size_t)n) == 0);
    assert(sync_sam.last_match_len == sam.last_match_len);
    assert(sync_sam.last_match_end == sam.last_match_end);
    assert(sync_sam.last_match_occ == sam.last_match_occ);
    nc_sam_match_t m3 = nc_sam_draft_direct(&sync_sam, 1, 16, d2);
    assert(m1.match_len == m3.match_len && m1.match_end == m3.match_end &&
           m1.occ_count == m3.occ_count && m1.consistent == m3.consistent &&
           m1.n_draft == m3.n_draft);

    nc_sam_free(&sync_sam);
    nc_sam_free(&batch_sam);
    nc_sam_free(&sam);
}

int main(void)
{
    int32_t seq1[512];
    uint32_t rng = 12345u;
    for (int i = 0; i < 512; i++) {
        rng = rng * 1664525u + 1013904223u;
        seq1[i] = (int32_t)(rng % 4);
    }
    check_exact(seq1, 512);

    int32_t seq2[300];
    for (int i = 0; i < 300; i++) seq2[i] = 42;
    check_exact(seq2, 300);

    int32_t seq3[400];
    for (int i = 0; i < 400; i++) seq3[i] = (i % 7);
    check_exact(seq3, 400);

    int32_t seq4[260];
    for (int i = 0; i < 260; i++) seq4[i] = (i < 130) ? (i % 13) : ((i - 130) % 13);
    check_exact(seq4, 260);

    const char *code =
        "const hourHand = new THREE.Mesh(hourGeo, goldMat);\n"
        "const minuteHand = new THREE.Mesh(minuteGeo, goldMat);\n"
        "const secondHand = new THREE.Mesh(secondGeo, redMat);\n"
        "const ";
    nc_sam_t sam;
    assert(nc_sam_init(&sam, 1024) == 0);
    for (size_t i = 0; code[i]; i++) assert(nc_sam_append(&sam, (int32_t)(unsigned char)code[i]) == 0);
    int32_t d[32];
    nc_sam_match_t dm = nc_sam_draft_direct(&sam, 3, 16, d);
    assert(dm.n_draft == 16);
    assert(d[0] == 's' && d[1] == 'e' && d[2] == 'c' && d[3] == 'o');
    assert(dm.match_len == 13);
    assert(dm.occ_count == 2);
    assert(dm.consistent == 0);

    int32_t seed = 'h';
    nc_sam_match_t am = nc_sam_draft_after(&sam, &seed, 1, 3, 16, d);
    assert(am.n_draft == 16);
    assert(d[0] == 'o' && d[1] == 'u' && d[2] == 'r' && d[3] == 'H');
    assert(am.occ_count == 1);
    assert(am.consistent == 1);

    int32_t seed3[3] = { 'm', 'i', 'n' };
    nc_sam_match_t am3 = nc_sam_draft_after(&sam, seed3, 3, 3, 16, d);
    assert(am3.n_draft == 16);
    assert(d[0] == 'u' && d[1] == 't' && d[2] == 'e' && d[3] == 'H');
    assert(am3.occ_count == 1);
    assert(am3.consistent == 1);

    const char *cons_code =
        "a=new THREE.MeshStandardMaterial({ color: 0xff });\n"
        "b=new THREE.MeshStandardMaterial({ color: 0x00 });\n"
        "c=new THREE.Mesh";
    int32_t cc_ids[256];
    size_t cc_n = strlen(cons_code);
    for (size_t i = 0; i < cc_n; i++) cc_ids[i] = (int32_t)(unsigned char)cons_code[i];
    assert(nc_sam_sync_prompt(&sam, cc_ids, cc_n) == 0);
    nc_sam_match_t cm = nc_sam_draft_direct(&sam, 3, 16, d);
    assert(cm.occ_count == 2);
    assert(cm.consistent == 1);
    assert(d[0] == 'S' && d[1] == 't' && d[2] == 'a' && d[3] == 'n');

    assert(nc_sam_reset(&sam, 2048) == 0);
    assert(sam.seq_len == 0);
    assert(nc_sam_draft_direct(&sam, 1, 8, d).n_draft == 0);

    size_t N = 49152;
    int32_t *big = malloc(N * sizeof(int32_t));
    assert(big != NULL);
    for (size_t i = 0; i < N; i++) {
        big[i] = (i % 1024 < 64) ? (int32_t)(i % 64) : (int32_t)((rng = rng * 1664525u + 1013904223u) % 4096);
    }
    double t0 = now_sec();
    assert(nc_sam_sync_prompt(&sam, big, N) == 0);
    double t1 = now_sec();
    int32_t dec_toks[512];
    for (int i = 0; i < 512; i++) {
        dec_toks[i] = (int32_t)((rng = rng * 1664525u + 1013904223u) % 4096);
    }
    assert(nc_sam_append_batch(&sam, dec_toks, 512) == 0);

    size_t N2 = N + 384;
    int32_t *turn2 = malloc(N2 * sizeof(int32_t));
    assert(turn2 != NULL);
    memcpy(turn2, big, N * sizeof(int32_t));
    for (size_t i = N; i < N2; i++) {
        turn2[i] = (int32_t)((rng = rng * 1664525u + 1013904223u) % 4096);
    }
    double r0 = now_sec();
    assert(nc_sam_sync_prompt(&sam, turn2, N2) == 0);
    double r1 = now_sec();

    nc_sam_t ref_sam;
    assert(nc_sam_init(&ref_sam, N2 + 256) == 0);
    assert(nc_sam_sync_prompt(&ref_sam, turn2, N2) == 0);
    assert(sam.seq_len == ref_sam.seq_len);
    assert(sam.n_states == ref_sam.n_states);
    assert(sam.n_edges == ref_sam.n_edges);
    assert(sam.last == ref_sam.last);
    assert(sam.last_match_len == ref_sam.last_match_len);
    assert(sam.last_match_end == ref_sam.last_match_end);
    assert(sam.last_match_occ == ref_sam.last_match_occ);
    assert(memcmp(sam.states, ref_sam.states, (size_t)sam.n_states * sizeof(nc_sam_state_t)) == 0);
    assert(memcmp(sam.edges, ref_sam.edges, (size_t)sam.n_edges * sizeof(nc_sam_edge_t)) == 0);
    for (int q = 0; q < 200; q++) {
        int32_t ex[2] = { turn2[q * 7 % N2], turn2[(q * 7 + 1) % N2] };
        int32_t o1[16], o2[16];
        nc_sam_match_t a1 = nc_sam_draft_after(&sam, ex, 2, 1, 16, o1);
        nc_sam_match_t a2 = nc_sam_draft_after(&ref_sam, ex, 2, 1, 16, o2);
        assert(a1.match_len == a2.match_len && a1.match_end == a2.match_end &&
               a1.occ_count == a2.occ_count && a1.consistent == a2.consistent &&
               a1.n_draft == a2.n_draft);
        for (int j = 0; j < a1.n_draft; j++) assert(o1[j] == o2[j]);
    }
    nc_sam_free(&ref_sam);
    free(turn2);

    double t2 = now_sec();
    for (int q = 0; q < 1000; q++) {
        int32_t ex = big[q % 128];
        nc_sam_draft_direct(&sam, 2, 15, d);
        nc_sam_draft_after(&sam, &ex, 1, 2, 15, d);
    }
    double t3 = now_sec();
    printf("test_ngram_sam: 48K cold %.2f ms | 48K+384 warm rollback+delta %.3f ms | 1000x(direct+after) %.3f ms (%.2f us/query, states=%d edges=%d ht_cap=%u) PASS\n",
           (t1 - t0) * 1e3, (r1 - r0) * 1e3, (t3 - t2) * 1e3, (t3 - t2) * 1e3, sam.n_states, sam.n_edges, sam.ht_cap);
    free(big);
    nc_sam_free(&sam);
    return 0;
}
