#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "nemochonk.h"
#include "ngram_sam.h"
#include "safetensors.h"
#include "tekken.h"
#include "nc_radix_cache.h"

#define NC_DIM 3072
#define NC_NLAYERS 72
#define NC_VOCAB 262144
#define NC_GDP_H 24
#define NC_GDP_K 128
#define NC_GDP_V 64
#define NC_GDP_R 3
#define NC_GDP_QKV_C 16896
#define NC_GDP_TOTAL 18432
#define NC_GDP_REP_STRIDE 30816
#define NC_MQA_H 16
#define NC_MQA_D 256
#define NC_MQA_QKV 4608
#define NC_MOE_E 512
#define NC_MOE_K 10
#define NC_MOE_LAT 768
#define NC_MOE_HID 4096
#define NC_DENSE_FF 12288
#define NC_MAX_SPEC_T 16
#define NC_MAX_TREE_T 8
#define NC_MAX_SPEC_SLOTS 7
#define NC_MTP_PENDING_CAP 64
#define NC_MOE_SMALL_MAX_T 16
#define NC_MAX_SLOTS 8
#define NC_DRAFT_POOL_CAP 48
#define NC_DRAFT_TREE_H_CAP 24
#define NC_DRAFT_TOPK_GREEDY 4
#define NC_DRAFT_TOPK_SAMPLE 16
#define NC_DRAFT_EXTRA_CAP 8192

typedef enum {
    NC_SPEC_CHAIN = 0,
    NC_SPEC_DYNAMIC = 1,
    NC_SPEC_TREE6 = 2,
    NC_SPEC_TREE7 = 3,
    NC_SPEC_TREE8 = 4,
    NC_SPEC_TREE8D4 = 5
} nc_spec_mode_t;

static const char *NC_PATTERN =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

typedef enum {
    NC_Q_BF16 = 0,
    NC_Q_Q8 = 1,
    NC_Q_Q4 = 2,
    NC_Q_Q4S = 3
} nc_qmode_t;

typedef enum {
    NC_KV_FP16 = 0,
    NC_KV_Q8_0 = 1,
    NC_KV_Q4A = 2,
    NC_KV_Q8K_Q4V = 3
} nc_kv_mode_t;

typedef struct {
    id<MTLBuffer> buf;
    uint64_t off;
} nc_ref_t;

typedef struct {
    id<MTLBuffer> buf;
    uint64_t off;
    uint64_t sc_off;
    uint32_t K;
    uint32_t N;
    nc_qmode_t qmode;
} nc_lin_t;

typedef struct {
    uint32_t w1_shard;
    uint32_t w1s_shard;
    uint32_t w2_shard;
    uint32_t w2s_shard;
    uint64_t w1_off;
    uint64_t w1s_off;
    uint64_t w2_off;
    uint64_t w2s_off;
} nc_expert_desc_t;

typedef struct {
    char kind;
    int has_moe;
    int gdp_idx;
    nc_ref_t attn_r_logit, attn_w_logit, attn_ret_logit, attn_norm;
    nc_ref_t ffn_r_logit, ffn_w_logit, ffn_ret_logit, ffn_norm;
    nc_ref_t sc_r_logit, sc_norm;

    nc_lin_t wqkv_gate;
    nc_lin_t wo;
    nc_lin_t w_decay;
    nc_ref_t q_conv, k_conv, v_conv, a_log, dt_bias, o_norm;

    nc_lin_t dense_w1, dense_w2;

    nc_lin_t gate;
    nc_ref_t router_bias;
    nc_lin_t lat_down, lat_up;
    nc_ref_t lat_norm;
    nc_lin_t sh_w1, sh_w2;
    id<MTLBuffer> exp_descs;
    id<MTLBuffer> exp_buf0;
    id<MTLBuffer> exp_buf1;

    id<MTLBuffer> gdp_S;
    id<MTLBuffer> gdp_conv;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
    id<MTLBuffer> k_scale;
    id<MTLBuffer> v_scale;
    id<MTLBuffer> k_blk;
    uint32_t k_blk_built;
    nc_kv_mode_t kv_mode;
} nc_layer_t;

typedef struct {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_quant_q8;
    id<MTLComputePipelineState> p_quant_q4a;
    id<MTLComputePipelineState> p_quant_q4s;
    id<MTLComputePipelineState> p_quant_q4s_perm;
    id<MTLComputePipelineState> p_embed_init;
    id<MTLComputePipelineState> p_embed_init_read_norm;
    id<MTLComputePipelineState> p_wide_read_norm;
    id<MTLComputePipelineState> p_wide_read_dual;
    id<MTLComputePipelineState> p_wide_write_read_norm;
    id<MTLComputePipelineState> p_wide_write_read_dual;
    id<MTLComputePipelineState> p_wide_write;
    id<MTLComputePipelineState> p_rms_norm;
    id<MTLComputePipelineState> p_rms_norm_dual;
    id<MTLComputePipelineState> p_clamped_relu2;
    id<MTLComputePipelineState> p_matvec_bf16;
    id<MTLComputePipelineState> p_matvec_bf16_1r;
    id<MTLComputePipelineState> p_matvec_bf16_1r_multi;
    id<MTLComputePipelineState> p_matvec_bf16_multi;
    id<MTLComputePipelineState> p_matvec_q8;
    id<MTLComputePipelineState> p_matvec_q8_1r;
    id<MTLComputePipelineState> p_matvec_q8_u4_1r;
    id<MTLComputePipelineState> p_matvec_q8_regmma_s4_1t;
    id<MTLComputePipelineState> p_matvec_q4s_regmma_s4_1t;
    id<MTLComputePipelineState> p_matvec_q4s_regmma_s4_2t;
    id<MTLComputePipelineState> p_matvec_q4s_regmma_s8_1t;
    id<MTLComputePipelineState> p_gemm_q4s;
    id<MTLComputePipelineState> p_matvec_q8_regmma_s4_2t;
    id<MTLComputePipelineState> p_matvec_q8_regmma_s4_2t_pipe;
    id<MTLComputePipelineState> p_matvec_q8_regmma_s4_2t_t16;
    id<MTLComputePipelineState> p_matvec_q8_regmma_s8_1t;
    id<MTLComputePipelineState> p_matvec_q8_regmma_s8_1t_t16;
    id<MTLComputePipelineState> p_matvec_q8_multi;
    id<MTLComputePipelineState> p_matvec_q8_multi_2r;
    id<MTLComputePipelineState> p_matvec_q8_idx_1r;
    id<MTLComputePipelineState> p_matvec_q8_regmma_idx;
    id<MTLComputePipelineState> p_matvec_q4a;
    id<MTLComputePipelineState> p_matvec_q4a_1r;
    id<MTLComputePipelineState> p_matvec_q4a_multi;
    id<MTLComputePipelineState> p_matvec_q4a_multi_2r;
    id<MTLComputePipelineState> p_matvec_q4s_4r;
    id<MTLComputePipelineState> p_matvec_q4s_2r;
    id<MTLComputePipelineState> p_matvec_q4s_short_4r;
    id<MTLComputePipelineState> p_matvec_q4s_short_multi;
    id<MTLComputePipelineState> p_gemm_bf16;
    id<MTLComputePipelineState> p_gemm_q8;
    id<MTLComputePipelineState> p_gemm_q4a;
    id<MTLComputePipelineState> p_gdp_conv;
    id<MTLComputePipelineState> p_gdp_conv_spec;
    id<MTLComputePipelineState> p_gdp_conv_batch;
    id<MTLComputePipelineState> p_gdp_conv_rec_batch;
    id<MTLComputePipelineState> p_gdp_conv_pf_batch;
    id<MTLComputePipelineState> p_gdp_rec_pf_batch;
    id<MTLComputePipelineState> p_mqa_kv_pf_batch;
    id<MTLComputePipelineState> p_mqa_attn_pf_batch;
    id<MTLComputePipelineState> p_gdp_conv_tree;
    id<MTLComputePipelineState> p_gdp_rec;
    id<MTLComputePipelineState> p_gdp_rec_spec;
    id<MTLComputePipelineState> p_gdp_rec_batch;
    id<MTLComputePipelineState> p_gdp_rec_tree;
    id<MTLComputePipelineState> p_gdp_onorm;
    id<MTLComputePipelineState> p_gdp_wdecay_gb;
    id<MTLComputePipelineState> p_gdp_wdecay_gb_gemm;
    id<MTLComputePipelineState> p_gdp_fused_1024;
    id<MTLComputePipelineState> p_gdp_conv_rec_96;
    id<MTLComputePipelineState> p_gdp_o_norm_conv;
    id<MTLComputePipelineState> p_gdp_conv_rec_tree_192;
    id<MTLComputePipelineState> p_gdp_commit_S;
    id<MTLComputePipelineState> p_gdp_commit_conv;
    id<MTLComputePipelineState> p_gdp_conv_norm_pf2d;
    id<MTLComputePipelineState> p_gdp_rec_pf_v2;
    id<MTLComputePipelineState> p_gdp_onorm_pf;
    id<MTLComputePipelineState> p_mqa_kv;
    id<MTLComputePipelineState> p_mqa_kv_batch;
    id<MTLComputePipelineState> p_mqa_attn;
    id<MTLComputePipelineState> p_mqa_attn_batch;
    id<MTLComputePipelineState> p_mqa_kv_v4;
    id<MTLComputePipelineState> p_mqa_kv_only_v4;
    id<MTLComputePipelineState> p_mqa_kv_compact_v4;
    id<MTLComputePipelineState> p_mqa_bk64_direct;
    id<MTLComputePipelineState> p_mqa_bk64_sk_part;
    id<MTLComputePipelineState> p_mqa_bk64_sk_comb;
    id<MTLComputePipelineState> p_mqa_bk64_tree_direct;
    id<MTLComputePipelineState> p_mqa_bk64_tree_sk_part;
    id<MTLComputePipelineState> p_mqa_qkv_write;
    id<MTLComputePipelineState> p_mqa_qkv_only;
    id<MTLComputePipelineState> p_mqa_qkv_compact;
    id<MTLComputePipelineState> p_mqa_qkv_sk_t1;
    id<MTLComputePipelineState> p_mqa_qkv_sk_t2;
    id<MTLComputePipelineState> p_mqa_qkv_sk_t4;
    id<MTLComputePipelineState> p_mqa_qkv_tree_sk_t1;
    id<MTLComputePipelineState> p_mqa_qkv_tree_sk_t2;
    id<MTLComputePipelineState> p_mqa_qkv_tree_sk_t4;
    id<MTLComputePipelineState> p_mqa_qkv_pf;
    id<MTLComputePipelineState> p_mqa_qkv_reduce;
    id<MTLComputePipelineState> p_moe_router;
    id<MTLComputePipelineState> p_moe_router_group_small;
    id<MTLComputePipelineState> p_moe_w1_dec;
    id<MTLComputePipelineState> p_moe_w2_dec;
    id<MTLComputePipelineState> p_moe_group_small;
    id<MTLComputePipelineState> p_moe_w1_multi;
    id<MTLComputePipelineState> p_moe_w2_multi;
    id<MTLComputePipelineState> p_moe_sort;
    id<MTLComputePipelineState> p_moe_gather;
    id<MTLComputePipelineState> p_moe_w1_grp;
    id<MTLComputePipelineState> p_moe_w2_grp;
    id<MTLComputePipelineState> p_moe_w1_tc16;
    id<MTLComputePipelineState> p_moe_w2_tc16;
    id<MTLComputePipelineState> p_moe_red10;
    id<MTLComputePipelineState> p_argmax1;
    id<MTLComputePipelineState> p_argmax2;
    id<MTLComputePipelineState> p_topk1;
    id<MTLComputePipelineState> p_topk2;
    id<MTLComputePipelineState> p_sample_filter;
    id<MTLComputePipelineState> p_mtp_prep_ids;
    id<MTLComputePipelineState> p_mtp_prep_batch;
    id<MTLComputePipelineState> p_add_rms_norm;
    id<MTLComputePipelineState> p_add2_rms_norm;
    id<MTLComputePipelineState> p_copy_buf;
    id<MTLComputePipelineState> p_copy_buf_v4;
    id<MTLComputePipelineState> p_copy_i32_1;
    id<MTLComputePipelineState> p_write_sentinel;

    st_model_t st;
    tekken_t tk;
    nc_qmode_t qmode;
    uint32_t max_ctx;
    uint32_t pf_chunk;
    int cb_splits;
    size_t page_size;
    int use_mtp;
    int n_draft;
    nc_spec_mode_t spec_mode;
    int tree_max_t;
    int tree_max_depth;
    int tree_width;
    float tree_p_expand;
    float tree_p_verify;
    float tree_decay;
    float tree_c_base;
    float tree_c_tok;
    float tree_c_rnd;
    int tree_stats;
    int use_ngram;
    int ngram_max_draft;
    int ngram_min_match;
    int ngram_seed_min;
    int ngram_lazy_min;
    int ngram_mtp_seed;
    int ngram_lazy_mtp;
    int ngram_trace;
    nc_sam_t sam;
    int32_t *sam_raw_prompt;
    size_t sam_raw_len;
    size_t sam_raw_cap;
    int gdp_layers[32];
    int n_gdp;
    int mqa_layers[16];
    int n_mqa;
    int next_active[NC_NLAYERS];
    int use_concurrent;
    int use_spin;
    int use_preencode;
    int use_residency;
    int use_depth2;
    uint32_t sent_seq;
    uint32_t ver_sent_seq;
    id<MTLEvent> ev;
    uint64_t ev_seq;
    id residency_set;

    const st_tensor_t *tok_emb_t;
    const st_tensor_t *lm_head_t;
    id<MTLBuffer> b_small;
    uint64_t small_pos;
    nc_ref_t final_r_logit;
    nc_ref_t final_norm;
    nc_lin_t lm_head;
    nc_lin_t lm_head_draft;
    uint32_t draft_vocab_base;
    uint32_t draft_n_extra;
    int draft_use_full;
    uint32_t draft_gen_cur;
    int32_t *draft_base_ids;
    int32_t *vocab_to_draft_rank;
    uint32_t *draft_extra_gen;
    id<MTLBuffer> b_draft_idx;
    id<MTLBuffer> b_draft_extra_qs;
    id<MTLBuffer> b_draft_extra_sb;
    nc_layer_t layers[NC_NLAYERS];
    nc_ref_t mtp_norm_e;
    nc_ref_t mtp_norm_h;
    nc_ref_t mtp_norm;
    nc_lin_t mtp_linear;
    nc_lin_t mtp_wq;
    nc_lin_t mtp_wkv;
    nc_layer_t mtp_layer;
    NSMutableArray<id<MTLBuffer>> *owned_bufs;

    id<MTLBuffer> b_streams;
    id<MTLBuffer> b_h_final;
    id<MTLBuffer> b_mtp_emb;
    id<MTLBuffer> b_mtp_cat;
    id<MTLBuffer> b_mtp_res;
    id<MTLBuffer> b_mtp_h;
    id<MTLBuffer> b_mtp_h_prev;
    id<MTLBuffer> b_mtp_h_tree;
    id<MTLBuffer> b_mtp_pending_h;
    id<MTLBuffer> b_spec_S;
    id<MTLBuffer> b_spec_conv;
    id<MTLBuffer> b_gdp_replay[2];
    uint32_t gdp_rep_cap_t;
    uint32_t gdp_rep_parity;
    uint32_t gdp_pending_n;
    uint32_t gdp_commit_n;
    uint32_t gdp_commit_path[16];
    id<MTLBuffer> b_norm_a;
    id<MTLBuffer> b_norm_b;
    id<MTLBuffer> b_tmp_d;
    id<MTLBuffer> b_tmp_d2;
    id<MTLBuffer> b_tmp_d3;
    id<MTLBuffer> b_qkv_gate;
    id<MTLBuffer> b_qkv_conv;
    id<MTLBuffer> b_db;
    id<MTLBuffer> b_gdp_o;
    id<MTLBuffer> b_gdp_on;
    id<MTLBuffer> b_mqa_out;
    id<MTLBuffer> b_mqa_part_o;
    id<MTLBuffer> b_mqa_part_ml;
    id<MTLBuffer> b_dense_hid;
    id<MTLBuffer> b_router_logits;
    id<MTLBuffer> b_topk_ids;
    id<MTLBuffer> b_topk_w;
    id<MTLBuffer> b_exp_offs;
    id<MTLBuffer> b_sorted_pairs;
    id<MTLBuffer> b_moe_tiles;
    id<MTLBuffer> b_ind_w1;
    id<MTLBuffer> b_ind_w2;
    id<MTLBuffer> b_lat_sorted;
    id<MTLBuffer> b_lat_in;
    id<MTLBuffer> b_lat_out;
    id<MTLBuffer> b_lat_norm;
    id<MTLBuffer> b_moe_hid;
    id<MTLBuffer> b_pair_out;
    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_part_v;
    id<MTLBuffer> b_part_i;
    id<MTLBuffer> b_topk_vals;
    id<MTLBuffer> b_topk_toks;
    id<MTLBuffer> b_argmax_out;
    id<MTLBuffer> b_pf_slots;
    id<MTLBuffer> b_pf_pos;
    id<MTLBuffer> b_argmax_max;
    id<MTLBuffer> b_cand_cnt;
    id<MTLBuffer> b_cand_v;
    id<MTLBuffer> b_cand_i;
    id<MTLBuffer> b_v_ids;
    id<MTLBuffer> b_mtp_in_ids;
    id<MTLBuffer> b_sentinel;
    id<MTLBuffer> b_tree_meta;
    id<MTLBuffer> b_kv_blk_scores;
    id<MTLBuffer> b_kv_blk_list;
    id<MTLComputePipelineState> p_mqa_qkv_blk_summary;
    id<MTLComputePipelineState> p_mqa_qkv_blk_score;
    id<MTLComputePipelineState> p_mqa_qkv_blk_select;
    id<MTLComputePipelineState> p_mqa_qkv_bk64_sk_t1;
    id<MTLComputePipelineState> p_mqa_qkv_bk64_tree_sk_t1;

    int debug;
    int profile;
    int legacy_mqa;
    int gdn_mode;
    nc_kv_mode_t kv_mode;
    int kv_mtp_quant;
    int kv_nt_override;
    int kv_sparse;
    uint32_t kv_sparse_min;
    uint32_t kv_sparse_topk;
    size_t scratch_cap;
} nc_ctx_t;

static double nc_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int nc_spin_wait_cb(id<MTLCommandBuffer> cb, volatile _Atomic uint32_t *sent, uint32_t target)
{
    uint64_t spins = 0;
    while (atomic_load_explicit(sent, memory_order_acquire) < target) {
        if ((++spins & 0xFFFFu) == 0u) {
            MTLCommandBufferStatus st = [cb status];
            if (st == MTLCommandBufferStatusCompleted) return 0;
            if (st == MTLCommandBufferStatusError) { [cb waitUntilCompleted]; return -1; }
            if (spins > 200000000ULL) { [cb waitUntilCompleted]; return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -1; }
        }
        __asm__ volatile("yield");
    }
    return 0;
}

static inline void nc_barrier(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc)
{
    if (c->use_concurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static inline id<MTLComputeCommandEncoder> nc_begin_enc(nc_ctx_t *c, id<MTLCommandBuffer> *out_cb)
{
    id<MTLCommandBuffer> cb = [c->queue commandBufferWithUnretainedReferences];
    *out_cb = cb;
    return c->use_concurrent
        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
        : [cb computeCommandEncoder];
}

static inline void nc_encode_sentinel(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, uint32_t slot, uint32_t seq)
{
    nc_barrier(c, enc);
    uint32_t scfg[2] = { slot, seq };
    [enc setComputePipelineState:c->p_write_sentinel];
    [enc setBytes:scfg length:sizeof(scfg) atIndex:0];
    [enc setBuffer:c->b_sentinel offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}

static inline void nc_collect_gpu_time(id<MTLCommandBuffer> cb, double *acc)
{
    if (!cb) return;
    if (cb.GPUEndTime <= cb.GPUStartTime) [cb waitUntilCompleted];
    if (cb.error) {
        fprintf(stderr, "METAL ERROR: %s\n", cb.error.localizedDescription.UTF8String);
    }
    if (acc) {
        double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (dt > 0.0 && dt < 60.0) *acc += dt;
    }
}

static inline float nc_bf16_f32(uint16_t u)
{
    uint32_t x = (uint32_t)u << 16;
    float f;
    memcpy(&f, &x, 4);
    return f;
}

static inline uint16_t nc_f32_to_f16(float x)
{
    __fp16 h = (__fp16)x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static void nc_quant_row_bf16_to_q4s_cpu(const uint16_t *src_row, uint32_t K,
                                         uint8_t *dst_qs, uint16_t *dst_sb)
{
    uint32_t nb = K >> 6;
    for (uint32_t b = 0; b < nb; b++) {
        const uint16_t *src = src_row + (size_t)b * 64;
        float vals[64];
        float vmin = nc_bf16_f32(src[0]);
        float vmax = vmin;
        for (uint32_t i = 0; i < 64; i++) {
            float v = nc_bf16_f32(src[i]);
            vals[i] = v;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float scale = (vmax - vmin) / 15.0f;
        float inv_s = scale > 0.0f ? (15.0f / (vmax - vmin)) : 0.0f;
        dst_sb[b * 2 + 0] = nc_f32_to_f16(scale);
        dst_sb[b * 2 + 1] = nc_f32_to_f16(vmin);
        uint8_t *dst = dst_qs + (size_t)b * 32;
        for (uint32_t i = 0; i < 32; i++) {
            int q0 = (int)lrintf((vals[2 * i] - vmin) * inv_s);
            int q1 = (int)lrintf((vals[2 * i + 1] - vmin) * inv_s);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            dst[i] = (uint8_t)((uint32_t)q0 | ((uint32_t)q1 << 4));
        }
    }
}

static nc_ref_t nc_wrap_range(nc_ctx_t *c, uint32_t shard, uint64_t off, uint64_t len, int keep);

static void nc_draft_shortlist_init(nc_ctx_t *c, int draft_q8)
{
    uint32_t base_n = 65536u;
    const char *dv_env = getenv("MLXASM_DRAFT_VOCAB");
    if (dv_env && dv_env[0] != '\0') {
        int v = atoi(dv_env);
        if (v <= 0 || v >= NC_VOCAB) base_n = NC_VOCAB;
        else if (v < 4096) base_n = 4096u;
        else base_n = (uint32_t)((v + 15) & ~15);
    }
    if (c->qmode == NC_Q_BF16) base_n = NC_VOCAB;
    c->draft_vocab_base = base_n;
    c->draft_n_extra = 0;
    c->draft_use_full = (base_n >= NC_VOCAB) ? 1 : 0;
    c->draft_gen_cur = 1;

    c->draft_base_ids = (int32_t *)malloc(NC_VOCAB * sizeof(int32_t));
    c->vocab_to_draft_rank = (int32_t *)malloc(NC_VOCAB * sizeof(int32_t));
    c->draft_extra_gen = (uint32_t *)calloc(NC_VOCAB, sizeof(uint32_t));

    int32_t pos = 0;
    for (int32_t id = 0; id < 1000 && id < NC_VOCAB; id++) {
        c->draft_base_ids[pos] = id;
        c->vocab_to_draft_rank[id] = pos++;
    }
    int32_t ascii_seen = 0;
    uint8_t *tier = (uint8_t *)calloc(NC_VOCAB, 1);
    for (int32_t id = 1000; id < NC_VOCAB; id++) {
        char buf[512];
        size_t bl = tekken_decode(&c->tk, id, buf, sizeof(buf));
        int ok = 1;
        for (size_t i = 0; i < bl; i++) {
            if ((unsigned char)buf[i] >= 128u) { ok = 0; break; }
        }
        if (!ok) {
            tier[id] = 3;
            c->vocab_to_draft_rank[id] = -1;
            continue;
        }
        if (ascii_seen < 40000) {
            c->draft_base_ids[pos] = id;
            c->vocab_to_draft_rank[id] = pos++;
            tier[id] = 0;
        } else {
            int code_like = (bl <= 5);
            if (!code_like) {
                for (size_t i = 0; i < bl; i++) {
                    unsigned char ch = (unsigned char)buf[i];
                    if ((ch >= '0' && ch <= '9') ||
                        (ch != ' ' && !(ch >= 'a' && ch <= 'z') && !(ch >= 'A' && ch <= 'Z'))) {
                        code_like = 1;
                        break;
                    }
                    if (i > 0 && ch >= 'A' && ch <= 'Z') {
                        code_like = 1;
                        break;
                    }
                }
            }
            tier[id] = code_like ? 1 : 2;
            c->vocab_to_draft_rank[id] = -1;
        }
        ascii_seen++;
    }
    for (uint8_t t_ord = 1; t_ord <= 3; t_ord++) {
        for (int32_t id = 1000; id < NC_VOCAB; id++) {
            if (tier[id] == t_ord) {
                c->draft_base_ids[pos] = id;
                c->vocab_to_draft_rank[id] = pos++;
            }
        }
    }
    free(tier);

    MTLResourceOptions uopts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    c->b_draft_idx = [c->dev newBufferWithLength:(size_t)NC_VOCAB * sizeof(int32_t) options:uopts];
    [c->owned_bufs addObject:c->b_draft_idx];
    memcpy(c->b_draft_idx.contents, c->draft_base_ids, (size_t)NC_VOCAB * sizeof(int32_t));

    if (c->qmode == NC_Q_BF16 || draft_q8 == 1 || (draft_q8 == 2 && base_n >= NC_VOCAB)) {
        c->lm_head_draft = c->lm_head;
        return;
    }

    const st_tensor_t *t = c->lm_head_t;
    nc_lin_t l = {nil, 0, 0, 0, 0, NC_Q_Q4S};
    l.K = (uint32_t)t->shape[1];
    l.N = base_n;
    size_t qs_bytes = ((size_t)l.N * (l.K / 2) + 15ULL) & ~15ULL;
    size_t out_bytes = qs_bytes + (size_t)l.N * (l.K / 64) * 4;
    id<MTLBuffer> dst = [c->dev newBufferWithLength:out_bytes options:uopts];
    [c->owned_bufs addObject:dst];
    l.buf = dst;
    l.off = 0;
    l.sc_off = qs_bytes;
    l.qmode = NC_Q_Q4S;

    @autoreleasepool {
        nc_ref_t src = nc_wrap_range(c, t->shard, t->offset, t->nbytes, 0);
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t cfg[4] = { l.K, l.N, 0, 0 };
        if (base_n < NC_VOCAB) {
            [enc setComputePipelineState:c->p_quant_q4s_perm];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:src.buf offset:src.off atIndex:1];
            [enc setBuffer:dst offset:0 atIndex:2];
            [enc setBuffer:dst offset:l.sc_off atIndex:3];
            [enc setBuffer:c->b_draft_idx offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(l.K / 64, l.N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else {
            [enc setComputePipelineState:c->p_quant_q4s];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:src.buf offset:src.off atIndex:1];
            [enc setBuffer:dst offset:0 atIndex:2];
            [enc setBuffer:dst offset:l.sc_off atIndex:3];
            [enc dispatchThreads:MTLSizeMake(l.K / 64, l.N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    c->lm_head_draft = l;

    if (base_n < NC_VOCAB) {
        c->b_draft_extra_qs = [c->dev newBufferWithLength:(size_t)NC_DRAFT_EXTRA_CAP * (l.K / 2) options:uopts];
        c->b_draft_extra_sb = [c->dev newBufferWithLength:(size_t)NC_DRAFT_EXTRA_CAP * (l.K / 64) * 4 options:uopts];
        [c->owned_bufs addObject:c->b_draft_extra_qs];
        [c->owned_bufs addObject:c->b_draft_extra_sb];
    }
}

static inline void nc_draft_shortlist_add(nc_ctx_t *c, int32_t tid)
{
    if (!c->use_mtp || c->draft_use_full || tid < 0 || tid >= NC_VOCAB) return;
    if (c->vocab_to_draft_rank[tid] < (int32_t)c->draft_vocab_base) return;
    if (c->draft_extra_gen[tid] == c->draft_gen_cur) return;
    if (c->draft_n_extra >= NC_DRAFT_EXTRA_CAP) {
        c->draft_use_full = 1;
        return;
    }
    uint32_t e = c->draft_n_extra++;
    c->draft_extra_gen[tid] = c->draft_gen_cur;
    ((int32_t *)c->b_draft_idx.contents)[c->draft_vocab_base + e] = tid;
    if (c->lm_head_draft.qmode == NC_Q_Q4S && c->b_draft_extra_qs && c->lm_head_t) {
        const uint16_t *w = (const uint16_t *)st_tensor_ptr(&c->st, c->lm_head_t);
        uint32_t K = c->lm_head_draft.K;
        nc_quant_row_bf16_to_q4s_cpu(
            w + (size_t)tid * K, K,
            (uint8_t *)c->b_draft_extra_qs.contents + (size_t)e * (K / 2),
            (uint16_t *)c->b_draft_extra_sb.contents + (size_t)e * (K / 64) * 2);
    }
}

static void nc_draft_shortlist_prepare(nc_ctx_t *c, const int32_t *prompt_ids, size_t n_prompt)
{
    if (!c->use_mtp) return;
    if (c->draft_vocab_base >= NC_VOCAB) {
        c->draft_use_full = 1;
        c->draft_n_extra = 0;
        return;
    }
    c->draft_gen_cur++;
    if (c->draft_gen_cur == 0) {
        memset(c->draft_extra_gen, 0, NC_VOCAB * sizeof(uint32_t));
        c->draft_gen_cur = 1;
    }
    c->draft_n_extra = 0;
    c->draft_use_full = 0;
    for (size_t i = 0; i < n_prompt; i++) {
        nc_draft_shortlist_add(c, prompt_ids[i]);
        if (c->draft_use_full) break;
    }
}

static inline int32_t nc_draft_map_id(const nc_ctx_t *c, int32_t row_id)
{
    if (c->draft_use_full || !c->b_draft_idx) return row_id;
    uint32_t lim = c->draft_vocab_base + c->draft_n_extra;
    if (row_id < 0 || (uint32_t)row_id >= lim) return 0;
    return ((const int32_t *)c->b_draft_idx.contents)[row_id];
}

static id<MTLComputePipelineState> nc_make_pso(nc_ctx_t *c, const char *fn)
{
    NSError *err = nil;
    id<MTLFunction> f = [c->lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
    if (!f) {
        fprintf(stderr, "nemochonk: missing Metal function %s\n", fn);
        return nil;
    }
    id<MTLComputePipelineState> p = [c->dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) {
        fprintf(stderr, "nemochonk: PSO error %s: %s\n", fn, err.localizedDescription.UTF8String);
    }
    return p;
}

static nc_ref_t nc_wrap_range(nc_ctx_t *c, uint32_t shard, uint64_t off, uint64_t len, int keep)
{
    st_shard_t *sh = &c->st.shards[shard];
    uint64_t pg = (uint64_t)c->page_size;
    uint64_t st = off & ~(pg - 1);
    uint64_t en = (off + len + pg - 1) & ~(pg - 1);
    uint64_t file_al = (sh->file_size + pg - 1) & ~(pg - 1);
    if (en > file_al) en = file_al;
    id<MTLBuffer> mb = [c->dev newBufferWithBytesNoCopy:(uint8_t *)sh->base + st
                                                 length:(NSUInteger)(en - st)
                                                options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                            deallocator:nil];
    if (mb && keep) [c->owned_bufs addObject:mb];
    nc_ref_t r = { mb, off - st };
    return r;
}

static nc_ref_t nc_pack_small(nc_ctx_t *c, const char *name)
{
    const st_tensor_t *t = st_find(&c->st, name);
    if (!t) {
        fprintf(stderr, "nemochonk: missing small tensor %s\n", name);
        nc_ref_t z = {nil, 0};
        return z;
    }
    uint64_t pos = (c->small_pos + 15ULL) & ~15ULL;
    memcpy((uint8_t *)c->b_small.contents + pos, st_tensor_ptr(&c->st, t), (size_t)t->nbytes);
    c->small_pos = pos + t->nbytes;
    nc_ref_t r = { c->b_small, pos };
    return r;
}

static nc_lin_t nc_load_lin(nc_ctx_t *c, const char *name, nc_qmode_t target_q)
{
    nc_lin_t l = {nil, 0, 0, 0, 0, NC_Q_BF16};
    const st_tensor_t *t = st_find(&c->st, name);
    if (!t || t->ndim != 2) {
        fprintf(stderr, "nemochonk: missing/bad linear %s\n", name);
        return l;
    }
    l.N = (uint32_t)t->shape[0];
    l.K = (uint32_t)t->shape[1];
    if (target_q == NC_Q_BF16 || (target_q == NC_Q_Q8 && (l.K % 32 != 0)) ||
        ((target_q == NC_Q_Q4 || target_q == NC_Q_Q4S) && (l.K % 64 != 0))) {
        nc_ref_t r = nc_wrap_range(c, t->shard, t->offset, t->nbytes, 1);
        l.buf = r.buf;
        l.off = r.off;
        l.qmode = NC_Q_BF16;
        return l;
    }
    size_t qs_bytes = 0, out_bytes = 0;
    if (target_q == NC_Q_Q8) {
        qs_bytes = ((size_t)l.N * l.K + 15ULL) & ~15ULL;
        out_bytes = qs_bytes + (size_t)l.N * (l.K / 32) * 2;
    } else if (target_q == NC_Q_Q4S) {
        qs_bytes = ((size_t)l.N * (l.K / 2) + 15ULL) & ~15ULL;
        out_bytes = qs_bytes + (size_t)l.N * (l.K / 64) * 4;
    } else {
        out_bytes = (size_t)l.N * (l.K / 64) * 36;
    }
    id<MTLBuffer> dst = [c->dev newBufferWithLength:out_bytes
                                            options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    [c->owned_bufs addObject:dst];
    l.buf = dst;
    l.off = 0;
    l.sc_off = (target_q == NC_Q_Q8 || target_q == NC_Q_Q4S) ? qs_bytes : 0;
    l.qmode = target_q;

    @autoreleasepool {
        nc_ref_t src = nc_wrap_range(c, t->shard, t->offset, t->nbytes, 0);
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        uint32_t cfg[4] = { l.K, l.N, 0, 0 };
        if (target_q == NC_Q_Q8) {
            [enc setComputePipelineState:c->p_quant_q8];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:src.buf offset:src.off atIndex:1];
            [enc setBuffer:dst offset:0 atIndex:2];
            [enc setBuffer:dst offset:l.sc_off atIndex:3];
            [enc dispatchThreads:MTLSizeMake(l.K / 32, l.N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else if (target_q == NC_Q_Q4S) {
            [enc setComputePipelineState:c->p_quant_q4s];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:src.buf offset:src.off atIndex:1];
            [enc setBuffer:dst offset:0 atIndex:2];
            [enc setBuffer:dst offset:l.sc_off atIndex:3];
            [enc dispatchThreads:MTLSizeMake(l.K / 64, l.N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        } else {
            [enc setComputePipelineState:c->p_quant_q4a];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:src.buf offset:src.off atIndex:1];
            [enc setBuffer:dst offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(l.K / 64, l.N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return l;
}

static nc_lin_t nc_load_fused4(nc_ctx_t *c,
                               const char *n0, const char *n1, const char *n2, const char *n3,
                               nc_qmode_t target_q)
{
    nc_lin_t l = {nil, 0, 0, 0, 0, NC_Q_BF16};
    const char *names[4] = { n0, n1, n2, n3 };
    const st_tensor_t *ts[4];
    uint32_t total_N = 0, K = 0;
    int cnt = 0;
    for (int i = 0; i < 4; i++) {
        if (!names[i]) break;
        ts[i] = st_find(&c->st, names[i]);
        if (!ts[i]) { fprintf(stderr, "nemochonk: missing %s\n", names[i]); return l; }
        K = (uint32_t)ts[i]->shape[1];
        total_N += (uint32_t)ts[i]->shape[0];
        cnt++;
    }
    l.K = K;
    l.N = total_N;
    l.qmode = target_q;
    size_t qs_row_bytes = (target_q == NC_Q_Q4S) ? (size_t)(K / 2) : (size_t)K;
    size_t qs_bytes = ((size_t)total_N * qs_row_bytes + 15ULL) & ~15ULL;
    size_t sc_row_bytes = (target_q == NC_Q_Q4S) ? (size_t)(K / 64) * 4 : (size_t)(K / 32) * 2;
    size_t row_bytes = (target_q == NC_Q_BF16) ? (size_t)K * 2
                     : (target_q == NC_Q_Q8)   ? (size_t)K
                     : (target_q == NC_Q_Q4S)  ? (size_t)(K / 2)
                                               : (size_t)(K / 64) * 36;
    size_t total_bytes = (target_q == NC_Q_Q8 || target_q == NC_Q_Q4S) ? (qs_bytes + sc_row_bytes * total_N) : (row_bytes * total_N);
    id<MTLBuffer> dst = [c->dev newBufferWithLength:total_bytes
                                            options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    [c->owned_bufs addObject:dst];
    l.buf = dst;
    l.off = 0;
    l.sc_off = (target_q == NC_Q_Q8 || target_q == NC_Q_Q4S) ? qs_bytes : 0;

    uint32_t row_off = 0;
    for (int i = 0; i < cnt; i++) {
        uint32_t ni = (uint32_t)ts[i]->shape[0];
        if (target_q == NC_Q_BF16) {
            memcpy((uint8_t *)dst.contents + (size_t)row_off * row_bytes,
                   st_tensor_ptr(&c->st, ts[i]),
                   (size_t)ni * row_bytes);
        } else {
            @autoreleasepool {
                nc_ref_t src = nc_wrap_range(c, ts[i]->shard, ts[i]->offset, ts[i]->nbytes, 0);
                id<MTLCommandBuffer> cb = [c->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t cfg[4] = { K, ni, 0, 0 };
                if (target_q == NC_Q_Q8) {
                    [enc setComputePipelineState:c->p_quant_q8];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                    [enc setBuffer:src.buf offset:src.off atIndex:1];
                    [enc setBuffer:dst offset:(size_t)row_off * K atIndex:2];
                    [enc setBuffer:dst offset:l.sc_off + (size_t)row_off * sc_row_bytes atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(K / 32, ni, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                } else if (target_q == NC_Q_Q4S) {
                    [enc setComputePipelineState:c->p_quant_q4s];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                    [enc setBuffer:src.buf offset:src.off atIndex:1];
                    [enc setBuffer:dst offset:(size_t)row_off * qs_row_bytes atIndex:2];
                    [enc setBuffer:dst offset:l.sc_off + (size_t)row_off * sc_row_bytes atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(K / 64, ni, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                } else {
                    [enc setComputePipelineState:c->p_quant_q4a];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                    [enc setBuffer:src.buf offset:src.off atIndex:1];
                    [enc setBuffer:dst offset:(size_t)row_off * row_bytes atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(K / 64, ni, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        row_off += ni;
    }
    return l;
}

static void nc_enc_linear(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                          const nc_lin_t *w, id<MTLBuffer> X, uint64_t x_off,
                          id<MTLBuffer> Y, uint64_t y_off, uint32_t T, uint32_t act)
{
    uint32_t cfg[4] = { w->K, w->N, T, act };
    if (T == 1) {
        if (w->qmode == NC_Q_BF16) {
            if (w->N <= 512) {
                [enc setComputePipelineState:c->p_matvec_bf16_1r];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:w->buf offset:w->off atIndex:1];
                [enc setBuffer:X offset:x_off atIndex:2];
                [enc setBuffer:Y offset:y_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(w->N, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:c->p_matvec_bf16];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:w->buf offset:w->off atIndex:1];
                [enc setBuffer:X offset:x_off atIndex:2];
                [enc setBuffer:Y offset:y_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((w->N + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        } else if (w->qmode == NC_Q_Q8) {
            id<MTLComputePipelineState> pso;
            uint32_t gx;
            if ((w->K % 512 == 0) && w->N <= 1024) {
                pso = c->p_matvec_q8_u4_1r;
                gx = (w->N + 3) / 4;
            } else if (w->N <= 3072 || w->N >= 8192) {
                pso = c->p_matvec_q8_1r;
                gx = (w->N + 3) / 4;
            } else {
                pso = c->p_matvec_q8;
                gx = (w->N + 7) / 8;
            }
            [enc setComputePipelineState:pso];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:w->buf offset:w->sc_off atIndex:2];
            [enc setBuffer:X offset:x_off atIndex:3];
            [enc setBuffer:Y offset:y_off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (w->qmode == NC_Q_Q4S) {
            int r4 = (w->N >= 16384);
            [enc setComputePipelineState:(r4 ? c->p_matvec_q4s_4r : c->p_matvec_q4s_2r)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:w->buf offset:w->sc_off atIndex:2];
            [enc setBuffer:X offset:x_off atIndex:3];
            [enc setBuffer:Y offset:y_off atIndex:4];
            uint32_t gx = r4 ? ((w->N + 15) / 16) : ((w->N + 7) / 8);
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            int r1 = (w->N <= 3072);
            [enc setComputePipelineState:(r1 ? c->p_matvec_q4a_1r : c->p_matvec_q4a)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            uint32_t gx = r1 ? ((w->N + 3) / 4) : ((w->N + 7) / 8);
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (w->qmode == NC_Q_Q8 && T <= 16 && (w->K % 64 == 0)) {
        uint32_t gy = (T + 7) / 8;
        id<MTLComputePipelineState> pso;
        uint32_t gx, tg = 128;
        if (T > 8 && w->N <= 1024) {
            pso = c->p_matvec_q8_regmma_s8_1t_t16;
            gx = (w->N + 7) / 8;
            gy = (T + 15) / 16;
            tg = 256;
        } else if (T > 8 && w->N >= 4096) {
            pso = c->p_matvec_q8_regmma_s4_2t_t16;
            gx = (w->N + 15) / 16;
            gy = 1;
        } else if (w->N <= 1024) {
            pso = c->p_matvec_q8_regmma_s8_1t;
            gx = (w->N + 7) / 8;
            tg = 256;
        } else if (w->N >= 16384 && T <= 8) {
            pso = c->p_matvec_q8_regmma_s4_2t_pipe;
            gx = (w->N + 15) / 16;
        } else if (w->N <= 3072 && T <= 8) {
            pso = c->p_matvec_q8_regmma_s4_1t;
            gx = (w->N + 7) / 8;
        } else {
            pso = c->p_matvec_q8_regmma_s4_2t;
            gx = (w->N + 15) / 16;
        }
        [enc setComputePipelineState:pso];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:w->buf offset:w->off atIndex:1];
        [enc setBuffer:w->buf offset:w->sc_off atIndex:2];
        [enc setBuffer:X offset:x_off atIndex:3];
        [enc setBuffer:Y offset:y_off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else if (w->qmode == NC_Q_Q4S && T <= 16 && (w->K % 64 == 0)) {
        uint32_t gy = (T + 7) / 8;
        id<MTLComputePipelineState> pso;
        uint32_t gx, tg = 128;
        if (w->N <= 1024) {
            pso = c->p_matvec_q4s_regmma_s8_1t;
            gx = (w->N + 7) / 8;
            tg = 256;
        } else if (w->N <= 3072) {
            pso = c->p_matvec_q4s_regmma_s4_1t;
            gx = (w->N + 7) / 8;
        } else {
            pso = c->p_matvec_q4s_regmma_s4_2t;
            gx = (w->N + 15) / 16;
        }
        [enc setComputePipelineState:pso];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:w->buf offset:w->off atIndex:1];
        [enc setBuffer:w->buf offset:w->sc_off atIndex:2];
        [enc setBuffer:X offset:x_off atIndex:3];
        [enc setBuffer:Y offset:y_off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    } else if (w->qmode == NC_Q_BF16 && T <= 16) {
        uint32_t gy = (T + 3) / 4;
        if (w->N <= 512) {
            [enc setComputePipelineState:c->p_matvec_bf16_1r_multi];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(w->N, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:c->p_matvec_bf16_multi];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((w->N + 3) / 4, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (T <= 4) {
        if (w->qmode == NC_Q_Q8) {
            int r2 = (w->N >= 768);
            [enc setComputePipelineState:(r2 ? c->p_matvec_q8_multi_2r : c->p_matvec_q8_multi)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:w->buf offset:w->sc_off atIndex:2];
            [enc setBuffer:X offset:x_off atIndex:3];
            [enc setBuffer:Y offset:y_off atIndex:4];
            uint32_t gx = r2 ? ((w->N + 7) / 8) : ((w->N + 3) / 4);
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            int r2 = (w->N >= 768);
            [enc setComputePipelineState:(r2 ? c->p_matvec_q4a_multi_2r : c->p_matvec_q4a_multi)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            uint32_t gx = r2 ? ((w->N + 7) / 8) : ((w->N + 3) / 4);
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        if (w->qmode == NC_Q_Q8 || w->qmode == NC_Q_Q4S) {
            [enc setComputePipelineState:(w->qmode == NC_Q_Q4S ? c->p_gemm_q4s : c->p_gemm_q8)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:w->buf offset:w->sc_off atIndex:2];
            [enc setBuffer:X offset:x_off atIndex:3];
            [enc setBuffer:Y offset:y_off atIndex:4];
        } else {
            id<MTLComputePipelineState> pso = (w->qmode == NC_Q_BF16) ? c->p_gemm_bf16 : c->p_gemm_q4a;
            [enc setComputePipelineState:pso];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:w->buf offset:w->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
        }
        uint32_t gx = (w->N + 63) / 64;
        uint32_t gy = (T + 63) / 64;
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void nc_reset_states_slot(nc_ctx_t *c, uint32_t slot)
{
    size_t s_bytes = (size_t)NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float);
    size_t c_bytes = (size_t)NC_GDP_QKV_C * 3 * sizeof(float);
    for (int i = 0; i < NC_NLAYERS; i++) {
        if (c->layers[i].gdp_S) {
            memset((uint8_t *)c->layers[i].gdp_S.contents + (size_t)slot * s_bytes, 0, s_bytes);
        }
        if (c->layers[i].gdp_conv) {
            memset((uint8_t *)c->layers[i].gdp_conv.contents + (size_t)slot * c_bytes, 0, c_bytes);
        }
    }
    if (slot == 0) {
        c->gdp_rep_parity = 0;
        c->gdp_pending_n = 0;
        c->gdp_commit_n = 0;
        for (int i = 0; i < NC_NLAYERS; i++) c->layers[i].k_blk_built = 0;
        c->mtp_layer.k_blk_built = 0;
    }
}

static void nc_reset_states(nc_ctx_t *c)
{
    nc_reset_states_slot(c, 0);
}

static int nc_load_layer_experts_prefix(nc_ctx_t *c, nc_layer_t *ly, const char *prefix)
{
    uint32_t sh_ids[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };
    uint64_t sh_min[2] = { UINT64_MAX, UINT64_MAX };
    uint64_t sh_max[2] = { 0, 0 };
    int n_sh = 0;

    const st_tensor_t *t_w1[NC_MOE_E], *t_w1s[NC_MOE_E], *t_w2[NC_MOE_E], *t_w2s[NC_MOE_E];
    char kn[256];
    for (int e = 0; e < NC_MOE_E; e++) {
        snprintf(kn, sizeof(kn), "%s.experts.%d.w1.weight", prefix, e);
        t_w1[e] = st_find(&c->st, kn);
        snprintf(kn, sizeof(kn), "%s.experts.%d.w1.weight_scale", prefix, e);
        t_w1s[e] = st_find(&c->st, kn);
        snprintf(kn, sizeof(kn), "%s.experts.%d.w2.weight", prefix, e);
        t_w2[e] = st_find(&c->st, kn);
        snprintf(kn, sizeof(kn), "%s.experts.%d.w2.weight_scale", prefix, e);
        t_w2s[e] = st_find(&c->st, kn);
        const st_tensor_t *arr[4] = { t_w1[e], t_w1s[e], t_w2[e], t_w2s[e] };
        for (int k = 0; k < 4; k++) {
            if (!arr[k]) { fprintf(stderr, "nemochonk: missing expert tensor %s e=%d k=%d\n", prefix, e, k); return -1; }
            int slot = -1;
            for (int s = 0; s < n_sh; s++) if (sh_ids[s] == arr[k]->shard) { slot = s; break; }
            if (slot < 0) {
                if (n_sh >= 2) { fprintf(stderr, "nemochonk: %s spans >2 shards\n", prefix); return -1; }
                slot = n_sh++;
                sh_ids[slot] = arr[k]->shard;
            }
            if (arr[k]->offset < sh_min[slot]) sh_min[slot] = arr[k]->offset;
            if (arr[k]->offset + arr[k]->nbytes > sh_max[slot]) sh_max[slot] = arr[k]->offset + arr[k]->nbytes;
        }
    }

    uint64_t pg = (uint64_t)c->page_size;
    uint64_t base_off[2] = { 0, 0 };
    id<MTLBuffer> bufs[2] = { nil, nil };
    for (int s = 0; s < n_sh; s++) {
        uint64_t st = sh_min[s] & ~(pg - 1);
        uint64_t en = (sh_max[s] + pg - 1) & ~(pg - 1);
        st_shard_t *sh = &c->st.shards[sh_ids[s]];
        uint64_t file_al = (sh->file_size + pg - 1) & ~(pg - 1);
        if (en > file_al) en = file_al;
        bufs[s] = [c->dev newBufferWithBytesNoCopy:(uint8_t *)sh->base + st
                                           length:(NSUInteger)(en - st)
                                          options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                      deallocator:nil];
        if (!bufs[s]) {
            fprintf(stderr, "nemochonk: expert buffer wrap failed %s s=%d len=%llu\n",
                    prefix, s, (unsigned long long)(en - st));
            return -1;
        }
        base_off[s] = st;
    }
    ly->exp_buf0 = bufs[0];
    ly->exp_buf1 = n_sh > 1 ? bufs[1] : bufs[0];

    ly->exp_descs = [c->dev newBufferWithLength:NC_MOE_E * sizeof(nc_expert_desc_t)
                                        options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    nc_expert_desc_t *ed = (nc_expert_desc_t *)ly->exp_descs.contents;
    for (int e = 0; e < NC_MOE_E; e++) {
        uint32_t s0 = (t_w1[e]->shard == sh_ids[0]) ? 0u : 1u;
        uint32_t s1 = (t_w1s[e]->shard == sh_ids[0]) ? 0u : 1u;
        uint32_t s2 = (t_w2[e]->shard == sh_ids[0]) ? 0u : 1u;
        uint32_t s3 = (t_w2s[e]->shard == sh_ids[0]) ? 0u : 1u;
        ed[e].w1_shard = s0;  ed[e].w1_off = t_w1[e]->offset - base_off[s0];
        ed[e].w1s_shard = s1; ed[e].w1s_off = t_w1s[e]->offset - base_off[s1];
        ed[e].w2_shard = s2;  ed[e].w2_off = t_w2[e]->offset - base_off[s2];
        ed[e].w2s_shard = s3; ed[e].w2s_off = t_w2s[e]->offset - base_off[s3];
    }
    return 0;
}

static void nc_residency_update_scratch(nc_ctx_t *c, int add)
{
    if (c->use_residency <= 0 || !c->residency_set) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)c->residency_set;
        id<MTLBuffer> bufs[] = {
            c->b_streams, c->b_h_final, c->b_mtp_emb, c->b_mtp_cat, c->b_mtp_res,
            c->b_mtp_h, c->b_mtp_h_prev, c->b_mtp_h_tree, c->b_mtp_pending_h, c->b_spec_S, c->b_spec_conv,
            c->b_gdp_replay[0], c->b_gdp_replay[1],
            c->b_norm_a, c->b_norm_b, c->b_tmp_d, c->b_tmp_d2, c->b_tmp_d3,
            c->b_qkv_gate, c->b_qkv_conv, c->b_db, c->b_gdp_o, c->b_gdp_on,
            c->b_mqa_out, c->b_mqa_part_o, c->b_mqa_part_ml,
            c->b_dense_hid, c->b_router_logits, c->b_topk_ids,
            c->b_topk_w, c->b_exp_offs, c->b_sorted_pairs, c->b_moe_tiles,
            c->b_ind_w1, c->b_ind_w2, c->b_lat_sorted, c->b_lat_in, c->b_lat_out,
            c->b_lat_norm, c->b_moe_hid, c->b_pair_out,
            (c->b_logits != c->b_moe_hid) ? c->b_logits : nil,
            c->b_part_v, c->b_part_i, c->b_topk_vals, c->b_topk_toks,
            c->b_argmax_out, c->b_argmax_max,
            c->b_cand_cnt, c->b_cand_v, c->b_cand_i, c->b_v_ids, c->b_mtp_in_ids
        };
        for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) {
            if (!bufs[i]) continue;
            if (add) [rset addAllocation:bufs[i]];
            else [rset removeAllocation:bufs[i]];
        }
        [rset commit];
    }
}

static void nc_residency_register_scratch(nc_ctx_t *c)
{
    nc_residency_update_scratch(c, 1);
}

static void nc_residency_init(nc_ctx_t *c)
{
    if (c->use_residency <= 0) return;
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = 1024;
        NSError *rerr = nil;
        id<MTLResidencySet> rset = [c->dev newResidencySetWithDescriptor:desc error:&rerr];
        if (!rset) {
            fprintf(stderr, "nemochonk: residency set init failed: %s\n",
                    rerr ? rerr.localizedDescription.UTF8String : "unknown");
            return;
        }
        if (c->b_small) [rset addAllocation:c->b_small];
        if (c->b_sentinel) [rset addAllocation:c->b_sentinel];
        if (c->b_tree_meta) [rset addAllocation:c->b_tree_meta];
        for (id<MTLBuffer> b in c->owned_bufs) [rset addAllocation:b];
        for (int li = 0; li < NC_NLAYERS; li++) {
            nc_layer_t *ly = &c->layers[li];
            if (ly->gdp_S) [rset addAllocation:ly->gdp_S];
            if (ly->gdp_conv) [rset addAllocation:ly->gdp_conv];
            if (ly->k_cache) [rset addAllocation:ly->k_cache];
            if (ly->v_cache) [rset addAllocation:ly->v_cache];
            if (ly->k_scale) [rset addAllocation:ly->k_scale];
            if (ly->v_scale) [rset addAllocation:ly->v_scale];
            if (ly->exp_descs) [rset addAllocation:ly->exp_descs];
            if (c->use_residency >= 2) {
                if (ly->exp_buf0) [rset addAllocation:ly->exp_buf0];
                if (ly->exp_buf1 && ly->exp_buf1 != ly->exp_buf0) [rset addAllocation:ly->exp_buf1];
            }
        }
        if (c->use_mtp) {
            nc_layer_t *ml = &c->mtp_layer;
            if (ml->k_cache) [rset addAllocation:ml->k_cache];
            if (ml->v_cache) [rset addAllocation:ml->v_cache];
            if (ml->k_scale) [rset addAllocation:ml->k_scale];
            if (ml->v_scale) [rset addAllocation:ml->v_scale];
            if (ml->exp_descs) [rset addAllocation:ml->exp_descs];
            if (c->use_residency >= 2) {
                if (ml->exp_buf0) [rset addAllocation:ml->exp_buf0];
                if (ml->exp_buf1 && ml->exp_buf1 != ml->exp_buf0) [rset addAllocation:ml->exp_buf1];
            }
        }
        [rset commit];
        [rset requestResidency];
        [c->queue addResidencySet:rset];
        c->residency_set = rset;
    }
}

static int nc_init(nc_ctx_t *c, const char *model_dir, const char *shader_path,
                   uint32_t max_ctx, int n_draft)
{
    c->max_ctx = max_ctx < 2048 ? 2048 : max_ctx;
    c->pf_chunk = 2048;
    c->page_size = (size_t)getpagesize();
    c->cb_splits = 1;
    c->use_concurrent = 1;
    c->use_spin = 1;
    c->use_preencode = 1;
    c->use_residency = 0;
    c->use_depth2 = 1;
    const char *pf_env = getenv("MLXASM_PF_CHUNK");
    if (pf_env && atoi(pf_env) > 0) c->pf_chunk = (uint32_t)atoi(pf_env);
    const char *sp_env = getenv("MLXASM_NC_SPLITS");
    if (sp_env && atoi(sp_env) > 0) c->cb_splits = atoi(sp_env);
    const char *conc_env = getenv("MLXASM_NC_CONCURRENT");
    if (conc_env) c->use_concurrent = atoi(conc_env);
    const char *spin_env = getenv("MLXASM_NC_SPIN");
    if (spin_env) c->use_spin = atoi(spin_env);
    const char *pre_env = getenv("MLXASM_NC_PREENCODE");
    if (pre_env) c->use_preencode = atoi(pre_env);
    const char *res_env = getenv("MLXASM_NC_RESIDENCY");
    if (res_env) c->use_residency = atoi(res_env);
    const char *d2_env = getenv("MLXASM_NC_DEPTH2");
    if (d2_env) c->use_depth2 = atoi(d2_env);

    c->qmode = NC_Q_Q8;
    const char *q_env = getenv("MLXASM_NC_QUANT");
    if (q_env) {
        if (strcmp(q_env, "bf16") == 0) c->qmode = NC_Q_BF16;
        else if (strcmp(q_env, "q4") == 0) c->qmode = NC_Q_Q4;
        else c->qmode = NC_Q_Q8;
    }
    const char *dbg_env = getenv("MLXASM_NC_DEBUG");
    if (dbg_env && atoi(dbg_env) > 0) c->debug = 1;
    const char *prof_env = getenv("MLXASM_PROFILE");
    if (prof_env && atoi(prof_env) > 0) c->profile = atoi(prof_env);
    const char *mqa_env = getenv("MLXASM_NC_MQA_LEGACY");
    if (mqa_env && atoi(mqa_env) > 0) c->legacy_mqa = 1;
    c->gdn_mode = 2;
    const char *gdn_env = getenv("MLXASM_GDN_MODE");
    if (gdn_env && gdn_env[0] != '\0') c->gdn_mode = atoi(gdn_env);
    c->kv_mode = (c->max_ctx > 16384u) ? NC_KV_Q8_0 : NC_KV_FP16;
    const char *kvq_env = getenv("MLXASM_KV_QUANT");
    if (kvq_env && kvq_env[0] != '\0') {
        if (strcmp(kvq_env, "q8_0") == 0 || strcmp(kvq_env, "q8") == 0 || strcmp(kvq_env, "int8") == 0) c->kv_mode = NC_KV_Q8_0;
        else if (strcmp(kvq_env, "q4") == 0 || strcmp(kvq_env, "q4a") == 0 || strcmp(kvq_env, "int4") == 0) c->kv_mode = NC_KV_Q4A;
        else if (strcmp(kvq_env, "q8k_q4v") == 0 || strcmp(kvq_env, "q8q4") == 0) c->kv_mode = NC_KV_Q8K_Q4V;
        else c->kv_mode = NC_KV_FP16;
    }
    c->kv_sparse = 1;
    const char *kvs_env = getenv("MLXASM_KV_SPARSE");
    if (kvs_env && kvs_env[0] != '\0') c->kv_sparse = atoi(kvs_env) > 0 ? 1 : 0;
    c->kv_sparse_min = 16384u;
    const char *kvsm_env = getenv("MLXASM_KV_SPARSE_MIN");
    if (kvsm_env && atoi(kvsm_env) > 0) c->kv_sparse_min = (uint32_t)atoi(kvsm_env);
    c->kv_sparse_topk = 64u;
    const char *kvsk_env = getenv("MLXASM_KV_SPARSE_TOPK");
    if (kvsk_env && atoi(kvsk_env) > 0) c->kv_sparse_topk = (uint32_t)atoi(kvsk_env);
    c->kv_mtp_quant = (c->kv_mode != NC_KV_FP16) ? 1 : 0;
    const char *kvm_env = getenv("MLXASM_KV_MTP_QUANT");
    if (kvm_env && kvm_env[0] != '\0') c->kv_mtp_quant = atoi(kvm_env) > 0 ? 1 : 0;
    c->kv_nt_override = 0;
    const char *kvnt_env = getenv("MLXASM_KV_NT");
    if (kvnt_env && kvnt_env[0] != '\0') {
        int v = atoi(kvnt_env);
        if (v == 1 || v == 2 || v == 4) c->kv_nt_override = v;
    }

    double t0 = nc_now();
    if (st_model_open(&c->st, model_dir) != 0) {
        fprintf(stderr, "nemochonk: failed to open safetensors in %s\n", model_dir);
        return -1;
    }
    char tk_path[1200];
    snprintf(tk_path, sizeof(tk_path), "%s/tekken.json", c->st.dir);
    if (tekken_load(&c->tk, tk_path) != 0) {
        fprintf(stderr, "nemochonk: failed to load %s\n", tk_path);
        return -1;
    }

    c->dev = MTLCreateSystemDefaultDevice();
    if (!c->dev) return -1;
    c->queue = [c->dev newCommandQueue];
    c->ev = [c->dev newEvent];
    c->ev_seq = 0;
    c->owned_bufs = [NSMutableArray array];

    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                              encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        fprintf(stderr, "nemochonk: cannot read shader %s\n", shader_path);
        return -1;
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    c->lib = [c->dev newLibraryWithSource:src options:opts error:&err];
    if (!c->lib) {
        fprintf(stderr, "nemochonk: shader compile failed: %s\n", err.localizedDescription.UTF8String);
        return -1;
    }

    c->p_quant_q8 = nc_make_pso(c, "nc_quant_bf16_to_q8");
    c->p_quant_q4a = nc_make_pso(c, "nc_quant_bf16_to_q4a");
    c->p_quant_q4s = nc_make_pso(c, "nc_quant_bf16_to_q4s");
    c->p_quant_q4s_perm = nc_make_pso(c, "nc_quant_bf16_to_q4s_perm");
    c->p_embed_init = nc_make_pso(c, "nc_embed_init");
    c->p_embed_init_read_norm = nc_make_pso(c, "nc_embed_init_read_norm");
    c->p_wide_read_norm = nc_make_pso(c, "nc_wide_read_norm");
    c->p_wide_read_dual = nc_make_pso(c, "nc_wide_read_dual");
    c->p_wide_write_read_norm = nc_make_pso(c, "nc_wide_write_read_norm");
    c->p_wide_write_read_dual = nc_make_pso(c, "nc_wide_write_read_dual");
    c->p_wide_write = nc_make_pso(c, "nc_wide_write");
    c->p_rms_norm = nc_make_pso(c, "nc_rms_norm");
    c->p_rms_norm_dual = nc_make_pso(c, "nc_rms_norm_dual");
    c->p_clamped_relu2 = nc_make_pso(c, "nc_clamped_relu2_buf");
    c->p_matvec_bf16 = nc_make_pso(c, "nc_matvec_bf16");
    c->p_matvec_bf16_1r = nc_make_pso(c, "nc_matvec_bf16_1r");
    c->p_matvec_bf16_1r_multi = nc_make_pso(c, "nc_matvec_bf16_1r_multi");
    c->p_matvec_bf16_multi = nc_make_pso(c, "nc_matvec_bf16_multi");
    c->p_matvec_q8 = nc_make_pso(c, "nc_matvec_q8");
    c->p_matvec_q8_1r = nc_make_pso(c, "nc_matvec_q8_1r");
    c->p_matvec_q8_u4_1r = nc_make_pso(c, "nc_matvec_q8_u4_1r");
    c->p_matvec_q8_regmma_s4_1t = nc_make_pso(c, "nc_matvec_q8_regmma_s4_1t");
    c->p_matvec_q4s_regmma_s4_1t = nc_make_pso(c, "nc_matvec_q4s_regmma_s4_1t");
    c->p_matvec_q4s_regmma_s4_2t = nc_make_pso(c, "nc_matvec_q4s_regmma_s4_2t");
    c->p_matvec_q4s_regmma_s8_1t = nc_make_pso(c, "nc_matvec_q4s_regmma_s8_1t");
    c->p_gemm_q4s = nc_make_pso(c, "nc_gemm_q4s");
    c->p_matvec_q8_regmma_s4_2t = nc_make_pso(c, "nc_matvec_q8_regmma_s4_2t");
    c->p_matvec_q8_regmma_s4_2t_pipe = nc_make_pso(c, "nc_matvec_q8_regmma_s4_2t_pipe");
    c->p_matvec_q8_regmma_s4_2t_t16 = nc_make_pso(c, "nc_matvec_q8_regmma_s4_2t_t16");
    c->p_matvec_q8_regmma_s8_1t = nc_make_pso(c, "nc_matvec_q8_regmma_s8_1t");
    c->p_matvec_q8_regmma_s8_1t_t16 = nc_make_pso(c, "nc_matvec_q8_regmma_s8_1t_t16");
    c->p_matvec_q8_multi = nc_make_pso(c, "nc_matvec_q8_multi");
    c->p_matvec_q8_multi_2r = nc_make_pso(c, "nc_matvec_q8_multi_2r");
    c->p_matvec_q8_idx_1r = nc_make_pso(c, "nc_matvec_q8_idx_1r");
    c->p_matvec_q8_regmma_idx = nc_make_pso(c, "nc_matvec_q8_regmma_idx");
    c->p_matvec_q4a = nc_make_pso(c, "nc_matvec_q4a");
    c->p_matvec_q4a_1r = nc_make_pso(c, "nc_matvec_q4a_1r");
    c->p_matvec_q4a_multi = nc_make_pso(c, "nc_matvec_q4a_multi");
    c->p_matvec_q4a_multi_2r = nc_make_pso(c, "nc_matvec_q4a_multi_2r");
    c->p_matvec_q4s_4r = nc_make_pso(c, "nc_matvec_q4s_4r");
    c->p_matvec_q4s_2r = nc_make_pso(c, "nc_matvec_q4s_2r");
    c->p_matvec_q4s_short_4r = nc_make_pso(c, "nc_matvec_q4s_short_4r");
    c->p_matvec_q4s_short_multi = nc_make_pso(c, "nc_matvec_q4s_short_multi");
    c->p_gemm_bf16 = nc_make_pso(c, "nc_gemm_bf16");
    c->p_gemm_q8 = nc_make_pso(c, "nc_gemm_q8");
    c->p_gemm_q4a = nc_make_pso(c, "nc_gemm_q4a");
    c->p_gdp_conv = nc_make_pso(c, "nc_gdp_conv_silu");
    c->p_gdp_conv_spec = nc_make_pso(c, "nc_gdp_conv_silu_spec");
    c->p_gdp_conv_batch = nc_make_pso(c, "nc_gdp_conv_silu_batch");
    c->p_gdp_conv_rec_batch = nc_make_pso(c, "nc_gdp_conv_rec_batch");
    c->p_gdp_conv_pf_batch = nc_make_pso(c, "nc_gdp_conv_silu_pf_batch");
    c->p_gdp_rec_pf_batch = nc_make_pso(c, "nc_gdp_recurrence_pf_batch");
    c->p_mqa_kv_pf_batch = nc_make_pso(c, "nc_mqa_kv_write_pf_batch");
    c->p_mqa_attn_pf_batch = nc_make_pso(c, "nc_mqa_attn_pf_batch");
    c->p_gdp_conv_tree = nc_make_pso(c, "nc_gdp_conv_silu_tree");
    c->p_gdp_rec = nc_make_pso(c, "nc_gdp_recurrence");
    c->p_gdp_rec_spec = nc_make_pso(c, "nc_gdp_recurrence_spec");
    c->p_gdp_rec_batch = nc_make_pso(c, "nc_gdp_recurrence_batch");
    c->p_gdp_rec_tree = nc_make_pso(c, "nc_gdp_recurrence_tree");
    c->p_gdp_onorm = nc_make_pso(c, "nc_gdp_o_norm");
    c->p_gdp_wdecay_gb = nc_make_pso(c, "nc_gdp_wdecay_gb");
    c->p_gdp_wdecay_gb_gemm = nc_make_pso(c, "nc_gdp_wdecay_gb_gemm");
    c->p_gdp_fused_1024 = nc_make_pso(c, "nc_gdp_fused_1024");
    c->p_gdp_conv_rec_96 = nc_make_pso(c, "nc_gdp_conv_rec_96");
    c->p_gdp_o_norm_conv = nc_make_pso(c, "nc_gdp_o_norm_conv");
    c->p_gdp_conv_rec_tree_192 = nc_make_pso(c, "nc_gdp_conv_rec_tree_192");
    c->p_gdp_commit_S = nc_make_pso(c, "nc_gdp_commit_S");
    c->p_gdp_commit_conv = nc_make_pso(c, "nc_gdp_commit_conv");
    c->p_gdp_conv_norm_pf2d = nc_make_pso(c, "nc_gdp_conv_norm_prefill_2d");
    c->p_gdp_rec_pf_v2 = nc_make_pso(c, "nc_gdp_rec_prefill_v2");
    c->p_gdp_onorm_pf = nc_make_pso(c, "nc_gdp_o_norm_pf");
    c->p_mqa_kv = nc_make_pso(c, "nc_mqa_kv_write");
    c->p_mqa_kv_batch = nc_make_pso(c, "nc_mqa_kv_write_batch");
    c->p_mqa_attn = nc_make_pso(c, "nc_mqa_attn");
    c->p_mqa_attn_batch = nc_make_pso(c, "nc_mqa_attn_batch");
    c->p_mqa_kv_v4 = nc_make_pso(c, "nc_mqa_kv_write_v4");
    c->p_mqa_kv_only_v4 = nc_make_pso(c, "nc_mqa_kv_only_v4");
    c->p_mqa_kv_compact_v4 = nc_make_pso(c, "nc_mqa_kv_compact_v4");
    c->p_mqa_bk64_direct = nc_make_pso(c, "nc_mqa_attn_bk64_direct");
    c->p_mqa_bk64_sk_part = nc_make_pso(c, "nc_mqa_attn_bk64_sk_part");
    c->p_mqa_bk64_sk_comb = nc_make_pso(c, "nc_mqa_attn_bk64_sk_comb");
    c->p_mqa_bk64_tree_direct = nc_make_pso(c, "nc_mqa_attn_bk64_tree_direct");
    c->p_mqa_bk64_tree_sk_part = nc_make_pso(c, "nc_mqa_attn_bk64_tree_sk_part");
    if (c->kv_mode != NC_KV_FP16) {
        const char *sfx = (c->kv_mode == NC_KV_Q8_0) ? "q8_0" : ((c->kv_mode == NC_KV_Q4A) ? "q4a" : "q8k_q4v");
        char fn[64];
        snprintf(fn, sizeof(fn), "nc_mqa_kv_write_%s", sfx);
        c->p_mqa_qkv_write = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_kv_only_%s", sfx);
        c->p_mqa_qkv_only = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_kv_compact_%s", sfx);
        c->p_mqa_qkv_compact = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_sk_t1_%s", sfx);
        c->p_mqa_qkv_sk_t1 = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_sk_t2_%s", sfx);
        c->p_mqa_qkv_sk_t2 = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_sk_t4_%s", sfx);
        c->p_mqa_qkv_sk_t4 = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_tree_sk_t1_%s", sfx);
        c->p_mqa_qkv_tree_sk_t1 = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_tree_sk_t2_%s", sfx);
        c->p_mqa_qkv_tree_sk_t2 = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_tree_sk_t4_%s", sfx);
        c->p_mqa_qkv_tree_sk_t4 = nc_make_pso(c, fn);
        snprintf(fn, sizeof(fn), "nc_mqa_qkv_pf_%s", sfx);
        c->p_mqa_qkv_pf = nc_make_pso(c, fn);
        c->p_mqa_qkv_reduce = nc_make_pso(c, "nc_mqa_qkv_reduce");
        if (c->kv_mode == NC_KV_Q8_0) {
            c->p_mqa_qkv_blk_summary = nc_make_pso(c, "nc_mqa_qkv_blk_summary_q8_0");
            c->p_mqa_qkv_blk_score = nc_make_pso(c, "nc_mqa_qkv_blk_score");
            c->p_mqa_qkv_blk_select = nc_make_pso(c, "nc_mqa_qkv_blk_select");
            c->p_mqa_qkv_bk64_sk_t1 = nc_make_pso(c, "nc_mqa_qkv_bk64_sk_q8_0");
            c->p_mqa_qkv_bk64_tree_sk_t1 = nc_make_pso(c, "nc_mqa_qkv_bk64_tree_sk_q8_0");
        }
    }
    c->p_moe_router = nc_make_pso(c, "nc_moe_router_top10");
    c->p_moe_router_group_small = nc_make_pso(c, "nc_moe_router_group_small");
    c->p_moe_w1_dec = nc_make_pso(c, "nc_moe_mxfp4_w1_relu2");
    c->p_moe_w2_dec = nc_make_pso(c, "nc_moe_mxfp4_w2_split");
    c->p_moe_group_small = nc_make_pso(c, "nc_moe_group_small");
    c->p_moe_w1_multi = nc_make_pso(c, "nc_moe_mxfp4_w1_multi");
    c->p_moe_w2_multi = nc_make_pso(c, "nc_moe_mxfp4_w2_multi");
    c->p_moe_sort = nc_make_pso(c, "nc_moe_sort_and_tiles");
    c->p_moe_gather = nc_make_pso(c, "nc_moe_gather_lat");
    c->p_moe_w1_grp = nc_make_pso(c, "nc_moe_mxfp4_w1_tc");
    c->p_moe_w2_grp = nc_make_pso(c, "nc_moe_mxfp4_w2_tc");
    c->p_moe_w1_tc16 = nc_make_pso(c, "nc_moe_mxfp4_w1_tc16");
    c->p_moe_w2_tc16 = nc_make_pso(c, "nc_moe_mxfp4_w2_tc16");
    c->p_moe_red10 = nc_make_pso(c, "nc_moe_reduce10_norm");
    c->p_argmax1 = nc_make_pso(c, "nc_argmax_stage1");
    c->p_argmax2 = nc_make_pso(c, "nc_argmax_stage2");
    c->p_topk1 = nc_make_pso(c, "nc_topk_stage1");
    c->p_topk2 = nc_make_pso(c, "nc_topk_stage2");
    c->p_sample_filter = nc_make_pso(c, "nc_sample_filter");
    c->p_mtp_prep_ids = nc_make_pso(c, "nc_mtp_prep_ids");
    c->p_mtp_prep_batch = nc_make_pso(c, "nc_mtp_prep_batch");
    c->p_add_rms_norm = nc_make_pso(c, "nc_add_rms_norm");
    c->p_add2_rms_norm = nc_make_pso(c, "nc_add2_rms_norm");
    c->p_copy_buf = nc_make_pso(c, "nc_copy_buf");
    c->p_copy_buf_v4 = nc_make_pso(c, "nc_copy_buf_v4");
    c->p_copy_i32_1 = nc_make_pso(c, "nc_copy_i32_1");
    c->p_write_sentinel = nc_make_pso(c, "nc_write_sentinel");

    MTLResourceOptions uopts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    c->b_small = [c->dev newBufferWithLength:(16 * 1024 * 1024) options:uopts];
    c->small_pos = 0;
    c->b_sentinel = [c->dev newBufferWithLength:16 options:uopts];
    memset(c->b_sentinel.contents, 0, 16);
    c->sent_seq = 0;
    c->ver_sent_seq = 0;
    c->b_tree_meta = [c->dev newBufferWithLength:384 options:uopts];
    memset(c->b_tree_meta.contents, 0, 384);

    c->tok_emb_t = st_find(&c->st, "tok_embeddings.weight");
    c->lm_head_t = st_find(&c->st, "output.weight");
    c->final_r_logit = nc_pack_small(c, "wide_residual_readout.read_logit");
    c->final_norm = nc_pack_small(c, "norm.weight");
    c->lm_head = nc_load_lin(c, "output.weight", c->qmode);

    for (int li = 0; li < NC_NLAYERS; li++) {
        c->next_active[li] = -1;
        if (NC_PATTERN[li] == 'E') continue;
        for (int nj = li + 1; nj < NC_NLAYERS; nj++) {
            if (NC_PATTERN[nj] != 'E') { c->next_active[li] = nj; break; }
        }
    }

    c->n_gdp = 0;
    c->n_mqa = 0;
    char kn[256], kn0[256], kn1[256], kn2[256], kn3[256];
    for (int li = 0; li < NC_NLAYERS; li++) {
        char ch = NC_PATTERN[li];
        nc_layer_t *ly = &c->layers[li];
        ly->kind = ch;
        ly->gdp_idx = -1;
        if (ch == 'E') continue;

        if (ch == '-') {
            snprintf(kn, sizeof(kn), "layers.%d.ffn_connection.reader.read_logit", li);
            ly->ffn_r_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_connection.writer.write_logit", li);
            ly->ffn_w_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_connection.writer.discount.retention_logit", li);
            ly->ffn_ret_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_norm.weight", li);
            ly->ffn_norm = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn.ffn.w1.weight", li);
            ly->dense_w1 = nc_load_lin(c, kn, c->qmode);
            snprintf(kn, sizeof(kn), "layers.%d.ffn.ffn.w2.weight", li);
            ly->dense_w2 = nc_load_lin(c, kn, c->qmode);
            continue;
        }

        ly->has_moe = (li + 1 < NC_NLAYERS && NC_PATTERN[li + 1] == 'E');
        snprintf(kn, sizeof(kn), "layers.%d.attention_connection.reader.read_logit", li);
        ly->attn_r_logit = nc_pack_small(c, kn);
        snprintf(kn, sizeof(kn), "layers.%d.attention_connection.writer.write_logit", li);
        ly->attn_w_logit = nc_pack_small(c, kn);
        snprintf(kn, sizeof(kn), "layers.%d.attention_connection.writer.discount.retention_logit", li);
        ly->attn_ret_logit = nc_pack_small(c, kn);
        snprintf(kn, sizeof(kn), "layers.%d.attention_norm.weight", li);
        ly->attn_norm = nc_pack_small(c, kn);

        if (ch == 'M') {
            int q4s_dense = 2;
            const char *q4s_env = getenv("MLXASM_NC_Q4S_DENSE");
            if (q4s_env && q4s_env[0] != '\0') q4s_dense = atoi(q4s_env);
            nc_qmode_t q_qkv = (c->qmode == NC_Q_Q8 && q4s_dense >= 1) ? NC_Q_Q4S : c->qmode;
            nc_qmode_t q_wo  = (c->qmode == NC_Q_Q8 && q4s_dense >= 2) ? NC_Q_Q4S : c->qmode;
            ly->gdp_idx = c->n_gdp;
            c->gdp_layers[c->n_gdp++] = li;
            snprintf(kn0, sizeof(kn0), "layers.%d.attention.wq.weight", li);
            snprintf(kn1, sizeof(kn1), "layers.%d.attention.wk.weight", li);
            snprintf(kn2, sizeof(kn2), "layers.%d.attention.wv.weight", li);
            snprintf(kn3, sizeof(kn3), "layers.%d.attention.wo_gate.weight", li);
            ly->wqkv_gate = nc_load_fused4(c, kn0, kn1, kn2, kn3, q_qkv);

            snprintf(kn0, sizeof(kn0), "layers.%d.attention.w_decay.weight", li);
            snprintf(kn1, sizeof(kn1), "layers.%d.attention.w_beta.weight", li);
            ly->w_decay = nc_load_fused4(c, kn0, kn1, NULL, NULL, NC_Q_BF16);

            snprintf(kn, sizeof(kn), "layers.%d.attention.wo.weight", li);
            ly->wo = nc_load_lin(c, kn, q_wo);

            snprintf(kn, sizeof(kn), "layers.%d.attention.q_conv1d.weight", li);
            ly->q_conv = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.attention.k_conv1d.weight", li);
            ly->k_conv = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.attention.v_conv1d.weight", li);
            ly->v_conv = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.attention.decay.A_log", li);
            ly->a_log = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.attention.decay.dt_bias", li);
            ly->dt_bias = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.attention.o_norm.weight", li);
            ly->o_norm = nc_pack_small(c, kn);

            ly->gdp_S = [c->dev newBufferWithLength:(size_t)NC_MAX_SLOTS * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float)
                                            options:uopts];
            ly->gdp_conv = [c->dev newBufferWithLength:(size_t)NC_MAX_SLOTS * NC_GDP_QKV_C * 3 * sizeof(float)
                                               options:uopts];
        } else {
            int q4s_dense = 2;
            const char *q4s_env = getenv("MLXASM_NC_Q4S_DENSE");
            if (q4s_env && q4s_env[0] != '\0') q4s_dense = atoi(q4s_env);
            nc_qmode_t q_qkv = (c->qmode == NC_Q_Q8 && q4s_dense >= 1) ? NC_Q_Q4S : c->qmode;
            nc_qmode_t q_wo  = (c->qmode == NC_Q_Q8 && q4s_dense >= 2) ? NC_Q_Q4S : c->qmode;
            snprintf(kn0, sizeof(kn0), "layers.%d.attention.wq.weight", li);
            snprintf(kn1, sizeof(kn1), "layers.%d.attention.wk.weight", li);
            snprintf(kn2, sizeof(kn2), "layers.%d.attention.wv.weight", li);
            ly->wqkv_gate = nc_load_fused4(c, kn0, kn1, kn2, NULL, q_qkv);

            snprintf(kn, sizeof(kn), "layers.%d.attention.wo.weight", li);
            ly->wo = nc_load_lin(c, kn, q_wo);

            ly->kv_mode = c->kv_mode;
            if (c->kv_mode == NC_KV_FP16) {
                ly->k_cache = [c->dev newBufferWithLength:(size_t)NC_MAX_SLOTS * c->max_ctx * NC_MQA_D * sizeof(uint16_t)
                                                 options:uopts];
                ly->v_cache = [c->dev newBufferWithLength:(size_t)NC_MAX_SLOTS * c->max_ctx * NC_MQA_D * sizeof(uint16_t)
                                                 options:uopts];
            } else {
                size_t k_db = (c->kv_mode == NC_KV_Q4A) ? 128u : 256u;
                size_t k_sb = (c->kv_mode == NC_KV_Q4A) ? 32u : 16u;
                size_t v_db = (c->kv_mode == NC_KV_Q8_0) ? 256u : 128u;
                size_t v_sb = (c->kv_mode == NC_KV_Q8_0) ? 16u : 32u;
                ly->k_cache = [c->dev newBufferWithLength:(size_t)c->max_ctx * k_db options:uopts];
                ly->k_scale = [c->dev newBufferWithLength:(size_t)c->max_ctx * k_sb options:uopts];
                ly->v_cache = [c->dev newBufferWithLength:(size_t)c->max_ctx * v_db options:uopts];
                ly->v_scale = [c->dev newBufferWithLength:(size_t)c->max_ctx * v_sb options:uopts];
                if (c->kv_mode == NC_KV_Q8_0) {
                    size_t n_blks = ((size_t)c->max_ctx + 63u) >> 6u;
                    ly->k_blk = [c->dev newBufferWithLength:n_blks * NC_MQA_D * 2u * sizeof(uint16_t) options:uopts];
                    ly->k_blk_built = 0;
                }
            }
            c->mqa_layers[c->n_mqa++] = li;
        }

        if (ly->has_moe) {
            snprintf(kn, sizeof(kn), "layers.%d.shortcut_moe_reader.read_logit", li);
            ly->sc_r_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.shortcut_moe_pre_norm.weight", li);
            ly->sc_norm = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_connection.reader.read_logit", li);
            ly->ffn_r_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_connection.writer.write_logit", li);
            ly->ffn_w_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_connection.writer.discount.retention_logit", li);
            ly->ffn_ret_logit = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.ffn_norm.weight", li);
            ly->ffn_norm = nc_pack_small(c, kn);

            snprintf(kn, sizeof(kn), "layers.%d.gate.weight", li);
            ly->gate = nc_load_lin(c, kn, NC_Q_BF16);
            snprintf(kn, sizeof(kn), "layers.%d.router_biases", li);
            ly->router_bias = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.routed_expert_down_proj.weight", li);
            ly->lat_down = nc_load_lin(c, kn, c->qmode == NC_Q_BF16 ? NC_Q_BF16 : NC_Q_Q8);
            snprintf(kn, sizeof(kn), "layers.%d.routed_expert_norm.weight", li);
            ly->lat_norm = nc_pack_small(c, kn);
            snprintf(kn, sizeof(kn), "layers.%d.routed_expert_up_proj.weight", li);
            ly->lat_up = nc_load_lin(c, kn, c->qmode == NC_Q_BF16 ? NC_Q_BF16 : NC_Q_Q8);
            int q4s_dense = 2;
            const char *q4s_env = getenv("MLXASM_NC_Q4S_DENSE");
            if (q4s_env && q4s_env[0] != '\0') q4s_dense = atoi(q4s_env);
            nc_qmode_t q_sh = (c->qmode == NC_Q_Q8 && q4s_dense >= 1) ? NC_Q_Q4S : c->qmode;
            snprintf(kn, sizeof(kn), "layers.%d.shared_experts.w1.weight", li);
            ly->sh_w1 = nc_load_lin(c, kn, q_sh);
            snprintf(kn, sizeof(kn), "layers.%d.shared_experts.w2.weight", li);
            ly->sh_w2 = nc_load_lin(c, kn, q_sh);

            snprintf(kn, sizeof(kn), "layers.%d", li);
            if (nc_load_layer_experts_prefix(c, ly, kn) != 0) return -1;
        }
    }

    c->n_draft = n_draft;
    if (c->n_draft < 0) c->n_draft = 0;
    if (c->n_draft > NC_MAX_TREE_T - 1) c->n_draft = NC_MAX_TREE_T - 1;
    c->use_mtp = (c->n_draft > 0 && st_find(&c->st, "mtp_linear.weight") != NULL);
    c->spec_mode = (c->n_draft >= 3) ? NC_SPEC_DYNAMIC : NC_SPEC_CHAIN;
    const char *sm_env = getenv("MLXASM_SPEC_MODE");
    if (sm_env && sm_env[0] != '\0') {
        if (strcmp(sm_env, "chain") == 0) c->spec_mode = NC_SPEC_CHAIN;
        else if (strcmp(sm_env, "tree") == 0 || strcmp(sm_env, "dynamic") == 0) c->spec_mode = NC_SPEC_DYNAMIC;
        else if (strcmp(sm_env, "tree6") == 0) c->spec_mode = NC_SPEC_TREE6;
        else if (strcmp(sm_env, "tree7") == 0) c->spec_mode = NC_SPEC_TREE7;
        else if (strcmp(sm_env, "tree8") == 0) c->spec_mode = NC_SPEC_TREE8;
        else if (strcmp(sm_env, "tree8d4") == 0) c->spec_mode = NC_SPEC_TREE8D4;
    }
    c->tree_max_t = 8;
    const char *tt_env = getenv("MLXASM_TREE_T");
    if (tt_env && atoi(tt_env) >= 2 && atoi(tt_env) <= NC_MAX_TREE_T) c->tree_max_t = atoi(tt_env);
    c->tree_max_depth = 7;
    const char *td_env = getenv("MLXASM_TREE_DEPTH");
    if (td_env && atoi(td_env) >= 1 && atoi(td_env) <= NC_MAX_TREE_T - 1) c->tree_max_depth = atoi(td_env);
    c->tree_width = 2;
    const char *tw_env = getenv("MLXASM_TREE_WIDTH");
    if (tw_env && atoi(tw_env) >= 1 && atoi(tw_env) <= 4) c->tree_width = atoi(tw_env);
    c->tree_p_expand = 0.14f;
    const char *tpe_env = getenv("MLXASM_TREE_P_EXP");
    if (tpe_env && tpe_env[0] != '\0') c->tree_p_expand = (float)atof(tpe_env);
    c->tree_p_verify = 0.02f;
    const char *tpv_env = getenv("MLXASM_TREE_P_VER");
    if (tpv_env && tpv_env[0] != '\0') c->tree_p_verify = (float)atof(tpv_env);
    c->tree_decay = 0.94f;
    const char *tdc_env = getenv("MLXASM_TREE_DECAY");
    if (tdc_env && tdc_env[0] != '\0') c->tree_decay = (float)atof(tdc_env);
    c->tree_c_base = 10.5f;
    const char *tcb_env = getenv("MLXASM_TREE_CBASE");
    if (tcb_env && tcb_env[0] != '\0') c->tree_c_base = (float)atof(tcb_env);
    c->tree_c_tok = 0.92f;
    const char *tct_env = getenv("MLXASM_TREE_CTOK");
    if (tct_env && tct_env[0] != '\0') c->tree_c_tok = (float)atof(tct_env);
    c->tree_c_rnd = 0.80f;
    const char *tcr_env = getenv("MLXASM_TREE_CRND");
    if (tcr_env && tcr_env[0] != '\0') c->tree_c_rnd = (float)atof(tcr_env);
    c->tree_stats = 0;
    const char *ts_env = getenv("MLXASM_TREE_STATS");
    if (ts_env && atoi(ts_env) > 0) c->tree_stats = atoi(ts_env);

    c->use_ngram = (!c->debug && c->use_mtp) ? 1 : 0;
    const char *ng_env = getenv("MLXASM_NGRAM");
    if (ng_env && ng_env[0] != '\0') c->use_ngram = atoi(ng_env) > 0 ? 1 : 0;
    c->ngram_max_draft = 15;
    const char *ngm_env = getenv("MLXASM_NGRAM_MAX");
    if (ngm_env && atoi(ngm_env) > 0) c->ngram_max_draft = atoi(ngm_env);
    if (c->ngram_max_draft > NC_MAX_SPEC_T - 1) c->ngram_max_draft = NC_MAX_SPEC_T - 1;
    if (c->gdn_mode == 0 && c->ngram_max_draft > NC_MAX_TREE_T - 1) c->ngram_max_draft = NC_MAX_TREE_T - 1;
    c->ngram_min_match = 4;
    const char *ngmin_env = getenv("MLXASM_NGRAM_MIN");
    if (ngmin_env && atoi(ngmin_env) > 0) c->ngram_min_match = atoi(ngmin_env);
    c->ngram_seed_min = 5;
    const char *ngsmin_env = getenv("MLXASM_NGRAM_SEED_MIN");
    if (ngsmin_env && atoi(ngsmin_env) > 0) c->ngram_seed_min = atoi(ngsmin_env);
    c->ngram_lazy_min = 7;
    const char *nglmin_env = getenv("MLXASM_NGRAM_LAZY_MIN");
    if (nglmin_env && atoi(nglmin_env) > 0) c->ngram_lazy_min = atoi(nglmin_env);
    c->ngram_mtp_seed = 1;
    const char *ngseed_env = getenv("MLXASM_NGRAM_MTP_SEED");
    if (ngseed_env && ngseed_env[0] != '\0') c->ngram_mtp_seed = atoi(ngseed_env) > 0 ? 1 : 0;
    c->ngram_lazy_mtp = 1;
    const char *nglazy_env = getenv("MLXASM_NGRAM_LAZY_MTP");
    if (nglazy_env && nglazy_env[0] != '\0') c->ngram_lazy_mtp = atoi(nglazy_env) > 0 ? 1 : 0;
    c->ngram_trace = 0;
    const char *ngtr_env = getenv("MLXASM_NGRAM_TRACE");
    if (ngtr_env && atoi(ngtr_env) > 0) c->ngram_trace = atoi(ngtr_env);
    if (c->use_ngram) {
        if (nc_sam_init(&c->sam, 8192) != 0) c->use_ngram = 0;
    }

    if (c->use_mtp) {
        int draft_q8 = 1;
        const char *dq8_env = getenv("MLXASM_MTP_DRAFT_Q8");
        if (dq8_env && dq8_env[0] != '\0') draft_q8 = atoi(dq8_env);
        nc_qmode_t mtp_q = (c->qmode == NC_Q_BF16) ? NC_Q_BF16 : NC_Q_Q8;
        nc_draft_shortlist_init(c, draft_q8);
        c->mtp_norm_e = nc_pack_small(c, "mtp_norm_e.weight");
        c->mtp_norm_h = nc_pack_small(c, "mtp_norm_h.weight");
        c->mtp_norm = nc_pack_small(c, "mtp_norm.weight");
        c->mtp_linear = nc_load_lin(c, "mtp_linear.weight", mtp_q);

        nc_layer_t *ml = &c->mtp_layer;
        ml->kind = '*';
        ml->has_moe = 1;
        ml->gdp_idx = -1;
        ml->attn_norm = nc_pack_small(c, "mtp_layers.0.attention_norm.weight");
        ml->wqkv_gate = nc_load_fused4(c,
            "mtp_layers.0.attention.wq.weight",
            "mtp_layers.0.attention.wk.weight",
            "mtp_layers.0.attention.wv.weight", NULL, mtp_q);
        c->mtp_wq = ml->wqkv_gate;
        c->mtp_wq.N = 4096;
        c->mtp_wkv = ml->wqkv_gate;
        c->mtp_wkv.N = 512;
        if (mtp_q == NC_Q_Q8) {
            c->mtp_wkv.off = ml->wqkv_gate.off + (uint64_t)4096 * ml->wqkv_gate.K;
            c->mtp_wkv.sc_off = ml->wqkv_gate.sc_off + (uint64_t)4096 * (ml->wqkv_gate.K / 32) * 2;
        } else if (mtp_q == NC_Q_BF16) {
            c->mtp_wkv.off = ml->wqkv_gate.off + (uint64_t)4096 * ml->wqkv_gate.K * 2;
        } else {
            c->mtp_wkv.off = ml->wqkv_gate.off + (uint64_t)4096 * (ml->wqkv_gate.K / 64) * 36;
        }
        ml->wo = nc_load_lin(c, "mtp_layers.0.attention.wo.weight", mtp_q);
        nc_kv_mode_t m_kvm = (c->kv_mtp_quant && c->kv_mode != NC_KV_FP16) ? c->kv_mode : NC_KV_FP16;
        ml->kv_mode = m_kvm;
        if (m_kvm == NC_KV_FP16) {
            ml->k_cache = [c->dev newBufferWithLength:(size_t)c->max_ctx * NC_MQA_D * sizeof(uint16_t)
                                             options:uopts];
            ml->v_cache = [c->dev newBufferWithLength:(size_t)c->max_ctx * NC_MQA_D * sizeof(uint16_t)
                                             options:uopts];
        } else {
            size_t k_db = (m_kvm == NC_KV_Q4A) ? 128u : 256u;
            size_t k_sb = (m_kvm == NC_KV_Q4A) ? 32u : 16u;
            size_t v_db = (m_kvm == NC_KV_Q8_0) ? 256u : 128u;
            size_t v_sb = (m_kvm == NC_KV_Q8_0) ? 16u : 32u;
            ml->k_cache = [c->dev newBufferWithLength:(size_t)c->max_ctx * k_db options:uopts];
            ml->k_scale = [c->dev newBufferWithLength:(size_t)c->max_ctx * k_sb options:uopts];
            ml->v_cache = [c->dev newBufferWithLength:(size_t)c->max_ctx * v_db options:uopts];
            ml->v_scale = [c->dev newBufferWithLength:(size_t)c->max_ctx * v_sb options:uopts];
            if (m_kvm == NC_KV_Q8_0) {
                size_t n_blks = ((size_t)c->max_ctx + 63u) >> 6u;
                ml->k_blk = [c->dev newBufferWithLength:n_blks * NC_MQA_D * 2u * sizeof(uint16_t) options:uopts];
                ml->k_blk_built = 0;
            }
        }
        ml->ffn_norm = nc_pack_small(c, "mtp_layers.0.ffn_norm.weight");
        ml->sc_norm = nc_pack_small(c, "mtp_layers.0.shortcut_moe_pre_norm.weight");
        ml->gate = nc_load_lin(c, "mtp_layers.0.gate.weight", NC_Q_BF16);
        ml->router_bias = nc_pack_small(c, "mtp_layers.0.router_biases");
        ml->lat_down = nc_load_lin(c, "mtp_layers.0.routed_expert_down_proj.weight", mtp_q);
        ml->lat_norm = nc_pack_small(c, "mtp_layers.0.routed_expert_norm.weight");
        ml->lat_up = nc_load_lin(c, "mtp_layers.0.routed_expert_up_proj.weight", mtp_q);
        ml->sh_w1 = nc_load_lin(c, "mtp_layers.0.shared_experts.w1.weight", mtp_q);
        ml->sh_w2 = nc_load_lin(c, "mtp_layers.0.shared_experts.w2.weight", mtp_q);
        if (nc_load_layer_experts_prefix(c, ml, "mtp_layers.0") != 0) return -1;
    }

    if (c->kv_mode == NC_KV_Q8_0) {
        size_t n_blks = ((size_t)c->max_ctx + 63u) >> 6u;
        c->b_kv_blk_scores = [c->dev newBufferWithLength:16u * n_blks * sizeof(float) options:MTLResourceStorageModeShared];
        c->b_kv_blk_list = [c->dev newBufferWithLength:1024u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    }

    nc_residency_init(c);
    nc_reset_states(c);
    const char *qname = c->qmode == NC_Q_BF16 ? "BF16+MXFP4" : (c->qmode == NC_Q_Q8 ? "Q8+MXFP4" : "Q4A+MXFP4");
    fprintf(stderr, "Loaded NemoChonk-Nano-95B on %s [%s%s%s] (%u shards, %u tensors, small=%.1fMB, %.2fs)\n",
            c->dev.name.UTF8String, qname, c->use_mtp ? "+MTP3" : "", c->use_ngram ? "+SAM" : "",
            c->st.n_shards, c->st.n_tensors, (double)c->small_pos / 1e6, nc_now() - t0);
    return 0;
}

static void nc_run_gdp_commit_only(nc_ctx_t *c, double *out_gpu_sec);

static void nc_ensure_gdp_replay(nc_ctx_t *c, uint32_t min_t)
{
    if (c->gdn_mode <= 0 || c->n_gdp <= 0) return;
    if (min_t < 4u) min_t = 4u;
    if (min_t > 16u) min_t = 16u;
    if (min_t <= c->gdp_rep_cap_t && c->b_gdp_replay[0] && c->b_gdp_replay[1]) return;
    if (c->gdp_commit_n > 0u && c->b_gdp_replay[0]) {
        nc_run_gdp_commit_only(c, NULL);
    }
    uint32_t cap = (min_t <= 8u) ? 8u : 16u;
    if (c->use_residency > 0 && c->residency_set) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)c->residency_set;
            if (c->b_gdp_replay[0]) [rset removeAllocation:c->b_gdp_replay[0]];
            if (c->b_gdp_replay[1]) [rset removeAllocation:c->b_gdp_replay[1]];
            [rset commit];
        }
    }
    MTLResourceOptions uopts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    size_t bytes = (size_t)c->n_gdp * (size_t)cap * (size_t)NC_GDP_REP_STRIDE * sizeof(float);
    c->b_gdp_replay[0] = [c->dev newBufferWithLength:bytes options:uopts];
    c->b_gdp_replay[1] = [c->dev newBufferWithLength:bytes options:uopts];
    c->gdp_rep_cap_t = cap;
    if (c->use_residency > 0 && c->residency_set) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)c->residency_set;
            if (c->b_gdp_replay[0]) [rset addAllocation:c->b_gdp_replay[0]];
            if (c->b_gdp_replay[1]) [rset addAllocation:c->b_gdp_replay[1]];
            [rset commit];
        }
    }
}

static void nc_alloc_scratch_resize(nc_ctx_t *c, size_t C)
{
    if (C < 64) C = 64;
    if (C > c->pf_chunk) C = c->pf_chunk;
    if (C == c->scratch_cap) return;
    if (c->scratch_cap > 0) nc_residency_update_scratch(c, 0);
    c->scratch_cap = C;
    MTLResourceOptions uopts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    c->b_streams = [c->dev newBufferWithLength:C * 3 * NC_DIM * sizeof(float) options:uopts];
    c->b_h_final = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
    if (c->use_mtp) {
        c->b_mtp_emb = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
        c->b_mtp_cat = [c->dev newBufferWithLength:C * 2 * NC_DIM * sizeof(float) options:uopts];
        c->b_mtp_res = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
        if (!c->b_mtp_h) {
            c->b_mtp_h = [c->dev newBufferWithLength:NC_MAX_SPEC_T * NC_DIM * sizeof(float) options:uopts];
        }
        if (!c->b_mtp_h_prev) {
            c->b_mtp_h_prev = [c->dev newBufferWithLength:NC_DIM * sizeof(float) options:uopts];
        }
        if (!c->b_mtp_h_tree) {
            c->b_mtp_h_tree = [c->dev newBufferWithLength:NC_DRAFT_TREE_H_CAP * NC_DIM * sizeof(float) options:uopts];
        }
        if (c->use_ngram && !c->b_mtp_pending_h) {
            c->b_mtp_pending_h = [c->dev newBufferWithLength:(size_t)NC_MTP_PENDING_CAP * NC_DIM * sizeof(float) options:uopts];
        }
        if (c->gdn_mode == 0) {
            if (!c->b_spec_S) {
                c->b_spec_S = [c->dev newBufferWithLength:(size_t)c->n_gdp * NC_MAX_SPEC_SLOTS * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float)
                                                 options:uopts];
                c->b_spec_conv = [c->dev newBufferWithLength:(size_t)c->n_gdp * NC_MAX_SPEC_SLOTS * NC_GDP_QKV_C * 3 * sizeof(float)
                                                    options:uopts];
            }
        } else {
            nc_ensure_gdp_replay(c, 8u);
        }
    }
    c->b_norm_a = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
    c->b_norm_b = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
    c->b_tmp_d = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
    c->b_tmp_d2 = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
    c->b_tmp_d3 = [c->dev newBufferWithLength:C * NC_DIM * sizeof(float) options:uopts];
    c->b_qkv_gate = [c->dev newBufferWithLength:C * NC_GDP_TOTAL * sizeof(float) options:uopts];
    c->b_qkv_conv = [c->dev newBufferWithLength:C * NC_GDP_QKV_C * sizeof(float) options:uopts];
    c->b_db = [c->dev newBufferWithLength:C * 96 * sizeof(float) options:uopts];
    c->b_gdp_o = [c->dev newBufferWithLength:C * 1536 * sizeof(float) options:uopts];
    c->b_gdp_on = [c->dev newBufferWithLength:C * 1536 * sizeof(float) options:uopts];
    c->b_mqa_out = [c->dev newBufferWithLength:C * 4096 * sizeof(float) options:uopts];
    if (!c->b_mqa_part_o) {
        MTLResourceOptions popts = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        c->b_mqa_part_o = [c->dev newBufferWithLength:384ULL * NC_MQA_H * NC_MQA_D * sizeof(float) options:popts];
        c->b_mqa_part_ml = [c->dev newBufferWithLength:384ULL * NC_MQA_H * 2 * sizeof(float) options:popts];
    }
    c->b_dense_hid = [c->dev newBufferWithLength:C * NC_DENSE_FF * sizeof(float) options:uopts];
    c->b_router_logits = [c->dev newBufferWithLength:C * NC_MOE_E * sizeof(float) options:uopts];
    c->b_topk_ids = [c->dev newBufferWithLength:C * NC_MOE_K * sizeof(int32_t) options:uopts];
    c->b_topk_w = [c->dev newBufferWithLength:C * NC_MOE_K * sizeof(float) options:uopts];
    if (!c->b_exp_offs) {
        c->b_exp_offs = [c->dev newBufferWithLength:(NC_MOE_E + 1) * sizeof(uint32_t) options:uopts];
    }
    c->b_sorted_pairs = [c->dev newBufferWithLength:C * NC_MOE_K * sizeof(uint32_t) options:uopts];
    size_t tiles_bytes = (NC_MOE_E + C * NC_MOE_K / 16 + 64) * 16;
    if (tiles_bytes < NC_MOE_E * 40) tiles_bytes = NC_MOE_E * 40;
    c->b_moe_tiles = [c->dev newBufferWithLength:tiles_bytes options:uopts];
    if (!c->b_ind_w1) c->b_ind_w1 = [c->dev newBufferWithLength:16 options:uopts];
    if (!c->b_ind_w2) c->b_ind_w2 = [c->dev newBufferWithLength:16 options:uopts];
    c->b_lat_sorted = [c->dev newBufferWithLength:C * NC_MOE_K * NC_MOE_LAT * sizeof(uint16_t) options:uopts];
    c->b_lat_in = [c->dev newBufferWithLength:C * NC_MOE_LAT * sizeof(float) options:uopts];
    c->b_lat_out = [c->dev newBufferWithLength:C * NC_MOE_LAT * sizeof(float) options:uopts];
    c->b_lat_norm = [c->dev newBufferWithLength:C * NC_MOE_LAT * sizeof(float) options:uopts];
    c->b_moe_hid = [c->dev newBufferWithLength:C * NC_MOE_K * NC_MOE_HID * sizeof(uint16_t) options:uopts];
    c->b_pair_out = [c->dev newBufferWithLength:C * NC_MOE_K * NC_MOE_LAT * sizeof(float) options:uopts];
    size_t logits_bytes = (size_t)NC_MAX_SPEC_T * NC_VOCAB * sizeof(float);
    if (c->b_moe_hid.length >= logits_bytes) {
        c->b_logits = c->b_moe_hid;
    } else {
        c->b_logits = [c->dev newBufferWithLength:logits_bytes options:uopts];
    }
    if (!c->b_part_v) {
        c->b_part_v = [c->dev newBufferWithLength:(size_t)NC_MAX_SPEC_T * 256 * 8 * sizeof(float) options:uopts];
        c->b_part_i = [c->dev newBufferWithLength:(size_t)NC_MAX_SPEC_T * 256 * 8 * sizeof(int32_t) options:uopts];
        c->b_topk_vals = [c->dev newBufferWithLength:(size_t)NC_MAX_SPEC_T * NC_DRAFT_TOPK_SAMPLE * sizeof(float) options:uopts];
        c->b_topk_toks = [c->dev newBufferWithLength:(size_t)NC_MAX_SPEC_T * NC_DRAFT_TOPK_SAMPLE * sizeof(int32_t) options:uopts];
        c->b_argmax_out = [c->dev newBufferWithLength:NC_MAX_SPEC_T * sizeof(int32_t) options:uopts];
        c->b_pf_slots = [c->dev newBufferWithLength:1024 * sizeof(uint32_t) options:uopts];
        c->b_pf_pos = [c->dev newBufferWithLength:1024 * sizeof(uint32_t) options:uopts];
        c->b_argmax_max = [c->dev newBufferWithLength:NC_MAX_SPEC_T * sizeof(float) options:uopts];
        c->b_cand_cnt = [c->dev newBufferWithLength:NC_MAX_SPEC_T * sizeof(uint32_t) options:uopts];
        c->b_cand_v = [c->dev newBufferWithLength:(size_t)NC_MAX_SPEC_T * 1024 * sizeof(float) options:uopts];
        c->b_cand_i = [c->dev newBufferWithLength:(size_t)NC_MAX_SPEC_T * 1024 * sizeof(int32_t) options:uopts];
    }
    c->b_v_ids = [c->dev newBufferWithLength:C * sizeof(int32_t) options:uopts];
    c->b_mtp_in_ids = [c->dev newBufferWithLength:C * sizeof(int32_t) options:uopts];
    nc_residency_register_scratch(c);
}

static void nc_alloc_scratch(nc_ctx_t *c, size_t C)
{
    if (C < 64) C = 64;
    if (C > c->pf_chunk) C = c->pf_chunk;
    if (C <= c->scratch_cap) return;
    nc_alloc_scratch_resize(c, C);
}

static void nc_shrink_scratch_for_decode(nc_ctx_t *c)
{
    if (c->scratch_cap > 64) nc_alloc_scratch_resize(c, 64);
}

static void nc_fill_embed_cpu(nc_ctx_t *c, const int32_t *ids, uint32_t T)
{
    const uint16_t *emb = (const uint16_t *)st_tensor_ptr(&c->st, c->tok_emb_t);
    float *dst = (float *)c->b_streams.contents;
    for (uint32_t t = 0; t < T; t++) {
        const uint16_t *row = emb + (size_t)ids[t] * NC_DIM;
        float *s0 = dst + (size_t)t * 3 * NC_DIM;
        float *s1 = s0 + NC_DIM;
        float *s2 = s1 + NC_DIM;
        for (uint32_t d = 0; d < NC_DIM; d++) {
            float v = nc_bf16_f32(row[d]);
            s0[d] = v; s1[d] = v; s2[d] = v;
        }
    }
}

static void nc_fill_mtp_emb_cpu(nc_ctx_t *c, const int32_t *ids, uint32_t T)
{
    const uint16_t *emb = (const uint16_t *)st_tensor_ptr(&c->st, c->tok_emb_t);
    float *dst = (float *)c->b_mtp_emb.contents;
    for (uint32_t t = 0; t < T; t++) {
        const uint16_t *row = emb + (size_t)ids[t] * NC_DIM;
        float *d0 = dst + (size_t)t * NC_DIM;
        for (uint32_t d = 0; d < NC_DIM; d++) d0[d] = nc_bf16_f32(row[d]);
    }
}

static void nc_enc_router_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, const nc_layer_t *ly, uint32_t T)
{
    if (T >= 2 && T <= 8) {
        uint32_t rcfg[4] = { NC_MOE_E, T, NC_MOE_HID / 64, NC_MOE_LAT / 16 };
        [enc setComputePipelineState:c->p_moe_router_group_small];
        [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
        [enc setBuffer:c->b_router_logits offset:0 atIndex:1];
        [enc setBuffer:ly->router_bias.buf offset:ly->router_bias.off atIndex:2];
        [enc setBuffer:c->b_topk_ids offset:0 atIndex:3];
        [enc setBuffer:c->b_topk_w offset:0 atIndex:4];
        [enc setBuffer:c->b_moe_tiles offset:0 atIndex:5];
        [enc setBuffer:c->b_ind_w1 offset:0 atIndex:6];
        [enc setBuffer:c->b_ind_w2 offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        uint32_t rcfg[4] = { NC_MOE_E, 0, 0, 0 };
        [enc setComputePipelineState:c->p_moe_router];
        [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
        [enc setBuffer:c->b_router_logits offset:0 atIndex:1];
        [enc setBuffer:ly->router_bias.buf offset:ly->router_bias.off atIndex:2];
        [enc setBuffer:c->b_topk_ids offset:0 atIndex:3];
        [enc setBuffer:c->b_topk_w offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void nc_enc_moe_group_small_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, uint32_t T)
{
    uint32_t gcfg[4] = { T * NC_MOE_K, NC_MOE_HID / 64, NC_MOE_LAT / 16, 0 };
    [enc setComputePipelineState:c->p_moe_group_small];
    [enc setBytes:gcfg length:sizeof(gcfg) atIndex:0];
    [enc setBuffer:c->b_topk_ids offset:0 atIndex:1];
    [enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
    [enc setBuffer:c->b_ind_w1 offset:0 atIndex:3];
    [enc setBuffer:c->b_ind_w2 offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void nc_enc_moe_sort_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, uint32_t T)
{
    uint32_t n_pairs = T * NC_MOE_K;
    int use_tc16 = (T <= 768);
    uint32_t scfg[4] = { n_pairs, use_tc16 ? 16u : 32u, use_tc16 ? 32u : 64u, 12u };
    [enc setComputePipelineState:c->p_moe_sort];
    [enc setBytes:scfg length:sizeof(scfg) atIndex:0];
    [enc setBuffer:c->b_topk_ids offset:0 atIndex:1];
    [enc setBuffer:c->b_exp_offs offset:0 atIndex:2];
    [enc setBuffer:c->b_sorted_pairs offset:0 atIndex:3];
    [enc setBuffer:c->b_moe_tiles offset:0 atIndex:4];
    [enc setBuffer:c->b_ind_w1 offset:0 atIndex:5];
    [enc setBuffer:c->b_ind_w2 offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void nc_enc_moe_gather_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, uint32_t T)
{
    uint32_t n_pairs = T * NC_MOE_K;
    uint32_t scfg[4] = { n_pairs, 0, 0, 0 };
    [enc setComputePipelineState:c->p_moe_gather];
    [enc setBytes:scfg length:sizeof(scfg) atIndex:0];
    [enc setBuffer:c->b_sorted_pairs offset:0 atIndex:1];
    [enc setBuffer:c->b_lat_in offset:0 atIndex:2];
    [enc setBuffer:c->b_lat_sorted offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(NC_MOE_LAT, n_pairs, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void nc_enc_moe_w1_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, const nc_layer_t *ly, uint32_t T)
{
    uint32_t m1cfg[4] = { NC_MOE_HID, 0, 0, 0 };
    if (T == 1) {
        [enc setComputePipelineState:c->p_moe_w1_dec];
        [enc setBytes:m1cfg length:sizeof(m1cfg) atIndex:0];
        [enc setBuffer:ly->exp_descs offset:0 atIndex:1];
        [enc setBuffer:c->b_topk_ids offset:0 atIndex:2];
        [enc setBuffer:c->b_lat_in offset:0 atIndex:3];
        [enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
        [enc setBuffer:ly->exp_buf0 offset:0 atIndex:5];
        [enc setBuffer:ly->exp_buf1 offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MOE_HID / 8, NC_MOE_K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        [enc setComputePipelineState:c->p_moe_w1_multi];
        [enc setBytes:m1cfg length:sizeof(m1cfg) atIndex:0];
        [enc setBuffer:ly->exp_descs offset:0 atIndex:1];
        [enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
        [enc setBuffer:c->b_lat_in offset:0 atIndex:3];
        [enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
        [enc setBuffer:ly->exp_buf0 offset:0 atIndex:5];
        [enc setBuffer:ly->exp_buf1 offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        int use_tc16 = (T <= 768);
        [enc setComputePipelineState:(use_tc16 ? c->p_moe_w1_tc16 : c->p_moe_w1_grp)];
        [enc setBytes:m1cfg length:sizeof(m1cfg) atIndex:0];
        [enc setBuffer:ly->exp_descs offset:0 atIndex:1];
        [enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
        [enc setBuffer:c->b_lat_sorted offset:0 atIndex:3];
        [enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
        [enc setBuffer:ly->exp_buf0 offset:0 atIndex:5];
        [enc setBuffer:ly->exp_buf1 offset:0 atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void nc_enc_moe_w2_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, const nc_layer_t *ly, uint32_t T)
{
    uint32_t m2cfg[4] = { NC_MOE_LAT, 0, 0, 0 };
    if (T == 1) {
        [enc setComputePipelineState:c->p_moe_w2_dec];
        [enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:0];
        [enc setBuffer:ly->exp_descs offset:0 atIndex:1];
        [enc setBuffer:c->b_topk_ids offset:0 atIndex:2];
        [enc setBuffer:c->b_topk_w offset:0 atIndex:3];
        [enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
        [enc setBuffer:c->b_pair_out offset:0 atIndex:5];
        [enc setBuffer:ly->exp_buf0 offset:0 atIndex:6];
        [enc setBuffer:ly->exp_buf1 offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MOE_LAT / 8, NC_MOE_K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        [enc setComputePipelineState:c->p_moe_w2_multi];
        [enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:0];
        [enc setBuffer:ly->exp_descs offset:0 atIndex:1];
        [enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
        [enc setBuffer:c->b_topk_w offset:0 atIndex:3];
        [enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
        [enc setBuffer:c->b_pair_out offset:0 atIndex:5];
        [enc setBuffer:ly->exp_buf0 offset:0 atIndex:6];
        [enc setBuffer:ly->exp_buf1 offset:0 atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        int use_tc16 = (T <= 768);
        [enc setComputePipelineState:(use_tc16 ? c->p_moe_w2_tc16 : c->p_moe_w2_grp)];
        [enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:0];
        [enc setBuffer:ly->exp_descs offset:0 atIndex:1];
        [enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
        [enc setBuffer:c->b_sorted_pairs offset:0 atIndex:3];
        [enc setBuffer:c->b_topk_w offset:0 atIndex:4];
        [enc setBuffer:c->b_moe_hid offset:0 atIndex:5];
        [enc setBuffer:c->b_pair_out offset:0 atIndex:6];
        [enc setBuffer:ly->exp_buf0 offset:0 atIndex:7];
        [enc setBuffer:ly->exp_buf1 offset:0 atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void nc_enc_moe_red10_step(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, const nc_layer_t *ly, uint32_t T)
{
    uint32_t redcfg[4] = { NC_MOE_LAT, 0, 0, 0 };
    [enc setComputePipelineState:c->p_moe_red10];
    [enc setBytes:redcfg length:sizeof(redcfg) atIndex:0];
    [enc setBuffer:c->b_pair_out offset:0 atIndex:1];
    [enc setBuffer:ly->lat_norm.buf offset:ly->lat_norm.off atIndex:2];
    [enc setBuffer:c->b_lat_norm offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void nc_enc_layer_epilogue(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                  nc_ref_t w_logit, nc_ref_t ret_logit,
                                  id<MTLBuffer> upd, id<MTLBuffer> extra, uint32_t has_extra,
                                  uint32_t T, int next_li, int final_h_mode)
{
    if (next_li >= 0) {
        nc_layer_t *nly = &c->layers[next_li];
        nc_ref_t nr0 = (nly->kind == '-') ? nly->ffn_r_logit : nly->attn_r_logit;
        nc_ref_t nw0 = (nly->kind == '-') ? nly->ffn_norm : nly->attn_norm;
        uint32_t wcfg[4] = { NC_DIM, T, has_extra, 0 };
        if (nly->has_moe) {
            [enc setComputePipelineState:c->p_wide_write_read_dual];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:0 atIndex:1];
            [enc setBuffer:upd offset:0 atIndex:2];
            [enc setBuffer:extra offset:0 atIndex:3];
            [enc setBuffer:w_logit.buf offset:w_logit.off atIndex:4];
            [enc setBuffer:ret_logit.buf offset:ret_logit.off atIndex:5];
            [enc setBuffer:nr0.buf offset:nr0.off atIndex:6];
            [enc setBuffer:nw0.buf offset:nw0.off atIndex:7];
            [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
            [enc setBuffer:nly->sc_r_logit.buf offset:nly->sc_r_logit.off atIndex:9];
            [enc setBuffer:nly->sc_norm.buf offset:nly->sc_norm.off atIndex:10];
            [enc setBuffer:c->b_norm_b offset:0 atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:c->p_wide_write_read_norm];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:0 atIndex:1];
            [enc setBuffer:upd offset:0 atIndex:2];
            [enc setBuffer:extra offset:0 atIndex:3];
            [enc setBuffer:w_logit.buf offset:w_logit.off atIndex:4];
            [enc setBuffer:ret_logit.buf offset:ret_logit.off atIndex:5];
            [enc setBuffer:nr0.buf offset:nr0.off atIndex:6];
            [enc setBuffer:nw0.buf offset:nw0.off atIndex:7];
            [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else if (final_h_mode != 0) {
        uint32_t wcfg[4] = { NC_DIM, T, has_extra, 0 };
        [enc setComputePipelineState:c->p_wide_write_read_norm];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:upd offset:0 atIndex:2];
        [enc setBuffer:extra offset:0 atIndex:3];
        [enc setBuffer:w_logit.buf offset:w_logit.off atIndex:4];
        [enc setBuffer:ret_logit.buf offset:ret_logit.off atIndex:5];
        [enc setBuffer:c->final_r_logit.buf offset:c->final_r_logit.off atIndex:6];
        [enc setBuffer:c->final_norm.buf offset:c->final_norm.off atIndex:7];
        [enc setBuffer:c->b_h_final offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t wcfg[4] = { NC_DIM, T, has_extra, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:upd offset:0 atIndex:2];
        [enc setBuffer:extra offset:0 atIndex:3];
        [enc setBuffer:w_logit.buf offset:w_logit.off atIndex:4];
        [enc setBuffer:ret_logit.buf offset:ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM / 4, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    nc_barrier(c, enc);
}

static inline uint32_t nc_mqa_pick_splits(uint32_t pos0, uint32_t T)
{
    uint32_t max_len = pos0 + T;
    uint32_t n_blk64 = (max_len + 63u) >> 6u;
    if (T == 1u) {
        if (max_len <= 128u) return 1u;
        uint32_t sp = 120u;
        if (sp > n_blk64) sp = n_blk64;
        return sp < 1u ? 1u : sp;
    }
    if (T <= 16u) {
        if (max_len <= 256u) return 1u;
        uint32_t sp = (240u + T - 1u) / T;
        if (sp > n_blk64) sp = n_blk64;
        if (T * sp > 384u) sp = 384u / T;
        return sp < 1u ? 1u : sp;
    }
    if (max_len < 1024u || T >= 180u) return 1u;
    uint32_t sp = (240u + T - 1u) / T;
    uint32_t max_sp = max_len / 512u;
    if (sp > max_sp) sp = max_sp;
    if (sp > 16u) sp = 16u;
    if (T * sp > 384u) sp = 384u / T;
    return sp < 1u ? 1u : sp;
}

static void nc_encode_mqa_qkv_attn(
    nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
    const nc_layer_t *ly, uint32_t T, uint32_t pos0, uint32_t n_tree,
    const uint32_t *tree_masks, id<MTLBuffer> masks_buf, uint64_t masks_off)
{
    int is_tree = (tree_masks != NULL || masks_buf != nil);
    if (!is_tree && T > 32u) {
        uint32_t acfg[4] = { pos0, T, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_qkv_pf];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->k_scale offset:0 atIndex:3];
        [enc setBuffer:ly->v_cache offset:0 atIndex:4];
        [enc setBuffer:ly->v_scale offset:0 atIndex:5];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t nt_blk = (T <= 8u) ? 1u : 4u;
    if (c->kv_nt_override == 1 || c->kv_nt_override == 2 || c->kv_nt_override == 4) {
        nt_blk = (uint32_t)c->kv_nt_override;
    }
    uint32_t eff_nt = is_tree ? ((n_tree > 0u) ? n_tree : T) : T;
    uint32_t seq_max = pos0 + eff_nt;

    if (ly->kv_mode == NC_KV_Q8_0 && c->kv_sparse && ly->k_blk && pos0 >= c->kv_sparse_min) {
        nc_layer_t *mly = (nc_layer_t *)ly;
        uint32_t n_done = pos0 >> 6u;
        if (n_done < mly->k_blk_built) mly->k_blk_built = n_done;
        if (n_done > mly->k_blk_built) {
            uint32_t scfg[4] = { mly->k_blk_built, n_done - mly->k_blk_built, 0, 0 };
            [enc setComputePipelineState:c->p_mqa_qkv_blk_summary];
            [enc setBytes:scfg length:sizeof(scfg) atIndex:0];
            [enc setBuffer:ly->k_cache offset:0 atIndex:1];
            [enc setBuffer:ly->k_scale offset:0 atIndex:2];
            [enc setBuffer:ly->k_blk offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_done - mly->k_blk_built, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            nc_barrier(c, enc);
            mly->k_blk_built = n_done;
        }
        uint32_t n_total_blks = (seq_max + 63u) >> 6u;
        uint32_t n_sink = 4u;
        uint32_t n_local = 32u;
        uint32_t k_top = c->kv_sparse_topk;
        if (n_total_blks > n_sink + n_local + k_top) {
            uint32_t n_mid = n_total_blks - n_sink - n_local;
            uint32_t n_active = n_sink + k_top + n_local;
            uint32_t bcfg[4] = { n_sink, n_mid, T, 0 };
            [enc setComputePipelineState:c->p_mqa_qkv_blk_score];
            [enc setBytes:bcfg length:sizeof(bcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->k_blk offset:0 atIndex:2];
            [enc setBuffer:c->b_kv_blk_scores offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_mid + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            nc_barrier(c, enc);

            uint32_t selcfg[4] = { n_sink, n_mid, k_top, n_total_blks };
            [enc setComputePipelineState:c->p_mqa_qkv_blk_select];
            [enc setBytes:selcfg length:sizeof(selcfg) atIndex:0];
            [enc setBuffer:c->b_kv_blk_scores offset:0 atIndex:1];
            [enc setBuffer:c->b_kv_blk_list offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            nc_barrier(c, enc);

            uint32_t max_sp_mem = 384u / T;
            if (max_sp_mem > 256u) max_sp_mem = 256u;
            uint32_t nsp = (n_active + 1u) / 2u;
            if (nsp > max_sp_mem) nsp = max_sp_mem;
            if (nsp > n_active) nsp = n_active;
            if (nsp < 1u) nsp = 1u;

            uint32_t acfg[8] = { pos0, nsp, T, eff_nt, n_active, 0, 0, 0 };
            [enc setComputePipelineState:(is_tree ? c->p_mqa_qkv_bk64_tree_sk_t1 : c->p_mqa_qkv_bk64_sk_t1)];
            [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->k_cache offset:0 atIndex:2];
            [enc setBuffer:ly->k_scale offset:0 atIndex:3];
            [enc setBuffer:ly->v_cache offset:0 atIndex:4];
            [enc setBuffer:ly->v_scale offset:0 atIndex:5];
            [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:6];
            [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:7];
            [enc setBuffer:c->b_kv_blk_list offset:0 atIndex:8];
            if (is_tree) {
                if (masks_buf) [enc setBuffer:masks_buf offset:masks_off atIndex:9];
                else [enc setBytes:tree_masks length:(NSUInteger)T * sizeof(uint32_t) atIndex:9];
            }
            [enc dispatchThreadgroups:MTLSizeMake(T, nsp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            nc_barrier(c, enc);

            uint32_t rcfg[4] = { nsp, 0, 0, 0 };
            [enc setComputePipelineState:c->p_mqa_qkv_reduce];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:1];
            [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:2];
            [enc setBuffer:c->b_mqa_out offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 2) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            return;
        }
    }
    uint32_t max_sp_mem = 384u / T;
    if (max_sp_mem > 256u) max_sp_mem = 256u;
    uint32_t sp_cap = (T == 1u) ? 180u : ((T == 2u) ? 120u : ((T <= 4u) ? 90u : max_sp_mem));
    if (sp_cap > max_sp_mem) sp_cap = max_sp_mem;
    uint32_t nsp = (T <= 8u) ? ((seq_max + 255u) / 256u) : ((seq_max + 511u) / 512u);
    if (nsp > sp_cap) nsp = sp_cap;
    uint32_t max_tiles = (seq_max + 15u) / 16u;
    if (nsp > max_tiles) nsp = max_tiles;
    if (nsp < 1u) nsp = 1u;

    uint32_t n_tb = (T + nt_blk - 1u) / nt_blk;
    uint32_t acfg[4] = { pos0, nsp, T, eff_nt };
    id<MTLComputePipelineState> pso;
    if (is_tree) {
        pso = (nt_blk == 1u) ? c->p_mqa_qkv_tree_sk_t1 : ((nt_blk == 2u) ? c->p_mqa_qkv_tree_sk_t2 : c->p_mqa_qkv_tree_sk_t4);
    } else {
        pso = (nt_blk == 1u) ? c->p_mqa_qkv_sk_t1 : ((nt_blk == 2u) ? c->p_mqa_qkv_sk_t2 : c->p_mqa_qkv_sk_t4);
    }
    [enc setComputePipelineState:pso];
    [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
    [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
    [enc setBuffer:ly->k_cache offset:0 atIndex:2];
    [enc setBuffer:ly->k_scale offset:0 atIndex:3];
    [enc setBuffer:ly->v_cache offset:0 atIndex:4];
    [enc setBuffer:ly->v_scale offset:0 atIndex:5];
    [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:6];
    [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:7];
    if (is_tree) {
        if (masks_buf) [enc setBuffer:masks_buf offset:masks_off atIndex:8];
        else [enc setBytes:tree_masks length:(NSUInteger)T * sizeof(uint32_t) atIndex:8];
    }
    [enc dispatchThreadgroups:MTLSizeMake(n_tb, nsp, 1) threadsPerThreadgroup:MTLSizeMake(nt_blk * 128u, 1, 1)];
    nc_barrier(c, enc);
    uint32_t rcfg[4] = { nsp, 0, 0, 0 };
    [enc setComputePipelineState:c->p_mqa_qkv_reduce];
    [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
    [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:1];
    [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:2];
    [enc setBuffer:c->b_mqa_out offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 2) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void nc_encode_mqa_kv(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                             const nc_layer_t *ly, uint32_t T, uint32_t pos0)
{
    uint32_t kcfg[4] = { T, pos0, 0, 0 };
    if (ly->kv_mode != NC_KV_FP16) {
        [enc setComputePipelineState:c->p_mqa_qkv_write];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->k_scale offset:0 atIndex:3];
        [enc setBuffer:ly->v_cache offset:0 atIndex:4];
        [enc setBuffer:ly->v_scale offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        return;
    }
    if (c->legacy_mqa || (T <= 4u && pos0 + T <= 64u)) {
        [enc setComputePipelineState:c->p_mqa_kv];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(NC_MQA_D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:c->p_mqa_kv_v4];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

static void nc_encode_mqa_attn_tree_only_ex(
    nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
    const nc_layer_t *ly, uint32_t T, uint32_t pos0, uint32_t n_tree,
    const uint32_t *tree_masks, id<MTLBuffer> masks_buf, uint64_t masks_off)
{
    if (ly->kv_mode != NC_KV_FP16) {
        nc_encode_mqa_qkv_attn(c, enc, ly, T, pos0, n_tree, tree_masks, masks_buf, masks_off);
        return;
    }
    uint32_t sp = nc_mqa_pick_splits(pos0 + (n_tree > T ? (n_tree - T) : 0u), T);
    uint32_t acfg[4] = { pos0, T, sp, n_tree };
    if (sp <= 1u) {
        [enc setComputePipelineState:c->p_mqa_bk64_tree_direct];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:4];
        if (masks_buf) [enc setBuffer:masks_buf offset:masks_off atIndex:5];
        else [enc setBytes:tree_masks length:(NSUInteger)T * sizeof(uint32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:c->p_mqa_bk64_tree_sk_part];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:4];
        [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:5];
        if (masks_buf) [enc setBuffer:masks_buf offset:masks_off atIndex:6];
        else [enc setBytes:tree_masks length:(NSUInteger)T * sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(T, sp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        nc_barrier(c, enc);
        [enc setComputePipelineState:c->p_mqa_bk64_sk_comb];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:1];
        [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:2];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void __attribute__((unused)) nc_encode_mqa_attn_tree_only(
    nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
    const nc_layer_t *ly, uint32_t T, uint32_t pos0, const uint32_t *tree_masks)
{
    nc_encode_mqa_attn_tree_only_ex(c, enc, ly, T, pos0, T, tree_masks, nil, 0);
}

static void __attribute__((unused)) nc_encode_mqa_attn_tree(
    nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
    const nc_layer_t *ly, uint32_t T, uint32_t pos0, const uint32_t *tree_masks)
{
    nc_encode_mqa_kv(c, enc, ly, T, pos0);
    nc_barrier(c, enc);
    nc_encode_mqa_attn_tree_only_ex(c, enc, ly, T, pos0, T, tree_masks, nil, 0);
}

static void nc_encode_mqa_attn_only(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                    const nc_layer_t *ly, uint32_t T, uint32_t pos0)
{
    if (ly->kv_mode != NC_KV_FP16) {
        nc_encode_mqa_qkv_attn(c, enc, ly, T, pos0, T, NULL, nil, 0);
        return;
    }
    if (c->legacy_mqa || (T <= 4u && pos0 + T <= 64u)) {
        uint32_t acfg[4] = { pos0, 0, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_attn];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    uint32_t sp = nc_mqa_pick_splits(pos0, T);
    uint32_t acfg[4] = { pos0, T, sp, 0 };
    if (sp <= 1u) {
        [enc setComputePipelineState:c->p_mqa_bk64_direct];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:c->p_mqa_bk64_sk_part];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:4];
        [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, sp, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        nc_barrier(c, enc);
        [enc setComputePipelineState:c->p_mqa_bk64_sk_comb];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_mqa_part_o offset:0 atIndex:1];
        [enc setBuffer:c->b_mqa_part_ml offset:0 atIndex:2];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void nc_set_gdp_commit_path_i(nc_ctx_t *c, const int *path, uint32_t n)
{
    if (n > 16u) n = 16u;
    c->gdp_commit_n = n;
    for (uint32_t i = 0; i < n; i++) c->gdp_commit_path[i] = (uint32_t)path[i];
}

static void nc_set_gdp_commit_linear(nc_ctx_t *c, uint32_t n)
{
    if (n > 16u) n = 16u;
    c->gdp_commit_n = n;
    for (uint32_t i = 0; i < n; i++) c->gdp_commit_path[i] = i;
}

static inline void nc_gdp_on_model_commit(nc_ctx_t *c, uint32_t T, int save_spec)
{
    if (c->gdn_mode > 0 && T <= 16u) {
        if (save_spec && T > 1u) {
            c->gdp_rep_parity ^= 1u;
            c->gdp_pending_n = T;
            c->gdp_commit_n = 0;
        } else {
            c->gdp_pending_n = 0;
            c->gdp_commit_n = 0;
        }
    }
}

static inline void nc_fill_gdp_cfg(const nc_ctx_t *c, uint32_t T, int save_spec, uint32_t cfg[20])
{
    memset(cfg, 0, 20 * sizeof(uint32_t));
    cfg[0] = T;
    cfg[1] = c->gdp_commit_n;
    cfg[2] = (save_spec && T > 1u) ? 1u : 0u;
    for (uint32_t p = 0; p < c->gdp_commit_n && p < 16u; p++) cfg[4 + p] = c->gdp_commit_path[p];
}

static void nc_fill_gdp_tcfg(uint32_t T, const int *parents, int32_t tcfg[28])
{
    memset(tcfg, 0, 28 * sizeof(int32_t));
    uint32_t later[8] = {0};
    for (uint32_t t = 0; t < T && t < 8u; t++) {
        int32_t p1 = parents ? (int32_t)parents[t] : ((t > 0u) ? (int32_t)(t - 1u) : -1);
        int32_t p2 = (p1 >= 0) ? (parents ? (int32_t)parents[p1] : (p1 - 1)) : -2;
        int32_t p3 = (p2 >= 0) ? (parents ? (int32_t)parents[p2] : (p2 - 1)) : (p2 - 1);
        tcfg[t * 3u + 0u] = p3;
        tcfg[t * 3u + 1u] = p2;
        tcfg[t * 3u + 2u] = p1;
        if (p1 >= 0 && t > (uint32_t)p1 + 1u) later[p1]++;
    }
    int32_t slot_owner[6] = { -1, -1, -1, -1, -1, -1 };
    uint32_t slot_rem[6] = { 0, 0, 0, 0, 0, 0 };
    uint32_t save_lo = 0xFFFFFFFFu, save_hi = 0xFFFFFFFFu;
    uint32_t load_lo = 0xFFFFFFFFu, load_hi = 0xFFFFFFFFu;
    for (uint32_t t = 0; t < T && t < 8u; t++) {
        int32_t par = parents ? (int32_t)parents[t] : ((t > 0u) ? (int32_t)(t - 1u) : -1);
        uint32_t lslot = 0xFFu;
        if (t > 0u && par >= 0 && par != (int32_t)(t - 1u)) {
            for (uint32_t s = 0; s < 6u; s++) {
                if (slot_owner[s] == par) {
                    lslot = s;
                    if (slot_rem[s] > 0u && --slot_rem[s] == 0u) slot_owner[s] = -1;
                    break;
                }
            }
        }
        uint32_t sslot = 0xFFu;
        if (later[t] > 0u) {
            for (uint32_t s = 0; s < 6u; s++) {
                if (slot_owner[s] < 0) {
                    sslot = s;
                    slot_owner[s] = (int32_t)t;
                    slot_rem[s] = later[t];
                    break;
                }
            }
        }
        uint32_t sh = (t & 3u) * 8u;
        if (t < 4u) {
            load_lo = (load_lo & ~(0xFFu << sh)) | (lslot << sh);
            save_lo = (save_lo & ~(0xFFu << sh)) | (sslot << sh);
        } else {
            load_hi = (load_hi & ~(0xFFu << sh)) | (lslot << sh);
            save_hi = (save_hi & ~(0xFFu << sh)) | (sslot << sh);
        }
    }
    memcpy(&tcfg[24], &save_lo, 4);
    memcpy(&tcfg[25], &save_hi, 4);
    memcpy(&tcfg[26], &load_lo, 4);
    memcpy(&tcfg[27], &load_hi, 4);
}

static void nc_encode_gdp_wdecay_gb(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                    const nc_layer_t *ly, uint32_t T)
{
    uint32_t wcfg[4] = { ly->w_decay.K, T, 0, 0 };
    if (T <= 64u) {
        [enc setComputePipelineState:c->p_gdp_wdecay_gb];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:ly->w_decay.buf offset:ly->w_decay.off atIndex:1];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:2];
        [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
        [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
        [enc setBuffer:c->b_db offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(96, (T + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:c->p_gdp_wdecay_gb_gemm];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:ly->w_decay.buf offset:ly->w_decay.off atIndex:1];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:2];
        [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
        [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
        [enc setBuffer:c->b_db offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(3, (T + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void nc_encode_gdp_fused_1024(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                     const nc_layer_t *ly, uint32_t T, int save_spec)
{
    uint32_t cfg[20];
    nc_fill_gdp_cfg(c, T, save_spec, cfg);
    id<MTLBuffer> rep_rd = c->b_gdp_replay[c->gdp_rep_parity] ? c->b_gdp_replay[c->gdp_rep_parity] : c->b_db;
    id<MTLBuffer> rep_wr = c->b_gdp_replay[c->gdp_rep_parity ^ 1u] ? c->b_gdp_replay[c->gdp_rep_parity ^ 1u] : c->b_db;
    uint64_t rep_off = c->b_gdp_replay[0]
        ? ((uint64_t)ly->gdp_idx * (uint64_t)c->gdp_rep_cap_t * NC_GDP_REP_STRIDE * sizeof(float))
        : 0ULL;
    [enc setComputePipelineState:c->p_gdp_fused_1024];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
    [enc setBuffer:c->b_db offset:0 atIndex:2];
    [enc setBuffer:ly->gdp_conv offset:0 atIndex:3];
    [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:4];
    [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:5];
    [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:6];
    [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:7];
    [enc setBuffer:ly->gdp_S offset:0 atIndex:8];
    [enc setBuffer:c->b_gdp_on offset:0 atIndex:9];
    [enc setBuffer:rep_rd offset:rep_off atIndex:10];
    [enc setBuffer:rep_wr offset:rep_off atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

static void nc_encode_gdp_conv_rec_96(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                      const nc_layer_t *ly, uint32_t T, int save_spec)
{
    uint32_t cfg[20];
    nc_fill_gdp_cfg(c, T, save_spec, cfg);
    id<MTLBuffer> rep_rd = c->b_gdp_replay[c->gdp_rep_parity] ? c->b_gdp_replay[c->gdp_rep_parity] : c->b_db;
    id<MTLBuffer> rep_wr = c->b_gdp_replay[c->gdp_rep_parity ^ 1u] ? c->b_gdp_replay[c->gdp_rep_parity ^ 1u] : c->b_db;
    uint64_t rep_off = c->b_gdp_replay[0]
        ? ((uint64_t)ly->gdp_idx * (uint64_t)c->gdp_rep_cap_t * NC_GDP_REP_STRIDE * sizeof(float))
        : 0ULL;
    [enc setComputePipelineState:c->p_gdp_conv_rec_96];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
    [enc setBuffer:c->b_db offset:0 atIndex:2];
    [enc setBuffer:ly->gdp_conv offset:0 atIndex:3];
    [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:4];
    [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:5];
    [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:6];
    [enc setBuffer:ly->gdp_S offset:0 atIndex:7];
    [enc setBuffer:c->b_gdp_o offset:0 atIndex:8];
    [enc setBuffer:rep_rd offset:rep_off atIndex:9];
    [enc setBuffer:rep_wr offset:rep_off atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void nc_encode_gdp_o_norm_conv(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                      const nc_layer_t *ly, uint32_t T, int save_spec)
{
    uint32_t cfg[20];
    nc_fill_gdp_cfg(c, T, save_spec, cfg);
    id<MTLBuffer> rep_rd = c->b_gdp_replay[c->gdp_rep_parity] ? c->b_gdp_replay[c->gdp_rep_parity] : c->b_db;
    uint64_t rep_off = c->b_gdp_replay[0]
        ? ((uint64_t)ly->gdp_idx * (uint64_t)c->gdp_rep_cap_t * NC_GDP_REP_STRIDE * sizeof(float))
        : 0ULL;
    [enc setComputePipelineState:c->p_gdp_o_norm_conv];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
    [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
    [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
    [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
    [enc setBuffer:ly->gdp_conv offset:0 atIndex:5];
    [enc setBuffer:rep_rd offset:rep_off atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void nc_encode_gdp_conv_rec_tree_only(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                             const nc_layer_t *ly, uint32_t T,
                                             const int *parents, id<MTLBuffer> tree_meta_buf,
                                             uint64_t tcfg_off, int save_spec)
{
    uint32_t cfg[20];
    nc_fill_gdp_cfg(c, T, save_spec, cfg);
    id<MTLBuffer> rep_rd = c->b_gdp_replay[c->gdp_rep_parity] ? c->b_gdp_replay[c->gdp_rep_parity] : c->b_db;
    id<MTLBuffer> rep_wr = c->b_gdp_replay[c->gdp_rep_parity ^ 1u] ? c->b_gdp_replay[c->gdp_rep_parity ^ 1u] : c->b_db;
    uint64_t rep_off = c->b_gdp_replay[0]
        ? ((uint64_t)ly->gdp_idx * (uint64_t)c->gdp_rep_cap_t * NC_GDP_REP_STRIDE * sizeof(float))
        : 0ULL;
    [enc setComputePipelineState:c->p_gdp_conv_rec_tree_192];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
    [enc setBuffer:c->b_db offset:0 atIndex:2];
    [enc setBuffer:ly->gdp_conv offset:0 atIndex:3];
    [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:4];
    [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:5];
    [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:6];
    [enc setBuffer:ly->gdp_S offset:0 atIndex:7];
    [enc setBuffer:c->b_gdp_o offset:0 atIndex:8];
    [enc setBuffer:rep_rd offset:rep_off atIndex:9];
    [enc setBuffer:rep_wr offset:rep_off atIndex:10];
    if (tree_meta_buf) {
        [enc setBuffer:tree_meta_buf offset:tcfg_off atIndex:11];
    } else {
        int32_t tcfg[28];
        nc_fill_gdp_tcfg(T, parents, tcfg);
        [enc setBytes:tcfg length:sizeof(tcfg) atIndex:11];
    }
    [enc dispatchThreadgroups:MTLSizeMake(8, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void nc_encode_gdp_commit(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc)
{
    if (c->gdn_mode <= 0 || c->gdp_commit_n == 0u || !c->b_gdp_replay[0]) return;
    uint32_t cfg[20];
    memset(cfg, 0, sizeof(cfg));
    cfg[1] = c->gdp_commit_n;
    for (uint32_t p = 0; p < c->gdp_commit_n && p < 16u; p++) cfg[4 + p] = c->gdp_commit_path[p];
    id<MTLBuffer> rep_rd = c->b_gdp_replay[c->gdp_rep_parity];
    size_t rep_layer_bytes = (size_t)c->gdp_rep_cap_t * NC_GDP_REP_STRIDE * sizeof(float);
    for (int g = 0; g < c->n_gdp; g++) {
        nc_layer_t *ly = &c->layers[c->gdp_layers[g]];
        uint64_t rep_off = (uint64_t)g * rep_layer_bytes;
        [enc setComputePipelineState:c->p_gdp_commit_S];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:ly->gdp_S offset:0 atIndex:1];
        [enc setBuffer:rep_rd offset:rep_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:c->p_gdp_commit_conv];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:ly->gdp_conv offset:0 atIndex:1];
        [enc setBuffer:rep_rd offset:rep_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    nc_barrier(c, enc);
    c->gdp_commit_n = 0;
    c->gdp_pending_n = 0;
}

static void nc_run_gdp_commit_only(nc_ctx_t *c, double *out_gpu_sec)
{
    if (c->gdn_mode <= 0 || c->gdp_commit_n == 0u) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        nc_encode_gdp_commit(c, enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR gdp_commit: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
}

static inline int nc_gdn_use_f1024(const nc_ctx_t *c, uint32_t T)
{
    if (c->gdn_mode == 2) return (T <= 4u);
    if (c->gdn_mode == 3) return 1;
    if (c->gdn_mode == 4) return (T == 1u);
    return 0;
}

static void nc_encode_layer_fused_ex(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int li,
                                     uint32_t T, uint32_t pos0, int save_spec,
                                     int skip_read, int next_li, int final_h_mode,
                                     const int *tree_parents, const int *tree_tmeta,
                                     const uint32_t *tree_masks, id<MTLBuffer> tree_meta_buf)
{
    nc_layer_t *ly = &c->layers[li];
    if (ly->kind == 'E') return;

    if (ly->kind == '-') {
        if (!skip_read) {
            uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
            [enc setComputePipelineState:c->p_wide_read_norm];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:0 atIndex:1];
            [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:2];
            [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:3];
            [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            nc_barrier(c, enc);
        }
        nc_enc_linear(c, enc, &ly->dense_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
        nc_barrier(c, enc);
        nc_enc_linear(c, enc, &ly->dense_w2, c->b_dense_hid, 0, c->b_tmp_d, 0, T, 0);
        nc_barrier(c, enc);
        nc_enc_layer_epilogue(c, enc, ly->ffn_w_logit, ly->ffn_ret_logit,
                              c->b_tmp_d, c->b_tmp_d, 0, T, next_li, final_h_mode);
        return;
    }

    if (!skip_read) {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        if (ly->has_moe) {
            [enc setComputePipelineState:c->p_wide_read_dual];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:0 atIndex:1];
            [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
            [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
            [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
            [enc setBuffer:ly->sc_r_logit.buf offset:ly->sc_r_logit.off atIndex:5];
            [enc setBuffer:ly->sc_norm.buf offset:ly->sc_norm.off atIndex:6];
            [enc setBuffer:c->b_norm_b offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:c->p_wide_read_norm];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:0 atIndex:1];
            [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
            [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
            [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        nc_barrier(c, enc);
    }

    if (ly->kind == 'M' && !ly->has_moe) {
        if (c->gdn_mode > 0 && T <= 16u) {
            int use_tree_gdn = (save_spec && T > 1u && T <= 8u && (tree_parents || tree_meta_buf));
            int use_f1024 = (!use_tree_gdn && nc_gdn_use_f1024(c, T));
            nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
            nc_encode_gdp_wdecay_gb(c, enc, ly, T);
            nc_barrier(c, enc);

            if (use_f1024) {
                nc_encode_gdp_fused_1024(c, enc, ly, T, save_spec);
                nc_barrier(c, enc);
            } else {
                if (use_tree_gdn) {
                    nc_encode_gdp_conv_rec_tree_only(c, enc, ly, T, tree_parents, tree_meta_buf, 256, save_spec);
                } else {
                    nc_encode_gdp_conv_rec_96(c, enc, ly, T, save_spec);
                }
                nc_barrier(c, enc);
                nc_encode_gdp_o_norm_conv(c, enc, ly, T, save_spec);
                nc_barrier(c, enc);
            }

            nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
            nc_barrier(c, enc);

            nc_enc_layer_epilogue(c, enc, ly->attn_w_logit, ly->attn_ret_logit,
                                  c->b_tmp_d, c->b_tmp_d, 0, T, next_li, final_h_mode);
            return;
        }
        if (c->gdn_mode > 0 && T > 16u) {
            nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
            nc_encode_gdp_wdecay_gb(c, enc, ly, T);
            nc_barrier(c, enc);

            uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
            [enc setComputePipelineState:c->p_gdp_conv_norm_pf2d];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(33, (T + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            nc_barrier(c, enc);

            uint32_t rcfg[4] = { T, 0, 0, 0 };
            [enc setComputePipelineState:c->p_gdp_rec_pf_v2];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:3];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            nc_barrier(c, enc);

            uint32_t ocfg[4] = { NC_GDP_TOTAL, T, 0, 0 };
            [enc setComputePipelineState:c->p_gdp_onorm_pf];
            [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
            [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
            [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            nc_barrier(c, enc);

            nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
            nc_barrier(c, enc);

            nc_enc_layer_epilogue(c, enc, ly->attn_w_logit, ly->attn_ret_logit,
                                  c->b_tmp_d, c->b_tmp_d, 0, T, next_li, final_h_mode);
            return;
        }
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
        nc_enc_linear(c, enc, &ly->w_decay, c->b_norm_a, 0, c->b_db, 0, T, 0);
        nc_barrier(c, enc);

        uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
        if (save_spec && T > 1 && (tree_tmeta || tree_meta_buf)) {
            [enc setComputePipelineState:c->p_gdp_conv_tree];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_conv offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_QKV_C * 3 * sizeof(float) atIndex:7];
            if (tree_meta_buf) [enc setBuffer:tree_meta_buf offset:0 atIndex:8];
            else [enc setBytes:tree_tmeta length:24 * sizeof(int) atIndex:8];
        } else if (save_spec && T > 1) {
            [enc setComputePipelineState:c->p_gdp_conv_spec];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_conv offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_QKV_C * 3 * sizeof(float) atIndex:7];
        } else {
            [enc setComputePipelineState:c->p_gdp_conv];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
        }
        [enc dispatchThreads:MTLSizeMake(NC_GDP_QKV_C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);

        uint32_t rcfg[4] = { T, 0, 0, 0 };
        if (save_spec && T > 1 && (tree_tmeta || tree_meta_buf)) {
            [enc setComputePipelineState:c->p_gdp_rec_tree];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
            [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_S offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float) atIndex:7];
            if (tree_meta_buf) [enc setBuffer:tree_meta_buf offset:0 atIndex:8];
            else [enc setBytes:tree_tmeta length:24 * sizeof(int) atIndex:8];
        } else if (save_spec && T > 1) {
            [enc setComputePipelineState:c->p_gdp_rec_spec];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
            [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_S offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float) atIndex:7];
        } else {
            [enc setComputePipelineState:c->p_gdp_rec];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
            [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_V / 4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        nc_barrier(c, enc);

        uint32_t ocfg[4] = { NC_GDP_TOTAL, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_onorm];
        [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
        [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
        [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
        nc_barrier(c, enc);

        nc_enc_layer_epilogue(c, enc, ly->attn_w_logit, ly->attn_ret_logit,
                              c->b_tmp_d, c->b_tmp_d, 0, T, next_li, final_h_mode);
        return;
    }

    if (ly->kind == 'M' && ly->has_moe) {
        if (c->gdn_mode > 0 && T <= 16u) {
            int use_tree_gdn = (save_spec && T > 1u && T <= 8u && (tree_parents || tree_meta_buf));
            int use_f1024 = (!use_tree_gdn && nc_gdn_use_f1024(c, T));
            nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
            nc_encode_gdp_wdecay_gb(c, enc, ly, T);
            nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0);
            nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0);
            nc_barrier(c, enc);

            if (use_f1024) {
                nc_encode_gdp_fused_1024(c, enc, ly, T, save_spec);
                nc_enc_router_step(c, enc, ly, T);
                nc_barrier(c, enc);

                nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
                if (T <= 8) {
                    nc_enc_moe_w1_step(c, enc, ly, T);
                } else {
                    nc_enc_moe_group_small_step(c, enc, T);
                }
                nc_barrier(c, enc);

                uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
                [enc setComputePipelineState:c->p_wide_write_read_norm];
                [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
                [enc setBuffer:c->b_streams offset:0 atIndex:1];
                [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
                [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
                [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
                [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
                [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
                [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
                [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (T <= 8) {
                    nc_enc_moe_w2_step(c, enc, ly, T);
                } else {
                    nc_enc_moe_w1_step(c, enc, ly, T);
                }
                nc_barrier(c, enc);

                nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
                if (T <= 8) {
                    nc_enc_moe_red10_step(c, enc, ly, T);
                } else {
                    nc_enc_moe_w2_step(c, enc, ly, T);
                }
                nc_barrier(c, enc);

                nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
                if (T <= 8) {
                    nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
                } else {
                    nc_enc_moe_red10_step(c, enc, ly, T);
                }
                nc_barrier(c, enc);

                if (T > 8) {
                    nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
                    nc_barrier(c, enc);
                }
            } else {
                if (use_tree_gdn) {
                    nc_encode_gdp_conv_rec_tree_only(c, enc, ly, T, tree_parents, tree_meta_buf, 256, save_spec);
                } else {
                    nc_encode_gdp_conv_rec_96(c, enc, ly, T, save_spec);
                }
                nc_enc_router_step(c, enc, ly, T);
                nc_barrier(c, enc);

                nc_encode_gdp_o_norm_conv(c, enc, ly, T, save_spec);
                if (T <= 8) {
                    nc_enc_moe_w1_step(c, enc, ly, T);
                } else {
                    nc_enc_moe_group_small_step(c, enc, T);
                }
                nc_barrier(c, enc);

                nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
                if (T <= 8) {
                    nc_enc_moe_w2_step(c, enc, ly, T);
                } else {
                    nc_enc_moe_w1_step(c, enc, ly, T);
                }
                nc_barrier(c, enc);

                uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
                [enc setComputePipelineState:c->p_wide_write_read_norm];
                [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
                [enc setBuffer:c->b_streams offset:0 atIndex:1];
                [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
                [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
                [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
                [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
                [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
                [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
                [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (T <= 8) {
                    nc_enc_moe_red10_step(c, enc, ly, T);
                } else {
                    nc_enc_moe_w2_step(c, enc, ly, T);
                }
                nc_barrier(c, enc);

                nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
                if (T <= 8) {
                    nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
                } else {
                    nc_enc_moe_red10_step(c, enc, ly, T);
                }
                nc_barrier(c, enc);

                nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
                if (T > 8) nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
                nc_barrier(c, enc);
            }

            nc_enc_layer_epilogue(c, enc, ly->ffn_w_logit, ly->ffn_ret_logit,
                                  c->b_tmp_d3, c->b_tmp_d2, 1, T, next_li, final_h_mode);
            return;
        }
        if (c->gdn_mode > 0 && T > 16u) {
            nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
            nc_encode_gdp_wdecay_gb(c, enc, ly, T);
            nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0);
            nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0);
            nc_barrier(c, enc);

            uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
            [enc setComputePipelineState:c->p_gdp_conv_norm_pf2d];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(33, (T + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            nc_enc_router_step(c, enc, ly, T);
            nc_barrier(c, enc);

            uint32_t rcfg[4] = { T, 0, 0, 0 };
            [enc setComputePipelineState:c->p_gdp_rec_pf_v2];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:3];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            nc_enc_moe_sort_step(c, enc, T);
            nc_barrier(c, enc);

            uint32_t ocfg[4] = { NC_GDP_TOTAL, T, 0, 0 };
            [enc setComputePipelineState:c->p_gdp_onorm_pf];
            [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
            [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
            [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            nc_enc_moe_gather_step(c, enc, T);
            nc_barrier(c, enc);

            nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
            nc_enc_moe_w1_step(c, enc, ly, T);
            nc_barrier(c, enc);

            uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
            [enc setComputePipelineState:c->p_wide_write_read_norm];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:0 atIndex:1];
            [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
            [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
            [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
            [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
            [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
            [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
            [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            nc_enc_moe_w2_step(c, enc, ly, T);
            nc_barrier(c, enc);

            nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
            nc_enc_moe_red10_step(c, enc, ly, T);
            nc_barrier(c, enc);

            nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
            nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
            nc_barrier(c, enc);

            nc_enc_layer_epilogue(c, enc, ly->ffn_w_logit, ly->ffn_ret_logit,
                                  c->b_tmp_d3, c->b_tmp_d2, 1, T, next_li, final_h_mode);
            return;
        }
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
        nc_enc_linear(c, enc, &ly->w_decay, c->b_norm_a, 0, c->b_db, 0, T, 0);
        nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0);
        nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0);
        nc_barrier(c, enc);

        uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
        if (save_spec && T > 1 && (tree_tmeta || tree_meta_buf)) {
            [enc setComputePipelineState:c->p_gdp_conv_tree];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_conv offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_QKV_C * 3 * sizeof(float) atIndex:7];
            if (tree_meta_buf) [enc setBuffer:tree_meta_buf offset:0 atIndex:8];
            else [enc setBytes:tree_tmeta length:24 * sizeof(int) atIndex:8];
        } else if (save_spec && T > 1) {
            [enc setComputePipelineState:c->p_gdp_conv_spec];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_conv offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_QKV_C * 3 * sizeof(float) atIndex:7];
        } else {
            [enc setComputePipelineState:c->p_gdp_conv];
            [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
            [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
            [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
            [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
            [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
            [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
        }
        [enc dispatchThreads:MTLSizeMake(NC_GDP_QKV_C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_enc_router_step(c, enc, ly, T);
        nc_barrier(c, enc);

        uint32_t rcfg[4] = { T, 0, 0, 0 };
        if (save_spec && T > 1 && (tree_tmeta || tree_meta_buf)) {
            [enc setComputePipelineState:c->p_gdp_rec_tree];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
            [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_S offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float) atIndex:7];
            if (tree_meta_buf) [enc setBuffer:tree_meta_buf offset:0 atIndex:8];
            else [enc setBytes:tree_tmeta length:24 * sizeof(int) atIndex:8];
        } else if (save_spec && T > 1) {
            [enc setComputePipelineState:c->p_gdp_rec_spec];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
            [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
            [enc setBuffer:c->b_spec_S offset:(size_t)ly->gdp_idx * NC_MAX_SPEC_SLOTS * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float) atIndex:7];
        } else {
            [enc setComputePipelineState:c->p_gdp_rec];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
            [enc setBuffer:c->b_db offset:0 atIndex:2];
            [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
            [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
            [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
            [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_V / 4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (T <= 8) {
            nc_enc_moe_w1_step(c, enc, ly, T);
        } else if (T <= NC_MOE_SMALL_MAX_T) {
            nc_enc_moe_group_small_step(c, enc, T);
        } else {
            nc_enc_moe_sort_step(c, enc, T);
        }
        nc_barrier(c, enc);

        uint32_t ocfg[4] = { NC_GDP_TOTAL, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_onorm];
        [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
        [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
        [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (T <= 8) {
            nc_enc_moe_w2_step(c, enc, ly, T);
        } else if (T <= NC_MOE_SMALL_MAX_T) {
            nc_enc_moe_w1_step(c, enc, ly, T);
        } else {
            nc_enc_moe_gather_step(c, enc, T);
        }
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
        if (T <= 8) {
            nc_enc_moe_red10_step(c, enc, ly, T);
        } else if (T <= NC_MOE_SMALL_MAX_T) {
            nc_enc_moe_w2_step(c, enc, ly, T);
        } else {
            nc_enc_moe_w1_step(c, enc, ly, T);
        }
        nc_barrier(c, enc);

        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write_read_norm];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (T > 8 && T <= NC_MOE_SMALL_MAX_T) {
            nc_enc_moe_red10_step(c, enc, ly, T);
        } else if (T > NC_MOE_SMALL_MAX_T) {
            nc_enc_moe_w2_step(c, enc, ly, T);
        }
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
        if (T <= NC_MOE_SMALL_MAX_T) {
            nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
        } else {
            nc_enc_moe_red10_step(c, enc, ly, T);
        }
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
        if (T > NC_MOE_SMALL_MAX_T) nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
        nc_barrier(c, enc);

        nc_enc_layer_epilogue(c, enc, ly->ffn_w_logit, ly->ffn_ret_logit,
                              c->b_tmp_d3, c->b_tmp_d2, 1, T, next_li, final_h_mode);
        return;
    }

    if (!ly->has_moe) {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
        nc_barrier(c, enc);
        nc_encode_mqa_kv(c, enc, ly, T, pos0);
        nc_barrier(c, enc);
        if (tree_masks || tree_meta_buf) nc_encode_mqa_attn_tree_only_ex(c, enc, ly, T, pos0, T, tree_masks, tree_meta_buf, 128);
        else nc_encode_mqa_attn_only(c, enc, ly, T, pos0);
        nc_barrier(c, enc);
        nc_enc_linear(c, enc, &ly->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, T, 0);
        nc_barrier(c, enc);
        nc_enc_layer_epilogue(c, enc, ly->attn_w_logit, ly->attn_ret_logit,
                              c->b_tmp_d, c->b_tmp_d, 0, T, next_li, final_h_mode);
        return;
    }

    nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
    nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0);
    nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0);
    nc_barrier(c, enc);

    nc_encode_mqa_kv(c, enc, ly, T, pos0);
    nc_enc_router_step(c, enc, ly, T);
    nc_barrier(c, enc);

    if (tree_masks || tree_meta_buf) nc_encode_mqa_attn_tree_only_ex(c, enc, ly, T, pos0, T, tree_masks, tree_meta_buf, 128);
    else nc_encode_mqa_attn_only(c, enc, ly, T, pos0);
    if (T <= 8) {
        nc_enc_moe_w1_step(c, enc, ly, T);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_group_small_step(c, enc, T);
    } else {
        nc_enc_moe_sort_step(c, enc, T);
    }
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ly->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, T, 0);
    if (T <= 8) {
        nc_enc_moe_w2_step(c, enc, ly, T);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_w1_step(c, enc, ly, T);
    } else {
        nc_enc_moe_gather_step(c, enc, T);
    }
    nc_barrier(c, enc);

    uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
    [enc setComputePipelineState:c->p_wide_write_read_norm];
    [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
    [enc setBuffer:c->b_streams offset:0 atIndex:1];
    [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
    [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
    [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
    [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
    [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
    [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (T <= 8) {
        nc_enc_moe_red10_step(c, enc, ly, T);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_w2_step(c, enc, ly, T);
    } else {
        nc_enc_moe_w1_step(c, enc, ly, T);
    }
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
    if (T <= 8) {
        nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_red10_step(c, enc, ly, T);
    } else {
        nc_enc_moe_w2_step(c, enc, ly, T);
    }
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
    if (T > 8 && T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
    } else if (T > NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_red10_step(c, enc, ly, T);
    }
    nc_barrier(c, enc);

    if (T > NC_MOE_SMALL_MAX_T) {
        nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
        nc_barrier(c, enc);
    }

    nc_enc_layer_epilogue(c, enc, ly->ffn_w_logit, ly->ffn_ret_logit,
                          c->b_tmp_d3, c->b_tmp_d2, 1, T, next_li, final_h_mode);
}

static void nc_encode_layer_fused(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int li,
                                  uint32_t T, uint32_t pos0, int save_spec,
                                  int skip_read, int next_li, int final_h_mode)
{
    nc_encode_layer_fused_ex(c, enc, li, T, pos0, save_spec, skip_read, next_li, final_h_mode, NULL, NULL, NULL, nil);
}

static void nc_encode_layer(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int li, uint32_t T, uint32_t pos0, int save_spec)
{
    nc_encode_layer_fused_ex(c, enc, li, T, pos0, save_spec, 0, -1, 0, NULL, NULL, NULL, nil);
}

static void nc_encode_gdp_rollback(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int slot)
{
    uint32_t s_cnt = NC_GDP_H * NC_GDP_V * NC_GDP_K;
    uint32_t c_cnt = NC_GDP_QKV_C * 3;
    uint32_t s_cnt4 = s_cnt >> 2;
    uint32_t c_cnt4 = c_cnt >> 2;
    uint32_t scfg[4] = { s_cnt4, 0, 0, 0 };
    uint32_t ccfg[4] = { c_cnt4, 0, 0, 0 };
    [enc setComputePipelineState:c->p_copy_buf_v4];
    for (int g = 0; g < c->n_gdp; g++) {
        nc_layer_t *ly = &c->layers[c->gdp_layers[g]];
        [enc setBytes:scfg length:sizeof(scfg) atIndex:0];
        [enc setBuffer:c->b_spec_S offset:((size_t)g * NC_MAX_SPEC_SLOTS + (size_t)slot) * s_cnt * sizeof(float) atIndex:1];
        [enc setBuffer:ly->gdp_S offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(s_cnt4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
        [enc setBuffer:c->b_spec_conv offset:((size_t)g * NC_MAX_SPEC_SLOTS + (size_t)slot) * c_cnt * sizeof(float) atIndex:1];
        [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(c_cnt4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    nc_barrier(c, enc);
}

static void nc_encode_mqa_kv_compact(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                     uint32_t pos0, const int *win_path, uint32_t n_acc)
{
    if (n_acc <= 1u) return;
    int contiguous = 1;
    for (uint32_t j = 0; j < n_acc; j++) {
        if (win_path[j] != (int)j) { contiguous = 0; break; }
    }
    if (contiguous) return;
    uint32_t cfg[12];
    memset(cfg, 0, sizeof(cfg));
    cfg[0] = pos0;
    cfg[1] = n_acc;
    for (uint32_t j = 0; j < n_acc && j < NC_MAX_TREE_T; j++) cfg[2 + j] = (uint32_t)win_path[j];
    for (int m = 0; m < c->n_mqa; m++) {
        nc_layer_t *ly = &c->layers[c->mqa_layers[m]];
        if (ly->kv_mode != NC_KV_FP16) {
            [enc setComputePipelineState:c->p_mqa_qkv_compact];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:ly->k_cache offset:0 atIndex:1];
            [enc setBuffer:ly->k_scale offset:0 atIndex:2];
            [enc setBuffer:ly->v_cache offset:0 atIndex:3];
            [enc setBuffer:ly->v_scale offset:0 atIndex:4];
        } else {
            [enc setComputePipelineState:c->p_mqa_kv_compact_v4];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:ly->k_cache offset:0 atIndex:1];
            [enc setBuffer:ly->v_cache offset:0 atIndex:2];
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    nc_barrier(c, enc);
}

static void nc_encode_final_h(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, uint32_t T, int all_tokens)
{
    uint32_t nt = all_tokens ? T : 1u;
    uint64_t s_off = all_tokens ? 0ULL : ((uint64_t)(T - 1) * 3 * NC_DIM * sizeof(float));
    uint32_t rcfg[4] = { NC_DIM, nt, 0, 0 };
    [enc setComputePipelineState:c->p_wide_read_norm];
    [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
    [enc setBuffer:c->b_streams offset:s_off atIndex:1];
    [enc setBuffer:c->final_r_logit.buf offset:c->final_r_logit.off atIndex:2];
    [enc setBuffer:c->final_norm.buf offset:c->final_norm.off atIndex:3];
    [enc setBuffer:c->b_h_final offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);
}

static void nc_encode_lm_head_custom(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                     const nc_lin_t *lm, id<MTLBuffer> h_buf, uint64_t h_off,
                                     uint32_t T_lm, id<MTLBuffer> out_buf, uint64_t out_off,
                                     float sample_delta)
{
    nc_enc_linear(c, enc, lm, h_buf, h_off, c->b_logits, 0, T_lm, 0);
    nc_barrier(c, enc);

    uint32_t a1cfg[4] = { NC_VOCAB, 0, 0, 0 };
    [enc setComputePipelineState:c->p_argmax1];
    [enc setBytes:a1cfg length:sizeof(a1cfg) atIndex:0];
    [enc setBuffer:c->b_logits offset:0 atIndex:1];
    [enc setBuffer:c->b_part_v offset:0 atIndex:2];
    [enc setBuffer:c->b_part_i offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(256, T_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    uint32_t a2cfg[4] = { 256, sample_delta > 0.0f ? 1u : 0u, 0, 0 };
    [enc setComputePipelineState:c->p_argmax2];
    [enc setBytes:a2cfg length:sizeof(a2cfg) atIndex:0];
    [enc setBuffer:c->b_part_v offset:0 atIndex:1];
    [enc setBuffer:c->b_part_i offset:0 atIndex:2];
    [enc setBuffer:out_buf offset:out_off atIndex:3];
    [enc setBuffer:c->b_argmax_max offset:0 atIndex:4];
    [enc setBuffer:c->b_cand_cnt offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, T_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    if (sample_delta > 0.0f) {
        uint32_t fcfg_u[4] = { NC_VOCAB, 1024u, 0, 0 };
        float fcfg_f[4] = { sample_delta, 0.0f, 0.0f, 0.0f };
        [enc setComputePipelineState:c->p_sample_filter];
        [enc setBytes:fcfg_u length:sizeof(fcfg_u) atIndex:0];
        [enc setBytes:fcfg_f length:sizeof(fcfg_f) atIndex:1];
        [enc setBuffer:c->b_logits offset:0 atIndex:2];
        [enc setBuffer:c->b_argmax_max offset:0 atIndex:3];
        [enc setBuffer:c->b_cand_cnt offset:0 atIndex:4];
        [enc setBuffer:c->b_cand_v offset:0 atIndex:5];
        [enc setBuffer:c->b_cand_i offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(256, T_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);
    }
}

static void nc_encode_lm_head_to(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> h_buf, uint64_t h_off, uint32_t T_lm,
                                 id<MTLBuffer> out_buf, uint64_t out_off, float sample_delta)
{
    nc_encode_lm_head_custom(c, enc, &c->lm_head, h_buf, h_off, T_lm, out_buf, out_off, sample_delta);
}

static void nc_encode_lm_head_buf(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> h_buf, uint64_t h_off, uint32_t T_lm)
{
    nc_encode_lm_head_to(c, enc, h_buf, h_off, T_lm, c->b_argmax_out, 0, 0.0f);
}

static void nc_encode_lm_head(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, uint32_t T)
{
    nc_encode_final_h(c, enc, T, 0);
    nc_encode_lm_head_to(c, enc, c->b_h_final, 0, 1, c->b_argmax_out, 0, 0.0f);
}

static void nc_encode_draft_lm_head_topk(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                         id<MTLBuffer> h_buf, uint64_t h_off,
                                         uint32_t T_lm, uint32_t k_out)
{
    uint32_t N_tot = NC_VOCAB;
    if (c->draft_use_full) {
        const nc_lin_t *lm = (c->lm_head_draft.N == NC_VOCAB) ? &c->lm_head_draft : &c->lm_head;
        nc_enc_linear(c, enc, lm, h_buf, h_off, c->b_logits, 0, T_lm, 0);
        N_tot = NC_VOCAB;
    } else if (c->lm_head_draft.qmode == NC_Q_Q4S && c->b_draft_extra_qs) {
        uint32_t nb = c->draft_vocab_base;
        uint32_t ne = c->draft_n_extra;
        N_tot = nb + ne;
        uint32_t cfg[4] = { c->lm_head_draft.K, nb, T_lm, ne };
        if (T_lm == 1u) {
            [enc setComputePipelineState:c->p_matvec_q4s_short_4r];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->lm_head_draft.buf offset:c->lm_head_draft.off atIndex:1];
            [enc setBuffer:c->lm_head_draft.buf offset:c->lm_head_draft.sc_off atIndex:2];
            [enc setBuffer:c->b_draft_extra_qs offset:0 atIndex:3];
            [enc setBuffer:c->b_draft_extra_sb offset:0 atIndex:4];
            [enc setBuffer:h_buf offset:h_off atIndex:5];
            [enc setBuffer:c->b_logits offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N_tot + 15u) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:c->p_matvec_q4s_short_multi];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->lm_head_draft.buf offset:c->lm_head_draft.off atIndex:1];
            [enc setBuffer:c->lm_head_draft.buf offset:c->lm_head_draft.sc_off atIndex:2];
            [enc setBuffer:c->b_draft_extra_qs offset:0 atIndex:3];
            [enc setBuffer:c->b_draft_extra_sb offset:0 atIndex:4];
            [enc setBuffer:h_buf offset:h_off atIndex:5];
            [enc setBuffer:c->b_logits offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((N_tot + 15u) / 16u, (T_lm + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else if (c->lm_head.qmode == NC_Q_Q8 && (c->lm_head.K % 64 == 0)) {
        N_tot = c->draft_vocab_base + c->draft_n_extra;
        uint32_t cfg[4] = { c->lm_head.K, N_tot, T_lm, 0 };
        if (T_lm == 1u) {
            [enc setComputePipelineState:c->p_matvec_q8_idx_1r];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->lm_head.buf offset:c->lm_head.off atIndex:1];
            [enc setBuffer:c->lm_head.buf offset:c->lm_head.sc_off atIndex:2];
            [enc setBuffer:h_buf offset:h_off atIndex:3];
            [enc setBuffer:c->b_logits offset:0 atIndex:4];
            [enc setBuffer:c->b_draft_idx offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N_tot + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:c->p_matvec_q8_regmma_idx];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:c->lm_head.buf offset:c->lm_head.off atIndex:1];
            [enc setBuffer:c->lm_head.buf offset:c->lm_head.sc_off atIndex:2];
            [enc setBuffer:h_buf offset:h_off atIndex:3];
            [enc setBuffer:c->b_logits offset:0 atIndex:4];
            [enc setBuffer:c->b_draft_idx offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N_tot + 15u) / 16u, (T_lm + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        nc_enc_linear(c, enc, &c->lm_head, h_buf, h_off, c->b_logits, 0, T_lm, 0);
        N_tot = NC_VOCAB;
    }
    nc_barrier(c, enc);

    uint32_t k_stage1 = (k_out <= 4u) ? 4u : 8u;
    uint32_t t1cfg[4] = { N_tot, k_stage1, 0, 0 };
    [enc setComputePipelineState:c->p_topk1];
    [enc setBytes:t1cfg length:sizeof(t1cfg) atIndex:0];
    [enc setBuffer:c->b_logits offset:0 atIndex:1];
    [enc setBuffer:c->b_part_v offset:0 atIndex:2];
    [enc setBuffer:c->b_part_i offset:0 atIndex:3];
    [enc setBuffer:c->b_cand_v offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(256, T_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    uint32_t t2cfg[4] = { k_stage1, k_out, 0, 0 };
    [enc setComputePipelineState:c->p_topk2];
    [enc setBytes:t2cfg length:sizeof(t2cfg) atIndex:0];
    [enc setBuffer:c->b_part_v offset:0 atIndex:1];
    [enc setBuffer:c->b_part_i offset:0 atIndex:2];
    [enc setBuffer:c->b_topk_vals offset:0 atIndex:3];
    [enc setBuffer:c->b_topk_toks offset:0 atIndex:4];
    [enc setBuffer:c->b_argmax_out offset:0 atIndex:5];
    [enc setBuffer:c->b_cand_v offset:0 atIndex:6];
    [enc setBuffer:c->b_argmax_max offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, T_lm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);
}

static void nc_encode_full_model_cpu_ex(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                        uint32_t T, uint32_t pos0, int save_spec,
                                        int compute_logits, int save_all_h, float sample_delta,
                                        const int *tree_parents, const int *tree_tmeta,
                                        const uint32_t *tree_masks, id<MTLBuffer> tree_meta_buf)
{
    int need_final_h = (compute_logits || save_all_h);
    int first = 1;
    for (int li = 0; li < NC_NLAYERS; li++) {
        if (NC_PATTERN[li] == 'E') continue;
        int skip_read = !first;
        first = 0;
        int nli = c->next_active[li];
        int fh = (nli < 0 && need_final_h) ? 1 : 0;
        nc_encode_layer_fused_ex(c, enc, li, T, pos0, save_spec, skip_read, nli, fh,
                                 tree_parents, tree_tmeta, tree_masks, tree_meta_buf);
    }
    if (compute_logits) {
        if (save_all_h && save_spec) {
            nc_encode_lm_head_to(c, enc, c->b_h_final, 0, T, c->b_argmax_out, 0, sample_delta);
        } else {
            nc_encode_lm_head_to(c, enc, c->b_h_final, (size_t)(T - 1) * NC_DIM * sizeof(float),
                                 1, c->b_argmax_out, 0, sample_delta);
        }
    }
}

static void nc_encode_full_model_cpu(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                     uint32_t T, uint32_t pos0, int save_spec,
                                     int compute_logits, int save_all_h, float sample_delta)
{
    nc_encode_full_model_cpu_ex(c, enc, T, pos0, save_spec, compute_logits, save_all_h, sample_delta, NULL, NULL, NULL, nil);
}

static void nc_encode_mtp_kv_last_cpu(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                      uint32_t T, uint32_t pos0,
                                      id<MTLBuffer> h_in, uint64_t h_in_off,
                                      id<MTLBuffer> h_out, uint64_t h_out_off,
                                      int compute_logits, uint32_t k_out)
{
    nc_layer_t *ml = &c->mtp_layer;
    uint32_t dcfg[4] = { NC_DIM, T, 0, 0 };
    [enc setComputePipelineState:c->p_mtp_prep_batch];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_emb offset:0 atIndex:1];
    [enc setBuffer:h_in offset:h_in_off atIndex:2];
    [enc setBuffer:c->mtp_norm_e.buf offset:c->mtp_norm_e.off atIndex:3];
    [enc setBuffer:c->mtp_norm_h.buf offset:c->mtp_norm_h.off atIndex:4];
    [enc setBuffer:c->b_mtp_cat offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &c->mtp_linear, c->b_mtp_cat, 0, c->b_mtp_res, 0, T, 0);
    nc_barrier(c, enc);

    if (T == 1u && compute_logits) {
        [enc setComputePipelineState:c->p_rms_norm_dual];
        [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
        [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
        [enc setBuffer:ml->attn_norm.buf offset:ml->attn_norm.off atIndex:2];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:3];
        [enc setBuffer:ml->sc_norm.buf offset:ml->sc_norm.off atIndex:4];
        [enc setBuffer:c->b_norm_b offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ml->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, 1, 0);
        nc_enc_linear(c, enc, &ml->gate, c->b_norm_b, 0, c->b_router_logits, 0, 1, 0);
        nc_enc_linear(c, enc, &ml->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, 1, 0);
        nc_barrier(c, enc);

        nc_encode_mqa_kv(c, enc, ml, 1, pos0);
        nc_enc_router_step(c, enc, ml, 1);
        nc_barrier(c, enc);

        nc_encode_mqa_attn_only(c, enc, ml, 1, pos0);
        nc_enc_moe_w1_step(c, enc, ml, 1);
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ml->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, 1, 0);
        nc_enc_moe_w2_step(c, enc, ml, 1);
        nc_barrier(c, enc);

        [enc setComputePipelineState:c->p_add_rms_norm];
        [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
        [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:ml->ffn_norm.buf offset:ml->ffn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_enc_moe_red10_step(c, enc, ml, 1);
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ml->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, 1, 1);
        nc_enc_linear(c, enc, &ml->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, 1, 0);
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ml->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, 1, 0);
        nc_barrier(c, enc);

        [enc setComputePipelineState:c->p_add2_rms_norm];
        [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
        [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d3 offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
        [enc setBuffer:c->mtp_norm.buf offset:c->mtp_norm.off atIndex:4];
        [enc setBuffer:h_out offset:h_out_off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);

        nc_encode_draft_lm_head_topk(c, enc, h_out, h_out_off, 1, k_out);
        return;
    }

    [enc setComputePipelineState:c->p_rms_norm];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:ml->attn_norm.buf offset:ml->attn_norm.off atIndex:2];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &c->mtp_wkv, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
    nc_barrier(c, enc);

    uint32_t kcfg[4] = { T, pos0, 0, 0 };
    if (ml->kv_mode != NC_KV_FP16) {
        [enc setComputePipelineState:c->p_mqa_qkv_only];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ml->k_cache offset:0 atIndex:2];
        [enc setBuffer:ml->k_scale offset:0 atIndex:3];
        [enc setBuffer:ml->v_cache offset:0 atIndex:4];
        [enc setBuffer:ml->v_scale offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    } else {
        [enc setComputePipelineState:c->p_mqa_kv_only_v4];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ml->k_cache offset:0 atIndex:2];
        [enc setBuffer:ml->v_cache offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(64, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    nc_barrier(c, enc);

    if (!compute_logits) return;

    uint64_t last_off = (uint64_t)(T - 1u) * NC_DIM * sizeof(float);
    uint32_t last_pos = pos0 + T - 1u;
    uint32_t dcfg1[4] = { NC_DIM, 1, 0, 0 };

    [enc setComputePipelineState:c->p_rms_norm];
    [enc setBytes:dcfg1 length:sizeof(dcfg1) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:last_off atIndex:1];
    [enc setBuffer:ml->sc_norm.buf offset:ml->sc_norm.off atIndex:2];
    [enc setBuffer:c->b_norm_b offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &c->mtp_wq, c->b_norm_a, last_off, c->b_qkv_gate, 0, 1, 0);
    nc_enc_linear(c, enc, &ml->gate, c->b_norm_b, 0, c->b_router_logits, 0, 1, 0);
    nc_enc_linear(c, enc, &ml->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, 1, 0);
    nc_barrier(c, enc);

    nc_encode_mqa_attn_only(c, enc, ml, 1, last_pos);
    nc_enc_router_step(c, enc, ml, 1);
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, 1, 0);
    nc_enc_moe_w1_step(c, enc, ml, 1);
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_add_rms_norm];
    [enc setBytes:dcfg1 length:sizeof(dcfg1) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:last_off atIndex:1];
    [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
    [enc setBuffer:ml->ffn_norm.buf offset:ml->ffn_norm.off atIndex:3];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_enc_moe_w2_step(c, enc, ml, 1);
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, 1, 1);
    nc_enc_moe_red10_step(c, enc, ml, 1);
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, 1, 0);
    nc_enc_linear(c, enc, &ml->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, 1, 0);
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_add2_rms_norm];
    [enc setBytes:dcfg1 length:sizeof(dcfg1) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:last_off atIndex:1];
    [enc setBuffer:c->b_tmp_d3 offset:0 atIndex:2];
    [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
    [enc setBuffer:c->mtp_norm.buf offset:c->mtp_norm.off atIndex:4];
    [enc setBuffer:h_out offset:h_out_off atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_encode_draft_lm_head_topk(c, enc, h_out, h_out_off, 1, k_out);
}

static void nc_encode_mtp_tree_batch(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                     uint32_t B, uint32_t pos_prefix, uint32_t kv_off,
                                     const uint32_t *kv_masks,
                                     id<MTLBuffer> h_in, uint64_t h_in_off,
                                     id<MTLBuffer> h_out, uint64_t h_out_off,
                                     uint32_t k_out)
{
    nc_layer_t *ml = &c->mtp_layer;
    uint32_t dcfg[4] = { NC_DIM, B, 0, 0 };
    [enc setComputePipelineState:c->p_mtp_prep_batch];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_emb offset:0 atIndex:1];
    [enc setBuffer:h_in offset:h_in_off atIndex:2];
    [enc setBuffer:c->mtp_norm_e.buf offset:c->mtp_norm_e.off atIndex:3];
    [enc setBuffer:c->mtp_norm_h.buf offset:c->mtp_norm_h.off atIndex:4];
    [enc setBuffer:c->b_mtp_cat offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &c->mtp_linear, c->b_mtp_cat, 0, c->b_mtp_res, 0, B, 0);
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_rms_norm_dual];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:ml->attn_norm.buf offset:ml->attn_norm.off atIndex:2];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:3];
    [enc setBuffer:ml->sc_norm.buf offset:ml->sc_norm.off atIndex:4];
    [enc setBuffer:c->b_norm_b offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, B, 0);
    nc_enc_linear(c, enc, &ml->gate, c->b_norm_b, 0, c->b_router_logits, 0, B, 0);
    nc_enc_linear(c, enc, &ml->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, B, 0);
    nc_barrier(c, enc);

    nc_encode_mqa_kv(c, enc, ml, B, pos_prefix + kv_off);
    nc_enc_router_step(c, enc, ml, B);
    nc_barrier(c, enc);

    nc_encode_mqa_attn_tree_only_ex(c, enc, ml, B, pos_prefix, kv_off + B, kv_masks, nil, 0);
    nc_enc_moe_w1_step(c, enc, ml, B);
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, B, 0);
    nc_enc_moe_w2_step(c, enc, ml, B);
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_add_rms_norm];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
    [enc setBuffer:ml->ffn_norm.buf offset:ml->ffn_norm.off atIndex:3];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_enc_moe_red10_step(c, enc, ml, B);
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, B, 1);
    nc_enc_linear(c, enc, &ml->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, B, 0);
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, B, 0);
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_add2_rms_norm];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:c->b_tmp_d3 offset:0 atIndex:2];
    [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
    [enc setBuffer:c->mtp_norm.buf offset:c->mtp_norm.off atIndex:4];
    [enc setBuffer:h_out offset:h_out_off atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_encode_draft_lm_head_topk(c, enc, h_out, h_out_off, B, k_out);
}

static void nc_encode_mtp_layer_cpu(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc,
                                    uint32_t T, uint32_t pos0,
                                    id<MTLBuffer> h_in, uint64_t h_in_off,
                                    id<MTLBuffer> h_out, uint64_t h_out_off,
                                    int compute_logits,
                                    id<MTLBuffer> argmax_dst, uint64_t argmax_off)
{
    nc_layer_t *ml = &c->mtp_layer;
    uint32_t dcfg[4] = { NC_DIM, T, 0, 0 };
    [enc setComputePipelineState:c->p_mtp_prep_batch];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_emb offset:0 atIndex:1];
    [enc setBuffer:h_in offset:h_in_off atIndex:2];
    [enc setBuffer:c->mtp_norm_e.buf offset:c->mtp_norm_e.off atIndex:3];
    [enc setBuffer:c->mtp_norm_h.buf offset:c->mtp_norm_h.off atIndex:4];
    [enc setBuffer:c->b_mtp_cat offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &c->mtp_linear, c->b_mtp_cat, 0, c->b_mtp_res, 0, T, 0);
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_rms_norm_dual];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:ml->attn_norm.buf offset:ml->attn_norm.off atIndex:2];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:3];
    [enc setBuffer:ml->sc_norm.buf offset:ml->sc_norm.off atIndex:4];
    [enc setBuffer:c->b_norm_b offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
    nc_enc_linear(c, enc, &ml->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0);
    nc_enc_linear(c, enc, &ml->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0);
    nc_barrier(c, enc);

    nc_encode_mqa_kv(c, enc, ml, T, pos0);
    nc_enc_router_step(c, enc, ml, T);
    nc_barrier(c, enc);

    nc_encode_mqa_attn_only(c, enc, ml, T, pos0);
    if (T <= 8) {
        nc_enc_moe_w1_step(c, enc, ml, T);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_group_small_step(c, enc, T);
    } else {
        nc_enc_moe_sort_step(c, enc, T);
    }
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, T, 0);
    if (T <= 8) {
        nc_enc_moe_w2_step(c, enc, ml, T);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_w1_step(c, enc, ml, T);
    } else {
        nc_enc_moe_gather_step(c, enc, T);
    }
    nc_barrier(c, enc);

    [enc setComputePipelineState:c->p_add_rms_norm];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
    [enc setBuffer:ml->ffn_norm.buf offset:ml->ffn_norm.off atIndex:3];
    [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (T <= 8) {
        nc_enc_moe_red10_step(c, enc, ml, T);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_w2_step(c, enc, ml, T);
    } else {
        nc_enc_moe_w1_step(c, enc, ml, T);
    }
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
    if (T <= 8) {
        nc_enc_linear(c, enc, &ml->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_red10_step(c, enc, ml, T);
    } else {
        nc_enc_moe_w2_step(c, enc, ml, T);
    }
    nc_barrier(c, enc);

    nc_enc_linear(c, enc, &ml->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
    if (T > 8 && T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_linear(c, enc, &ml->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
    } else if (T > NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_red10_step(c, enc, ml, T);
    }
    nc_barrier(c, enc);

    if (T > NC_MOE_SMALL_MAX_T) {
        nc_enc_linear(c, enc, &ml->lat_up, c->b_lat_norm, 0, c->b_tmp_d3, 0, T, 0);
        nc_barrier(c, enc);
    }

    [enc setComputePipelineState:c->p_add2_rms_norm];
    [enc setBytes:dcfg length:sizeof(dcfg) atIndex:0];
    [enc setBuffer:c->b_mtp_res offset:0 atIndex:1];
    [enc setBuffer:c->b_tmp_d3 offset:0 atIndex:2];
    [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
    [enc setBuffer:c->mtp_norm.buf offset:c->mtp_norm.off atIndex:4];
    [enc setBuffer:h_out offset:h_out_off atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    nc_barrier(c, enc);

    if (compute_logits) {
        nc_encode_lm_head_custom(c, enc, &c->lm_head_draft,
                                 h_out, h_out_off + (size_t)(T - 1) * NC_DIM * sizeof(float),
                                 1, argmax_dst, argmax_off, 0.0f);
    }
}

static int32_t nc_mtp_step(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                           id<MTLBuffer> h_buf, uint64_t h_off, int compute_logits,
                           int gdp_rollback_slot, double *out_gpu_sec)
{
    nc_fill_mtp_emb_cpu(c, ids, T);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        if (c->gdn_mode == 0 && gdp_rollback_slot >= 0) nc_encode_gdp_rollback(c, enc, gdp_rollback_slot);
        else if (c->gdn_mode > 0 && gdp_rollback_slot == -2) nc_encode_gdp_commit(c, enc);
        nc_encode_mtp_layer_cpu(c, enc, T, pos0, h_buf, h_off,
                                c->b_mtp_h, 0, compute_logits, c->b_argmax_out, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR mtp: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    if (!compute_logits) return -1;
    return *(const int32_t *)c->b_argmax_out.contents;
}

static void nc_forward_verify_ex(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                                 float sample_delta, int32_t *out_preds, double *out_gpu_sec)
{
    if (c->gdn_mode > 0 && T > 1u && T <= 16u) nc_ensure_gdp_replay(c, T);
    nc_fill_embed_cpu(c, ids, T);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        nc_encode_full_model_cpu(c, enc, T, pos0, 1, 1, 1, sample_delta);
        [enc endEncoding];
        [cb commit];
        nc_gdp_on_model_commit(c, T, 1);
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR verify: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    memcpy(out_preds, c->b_argmax_out.contents, (size_t)T * sizeof(int32_t));
}

static void nc_forward_verify(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                              int32_t *out_preds, double *out_gpu_sec)
{
    nc_forward_verify_ex(c, ids, T, pos0, 0.0f, out_preds, out_gpu_sec);
}

static void nc_submit_cb_wait(nc_ctx_t *c, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc,
                              __strong id<MTLCommandBuffer> *prev_cb, double *out_gpu_sec)
{
    volatile _Atomic uint32_t *sent = (volatile _Atomic uint32_t *)c->b_sentinel.contents;
    if (c->use_spin && prev_cb) {
        uint32_t seq = ++c->sent_seq;
        nc_encode_sentinel(c, enc, 0, seq);
        [enc endEncoding];
        [cb commit];
        nc_spin_wait_cb(cb, &sent[0], seq);
        nc_collect_gpu_time(*prev_cb, out_gpu_sec);
        *prev_cb = cb;
    } else {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        nc_collect_gpu_time(cb, out_gpu_sec);
    }
}

static id<MTLCommandBuffer> nc_mtp_step_root_launch(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                                                    id<MTLBuffer> h_buf, uint64_t h_off, int compute_logits,
                                                    uint32_t k_out, int gdp_rollback_slot,
                                                    int compact_mqa, const int *win_path,
                                                    uint32_t *out_seq)
{
    nc_fill_mtp_emb_cpu(c, ids, T);
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
    if (c->gdn_mode == 0 && gdp_rollback_slot >= 0) nc_encode_gdp_rollback(c, enc, gdp_rollback_slot);
    else if (c->gdn_mode > 0 && gdp_rollback_slot == -2) nc_encode_gdp_commit(c, enc);
    if (compact_mqa && win_path) nc_encode_mqa_kv_compact(c, enc, pos0, win_path, T);
    nc_encode_mtp_kv_last_cpu(c, enc, T, pos0, h_buf, h_off, c->b_mtp_h_tree, 0, compute_logits, k_out);
    uint32_t seq = 0;
    if (c->use_spin && out_seq) {
        seq = ++c->sent_seq;
        nc_encode_sentinel(c, enc, 0, seq);
    }
    [enc endEncoding];
    [cb commit];
    if (out_seq) *out_seq = seq;
    return cb;
}

static void nc_mtp_step_root_wait(nc_ctx_t *c, id<MTLCommandBuffer> cb, uint32_t seq,
                                  __strong id<MTLCommandBuffer> *prev_cb, double *out_gpu_sec)
{
    volatile _Atomic uint32_t *sent = (volatile _Atomic uint32_t *)c->b_sentinel.contents;
    if (c->use_spin && prev_cb && seq != 0) {
        nc_spin_wait_cb(cb, &sent[0], seq);
        nc_collect_gpu_time(*prev_cb, out_gpu_sec);
        *prev_cb = cb;
    } else {
        [cb waitUntilCompleted];
        nc_collect_gpu_time(cb, out_gpu_sec);
    }
}

static void nc_mtp_step_root(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                             id<MTLBuffer> h_buf, uint64_t h_off, int compute_logits,
                             uint32_t k_out, int gdp_rollback_slot,
                             int compact_mqa, const int *win_path,
                             __strong id<MTLCommandBuffer> *prev_cb, double *out_gpu_sec)
{
    @autoreleasepool {
        uint32_t seq = 0;
        id<MTLCommandBuffer> cb = nc_mtp_step_root_launch(c, ids, T, pos0, h_buf, h_off, compute_logits,
                                                          k_out, gdp_rollback_slot, compact_mqa, win_path,
                                                          (c->use_spin && prev_cb) ? &seq : NULL);
        nc_mtp_step_root_wait(c, cb, seq, prev_cb, out_gpu_sec);
    }
}

static id<MTLCommandBuffer> nc_mtp_draft_batch_launch(nc_ctx_t *c, uint32_t B, uint32_t pos_prefix,
                                                      uint32_t kv_off, uint32_t h_dst_slot,
                                                      const int32_t *toks, const uint32_t *h_src_slots,
                                                      const uint32_t *kv_masks, uint32_t k_out,
                                                      uint32_t *out_seq)
{
    nc_fill_mtp_emb_cpu(c, toks, B);
    const float *ht = (const float *)c->b_mtp_h_tree.contents;
    float *hd = (float *)c->b_mtp_h.contents;
    for (uint32_t j = 0; j < B; j++) {
        memcpy(hd + (size_t)j * NC_DIM, ht + (size_t)h_src_slots[j] * NC_DIM, NC_DIM * sizeof(float));
    }
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
    nc_encode_mtp_tree_batch(c, enc, B, pos_prefix, kv_off, kv_masks,
                             c->b_mtp_h, 0,
                             c->b_mtp_h_tree, (uint64_t)h_dst_slot * NC_DIM * sizeof(float),
                             k_out);
    uint32_t seq = 0;
    if (c->use_spin && out_seq) {
        seq = ++c->sent_seq;
        nc_encode_sentinel(c, enc, 0, seq);
    }
    [enc endEncoding];
    [cb commit];
    if (out_seq) *out_seq = seq;
    return cb;
}

static id<MTLCommandBuffer> nc_build_model_cb(nc_ctx_t *c, uint32_t T, uint32_t pos0,
                                              int save_spec, int compute_logits, int save_all_h,
                                              int rollback_slot, uint32_t sent_target,
                                              float sample_delta) NS_RETURNS_RETAINED
{
    id<MTLCommandBuffer> cb = nil;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        if (c->gdn_mode == 0 && rollback_slot >= 0) nc_encode_gdp_rollback(c, enc, rollback_slot);
        else if (c->gdn_mode > 0 && rollback_slot == -2) nc_encode_gdp_commit(c, enc);
        nc_encode_full_model_cpu(c, enc, T, pos0, save_spec, compute_logits, save_all_h, sample_delta);
        if (sent_target > 0) nc_encode_sentinel(c, enc, 0, sent_target);
        [enc endEncoding];
    }
    return cb;
}

static id<MTLCommandBuffer> nc_preencode_verify_cb(nc_ctx_t *c, uint32_t T, uint32_t pos0,
                                                   int use_tree_meta, float sample_delta,
                                                   uint32_t *out_seq)
{
    if (c->gdn_mode > 0 && T > 1u && T <= 16u) nc_ensure_gdp_replay(c, T);
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
    nc_encode_full_model_cpu_ex(c, enc, T, pos0, 1, 1, 1, sample_delta,
                                NULL, NULL, NULL, use_tree_meta ? c->b_tree_meta : nil);
    uint32_t seq = 0;
    if (c->use_spin && out_seq) {
        seq = ++c->ver_sent_seq;
        nc_encode_sentinel(c, enc, 1, seq);
    }
    [enc endEncoding];
    if (out_seq) *out_seq = seq;
    return cb;
}

static void nc_mtp_finalize_state(nc_ctx_t *c, uint32_t pos0, int T_prev, int is_tree,
                                  const int *win_path, const int32_t *v_ids_win, uint32_t m_acc,
                                  __strong id<MTLCommandBuffer> *prev_cb, double *out_gpu_sec)
{
    int win_node = win_path[m_acc - 1u];
    int need_gdp_commit = (c->gdn_mode > 0 && c->gdp_commit_n > 0u);
    int rb_slot = (c->gdn_mode == 0 && win_node < T_prev - 1) ? win_node : -1;
    int need_cmp = 0;
    if (is_tree && m_acc > 1u) {
        for (uint32_t j = 0; j < m_acc; j++) {
            if (win_path[j] != (int)j) { need_cmp = 1; break; }
        }
    }
    int need_mtp = (m_acc > 1u);
    if (rb_slot < 0 && !need_gdp_commit && !need_cmp && !need_mtp) return;
    if (need_mtp) {
        nc_fill_mtp_emb_cpu(c, v_ids_win + 1, m_acc - 1u);
        const float *hf = (const float *)c->b_h_final.contents;
        float *hd = (float *)c->b_mtp_h.contents;
        for (uint32_t j = 0; j < m_acc - 1u; j++) {
            memcpy(hd + (size_t)j * NC_DIM, hf + (size_t)win_path[j] * NC_DIM, NC_DIM * sizeof(float));
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        if (rb_slot >= 0) nc_encode_gdp_rollback(c, enc, rb_slot);
        if (need_gdp_commit) nc_encode_gdp_commit(c, enc);
        if (need_cmp) nc_encode_mqa_kv_compact(c, enc, pos0, win_path, m_acc);
        if (need_mtp) {
            nc_encode_mtp_kv_last_cpu(c, enc, m_acc - 1u, pos0, c->b_mtp_h, 0, c->b_mtp_h_tree, 0, 0, 1u);
        }
        nc_submit_cb_wait(c, cb, enc, prev_cb, out_gpu_sec);
    }
}

static void nc_forward_verify_tree(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                                   int is_tree, const int *tree_parents, const int *tmeta,
                                   const uint32_t *tree_masks, float sample_delta,
                                   int32_t *out_preds,
                                   __strong id<MTLCommandBuffer> *pre_cbs, const uint32_t *pre_seqs,
                                   __strong id<MTLCommandBuffer> *prev_cb, double *out_gpu_sec)
{
    if (c->gdn_mode > 0 && T > 1u && T <= 16u) nc_ensure_gdp_replay(c, T);
    nc_fill_embed_cpu(c, ids, T);
    if (c->b_tree_meta && T <= NC_MAX_TREE_T) {
        memcpy(c->b_tree_meta.contents, tmeta, 24 * sizeof(int));
        memcpy((uint8_t *)c->b_tree_meta.contents + 128, tree_masks, (size_t)T * sizeof(uint32_t));
        if (c->gdn_mode > 0) {
            nc_fill_gdp_tcfg(T, tree_parents, (int32_t *)((uint8_t *)c->b_tree_meta.contents + 256));
        }
    }
    id<MTLCommandBuffer> hit_cb = (pre_cbs && T <= NC_MAX_SPEC_T) ? pre_cbs[T] : nil;
    uint32_t hit_seq = (hit_cb && pre_seqs) ? pre_seqs[T] : 0;
    if (pre_cbs) {
        for (int i = 0; i <= NC_MAX_SPEC_T; i++) pre_cbs[i] = nil;
    }
    volatile _Atomic uint32_t *sent = (volatile _Atomic uint32_t *)c->b_sentinel.contents;
    if (hit_cb) {
        [hit_cb commit];
        nc_gdp_on_model_commit(c, T, 1);
        if (c->use_spin && prev_cb && hit_seq != 0) {
            nc_spin_wait_cb(hit_cb, &sent[1], hit_seq);
            nc_collect_gpu_time(*prev_cb, out_gpu_sec);
            *prev_cb = hit_cb;
        } else {
            [hit_cb waitUntilCompleted];
            nc_collect_gpu_time(hit_cb, out_gpu_sec);
        }
    } else {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
            nc_encode_full_model_cpu_ex(c, enc, T, pos0, 1, 1, 1, sample_delta,
                                        is_tree ? tree_parents : NULL,
                                        is_tree ? tmeta : NULL,
                                        is_tree ? tree_masks : NULL,
                                        nil);
            if (c->use_spin && prev_cb) {
                uint32_t seq = ++c->ver_sent_seq;
                nc_encode_sentinel(c, enc, 1, seq);
                [enc endEncoding];
                [cb commit];
                nc_gdp_on_model_commit(c, T, 1);
                nc_spin_wait_cb(cb, &sent[1], seq);
                nc_collect_gpu_time(*prev_cb, out_gpu_sec);
                *prev_cb = cb;
            } else {
                [enc endEncoding];
                [cb commit];
                nc_gdp_on_model_commit(c, T, 1);
                [cb waitUntilCompleted];
                nc_collect_gpu_time(cb, out_gpu_sec);
            }
        }
    }
    memcpy(out_preds, c->b_argmax_out.contents, (size_t)T * sizeof(int32_t));
}

static int32_t nc_run_lm_head_only(nc_ctx_t *c, double *out_gpu_sec)
{
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        nc_encode_lm_head_buf(c, enc, c->b_h_final, 0, 1);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR lm_head: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    return *(const int32_t *)c->b_argmax_out.contents;
}

static void nc_run_gdp_rollback_only(nc_ctx_t *c, int rollback_slot, double *out_gpu_sec)
{
    if (rollback_slot < 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        nc_encode_gdp_rollback(c, enc, rollback_slot);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR gdp_rb: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
}

static int32_t nc_forward_chunk_ex(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                                   int compute_logits, int save_all_h, float sample_delta,
                                   double *out_gpu_sec)
{
    if (c->gdn_mode > 0 && c->gdp_commit_n > 0u && (T > 16u || c->debug || c->cb_splits > 1)) {
        nc_run_gdp_commit_only(c, out_gpu_sec);
    }
    if (c->debug) {
        nc_fill_embed_cpu(c, ids, T);
        for (int li = 0; li < NC_NLAYERS; li++) {
            if (NC_PATTERN[li] == 'E') continue;
            @autoreleasepool {
                id<MTLCommandBuffer> lcb = nil;
                id<MTLComputeCommandEncoder> lenc = nc_begin_enc(c, &lcb);
                nc_encode_layer(c, lenc, li, T, pos0, 0);
                [lenc endEncoding];
                [lcb commit];
                [lcb waitUntilCompleted];
                if (lcb.error) {
                    fprintf(stderr, "METAL ERROR layer %d (%c): %s\n", li, NC_PATTERN[li], lcb.error.localizedDescription.UTF8String);
                }
            }
            if (li == 0 || li == 1 || li == 5 || li == 7 || li == 70 || li == 71) {
                const float *s = (const float *)c->b_streams.contents + (size_t)(T - 1) * 3 * NC_DIM;
                double n2 = 0.0;
                for (int k = 0; k < 3 * NC_DIM; k++) n2 += (double)s[k] * s[k];
                fprintf(stderr, "After layer %2d (%c): streams[-1,0,:4]=[%.6f, %.6f, %.6f, %.6f] norm=%.4f\n",
                        li, NC_PATTERN[li], s[0], s[1], s[2], s[3], sqrt(n2));
            }
        }
        if (!compute_logits) return -1;
        @autoreleasepool {
            id<MTLCommandBuffer> fcb = nil;
            id<MTLComputeCommandEncoder> fenc = nc_begin_enc(c, &fcb);
            nc_encode_lm_head(c, fenc, T);
            [fenc endEncoding];
            [fcb commit];
            [fcb waitUntilCompleted];
        }
        const float *hf = (const float *)c->b_h_final.contents;
        double hn2 = 0.0;
        for (int k = 0; k < NC_DIM; k++) hn2 += (double)hf[k] * hf[k];
        fprintf(stderr, "h_final[-1,:4]=[%.6f, %.6f, %.6f, %.6f] norm=%.4f\n",
                hf[0], hf[1], hf[2], hf[3], sqrt(hn2));
        const float *lg = (const float *)c->b_logits.contents;
        int best_ids[10]; float best_v[10];
        for (int k = 0; k < 10; k++) { best_ids[k] = -1; best_v[k] = -1e30f; }
        for (int i = 0; i < NC_VOCAB; i++) {
            float v = lg[i];
            if (v > best_v[9]) {
                int p = 9;
                while (p > 0 && v > best_v[p - 1]) {
                    best_v[p] = best_v[p - 1];
                    best_ids[p] = best_ids[p - 1];
                    p--;
                }
                best_v[p] = v;
                best_ids[p] = i;
            }
        }
        fprintf(stderr, "Top-10 predictions:\n");
        for (int k = 0; k < 10; k++) {
            char buf[128];
            size_t bl = tekken_decode(&c->tk, best_ids[k], buf, sizeof(buf) - 1);
            buf[bl] = '\0';
            fprintf(stderr, "  id=%6d  logit=%7.3f  tok='%s'\n", best_ids[k], best_v[k], buf);
        }
        return *(const int32_t *)c->b_argmax_out.contents;
    }

    int splits = c->cb_splits;
    if (splits < 1) splits = 1;
    if (splits > 12) splits = 12;
    nc_fill_embed_cpu(c, ids, T);
    if (splits == 1) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
            nc_encode_full_model_cpu(c, enc, T, pos0, 0, compute_logits, save_all_h, sample_delta);
            [enc endEncoding];
            [cb commit];
            nc_gdp_on_model_commit(c, T, 0);
            [cb waitUntilCompleted];
            if (cb.error) fprintf(stderr, "METAL ERROR forward: %s\n", cb.error.localizedDescription.UTF8String);
            if (out_gpu_sec) {
                double dt = cb.GPUEndTime - cb.GPUStartTime;
                if (dt > 0.0) *out_gpu_sec += dt;
            }
        }
        if (!compute_logits) return -1;
        return *(const int32_t *)c->b_argmax_out.contents;
    }

    id<MTLCommandBuffer> cbs[12];
    int n_cbs = 0;
    int per = (NC_NLAYERS + splits - 1) / splits;
    uint64_t prev_ev = 0;
    for (int s = 0; s < splits; s++) {
        int l0 = s * per;
        int l1 = l0 + per;
        if (l0 >= NC_NLAYERS) break;
        if (l1 > NC_NLAYERS) l1 = NC_NLAYERS;
        id<MTLCommandBuffer> cb = [c->queue commandBufferWithUnretainedReferences];
        if (prev_ev > 0) [cb encodeWaitForEvent:c->ev value:prev_ev];
        id<MTLComputeCommandEncoder> enc = c->use_concurrent
            ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [cb computeCommandEncoder];
        for (int li = l0; li < l1; li++) nc_encode_layer(c, enc, li, T, pos0, 0);
        if (l1 == NC_NLAYERS) {
            if (save_all_h == 1) {
                nc_encode_final_h(c, enc, T, 1);
                if (compute_logits) {
                    nc_encode_lm_head_buf(c, enc, c->b_h_final, (size_t)(T - 1) * NC_DIM * sizeof(float), 1);
                }
            } else if (compute_logits) {
                nc_encode_lm_head(c, enc, T);
            } else if (save_all_h == 2) {
                nc_encode_final_h(c, enc, T, 0);
            }
        }
        [enc endEncoding];
        if (l1 < NC_NLAYERS) {
            prev_ev = ++c->ev_seq;
            [cb encodeSignalEvent:c->ev value:prev_ev];
        }
        [cb commit];
        cbs[n_cbs++] = cb;
    }
    for (int i = 0; i < n_cbs; i++) {
        [cbs[i] waitUntilCompleted];
        if (cbs[i].error) {
            fprintf(stderr, "METAL ERROR split %d: %s\n", i, cbs[i].error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cbs[i].GPUEndTime - cbs[i].GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    if (!compute_logits) return -1;
    return *(const int32_t *)c->b_argmax_out.contents;
}

static int32_t nc_forward_chunk(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                                int compute_logits, int save_all_h, double *out_gpu_sec)
{
    return nc_forward_chunk_ex(c, ids, T, pos0, compute_logits, save_all_h, 0.0f, out_gpu_sec);
}

static void nc_encode_moe_simple(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, const nc_layer_t *ly, uint32_t T)
{
    nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0);
    nc_enc_router_step(c, enc, ly, T);
    nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0);
    if (T == 1) {
        nc_enc_moe_w1_step(c, enc, ly, 1);
        nc_enc_moe_w2_step(c, enc, ly, 1);
    } else if (T <= NC_MOE_SMALL_MAX_T) {
        nc_enc_moe_group_small_step(c, enc, T);
        nc_enc_moe_w1_step(c, enc, ly, T);
        nc_enc_moe_w2_step(c, enc, ly, T);
    } else {
        nc_enc_moe_sort_step(c, enc, T);
        nc_enc_moe_gather_step(c, enc, T);
        nc_enc_moe_w1_step(c, enc, ly, T);
        nc_enc_moe_w2_step(c, enc, ly, T);
    }
    nc_enc_moe_red10_step(c, enc, ly, T);
    nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d, 0, T, 0);
    nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
    nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
}

static void nc_encode_layer_slot(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int li,
                                 uint32_t T, uint32_t pos0, uint32_t slot)
{
    nc_layer_t *ly = &c->layers[li];
    if (ly->kind == 'E') return;
    size_t conv_off = (size_t)slot * NC_GDP_QKV_C * 3 * sizeof(float);
    size_t s_off = (size_t)slot * NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float);
    size_t kv_off = (size_t)slot * c->max_ctx * NC_MQA_D * sizeof(uint16_t);

    if (ly->kind == '-') {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_norm];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:2];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        nc_enc_linear(c, enc, &ly->dense_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
        nc_enc_linear(c, enc, &ly->dense_w2, c->b_dense_hid, 0, c->b_tmp_d, 0, T, 0);

        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->ffn_w_logit.buf offset:ly->ffn_w_logit.off atIndex:4];
        [enc setBuffer:ly->ffn_ret_logit.buf offset:ly->ffn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (ly->has_moe) {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_dual];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
        [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc setBuffer:ly->sc_r_logit.buf offset:ly->sc_r_logit.off atIndex:5];
        [enc setBuffer:ly->sc_norm.buf offset:ly->sc_norm.off atIndex:6];
        [enc setBuffer:c->b_norm_b offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_norm];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
        [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (ly->kind == 'M') {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
        nc_enc_linear(c, enc, &ly->w_decay, c->b_norm_a, 0, c->b_db, 0, T, 0);

        uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_conv];
        [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->gdp_conv offset:conv_off atIndex:2];
        [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
        [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
        [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
        [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(NC_GDP_QKV_C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t rcfg[4] = { T, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_rec];
        [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
        [enc setBuffer:c->b_db offset:0 atIndex:2];
        [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
        [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
        [enc setBuffer:ly->gdp_S offset:s_off atIndex:5];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_V / 4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t ocfg[4] = { NC_GDP_TOTAL, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_onorm];
        [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
        [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
        [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
    } else {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);

        uint32_t kcfg[4] = { T, pos0, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_kv];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:kv_off atIndex:2];
        [enc setBuffer:ly->v_cache offset:kv_off atIndex:3];
        [enc dispatchThreads:MTLSizeMake(NC_MQA_D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t acfg[4] = { pos0, 0, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_attn];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:kv_off atIndex:2];
        [enc setBuffer:ly->v_cache offset:kv_off atIndex:3];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        nc_enc_linear(c, enc, &ly->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, T, 0);
    }

    if (ly->has_moe) {
        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write_read_norm];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        nc_encode_moe_simple(c, enc, ly, T);

        uint32_t wcfg2[4] = { NC_DIM, T, 1, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg2 length:sizeof(wcfg2) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
        [enc setBuffer:ly->ffn_w_logit.buf offset:ly->ffn_w_logit.off atIndex:4];
        [enc setBuffer:ly->ffn_ret_logit.buf offset:ly->ffn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void nc_encode_layer_batch(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int li,
                                  uint32_t B, const uint32_t *slot_ids, const uint32_t *positions)
{
    nc_layer_t *ly = &c->layers[li];
    if (ly->kind == 'E') return;

    if (ly->kind == '-') {
        uint32_t cfg[4] = { NC_DIM, B, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_norm];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:2];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->dense_w1, c->b_norm_a, 0, c->b_dense_hid, 0, B, 1);
        nc_barrier(c, enc);
        nc_enc_linear(c, enc, &ly->dense_w2, c->b_dense_hid, 0, c->b_tmp_d, 0, B, 0);
        nc_barrier(c, enc);

        uint32_t wcfg[4] = { NC_DIM, B, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->ffn_w_logit.buf offset:ly->ffn_w_logit.off atIndex:4];
        [enc setBuffer:ly->ffn_ret_logit.buf offset:ly->ffn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);
        return;
    }

    if (ly->has_moe) {
        uint32_t cfg[4] = { NC_DIM, B, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_dual];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
        [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc setBuffer:ly->sc_r_logit.buf offset:ly->sc_r_logit.off atIndex:5];
        [enc setBuffer:ly->sc_norm.buf offset:ly->sc_norm.off atIndex:6];
        [enc setBuffer:c->b_norm_b offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);
    } else {
        uint32_t cfg[4] = { NC_DIM, B, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_norm];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
        [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);
    }

    if (ly->kind == 'M') {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, B, 0);
        nc_enc_linear(c, enc, &ly->w_decay, c->b_norm_a, 0, c->b_db, 0, B, 0);
        if (ly->has_moe) {
            nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, B, 0);
            nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, B, 0);
        }
        nc_barrier(c, enc);

        uint32_t ccfg[4] = { B, NC_GDP_TOTAL, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_conv_rec_batch];
        [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:c->b_db offset:0 atIndex:2];
        [enc setBuffer:ly->gdp_conv offset:0 atIndex:3];
        [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:4];
        [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:5];
        [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:6];
        [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:7];
        [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:8];
        [enc setBuffer:ly->gdp_S offset:0 atIndex:9];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:10];
        [enc setBytes:slot_ids length:B * sizeof(uint32_t) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(4, NC_GDP_H, B) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (ly->has_moe) {
            nc_enc_router_step(c, enc, ly, B);
        }
        nc_barrier(c, enc);

        uint32_t ocfg[4] = { NC_GDP_TOTAL, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_onorm];
        [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
        [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
        [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (ly->has_moe) {
            nc_enc_moe_w1_step(c, enc, ly, B);
        }
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, B, 0);
        if (ly->has_moe) {
            nc_enc_moe_w2_step(c, enc, ly, B);
        }
        nc_barrier(c, enc);
        if (ly->has_moe) {
            nc_enc_moe_red10_step(c, enc, ly, B);
            nc_barrier(c, enc);
        }
    } else {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, B, 0);
        if (ly->has_moe) {
            nc_enc_linear(c, enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, B, 0);
            nc_enc_linear(c, enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, B, 0);
        }
        nc_barrier(c, enc);

        uint32_t kcfg[4] = { B, c->max_ctx, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_kv_batch];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBytes:slot_ids length:B * sizeof(uint32_t) atIndex:4];
        [enc setBytes:positions length:B * sizeof(uint32_t) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_MQA_D, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (ly->has_moe) {
            nc_enc_router_step(c, enc, ly, B);
        }
        nc_barrier(c, enc);

        uint32_t acfg[4] = { c->max_ctx, 0, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_attn_batch];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:4];
        [enc setBytes:slot_ids length:B * sizeof(uint32_t) atIndex:5];
        [enc setBytes:positions length:B * sizeof(uint32_t) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (ly->has_moe) {
            nc_enc_moe_w1_step(c, enc, ly, B);
        }
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, B, 0);
        if (ly->has_moe) {
            nc_enc_moe_w2_step(c, enc, ly, B);
        }
        nc_barrier(c, enc);
        if (ly->has_moe) {
            nc_enc_moe_red10_step(c, enc, ly, B);
            nc_barrier(c, enc);
        }
    }

    if (ly->has_moe) {
        uint32_t wcfg[4] = { NC_DIM, B, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write_read_norm];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);

        nc_enc_linear(c, enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d, 0, B, 0);
        nc_enc_linear(c, enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, B, 1);
        nc_barrier(c, enc);
        nc_enc_linear(c, enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, B, 0);
        nc_barrier(c, enc);

        uint32_t wcfg2[4] = { NC_DIM, B, 1, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg2 length:sizeof(wcfg2) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
        [enc setBuffer:ly->ffn_w_logit.buf offset:ly->ffn_w_logit.off atIndex:4];
        [enc setBuffer:ly->ffn_ret_logit.buf offset:ly->ffn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);
    } else {
        uint32_t wcfg[4] = { NC_DIM, B, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        nc_barrier(c, enc);
    }
}

static int32_t nc_forward_chunk_slot(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0,
                                     int compute_logits, uint32_t slot, double *out_gpu_sec)
{
    nc_fill_embed_cpu(c, ids, T);
    int splits = (T > 1) ? c->cb_splits : 1;
    if (splits < 1) splits = 1;
    if (splits > 12) splits = 12;
    id<MTLCommandBuffer> cbs[12];
    int n_cbs = 0;
    for (int sp = 0; sp < splits; sp++) {
        int l0 = (sp * NC_NLAYERS) / splits;
        int l1 = ((sp + 1) * NC_NLAYERS) / splits;
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int li = l0; li < l1; li++) nc_encode_layer_slot(c, enc, li, T, pos0, slot);
        if (sp == splits - 1 && compute_logits) {
            nc_encode_lm_head(c, enc, T);
        }
        [enc endEncoding];
        [cb commit];
        cbs[n_cbs++] = cb;
    }
    for (int i = 0; i < n_cbs; i++) {
        [cbs[i] waitUntilCompleted];
        if (cbs[i].error) {
            fprintf(stderr, "METAL ERROR slot split %d: %s\n", i, cbs[i].error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cbs[i].GPUEndTime - cbs[i].GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    if (!compute_logits) return -1;
    return *(const int32_t *)c->b_argmax_out.contents;
}

static void nc_forward_batch(nc_ctx_t *c, const int32_t *ids, const uint32_t *slot_ids,
                             const uint32_t *positions, uint32_t B, int32_t *out_preds,
                             double *out_gpu_sec)
{
    nc_fill_embed_cpu(c, ids, B);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nc_begin_enc(c, &cb);
        for (int li = 0; li < NC_NLAYERS; li++) {
            nc_encode_layer_batch(c, enc, li, B, slot_ids, positions);
        }
        nc_encode_final_h(c, enc, B, 1);
        nc_barrier(c, enc);
        nc_encode_lm_head_buf(c, enc, c->b_h_final, 0, B);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR batch: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    memcpy(out_preds, c->b_argmax_out.contents, (size_t)B * sizeof(int32_t));
}

static void nc_encode_layer_pf_batch(nc_ctx_t *c, id<MTLComputeCommandEncoder> enc, int li,
                                     uint32_t T, uint32_t B, const uint32_t *slot_ids,
                                     const uint32_t *offs, const uint32_t *lens)
{
    nc_layer_t *ly = &c->layers[li];
    if (ly->kind == 'E') return;

    if (ly->kind == '-') {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_norm];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:2];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        nc_enc_linear(c, enc, &ly->dense_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
        nc_enc_linear(c, enc, &ly->dense_w2, c->b_dense_hid, 0, c->b_tmp_d, 0, T, 0);

        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->ffn_w_logit.buf offset:ly->ffn_w_logit.off atIndex:4];
        [enc setBuffer:ly->ffn_ret_logit.buf offset:ly->ffn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (ly->has_moe) {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_dual];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
        [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc setBuffer:ly->sc_r_logit.buf offset:ly->sc_r_logit.off atIndex:5];
        [enc setBuffer:ly->sc_norm.buf offset:ly->sc_norm.off atIndex:6];
        [enc setBuffer:c->b_norm_b offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t cfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_read_norm];
        [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:ly->attn_r_logit.buf offset:ly->attn_r_logit.off atIndex:2];
        [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (ly->kind == 'M') {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);
        nc_enc_linear(c, enc, &ly->w_decay, c->b_norm_a, 0, c->b_db, 0, T, 0);

        uint32_t ccfg[4] = { B, NC_GDP_TOTAL, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_conv_pf_batch];
        [enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
        [enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
        [enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
        [enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
        [enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
        [enc setBytes:slot_ids length:B * sizeof(uint32_t) atIndex:7];
        [enc setBytes:offs length:B * sizeof(uint32_t) atIndex:8];
        [enc setBytes:lens length:B * sizeof(uint32_t) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(NC_GDP_QKV_C, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t rcfg[4] = { B, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_rec_pf_batch];
        [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
        [enc setBuffer:c->b_db offset:0 atIndex:2];
        [enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
        [enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
        [enc setBuffer:ly->gdp_S offset:0 atIndex:5];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
        [enc setBytes:slot_ids length:B * sizeof(uint32_t) atIndex:7];
        [enc setBytes:offs length:B * sizeof(uint32_t) atIndex:8];
        [enc setBytes:lens length:B * sizeof(uint32_t) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_V / 4, NC_GDP_H, B) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t ocfg[4] = { NC_GDP_TOTAL, 0, 0, 0 };
        [enc setComputePipelineState:c->p_gdp_onorm];
        [enc setBytes:ocfg length:sizeof(ocfg) atIndex:0];
        [enc setBuffer:c->b_gdp_o offset:0 atIndex:1];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:2];
        [enc setBuffer:ly->o_norm.buf offset:ly->o_norm.off atIndex:3];
        [enc setBuffer:c->b_gdp_on offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(NC_GDP_H, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        nc_enc_linear(c, enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0);
    } else {
        nc_enc_linear(c, enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0);

        uint32_t kcfg[4] = { T, c->max_ctx, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_kv_pf_batch];
        [enc setBytes:kcfg length:sizeof(kcfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_pf_slots offset:0 atIndex:4];
        [enc setBuffer:c->b_pf_pos offset:0 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_MQA_D, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t acfg[4] = { c->max_ctx, 0, 0, 0 };
        [enc setComputePipelineState:c->p_mqa_attn_pf_batch];
        [enc setBytes:acfg length:sizeof(acfg) atIndex:0];
        [enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
        [enc setBuffer:ly->k_cache offset:0 atIndex:2];
        [enc setBuffer:ly->v_cache offset:0 atIndex:3];
        [enc setBuffer:c->b_mqa_out offset:0 atIndex:4];
        [enc setBuffer:c->b_pf_slots offset:0 atIndex:5];
        [enc setBuffer:c->b_pf_pos offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(NC_MQA_H, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        nc_enc_linear(c, enc, &ly->wo, c->b_mqa_out, 0, c->b_tmp_d, 0, T, 0);
    }

    if (ly->has_moe) {
        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write_read_norm];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc setBuffer:ly->ffn_r_logit.buf offset:ly->ffn_r_logit.off atIndex:6];
        [enc setBuffer:ly->ffn_norm.buf offset:ly->ffn_norm.off atIndex:7];
        [enc setBuffer:c->b_norm_a offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        nc_encode_moe_simple(c, enc, ly, T);

        uint32_t wcfg2[4] = { NC_DIM, T, 1, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg2 length:sizeof(wcfg2) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d2 offset:0 atIndex:3];
        [enc setBuffer:ly->ffn_w_logit.buf offset:ly->ffn_w_logit.off atIndex:4];
        [enc setBuffer:ly->ffn_ret_logit.buf offset:ly->ffn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        uint32_t wcfg[4] = { NC_DIM, T, 0, 0 };
        [enc setComputePipelineState:c->p_wide_write];
        [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
        [enc setBuffer:c->b_streams offset:0 atIndex:1];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:2];
        [enc setBuffer:c->b_tmp_d offset:0 atIndex:3];
        [enc setBuffer:ly->attn_w_logit.buf offset:ly->attn_w_logit.off atIndex:4];
        [enc setBuffer:ly->attn_ret_logit.buf offset:ly->attn_ret_logit.off atIndex:5];
        [enc dispatchThreads:MTLSizeMake(NC_DIM, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void nc_forward_prefill_batch(nc_ctx_t *c, const int32_t *ids, uint32_t T,
                                     uint32_t B, const uint32_t *slot_ids,
                                     const uint32_t *offs, const uint32_t *lens,
                                     int32_t *out_preds, double *out_gpu_sec)
{
    nc_fill_embed_cpu(c, ids, T);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int li = 0; li < NC_NLAYERS; li++) {
            nc_encode_layer_pf_batch(c, enc, li, T, B, slot_ids, offs, lens);
        }
        for (uint32_t b = 0; b < B; b++) {
            uint32_t last_t = offs[b] + lens[b] - 1u;
            uint32_t rcfg[4] = { NC_DIM, 1u, 0, 0 };
            [enc setComputePipelineState:c->p_wide_read_norm];
            [enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [enc setBuffer:c->b_streams offset:(uint64_t)last_t * 3 * NC_DIM * sizeof(float) atIndex:1];
            [enc setBuffer:c->final_r_logit.buf offset:c->final_r_logit.off atIndex:2];
            [enc setBuffer:c->final_norm.buf offset:c->final_norm.off atIndex:3];
            [enc setBuffer:c->b_h_final offset:(uint64_t)b * NC_DIM * sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        nc_encode_lm_head_buf(c, enc, c->b_h_final, 0, B);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            fprintf(stderr, "METAL ERROR pf_batch: %s\n", cb.error.localizedDescription.UTF8String);
        }
        if (out_gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *out_gpu_sec += dt;
        }
    }
    memcpy(out_preds, c->b_argmax_out.contents, (size_t)B * sizeof(int32_t));
}

static void nc_profile_step(nc_ctx_t *c, const int32_t *ids, uint32_t T, uint32_t pos0)
{
    nc_fill_embed_cpu(c, ids, T);
    double t_gdp = 0, t_dense = 0, t_moe_g = 0, t_moe_d = 0, t_lm = 0;
    for (int li = 0; li < NC_NLAYERS; li++) {
        if (NC_PATTERN[li] == 'E') continue;
        @autoreleasepool {
            id<MTLCommandBuffer> lcb = nil;
            id<MTLComputeCommandEncoder> lenc = nc_begin_enc(c, &lcb);
            nc_encode_layer(c, lenc, li, T, pos0, 0);
            [lenc endEncoding];
            [lcb commit];
            [lcb waitUntilCompleted];
            double dt = (lcb.GPUEndTime - lcb.GPUStartTime) * 1e3;
            if (NC_PATTERN[li] == '-') t_dense += dt;
            else if (NC_PATTERN[li] == 'M' && !c->layers[li].has_moe) t_gdp += dt;
            else if (NC_PATTERN[li] == 'M' && c->layers[li].has_moe) t_moe_g += dt;
            else t_moe_d += dt;
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> fcb = nil;
        id<MTLComputeCommandEncoder> fenc = nc_begin_enc(c, &fcb);
        nc_encode_lm_head(c, fenc, T);
        [fenc endEncoding];
        [fcb commit];
        [fcb waitUntilCompleted];
        t_lm = (fcb.GPUEndTime - fcb.GPUStartTime) * 1e3;
    }
    double tot = t_gdp + t_dense + t_moe_g + t_moe_d + t_lm;
    fprintf(stderr, "[profile T=%u pos=%u] total=%.2fms | 12xM=%.2fms | 20x(M+E)=%.2fms | 8x(*+E)=%.2fms | 4x(-)=%.2fms | LM=%.2fms\n",
            T, pos0, tot, t_gdp, t_moe_g, t_moe_d, t_dense, t_lm);
    if (c->profile >= 2 && T > 4) {
        nc_layer_t *ly = &c->layers[7];
        #define NC_TIME_PF(LABEL, ...) do { \
            @autoreleasepool { \
                id<MTLCommandBuffer> _cb = [c->queue commandBuffer]; \
                id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder]; \
                __VA_ARGS__; \
                [_enc endEncoding]; [_cb commit]; [_cb waitUntilCompleted]; \
                fprintf(stderr, "  L7(T=%u) %-14s: %.3f ms\n", T, LABEL, (_cb.GPUEndTime - _cb.GPUStartTime) * 1e3); \
            } \
        } while (0)
        NC_TIME_PF("wqkv_gate", nc_enc_linear(c, _enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0));
        if (c->gdn_mode > 0 && T > 16u) {
            NC_TIME_PF("w_decay_gb", nc_encode_gdp_wdecay_gb(c, _enc, ly, T));
            NC_TIME_PF("gdp_conv2d", {
                uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
                [_enc setComputePipelineState:c->p_gdp_conv_norm_pf2d];
                [_enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
                [_enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
                [_enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
                [_enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
                [_enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
                [_enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
                [_enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
                [_enc dispatchThreadgroups:MTLSizeMake(33, (T + 15u) / 16u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            NC_TIME_PF("gdp_rec_v2", {
                uint32_t rcfg[4] = { T, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_gdp_rec_pf_v2];
                [_enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
                [_enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
                [_enc setBuffer:c->b_db offset:0 atIndex:2];
                [_enc setBuffer:ly->gdp_S offset:0 atIndex:3];
                [_enc setBuffer:c->b_gdp_o offset:0 atIndex:4];
                [_enc dispatchThreadgroups:MTLSizeMake(8, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        } else if (c->gdn_mode > 0) {
            NC_TIME_PF("w_decay_gb", nc_encode_gdp_wdecay_gb(c, _enc, ly, T));
            if (nc_gdn_use_f1024(c, T)) {
                NC_TIME_PF("gdp_f1024", nc_encode_gdp_fused_1024(c, _enc, ly, T, 0));
            } else {
                NC_TIME_PF("gdp_cr96", nc_encode_gdp_conv_rec_96(c, _enc, ly, T, 0));
                NC_TIME_PF("gdp_onorm_c", nc_encode_gdp_o_norm_conv(c, _enc, ly, T, 0));
            }
        } else {
            NC_TIME_PF("gdp_conv", {
                uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
                [_enc setComputePipelineState:c->p_gdp_conv];
                [_enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
                [_enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
                [_enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
                [_enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
                [_enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
                [_enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
                [_enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
                [_enc dispatchThreads:MTLSizeMake(NC_GDP_QKV_C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            NC_TIME_PF("gdp_rec", {
                uint32_t rcfg[4] = { T, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_gdp_rec];
                [_enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
                [_enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
                [_enc setBuffer:c->b_db offset:0 atIndex:2];
                [_enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
                [_enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
                [_enc setBuffer:ly->gdp_S offset:0 atIndex:5];
                [_enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
                [_enc dispatchThreadgroups:MTLSizeMake(NC_GDP_V / 4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        }
        NC_TIME_PF("wo", nc_enc_linear(c, _enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0));
        NC_TIME_PF("moe_sort+gath", {
            uint32_t np = T * NC_MOE_K;
            int u16 = (T <= 768);
            uint32_t scfg[4] = { np, u16 ? 16u : 32u, u16 ? 32u : 64u, 12u };
            [_enc setComputePipelineState:c->p_moe_sort];
            [_enc setBytes:scfg length:sizeof(scfg) atIndex:0];
            [_enc setBuffer:c->b_topk_ids offset:0 atIndex:1];
            [_enc setBuffer:c->b_exp_offs offset:0 atIndex:2];
            [_enc setBuffer:c->b_sorted_pairs offset:0 atIndex:3];
            [_enc setBuffer:c->b_moe_tiles offset:0 atIndex:4];
            [_enc setBuffer:c->b_ind_w1 offset:0 atIndex:5];
            [_enc setBuffer:c->b_ind_w2 offset:0 atIndex:6];
            [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [_enc setComputePipelineState:c->p_moe_gather];
            [_enc setBytes:scfg length:sizeof(scfg) atIndex:0];
            [_enc setBuffer:c->b_sorted_pairs offset:0 atIndex:1];
            [_enc setBuffer:c->b_lat_in offset:0 atIndex:2];
            [_enc setBuffer:c->b_lat_sorted offset:0 atIndex:3];
            [_enc dispatchThreads:MTLSizeMake(NC_MOE_LAT, np, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        NC_TIME_PF("moe_w1_tc", {
            uint32_t m1cfg[4] = { NC_MOE_HID, 0, 0, 0 };
            [_enc setComputePipelineState:(T <= 768 ? c->p_moe_w1_tc16 : c->p_moe_w1_grp)];
            [_enc setBytes:m1cfg length:sizeof(m1cfg) atIndex:0];
            [_enc setBuffer:ly->exp_descs offset:0 atIndex:1];
            [_enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
            [_enc setBuffer:c->b_lat_sorted offset:0 atIndex:3];
            [_enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
            [_enc setBuffer:ly->exp_buf0 offset:0 atIndex:5];
            [_enc setBuffer:ly->exp_buf1 offset:0 atIndex:6];
            [_enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        NC_TIME_PF("moe_w2_tc", {
            uint32_t m2cfg[4] = { NC_MOE_LAT, 0, 0, 0 };
            [_enc setComputePipelineState:(T <= 768 ? c->p_moe_w2_tc16 : c->p_moe_w2_grp)];
            [_enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:0];
            [_enc setBuffer:ly->exp_descs offset:0 atIndex:1];
            [_enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
            [_enc setBuffer:c->b_sorted_pairs offset:0 atIndex:3];
            [_enc setBuffer:c->b_topk_w offset:0 atIndex:4];
            [_enc setBuffer:c->b_moe_hid offset:0 atIndex:5];
            [_enc setBuffer:c->b_pair_out offset:0 atIndex:6];
            [_enc setBuffer:ly->exp_buf0 offset:0 atIndex:7];
            [_enc setBuffer:ly->exp_buf1 offset:0 atIndex:8];
            [_enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        NC_TIME_PF("sh_w1+w2", {
            nc_enc_linear(c, _enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1);
            nc_enc_linear(c, _enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0);
        });
        #undef NC_TIME_PF
    }
    if (c->profile >= 2 && (T == 1 || T == 4)) {
        nc_layer_t *ly = &c->layers[7];
        #define NC_TIME_OP(LABEL, ...) do { \
            @autoreleasepool { \
                id<MTLCommandBuffer> _cb = [c->queue commandBuffer]; \
                id<MTLComputeCommandEncoder> _enc = [_cb computeCommandEncoder]; \
                __VA_ARGS__; \
                [_enc endEncoding]; [_cb commit]; [_cb waitUntilCompleted]; \
                fprintf(stderr, "  L7(T=%u) %-14s: %.3f ms\n", T, LABEL, (_cb.GPUEndTime - _cb.GPUStartTime) * 1e3); \
            } \
        } while (0)
        NC_TIME_OP("wqkv_gate", nc_enc_linear(c, _enc, &ly->wqkv_gate, c->b_norm_a, 0, c->b_qkv_gate, 0, T, 0));
        if (c->gdn_mode > 0) {
            NC_TIME_OP("w_decay_gb", nc_encode_gdp_wdecay_gb(c, _enc, ly, T));
            if (nc_gdn_use_f1024(c, T)) {
                NC_TIME_OP("gdp_f1024", nc_encode_gdp_fused_1024(c, _enc, ly, T, 0));
            } else {
                NC_TIME_OP("gdp_cr96", nc_encode_gdp_conv_rec_96(c, _enc, ly, T, 0));
                NC_TIME_OP("gdp_onorm_c", nc_encode_gdp_o_norm_conv(c, _enc, ly, T, 0));
            }
        } else {
            NC_TIME_OP("w_decay", nc_enc_linear(c, _enc, &ly->w_decay, c->b_norm_a, 0, c->b_db, 0, T, 0));
            NC_TIME_OP("gdp_conv", {
                uint32_t ccfg[4] = { T, NC_GDP_TOTAL, 0, 0 };
                [_enc setComputePipelineState:c->p_gdp_conv];
                [_enc setBytes:ccfg length:sizeof(ccfg) atIndex:0];
                [_enc setBuffer:c->b_qkv_gate offset:0 atIndex:1];
                [_enc setBuffer:ly->gdp_conv offset:0 atIndex:2];
                [_enc setBuffer:ly->q_conv.buf offset:ly->q_conv.off atIndex:3];
                [_enc setBuffer:ly->k_conv.buf offset:ly->k_conv.off atIndex:4];
                [_enc setBuffer:ly->v_conv.buf offset:ly->v_conv.off atIndex:5];
                [_enc setBuffer:c->b_qkv_conv offset:0 atIndex:6];
                [_enc dispatchThreads:MTLSizeMake(NC_GDP_QKV_C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            });
            NC_TIME_OP("gdp_rec", {
                uint32_t rcfg[4] = { T, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_gdp_rec];
                [_enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
                [_enc setBuffer:c->b_qkv_conv offset:0 atIndex:1];
                [_enc setBuffer:c->b_db offset:0 atIndex:2];
                [_enc setBuffer:ly->a_log.buf offset:ly->a_log.off atIndex:3];
                [_enc setBuffer:ly->dt_bias.buf offset:ly->dt_bias.off atIndex:4];
                [_enc setBuffer:ly->gdp_S offset:0 atIndex:5];
                [_enc setBuffer:c->b_gdp_o offset:0 atIndex:6];
                [_enc dispatchThreadgroups:MTLSizeMake(NC_GDP_V / 4, NC_GDP_H, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        }
        NC_TIME_OP("wo", nc_enc_linear(c, _enc, &ly->wo, c->b_gdp_on, 0, c->b_tmp_d, 0, T, 0));
        NC_TIME_OP("gate", nc_enc_linear(c, _enc, &ly->gate, c->b_norm_b, 0, c->b_router_logits, 0, T, 0));
        NC_TIME_OP("router_top10", {
            uint32_t rcfg[4] = { NC_MOE_E, 0, 0, 0 };
            [_enc setComputePipelineState:c->p_moe_router];
            [_enc setBytes:rcfg length:sizeof(rcfg) atIndex:0];
            [_enc setBuffer:c->b_router_logits offset:0 atIndex:1];
            [_enc setBuffer:ly->router_bias.buf offset:ly->router_bias.off atIndex:2];
            [_enc setBuffer:c->b_topk_ids offset:0 atIndex:3];
            [_enc setBuffer:c->b_topk_w offset:0 atIndex:4];
            [_enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        NC_TIME_OP("lat_down", nc_enc_linear(c, _enc, &ly->lat_down, c->b_norm_b, 0, c->b_lat_in, 0, T, 0));
        if (T == 1) {
            NC_TIME_OP("moe_w1", {
                uint32_t m1cfg[4] = { NC_MOE_HID, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_moe_w1_dec];
                [_enc setBytes:m1cfg length:sizeof(m1cfg) atIndex:0];
                [_enc setBuffer:ly->exp_descs offset:0 atIndex:1];
                [_enc setBuffer:c->b_topk_ids offset:0 atIndex:2];
                [_enc setBuffer:c->b_lat_in offset:0 atIndex:3];
                [_enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
                [_enc setBuffer:ly->exp_buf0 offset:0 atIndex:5];
                [_enc setBuffer:ly->exp_buf1 offset:0 atIndex:6];
                [_enc dispatchThreadgroups:MTLSizeMake(NC_MOE_HID / 8, NC_MOE_K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            NC_TIME_OP("moe_w2", {
                uint32_t m2cfg[4] = { NC_MOE_LAT, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_moe_w2_dec];
                [_enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:0];
                [_enc setBuffer:ly->exp_descs offset:0 atIndex:1];
                [_enc setBuffer:c->b_topk_ids offset:0 atIndex:2];
                [_enc setBuffer:c->b_topk_w offset:0 atIndex:3];
                [_enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
                [_enc setBuffer:c->b_pair_out offset:0 atIndex:5];
                [_enc setBuffer:ly->exp_buf0 offset:0 atIndex:6];
                [_enc setBuffer:ly->exp_buf1 offset:0 atIndex:7];
                [_enc dispatchThreadgroups:MTLSizeMake(NC_MOE_LAT / 8, NC_MOE_K, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        } else {
            NC_TIME_OP("moe_grp+w1", {
                uint32_t gcfg[4] = { T * NC_MOE_K, NC_MOE_HID / 64, NC_MOE_LAT / 16, 0 };
                [_enc setComputePipelineState:c->p_moe_group_small];
                [_enc setBytes:gcfg length:sizeof(gcfg) atIndex:0];
                [_enc setBuffer:c->b_topk_ids offset:0 atIndex:1];
                [_enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
                [_enc setBuffer:c->b_ind_w1 offset:0 atIndex:3];
                [_enc setBuffer:c->b_ind_w2 offset:0 atIndex:4];
                [_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                uint32_t m1cfg[4] = { NC_MOE_HID, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_moe_w1_multi];
                [_enc setBytes:m1cfg length:sizeof(m1cfg) atIndex:0];
                [_enc setBuffer:ly->exp_descs offset:0 atIndex:1];
                [_enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
                [_enc setBuffer:c->b_lat_in offset:0 atIndex:3];
                [_enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
                [_enc setBuffer:ly->exp_buf0 offset:0 atIndex:5];
                [_enc setBuffer:ly->exp_buf1 offset:0 atIndex:6];
                [_enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            NC_TIME_OP("moe_w2", {
                uint32_t m2cfg[4] = { NC_MOE_LAT, 0, 0, 0 };
                [_enc setComputePipelineState:c->p_moe_w2_multi];
                [_enc setBytes:m2cfg length:sizeof(m2cfg) atIndex:0];
                [_enc setBuffer:ly->exp_descs offset:0 atIndex:1];
                [_enc setBuffer:c->b_moe_tiles offset:0 atIndex:2];
                [_enc setBuffer:c->b_topk_w offset:0 atIndex:3];
                [_enc setBuffer:c->b_moe_hid offset:0 atIndex:4];
                [_enc setBuffer:c->b_pair_out offset:0 atIndex:5];
                [_enc setBuffer:ly->exp_buf0 offset:0 atIndex:6];
                [_enc setBuffer:ly->exp_buf1 offset:0 atIndex:7];
                [_enc dispatchThreadgroupsWithIndirectBuffer:c->b_ind_w2 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        }
        NC_TIME_OP("red10_norm", {
            uint32_t redcfg[4] = { NC_MOE_LAT, 0, 0, 0 };
            [_enc setComputePipelineState:c->p_moe_red10];
            [_enc setBytes:redcfg length:sizeof(redcfg) atIndex:0];
            [_enc setBuffer:c->b_pair_out offset:0 atIndex:1];
            [_enc setBuffer:ly->lat_norm.buf offset:ly->lat_norm.off atIndex:2];
            [_enc setBuffer:c->b_lat_norm offset:0 atIndex:3];
            [_enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        NC_TIME_OP("lat_up", nc_enc_linear(c, _enc, &ly->lat_up, c->b_lat_norm, 0, c->b_tmp_d, 0, T, 0));
        NC_TIME_OP("sh_w1", nc_enc_linear(c, _enc, &ly->sh_w1, c->b_norm_a, 0, c->b_dense_hid, 0, T, 1));
        NC_TIME_OP("sh_w2", nc_enc_linear(c, _enc, &ly->sh_w2, c->b_dense_hid, 0, c->b_tmp_d2, 0, T, 0));
        #undef NC_TIME_OP
    }
}

static void nc_destroy(nc_ctx_t *c)
{
    if (c->residency_set) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)c->residency_set;
            [c->queue removeResidencySet:rset];
            [rset endResidency];
        }
        c->residency_set = nil;
    }
    free(c->draft_base_ids);
    free(c->vocab_to_draft_rank);
    free(c->draft_extra_gen);
    c->draft_base_ids = NULL;
    c->vocab_to_draft_rank = NULL;
    c->draft_extra_gen = NULL;
    nc_sam_free(&c->sam);
    free(c->sam_raw_prompt);
    c->sam_raw_prompt = NULL;
    c->sam_raw_len = 0;
    c->sam_raw_cap = 0;
    tekken_free(&c->tk);
    st_model_close(&c->st);
}

#define NC_TOP_CAP 256

typedef struct {
    int32_t ids[NC_TOP_CAP];
    float   probs[NC_TOP_CAP];
    int     n;
} nc_dist_t;

static inline uint64_t nc_rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static inline float nc_rng_f32(uint64_t *s)
{
    return (float)((nc_rng_next(s) >> 40) * (1.0 / 16777216.0));
}

static void nc_build_dist(const float *logits, float temp, float top_p, nc_dist_t *d)
{
    float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
    for (int32_t i = 0; i < NC_VOCAB; i += 4) {
        float v0 = logits[i], v1 = logits[i + 1], v2 = logits[i + 2], v3 = logits[i + 3];
        if (v0 > m0) m0 = v0;
        if (v1 > m1) m1 = v1;
        if (v2 > m2) m2 = v2;
        if (v3 > m3) m3 = v3;
    }
    float max_v = m0 > m1 ? m0 : m1;
    float max_b = m2 > m3 ? m2 : m3;
    if (max_b > max_v) max_v = max_b;

    float t_eff = temp > 1e-5f ? temp : 1e-5f;
    float inv_t = 1.0f / t_eff;
    float thresh = max_v - 18.0f * t_eff;

    int32_t top_i[NC_TOP_CAP];
    float top_v[NC_TOP_CAP];
    int n_cand = 0;
    int heap_mode = 0;
    for (int32_t i = 0; i < NC_VOCAB; i++) {
        float v = logits[i];
        if (v < thresh) continue;
        if (!heap_mode) {
            top_v[n_cand] = v;
            top_i[n_cand] = i;
            n_cand++;
            if (n_cand == NC_TOP_CAP) {
                for (int k = NC_TOP_CAP / 2 - 1; k >= 0; k--) {
                    int p = k;
                    for (;;) {
                        int l = 2 * p + 1;
                        if (l >= NC_TOP_CAP) break;
                        int r = l + 1;
                        int s = (r < NC_TOP_CAP && top_v[r] < top_v[l]) ? r : l;
                        if (top_v[p] <= top_v[s]) break;
                        float tv = top_v[p]; top_v[p] = top_v[s]; top_v[s] = tv;
                        int32_t ti = top_i[p]; top_i[p] = top_i[s]; top_i[s] = ti;
                        p = s;
                    }
                }
                heap_mode = 1;
                thresh = top_v[0];
            }
        } else if (v > top_v[0]) {
            top_v[0] = v;
            top_i[0] = i;
            int p = 0;
            for (;;) {
                int l = 2 * p + 1;
                if (l >= NC_TOP_CAP) break;
                int r = l + 1;
                int s = (r < NC_TOP_CAP && top_v[r] < top_v[l]) ? r : l;
                if (top_v[p] <= top_v[s]) break;
                float tv = top_v[p]; top_v[p] = top_v[s]; top_v[s] = tv;
                int32_t ti = top_i[p]; top_i[p] = top_i[s]; top_i[s] = ti;
                p = s;
            }
            thresh = top_v[0];
        }
    }
    if (n_cand == 0) {
        d->ids[0] = 0;
        d->probs[0] = 1.0f;
        d->n = 1;
        return;
    }
    for (int a = 1; a < n_cand; a++) {
        float kv = top_v[a];
        int32_t ki = top_i[a];
        int b = a;
        while (b > 0 && top_v[b - 1] < kv) {
            top_v[b] = top_v[b - 1];
            top_i[b] = top_i[b - 1];
            b--;
        }
        top_v[b] = kv;
        top_i[b] = ki;
    }
    max_v = top_v[0];
    float sum = 0.0f;
    for (int k = 0; k < n_cand; k++) {
        float p = expf((top_v[k] - max_v) * inv_t);
        d->ids[k] = top_i[k];
        d->probs[k] = p;
        sum += p;
    }
    if (sum <= 0.0f) {
        d->ids[0] = top_i[0];
        d->probs[0] = 1.0f;
        d->n = 1;
        return;
    }
    float inv_s = 1.0f / sum;
    for (int k = 0; k < n_cand; k++) d->probs[k] *= inv_s;

    int keep = n_cand;
    if (top_p > 0.0f && top_p < 1.0f) {
        float acc = 0.0f;
        keep = 0;
        for (int k = 0; k < n_cand; k++) {
            acc += d->probs[k];
            keep = k + 1;
            if (acc >= top_p) break;
        }
        if (keep < 1) keep = 1;
        float rsum = 0.0f;
        for (int k = 0; k < keep; k++) rsum += d->probs[k];
        if (rsum > 0.0f) {
            float ir = 1.0f / rsum;
            for (int k = 0; k < keep; k++) d->probs[k] *= ir;
        }
    }
    d->n = keep;
}

static void nc_build_dist_fast(const nc_ctx_t *c, int tok_idx, float temp, float top_p, nc_dist_t *d)
{
    uint32_t cnt = ((const uint32_t *)c->b_cand_cnt.contents)[tok_idx];
    const float *logits = (const float *)c->b_logits.contents + (size_t)tok_idx * NC_VOCAB;
    if (cnt == 0 || cnt > 1024u) {
        nc_build_dist(logits, temp, top_p, d);
        return;
    }
    const float *cv = (const float *)c->b_cand_v.contents + (size_t)tok_idx * 1024;
    const int32_t *ci = (const int32_t *)c->b_cand_i.contents + (size_t)tok_idx * 1024;
    int32_t top_i[NC_TOP_CAP];
    float top_v[NC_TOP_CAP];
    int n_use = (int)cnt < NC_TOP_CAP ? (int)cnt : NC_TOP_CAP;
    if ((int)cnt <= NC_TOP_CAP) {
        for (int k = 0; k < n_use; k++) {
            top_v[k] = cv[k];
            top_i[k] = ci[k];
        }
    } else {
        for (int k = 0; k < NC_TOP_CAP; k++) { top_v[k] = -1e30f; top_i[k] = 0; }
        int min_idx = 0;
        float min_val = -1e30f;
        for (uint32_t i = 0; i < cnt; i++) {
            float v = cv[i];
            if (v > min_val) {
                top_v[min_idx] = v;
                top_i[min_idx] = ci[i];
                int nm = 0;
                float mv = top_v[0];
                for (int k = 1; k < NC_TOP_CAP; k++) {
                    if (top_v[k] < mv) { mv = top_v[k]; nm = k; }
                }
                min_idx = nm;
                min_val = mv;
            }
        }
    }
    for (int a = 1; a < n_use; a++) {
        float kv = top_v[a];
        int32_t ki = top_i[a];
        int b = a;
        while (b > 0 && top_v[b - 1] < kv) {
            top_v[b] = top_v[b - 1];
            top_i[b] = top_i[b - 1];
            b--;
        }
        top_v[b] = kv;
        top_i[b] = ki;
    }
    float inv_t = 1.0f / (temp > 1e-5f ? temp : 1e-5f);
    float max_v = top_v[0];
    float sum = 0.0f;
    for (int k = 0; k < n_use; k++) {
        float p = expf((top_v[k] - max_v) * inv_t);
        d->ids[k] = top_i[k];
        d->probs[k] = p;
        sum += p;
    }
    if (sum <= 0.0f) {
        d->ids[0] = top_i[0];
        d->probs[0] = 1.0f;
        d->n = 1;
        return;
    }
    float inv_s = 1.0f / sum;
    for (int k = 0; k < n_use; k++) d->probs[k] *= inv_s;

    int keep = n_use;
    if (top_p > 0.0f && top_p < 1.0f) {
        float acc = 0.0f;
        keep = 0;
        for (int k = 0; k < n_use; k++) {
            acc += d->probs[k];
            keep = k + 1;
            if (acc >= top_p) break;
        }
        if (keep < 1) keep = 1;
        float rsum = 0.0f;
        for (int k = 0; k < keep; k++) rsum += d->probs[k];
        if (rsum > 0.0f) {
            float ir = 1.0f / rsum;
            for (int k = 0; k < keep; k++) d->probs[k] *= ir;
        }
    }
    d->n = keep;
}

static int32_t nc_sample_dist(const nc_dist_t *d, uint64_t *rng)
{
    float u = nc_rng_f32(rng);
    float acc = 0.0f;
    for (int k = 0; k < d->n; k++) {
        acc += d->probs[k];
        if (u < acc) return d->ids[k];
    }
    return d->ids[0];
}

static int32_t nc_spec_accept_or_sample(const nc_dist_t *d, int32_t draft_id,
                                        uint64_t *rng, int *accepted)
{
    float pd = 0.0f;
    int d_idx = -1;
    for (int k = 0; k < d->n; k++) {
        if (d->ids[k] == draft_id) {
            pd = d->probs[k];
            d_idx = k;
            break;
        }
    }
    float u = nc_rng_f32(rng);
    if (pd > 0.0f && u < pd) {
        *accepted = 1;
        return draft_id;
    }
    *accepted = 0;
    float rem = 1.0f - pd;
    if (rem <= 1e-7f) return d->ids[0];
    float target = nc_rng_f32(rng) * rem;
    float acc = 0.0f;
    for (int k = 0; k < d->n; k++) {
        if (k == d_idx) continue;
        acc += d->probs[k];
        if (target < acc) return d->ids[k];
    }
    for (int k = 0; k < d->n; k++) {
        if (k != d_idx) return d->ids[k];
    }
    return d->ids[0];
}

static void nc_build_draft_q(const float *vals, const int32_t *ids, int k_in,
                             float temp, float top_p, nc_dist_t *d)
{
    int K = k_in < NC_TOP_CAP ? k_in : NC_TOP_CAP;
    if (K < 1) {
        d->ids[0] = 0;
        d->probs[0] = 1.0f;
        d->n = 1;
        return;
    }
    float inv_t = 1.0f / (temp > 1e-5f ? temp : 1e-5f);
    float max_v = vals[0];
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        float p = expf((vals[k] - max_v) * inv_t);
        d->ids[k] = ids[k];
        d->probs[k] = p;
        sum += p;
    }
    if (sum <= 0.0f) {
        d->ids[0] = ids[0];
        d->probs[0] = 1.0f;
        d->n = 1;
        return;
    }
    float inv_s = 1.0f / sum;
    for (int k = 0; k < K; k++) d->probs[k] *= inv_s;

    int keep = K;
    if (top_p > 0.0f && top_p < 1.0f) {
        float acc = 0.0f;
        keep = 0;
        for (int k = 0; k < K; k++) {
            acc += d->probs[k];
            keep = k + 1;
            if (acc >= top_p) break;
        }
        if (keep < 1) keep = 1;
        float rsum = 0.0f;
        for (int k = 0; k < keep; k++) rsum += d->probs[k];
        if (rsum > 0.0f) {
            float ir = 1.0f / rsum;
            for (int k = 0; k < keep; k++) d->probs[k] *= ir;
        }
    }
    d->n = keep;
}

static float nc_dist_prob(const nc_dist_t *d, int32_t tok_id)
{
    for (int k = 0; k < d->n; k++) {
        if (d->ids[k] == tok_id) return d->probs[k];
    }
    return 0.0f;
}

static void nc_dist_residual(nc_dist_t *p, const nc_dist_t *q)
{
    float tmp[NC_TOP_CAP];
    float sum = 0.0f;
    for (int i = 0; i < p->n; i++) {
        float qi = nc_dist_prob(q, p->ids[i]);
        float diff = p->probs[i] - qi;
        if (diff < 0.0f) diff = 0.0f;
        tmp[i] = diff;
        sum += diff;
    }
    if (sum > 1e-12f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < p->n; i++) p->probs[i] = tmp[i] * inv;
    }
}

static void nc_dist_remove_and_renorm(nc_dist_t *q, int32_t tok_id)
{
    float sum = 0.0f;
    for (int i = 0; i < q->n; i++) {
        if (q->ids[i] == tok_id) q->probs[i] = 0.0f;
        sum += q->probs[i];
    }
    if (sum > 1e-12f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < q->n; i++) q->probs[i] *= inv;
    } else {
        q->n = 0;
    }
}

static int nc_dist_draw_wor(const nc_dist_t *q, int max_draws, uint64_t *rng,
                            int32_t *out_ids, float *out_probs)
{
    if (q->n <= 0 || max_draws <= 0) return 0;
    nc_dist_t rem = *q;
    int cnt = 0;
    for (int d = 0; d < max_draws && rem.n > 0; d++) {
        float u = nc_rng_f32(rng);
        float acc = 0.0f;
        int pick = -1;
        for (int k = 0; k < rem.n; k++) {
            if (rem.probs[k] <= 0.0f) continue;
            acc += rem.probs[k];
            pick = k;
            if (u < acc) break;
        }
        if (pick < 0 || rem.probs[pick] <= 0.0f) break;
        int32_t tid = rem.ids[pick];
        out_ids[cnt] = tid;
        out_probs[cnt] = nc_dist_prob(q, tid);
        cnt++;
        nc_dist_remove_and_renorm(&rem, tid);
    }
    return cnt;
}

typedef struct {
    int T;
    int is_tree;
    int from_sam;
    int max_depth;
    int rounds_used;
    int32_t v_ids[NC_MAX_SPEC_T];
    int v_parent[NC_MAX_SPEC_T];
    uint32_t v_tree_mask[NC_MAX_SPEC_T];
    int tmeta[24];
    int v_ch_cnt[NC_MAX_SPEC_T];
    int v_ch[NC_MAX_SPEC_T][4];
    int has_q[NC_MAX_SPEC_T];
    nc_dist_t node_q[NC_MAX_TREE_T];
} nc_tree_plan_t;

typedef struct {
    int32_t tok;
    int parent;
    int prev_sib;
    int depth;
    float step_prob;
    float cum_prob;
    int expanded;
    int h_slot;
    int kv_slot;
    uint32_t kv_anc_mask;
    int q_idx;
} nc_pool_node_t;

static void nc_tree_build_tmeta(int T, const int *parent, int *tmeta)
{
    for (int i = 0; i < 8; i++) {
        tmeta[i] = (i < T) ? parent[i] : -1;
        tmeta[8 + i] = -1;
        tmeta[16 + i] = -1;
    }
    int n_bp = 0;
    for (int t = 1; t < T; t++) {
        int p = parent[t];
        if (p >= 0 && p != t - 1) {
            int slot = tmeta[8 + p];
            if (slot < 0 && n_bp < 4) {
                slot = n_bp++;
                tmeta[8 + p] = slot;
            }
            tmeta[16 + t] = slot;
        }
    }
}

static void nc_tree_dfs_emit(const nc_pool_node_t *pool, int pool_n, const int *sel,
                             const nc_dist_t *exp_q, int u, int v_par, int depth,
                             nc_tree_plan_t *out)
{
    int vt = out->T++;
    out->v_ids[vt] = pool[u].tok;
    out->v_parent[vt] = v_par;
    out->v_tree_mask[vt] = (v_par < 0) ? 1u : (out->v_tree_mask[v_par] | (1u << (uint32_t)vt));
    if (depth > out->max_depth) out->max_depth = depth;
    if (v_par >= 0) {
        if (v_par != vt - 1) out->is_tree = 1;
        int cc = out->v_ch_cnt[v_par];
        if (cc < 4) out->v_ch[v_par][cc] = vt;
        out->v_ch_cnt[v_par] = cc + 1;
    }
    if (pool[u].q_idx >= 0) {
        out->has_q[vt] = 1;
        out->node_q[vt] = exp_q[pool[u].q_idx];
    }
    for (int c = 1; c < pool_n; c++) {
        if (sel[c] && pool[c].parent == u) {
            nc_tree_dfs_emit(pool, pool_n, sel, exp_q, c, vt, depth + 1, out);
        }
    }
}

static void nc_spec_extract_children(const nc_ctx_t *c, int tok_slot, uint32_t k_out,
                                     int max_w, int do_sample, float temp, float top_p,
                                     uint64_t *rng, nc_dist_t *out_q,
                                     int32_t *ch_ids, float *ch_probs, int *out_n)
{
    const float *tv = (const float *)c->b_topk_vals.contents + (size_t)tok_slot * k_out;
    const int32_t *ti = (const int32_t *)c->b_topk_toks.contents + (size_t)tok_slot * k_out;
    int32_t mapped[NC_DRAFT_TOPK_SAMPLE];
    uint32_t K = k_out < NC_DRAFT_TOPK_SAMPLE ? k_out : NC_DRAFT_TOPK_SAMPLE;
    for (uint32_t k = 0; k < K; k++) mapped[k] = nc_draft_map_id(c, ti[k]);

    if (!do_sample) {
        float mv = tv[0];
        float z_full = ((const float *)c->b_argmax_max.contents)[tok_slot];
        float probs[NC_DRAFT_TOPK_SAMPLE];
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            float p = expf(tv[k] - mv);
            probs[k] = p;
            sum += p;
        }
        float denom = (z_full > sum) ? z_full : sum;
        float inv_s = denom > 0.0f ? (1.0f / denom) : 0.0f;
        int n = (int)K < max_w ? (int)K : max_w;
        for (int k = 0; k < n; k++) {
            ch_ids[k] = mapped[k];
            ch_probs[k] = probs[k] * inv_s;
        }
        *out_n = n;
    } else {
        nc_build_draft_q(tv, mapped, (int)K, temp, top_p, out_q);
        *out_n = nc_dist_draw_wor(out_q, max_w, rng, ch_ids, ch_probs);
    }
}

static void nc_spec_build_tree(nc_ctx_t *c, nc_radix_cache_t *radix,
                               uint32_t pos, int32_t cur_tok,
                               int max_depth_rem, int max_t_rem, int hint_t,
                               int do_sample, float temp, float top_p, float sample_delta, uint64_t *rng,
                               __strong id<MTLCommandBuffer> *pre_cbs, uint32_t *pre_seqs,
                               __strong id<MTLCommandBuffer> *prev_mtp_cb, double *gpu_mtp,
                               nc_tree_plan_t *out)
{
    memset(out, 0, sizeof(*out));
    for (int i = 0; i < NC_MAX_SPEC_T; i++) out->v_parent[i] = -1;

    uint32_t k_out = do_sample ? NC_DRAFT_TOPK_SAMPLE : NC_DRAFT_TOPK_GREEDY;
    int T_lim = c->tree_max_t;
    if (T_lim > max_t_rem) T_lim = max_t_rem;
    if (T_lim > NC_MAX_TREE_T) T_lim = NC_MAX_TREE_T;
    int D_lim = c->tree_max_depth;
    if (D_lim > max_depth_rem) D_lim = max_depth_rem;
    if (D_lim > T_lim - 1) D_lim = T_lim - 1;

    nc_spec_mode_t mode = c->spec_mode;
    static const int st_t6[6] = { -1, 0, 0, 1, 2, 3 };
    static const int st_t7[7] = { -1, 0, 0, 1, 1, 2, 3 };
    static const int st_t8[8] = { -1, 0, 0, 1, 1, 2, 3, 5 };
    static const int st_t8d4[8] = { -1, 0, 0, 1, 1, 2, 3, 6 };
    const int *st_par = NULL;
    int st_n = 0, st_md = 0;
    if (mode == NC_SPEC_TREE6) { st_par = st_t6; st_n = 6; st_md = 3; }
    else if (mode == NC_SPEC_TREE7) { st_par = st_t7; st_n = 7; st_md = 3; }
    else if (mode == NC_SPEC_TREE8) { st_par = st_t8; st_n = 8; st_md = 3; }
    else if (mode == NC_SPEC_TREE8D4) { st_par = st_t8d4; st_n = 8; st_md = 4; }
    if (st_par && (st_n > max_t_rem || st_md > max_depth_rem)) mode = NC_SPEC_CHAIN;

    nc_pool_node_t pool[NC_DRAFT_POOL_CAP];
    nc_dist_t exp_q[18];
    int n_exp_q = 0;
    memset(pool, 0, sizeof(pool));
    pool[0].tok = cur_tok;
    pool[0].parent = -1;
    pool[0].prev_sib = -1;
    pool[0].depth = 0;
    pool[0].step_prob = 1.0f;
    pool[0].cum_prob = 1.0f;
    pool[0].expanded = 1;
    pool[0].h_slot = 0;
    pool[0].kv_slot = -1;
    pool[0].kv_anc_mask = 0u;
    pool[0].q_idx = -1;
    int pool_n = 1;

    if (mode == NC_SPEC_CHAIN) {
        int cur_d = c->n_draft;
        if (cur_d > max_depth_rem) cur_d = max_depth_rem;
        if (cur_d > max_t_rem - 1) cur_d = max_t_rem - 1;
        if (cur_d < 1) cur_d = 1;
        int32_t c_id[2];
        float c_pr[2];
        int cn = 0;
        int qid = do_sample ? n_exp_q++ : -1;
        nc_spec_extract_children(c, 0, k_out, 1, do_sample, temp, top_p, rng,
                                 qid >= 0 ? &exp_q[qid] : NULL, c_id, c_pr, &cn);
        pool[0].q_idx = qid;
        if (cn >= 1) {
            pool[1].tok = c_id[0];
            pool[1].parent = 0;
            pool[1].prev_sib = -1;
            pool[1].depth = 1;
            pool[1].step_prob = c_pr[0];
            pool[1].cum_prob = c_pr[0];
            pool[1].q_idx = -1;
            pool_n = 2;
        }
        int kv_used = 0;
        int h_used = 1;
        for (int d = 1; d < cur_d && pool_n < NC_DRAFT_POOL_CAP; d++) {
            int u = pool_n - 1;
            if (pool[u].tok == c->tk.eos_id) break;
            pool[u].expanded = 1;
            pool[u].kv_slot = kv_used;
            pool[u].h_slot = h_used;
            pool[u].kv_anc_mask = pool[pool[u].parent].kv_anc_mask | (1u << (uint32_t)kv_used);
            if (radix) nc_radix_mark_dirty_mtp(radix, pos + (uint32_t)kv_used, 1);
            int32_t rtok = pool[u].tok;
            uint32_t hsrc = (uint32_t)pool[pool[u].parent].h_slot;
            uint32_t kmsk = pool[u].kv_anc_mask;
            uint32_t rseq = 0;
            id<MTLCommandBuffer> rcb = nc_mtp_draft_batch_launch(
                c, 1, pos, (uint32_t)kv_used, (uint32_t)h_used,
                &rtok, &hsrc, &kmsk, k_out, (c->use_spin && prev_mtp_cb) ? &rseq : NULL);
            if (d == 1 && c->use_preencode && pre_cbs && pre_seqs && cur_d + 1 <= NC_MAX_SPEC_T && !pre_cbs[cur_d + 1]) {
                pre_cbs[cur_d + 1] = nc_preencode_verify_cb(c, (uint32_t)(cur_d + 1), pos, 0, sample_delta, &pre_seqs[cur_d + 1]);
            }
            nc_mtp_step_root_wait(c, rcb, rseq, prev_mtp_cb, gpu_mtp);
            kv_used++;
            h_used++;
            out->rounds_used++;
            int qid2 = do_sample ? n_exp_q++ : -1;
            nc_spec_extract_children(c, 0, k_out, 1, do_sample, temp, top_p, rng,
                                     qid2 >= 0 ? &exp_q[qid2] : NULL, c_id, c_pr, &cn);
            pool[u].q_idx = qid2;
            if (cn < 1) break;
            int ni = pool_n++;
            pool[ni].tok = c_id[0];
            pool[ni].parent = u;
            pool[ni].prev_sib = -1;
            pool[ni].depth = d + 1;
            pool[ni].step_prob = c_pr[0];
            pool[ni].cum_prob = pool[u].cum_prob * c_pr[0];
            pool[ni].q_idx = -1;
        }
        int sel[NC_DRAFT_POOL_CAP];
        memset(sel, 0, sizeof(sel));
        for (int i = 0; i < pool_n; i++) sel[i] = 1;
        nc_tree_dfs_emit(pool, pool_n, sel, exp_q, 0, -1, 0, out);
        nc_tree_build_tmeta(out->T, out->v_parent, out->tmeta);
        return;
    }

    if (st_par) {
        int ch_cnt[NC_MAX_SPEC_T];
        int ch_list[NC_MAX_SPEC_T][2];
        int ndepth[NC_MAX_SPEC_T];
        memset(ch_cnt, 0, sizeof(ch_cnt));
        memset(ndepth, 0, sizeof(ndepth));
        for (int t = 1; t < st_n; t++) {
            int p = st_par[t];
            ndepth[t] = ndepth[p] + 1;
            ch_list[p][ch_cnt[p]++] = t;
        }
        int node_to_pool[NC_MAX_SPEC_T];
        for (int i = 0; i < NC_MAX_SPEC_T; i++) node_to_pool[i] = -1;
        node_to_pool[0] = 0;
        int32_t c_id[4];
        float c_pr[4];
        int cn = 0;
        int qid0 = do_sample ? n_exp_q++ : -1;
        nc_spec_extract_children(c, 0, k_out, ch_cnt[0], do_sample, temp, top_p, rng,
                                 qid0 >= 0 ? &exp_q[qid0] : NULL, c_id, c_pr, &cn);
        pool[0].q_idx = qid0;
        int prev_s = -1;
        for (int ci = 0; ci < cn; ci++) {
            int ni = pool_n++;
            int st_idx = ch_list[0][ci];
            node_to_pool[st_idx] = ni;
            pool[ni].tok = c_id[ci];
            pool[ni].parent = 0;
            pool[ni].prev_sib = prev_s;
            pool[ni].depth = 1;
            pool[ni].step_prob = c_pr[ci];
            pool[ni].cum_prob = c_pr[ci];
            pool[ni].q_idx = -1;
            prev_s = ni;
        }
        int kv_used = 0;
        int h_used = 1;
        int max_kv = max_t_rem < 16 ? max_t_rem : 16;
        for (int d = 1; d < st_md; d++) {
            int batch_st[4], batch_u[4];
            int32_t r_toks[4];
            uint32_t r_hsrc[4], r_kmsk[4];
            int B = 0;
            for (int t = 1; t < st_n && B < 4 && kv_used + B < max_kv; t++) {
                if (ndepth[t] == d && ch_cnt[t] > 0 && node_to_pool[t] >= 0) {
                    int u = node_to_pool[t];
                    if (pool[u].tok == c->tk.eos_id) continue;
                    pool[u].expanded = 1;
                    pool[u].kv_slot = kv_used + B;
                    pool[u].h_slot = h_used + B;
                    pool[u].kv_anc_mask = pool[pool[u].parent].kv_anc_mask | (1u << (uint32_t)pool[u].kv_slot);
                    batch_st[B] = t;
                    batch_u[B] = u;
                    r_toks[B] = pool[u].tok;
                    r_hsrc[B] = (uint32_t)pool[pool[u].parent].h_slot;
                    r_kmsk[B] = pool[u].kv_anc_mask;
                    B++;
                }
            }
            if (B == 0) break;
            if (radix) nc_radix_mark_dirty_mtp(radix, pos + (uint32_t)kv_used, (uint32_t)B);
            uint32_t rseq = 0;
            id<MTLCommandBuffer> rcb = nc_mtp_draft_batch_launch(
                c, (uint32_t)B, pos, (uint32_t)kv_used, (uint32_t)h_used,
                r_toks, r_hsrc, r_kmsk, k_out, (c->use_spin && prev_mtp_cb) ? &rseq : NULL);
            if (d == 1 && c->use_preencode && pre_cbs && pre_seqs && st_n <= NC_MAX_SPEC_T && !pre_cbs[st_n]) {
                pre_cbs[st_n] = nc_preencode_verify_cb(c, (uint32_t)st_n, pos, 1, sample_delta, &pre_seqs[st_n]);
            }
            nc_mtp_step_root_wait(c, rcb, rseq, prev_mtp_cb, gpu_mtp);
            kv_used += B;
            h_used += B;
            out->rounds_used++;
            for (int j = 0; j < B; j++) {
                int t = batch_st[j];
                int u = batch_u[j];
                int qid = (do_sample && n_exp_q < 18) ? n_exp_q++ : -1;
                nc_spec_extract_children(c, j, k_out, ch_cnt[t], do_sample, temp, top_p, rng,
                                         qid >= 0 ? &exp_q[qid] : NULL, c_id, c_pr, &cn);
                pool[u].q_idx = qid;
                int ps = -1;
                for (int ci = 0; ci < cn && pool_n < NC_DRAFT_POOL_CAP; ci++) {
                    int ni = pool_n++;
                    node_to_pool[ch_list[t][ci]] = ni;
                    pool[ni].tok = c_id[ci];
                    pool[ni].parent = u;
                    pool[ni].prev_sib = ps;
                    pool[ni].depth = d + 1;
                    pool[ni].step_prob = c_pr[ci];
                    pool[ni].cum_prob = pool[u].cum_prob * c_pr[ci];
                    pool[ni].q_idx = -1;
                    ps = ni;
                }
            }
        }
        int sel[NC_DRAFT_POOL_CAP];
        memset(sel, 0, sizeof(sel));
        for (int i = 0; i < pool_n; i++) sel[i] = 1;
        nc_tree_dfs_emit(pool, pool_n, sel, exp_q, 0, -1, 0, out);
        nc_tree_build_tmeta(out->T, out->v_parent, out->tmeta);
        return;
    }

    int32_t c_id[4];
    float c_pr[4];
    int cn = 0;
    int w0 = do_sample ? 3 : 4;
    if (w0 > T_lim - 1) w0 = T_lim - 1;
    if (w0 < 1) w0 = 1;
    int qid0 = do_sample ? n_exp_q++ : -1;
    nc_spec_extract_children(c, 0, k_out, w0, do_sample, temp, top_p, rng,
                             qid0 >= 0 ? &exp_q[qid0] : NULL, c_id, c_pr, &cn);
    pool[0].q_idx = qid0;
    int prev_s = -1;
    float prev_eff = 1.0f;
    for (int ci = 0; ci < cn && pool_n < NC_DRAFT_POOL_CAP; ci++) {
        int ni = pool_n++;
        float eff = do_sample ? ((ci == 0) ? sqrtf(c_pr[0]) : (0.30f * c_pr[ci])) : c_pr[ci];
        if (do_sample && ci > 0 && eff > prev_eff * 0.9999f) eff = prev_eff * 0.9999f;
        prev_eff = eff;
        pool[ni].tok = c_id[ci];
        pool[ni].parent = 0;
        pool[ni].prev_sib = prev_s;
        pool[ni].depth = 1;
        pool[ni].step_prob = c_pr[ci];
        pool[ni].cum_prob = eff;
        pool[ni].q_idx = -1;
        prev_s = ni;
    }

    int kv_used = 0;
    int h_used = 1;
    int max_kv = max_t_rem < 16 ? max_t_rem : 16;
    int max_rounds = D_lim - 1;
    if (max_rounds > 6) max_rounds = 6;
    for (int r = 0; r < max_rounds && kv_used < max_kv && h_used < NC_DRAFT_TREE_H_CAP; r++) {
        int ord_r[NC_DRAFT_POOL_CAP];
        int n_or = pool_n - 1;
        for (int i = 0; i < n_or; i++) ord_r[i] = i + 1;
        for (int a = 1; a < n_or; a++) {
            int ku = ord_r[a];
            float kp = pool[ku].cum_prob;
            int kd = pool[ku].depth;
            int b = a;
            while (b > 0) {
                int pu = ord_r[b - 1];
                if (pool[pu].cum_prob > kp) break;
                if (pool[pu].cum_prob == kp && pool[pu].depth <= kd) break;
                ord_r[b] = pu;
                b--;
            }
            ord_r[b] = ku;
        }
        float p_cut = (n_or >= T_lim - 1) ? pool[ord_r[T_lim - 2]].cum_prob : 0.0f;
        float cur_rate = 0.0f;
        if (c->tree_c_tok > 0.0f) {
            int tmp_sel[NC_DRAFT_POOL_CAP];
            memset(tmp_sel, 0, sizeof(tmp_sel));
            tmp_sel[0] = 1;
            int sc = 1;
            float e_acc = 1.0f;
            float best_r = 1.0f / (c->tree_c_base + c->tree_c_rnd * (float)r + c->tree_c_tok);
            if (pool_n > 1) {
                tmp_sel[1] = 1;
                sc = 2;
                e_acc += pool[1].cum_prob;
                float rt = e_acc / (c->tree_c_base + c->tree_c_rnd * (float)r + c->tree_c_tok * 2.0f);
                if (rt > best_r) best_r = rt;
            }
            for (int i = 0; i < n_or && sc < T_lim; i++) {
                int u = ord_r[i];
                if (tmp_sel[u]) continue;
                if (pool[u].cum_prob < c->tree_p_verify) break;
                if (!tmp_sel[pool[u].parent]) continue;
                if (do_sample && pool[u].prev_sib >= 0 && !tmp_sel[pool[u].prev_sib]) continue;
                tmp_sel[u] = 1;
                sc++;
                e_acc += pool[u].cum_prob;
                float rt = e_acc / (c->tree_c_base + c->tree_c_rnd * (float)r + c->tree_c_tok * (float)sc);
                if (rt > best_r) best_r = rt;
            }
            cur_rate = best_r;
        }

        int qual[NC_DRAFT_POOL_CAP];
        int n_qual = 0;
        for (int u = 1; u < pool_n; u++) {
            if (pool[u].expanded) continue;
            if (pool[u].depth >= D_lim) continue;
            if (pool[u].tok == c->tk.eos_id) continue;
            if (pool[u].cum_prob < c->tree_p_expand) continue;
            if (pool[u].cum_prob < p_cut) continue;
            qual[n_qual++] = u;
        }
        if (n_qual == 0) break;

        for (int a = 1; a < n_qual; a++) {
            int ku = qual[a];
            float kp = pool[ku].cum_prob;
            int b = a;
            while (b > 0 && pool[qual[b - 1]].cum_prob < kp) { qual[b] = qual[b - 1]; b--; }
            qual[b] = ku;
        }

        if (c->tree_c_rnd > 0.0f && cur_rate > 0.0f) {
            float max_child_p = pool[qual[0]].cum_prob * c->tree_decay;
            if (max_child_p < cur_rate * (c->tree_c_rnd + c->tree_c_tok * 0.5f)) break;
        }

        int B = n_qual < c->tree_width ? n_qual : c->tree_width;
        if (B > 4) B = 4;
        if (kv_used + B > max_kv) B = max_kv - kv_used;
        if (h_used + B > NC_DRAFT_TREE_H_CAP) B = NC_DRAFT_TREE_H_CAP - h_used;
        if (do_sample && n_exp_q + B > 18) B = 18 - n_exp_q;
        if (B <= 0) break;

        int32_t r_toks[4];
        uint32_t r_hsrc[4], r_kmsk[4];
        for (int j = 0; j < B; j++) {
            int u = qual[j];
            pool[u].expanded = 1;
            pool[u].kv_slot = kv_used + j;
            pool[u].h_slot = h_used + j;
            pool[u].kv_anc_mask = pool[pool[u].parent].kv_anc_mask | (1u << (uint32_t)pool[u].kv_slot);
            r_toks[j] = pool[u].tok;
            r_hsrc[j] = (uint32_t)pool[pool[u].parent].h_slot;
            r_kmsk[j] = pool[u].kv_anc_mask;
        }
        if (radix) nc_radix_mark_dirty_mtp(radix, pos + (uint32_t)kv_used, (uint32_t)B);
        uint32_t rseq = 0;
        id<MTLCommandBuffer> rcb = nc_mtp_draft_batch_launch(
            c, (uint32_t)B, pos, (uint32_t)kv_used, (uint32_t)h_used,
            r_toks, r_hsrc, r_kmsk, k_out, (c->use_spin && prev_mtp_cb) ? &rseq : NULL);
        if (c->use_preencode && pre_cbs && pre_seqs && r == 0) {
            int t_cand = (hint_t >= 2 && hint_t <= T_lim) ? hint_t : T_lim;
            if (t_cand >= 2 && t_cand <= NC_MAX_SPEC_T && !pre_cbs[t_cand]) {
                pre_cbs[t_cand] = nc_preencode_verify_cb(c, (uint32_t)t_cand, pos, 1, sample_delta, &pre_seqs[t_cand]);
            }
        }
        nc_mtp_step_root_wait(c, rcb, rseq, prev_mtp_cb, gpu_mtp);
        kv_used += B;
        h_used += B;
        out->rounds_used++;

        for (int j = 0; j < B; j++) {
            int u = qual[j];
            int qid = (do_sample && n_exp_q < 18) ? n_exp_q++ : -1;
            int wc = 2;
            nc_spec_extract_children(c, j, k_out, wc, do_sample, temp, top_p, rng,
                                     qid >= 0 ? &exp_q[qid] : NULL, c_id, c_pr, &cn);
            pool[u].q_idx = qid;
            int ps = -1;
            float pe = pool[u].cum_prob;
            for (int ci = 0; ci < cn && pool_n < NC_DRAFT_POOL_CAP; ci++) {
                int ni = pool_n++;
                float step_p = do_sample ? ((ci == 0) ? sqrtf(c_pr[0]) : (0.30f * c_pr[ci])) : c_pr[ci];
                float eff = pool[u].cum_prob * step_p * c->tree_decay;
                if (eff > pool[u].cum_prob * 0.9999f) eff = pool[u].cum_prob * 0.9999f;
                if (do_sample && ci > 0 && eff > pe * 0.9999f) eff = pe * 0.9999f;
                pe = eff;
                pool[ni].tok = c_id[ci];
                pool[ni].parent = u;
                pool[ni].prev_sib = ps;
                pool[ni].depth = pool[u].depth + 1;
                pool[ni].step_prob = c_pr[ci];
                pool[ni].cum_prob = eff;
                pool[ni].q_idx = -1;
                ps = ni;
            }
        }
    }

    int order[NC_DRAFT_POOL_CAP];
    int n_ord = pool_n - 1;
    for (int i = 0; i < n_ord; i++) order[i] = i + 1;
    for (int a = 1; a < n_ord; a++) {
        int ku = order[a];
        float kp = pool[ku].cum_prob;
        int kd = pool[ku].depth;
        int b = a;
        while (b > 0) {
            int pu = order[b - 1];
            if (pool[pu].cum_prob > kp) break;
            if (pool[pu].cum_prob == kp && pool[pu].depth <= kd) break;
            order[b] = pu;
            b--;
        }
        order[b] = ku;
    }

    int sel[NC_DRAFT_POOL_CAP];
    int sel_seq[NC_MAX_SPEC_T];
    memset(sel, 0, sizeof(sel));
    sel[0] = 1;
    sel_seq[0] = 0;
    int sel_cnt = 1;
    if (pool_n > 1) {
        sel[1] = 1;
        sel_seq[1] = 1;
        sel_cnt = 2;
    }
    for (int i = 0; i < n_ord && sel_cnt < T_lim; i++) {
        int u = order[i];
        if (sel[u]) continue;
        if (pool[u].cum_prob < c->tree_p_verify) break;
        if (!sel[pool[u].parent]) continue;
        if (do_sample && pool[u].prev_sib >= 0 && !sel[pool[u].prev_sib]) continue;
        sel[u] = 1;
        sel_seq[sel_cnt++] = u;
    }

    if (c->tree_c_tok > 0.0f && sel_cnt > 2) {
        float c_fix = c->tree_c_base + c->tree_c_rnd * (float)out->rounds_used;
        float e_acc = 1.0f + pool[sel_seq[1]].cum_prob;
        float best_score = e_acc / (c_fix + c->tree_c_tok * 2.0f);
        int best_k = 2;
        for (int k = 3; k <= sel_cnt; k++) {
            e_acc += pool[sel_seq[k - 1]].cum_prob;
            float sc = e_acc / (c_fix + c->tree_c_tok * (float)k);
            if (sc > best_score) {
                best_score = sc;
                best_k = k;
            }
        }
        for (int k = best_k; k < sel_cnt; k++) sel[sel_seq[k]] = 0;
    }

    nc_tree_dfs_emit(pool, pool_n, sel, exp_q, 0, -1, 0, out);
    nc_tree_build_tmeta(out->T, out->v_parent, out->tmeta);
}

static int nc_spec_verify_tree(const nc_ctx_t *c, const nc_tree_plan_t *plan,
                               const int32_t *v_pred, int do_sample,
                               float temp, float top_p, uint64_t *rng,
                               int *out_win_path, int32_t *out_acc_pred)
{
    int cur = 0;
    int n_acc = 0;
    for (;;) {
        out_win_path[n_acc] = cur;
        int n_ch = plan->v_ch_cnt[cur];
        if (!do_sample) {
            int32_t pred = v_pred[cur];
            int matched = -1;
            for (int ci = 0; ci < n_ch; ci++) {
                int ch = plan->v_ch[cur][ci];
                if (plan->v_ids[ch] == pred) { matched = ch; break; }
            }
            out_acc_pred[n_acc++] = pred;
            if (matched < 0 || pred == c->tk.eos_id || n_acc >= NC_MAX_SPEC_T) break;
            cur = matched;
        } else {
            nc_dist_t p_res;
            nc_build_dist_fast(c, cur, temp, top_p, &p_res);
            int matched = -1;
            int32_t chosen = -1;
            if (n_ch > 0 && cur < NC_MAX_TREE_T && plan->has_q[cur]) {
                nc_dist_t q_cur = plan->node_q[cur];
                for (int ci = 0; ci < n_ch; ci++) {
                    int ch = plan->v_ch[cur][ci];
                    int32_t cid = plan->v_ids[ch];
                    float pc = nc_dist_prob(&p_res, cid);
                    float qc = nc_dist_prob(&q_cur, cid);
                    float ratio = (qc > 1e-12f) ? (pc / qc) : 0.0f;
                    if (ratio > 1.0f) ratio = 1.0f;
                    float u = nc_rng_f32(rng);
                    if (qc > 0.0f && u < ratio) {
                        matched = ch;
                        chosen = cid;
                        break;
                    }
                    nc_dist_residual(&p_res, &q_cur);
                    if (ci + 1 < n_ch) nc_dist_remove_and_renorm(&q_cur, cid);
                }
            } else if (n_ch == 1) {
                int ch = plan->v_ch[cur][0];
                int acc = 0;
                chosen = nc_spec_accept_or_sample(&p_res, plan->v_ids[ch], rng, &acc);
                if (acc) matched = ch;
            }
            if (matched < 0 && chosen < 0) chosen = nc_sample_dist(&p_res, rng);
            out_acc_pred[n_acc++] = chosen;
            if (matched < 0 || chosen == c->tk.eos_id || n_acc >= NC_MAX_SPEC_T) break;
            cur = matched;
        }
    }
    return n_acc;
}

typedef struct {
    int32_t  mtp_d0;
    int      mtp_has_d0;
    uint32_t mtp_pos;
    uint32_t mtp_pending;
    int32_t  mtp_pending_ids[NC_MTP_PENDING_CAP];
    int      sam_streak;
    int      sam_miss_streak;
    int      sam_budget;
    int      in_think;
    int      sam_steps;
    int      tree_steps;
    int      mtp_lazy_skips;
    int      sam_drafted;
    int      sam_accepted;
    int      tree_drafted;
    int      tree_accepted;
} nc_hybrid_spec_t;

static inline int32_t nc_draft_root_top1(const nc_ctx_t *c)
{
    return nc_draft_map_id(c, ((const int32_t *)c->b_topk_toks.contents)[0]);
}

static void nc_sam_state_init(nc_ctx_t *c, nc_hybrid_spec_t *st, const int32_t *prompt_ids,
                              size_t n_prompt, int32_t first_tok, uint32_t pos)
{
    memset(st, 0, sizeof(*st));
    st->mtp_d0 = c->use_mtp ? nc_draft_root_top1(c) : -1;
    st->mtp_has_d0 = c->use_mtp ? 1 : 0;
    st->mtp_pos = pos;
    st->sam_budget = 7;
    if (st->sam_budget > c->ngram_max_draft) st->sam_budget = c->ngram_max_draft;
    int think = 0;
    for (size_t i = n_prompt; i > 0; i--) {
        if (prompt_ids[i - 1] == 34) { think = 1; break; }
        if (prompt_ids[i - 1] == 35 || prompt_ids[i - 1] == 4 || prompt_ids[i - 1] == 2) { think = 0; break; }
    }
    if (first_tok == 34) think = 1;
    else if (first_tok == 35) think = 0;
    st->in_think = think;
    if (c->use_ngram) {
        int warm_ok = 0;
        if (c->sam_raw_prompt && c->sam_raw_len > 0 && c->sam_raw_len <= n_prompt &&
            c->sam.undo_active &&
            (c->sam_raw_len == n_prompt ||
             (c->sam_raw_prompt[c->sam_raw_len - 1] >= 0 &&
              (uint32_t)c->sam_raw_prompt[c->sam_raw_len - 1] < c->tk.vocab_size &&
              c->tk.entries[c->sam_raw_prompt[c->sam_raw_len - 1]].is_special)) &&
            memcmp(c->sam_raw_prompt, prompt_ids, c->sam_raw_len * sizeof(int32_t)) == 0 &&
            nc_sam_rollback(&c->sam) == 0) {
            size_t delta = n_prompt - c->sam_raw_len;
            if (delta > 0) {
                size_t max_c = delta * 4 + 64;
                int32_t *cbuf = malloc(max_c * sizeof(int32_t));
                if (cbuf) {
                    size_t nc = tekken_canonicalize_ids(&c->tk, prompt_ids + c->sam_raw_len, delta, cbuf, max_c);
                    nc_sam_append_batch(&c->sam, cbuf, nc);
                    free(cbuf);
                }
            }
            nc_sam_checkpoint(&c->sam);
            warm_ok = 1;
        }
        if (!warm_ok) {
            size_t max_c = n_prompt * 4 + 64;
            int32_t *cbuf = malloc(max_c * sizeof(int32_t));
            if (cbuf) {
                size_t nc = tekken_canonicalize_ids(&c->tk, prompt_ids, n_prompt, cbuf, max_c);
                nc_sam_sync_prompt(&c->sam, cbuf, nc);
                free(cbuf);
            } else {
                nc_sam_sync_prompt(&c->sam, prompt_ids, n_prompt);
            }
        }
        if (n_prompt > c->sam_raw_cap) {
            size_t ncap = n_prompt + 4096;
            int32_t *np = realloc(c->sam_raw_prompt, ncap * sizeof(int32_t));
            if (np) {
                c->sam_raw_prompt = np;
                c->sam_raw_cap = ncap;
            }
        }
        if (c->sam_raw_prompt && n_prompt <= c->sam_raw_cap) {
            memcpy(c->sam_raw_prompt, prompt_ids, n_prompt * sizeof(int32_t));
            c->sam_raw_len = n_prompt;
        } else {
            c->sam_raw_len = 0;
        }
        if (first_tok >= 0) nc_sam_append(&c->sam, first_tok);
    }
}

static void nc_sam_flush_mtp_root(nc_ctx_t *c, nc_radix_cache_t *radix, nc_hybrid_spec_t *st,
                                  int compute_logits, uint32_t k_draft,
                                  __strong id<MTLCommandBuffer> *prev_mtp_cb, double *out_gpu_mtp)
{
    if (!c->use_mtp || st->mtp_pending == 0) return;
    if (radix) nc_radix_mark_dirty_mtp(radix, st->mtp_pos, st->mtp_pending);
    nc_mtp_step_root(c, st->mtp_pending_ids, st->mtp_pending, st->mtp_pos,
                     c->b_mtp_pending_h, 0, compute_logits, k_draft,
                     -1, 0, NULL, prev_mtp_cb, out_gpu_mtp);
    if (compute_logits) {
        st->mtp_d0 = nc_draft_root_top1(c);
        st->mtp_has_d0 = 1;
    }
    st->mtp_pos += st->mtp_pending;
    st->mtp_pending = 0;
}

static void nc_spec_fill_sam_plan(int32_t cur_tok, const int32_t *draft, int want, nc_tree_plan_t *out)
{
    memset(out, 0, sizeof(*out));
    out->T = want + 1;
    out->is_tree = 0;
    out->from_sam = 1;
    out->max_depth = want;
    out->rounds_used = 0;
    out->v_ids[0] = cur_tok;
    out->v_parent[0] = -1;
    out->v_tree_mask[0] = 1u;
    for (int d = 0; d < want; d++) {
        int vt = d + 1;
        out->v_ids[vt] = draft[d];
        out->v_parent[vt] = d;
        out->v_tree_mask[vt] = out->v_tree_mask[d] | (1u << (uint32_t)vt);
        out->v_ch_cnt[d] = 1;
        out->v_ch[d][0] = vt;
    }
    if (out->T <= NC_MAX_TREE_T) nc_tree_build_tmeta(out->T, out->v_parent, out->tmeta);
}

static int nc_spec_try_sam_plan(nc_ctx_t *c, nc_radix_cache_t *radix, nc_hybrid_spec_t *st,
                                int32_t cur_tok, int max_depth_rem, int max_t_rem,
                                uint32_t k_draft,
                                __strong id<MTLCommandBuffer> *prev_mtp_cb, double *gpu_mtp,
                                nc_tree_plan_t *out)
{
    int ng_cap = c->ngram_max_draft;
    if (ng_cap > max_depth_rem) ng_cap = max_depth_rem;
    if (ng_cap > max_t_rem - 1) ng_cap = max_t_rem - 1;
    if (ng_cap > NC_MAX_SPEC_T - 1) ng_cap = NC_MAX_SPEC_T - 1;
    if (c->gdn_mode == 0 && ng_cap > NC_MAX_TREE_T - 1) ng_cap = NC_MAX_TREE_T - 1;

    int pen = (st->sam_miss_streak >= 2) ? 2 : (st->sam_miss_streak == 1 ? 1 : 0);
    int min_dir = st->in_think ? 8 : (c->ngram_min_match + pen);
    int min_lazy = st->in_think ? 9 : (c->ngram_lazy_min + pen);
    int allow_seed = st->in_think ? 0 : c->ngram_mtp_seed;

    int32_t ng_dir[NC_MAX_SPEC_T];
    int32_t ng_aft[NC_MAX_SPEC_T];
    int32_t draft[NC_MAX_SPEC_T];
    nc_sam_match_t dm = { 0, -1, 0, 0, 0 };
    nc_sam_match_t am = { 0, -1, 0, 0, 0 };

    if (c->use_ngram && ng_cap > 0) {
        dm = nc_sam_draft_direct(&c->sam, 2, ng_cap, ng_dir);
        int think_ok = (!st->in_think) || (dm.consistent && (dm.occ_count == 1 || dm.match_len >= 10));

        if (!st->mtp_has_d0 && dm.n_draft >= 4 && think_ok &&
            ((dm.match_len >= min_lazy && (dm.consistent || (!st->in_think && (dm.match_len >= min_lazy + 1 || st->sam_streak >= 1)))) ||
             (!st->in_think && st->sam_streak >= 1 && dm.consistent && dm.match_len >= 6 + pen))) {
            int want = 7;
            if (dm.match_len >= 10 && dm.occ_count == 1 && st->sam_miss_streak == 0) {
                want = ng_cap;
            } else if (st->sam_streak >= 1 && dm.match_len >= 8 && st->sam_budget >= 11) {
                want = st->sam_budget;
            }
            if (want > dm.n_draft) want = dm.n_draft;
            if (want > ng_cap) want = ng_cap;
            if (want >= 4) {
                nc_spec_fill_sam_plan(cur_tok, ng_dir, want, out);
                return 1;
            }
        } else if (st->mtp_has_d0 && dm.n_draft >= 3 && ng_dir[0] == st->mtp_d0 && think_ok &&
                   dm.match_len >= min_dir && (dm.consistent || (!st->in_think && dm.match_len >= 5))) {
            int want;
            if (dm.match_len >= 10 && dm.occ_count == 1 && st->sam_miss_streak == 0) {
                want = ng_cap;
            } else if (dm.match_len >= 8 && (dm.consistent || st->sam_streak >= 1) && st->sam_budget >= 11) {
                want = st->sam_budget;
            } else if (dm.match_len >= 6 || (dm.match_len >= 5 && dm.occ_count == 1) || st->sam_streak >= 1) {
                want = 7;
            } else {
                want = 5;
            }
            if (want > dm.n_draft) want = dm.n_draft;
            if (want > ng_cap) want = ng_cap;
            if (want >= 3) {
                nc_spec_fill_sam_plan(cur_tok, ng_dir, want, out);
                return 1;
            }
        } else if (st->mtp_has_d0 && dm.n_draft >= 5 && dm.match_len >= 9 && think_ok &&
                   dm.consistent && pen == 0 && st->sam_streak >= 1) {
            int want = (dm.match_len >= 10 && dm.occ_count == 1) ? ng_cap
                     : ((dm.match_len >= 10 && st->sam_budget >= 11) ? st->sam_budget : 7);
            if (want > dm.n_draft) want = dm.n_draft;
            if (want > ng_cap) want = ng_cap;
            if (want >= 5) {
                nc_spec_fill_sam_plan(cur_tok, ng_dir, want, out);
                return 1;
            }
        } else if (st->mtp_has_d0 && allow_seed && ng_cap > 2) {
            am = nc_sam_draft_after(&c->sam, &st->mtp_d0, 1, 3, ng_cap - 1, ng_aft);
            if (am.n_draft >= 2 && am.match_len >= c->ngram_seed_min + pen &&
                (am.consistent || am.match_len >= 7)) {
                int want;
                if (am.match_len >= 10 && am.occ_count == 1 && st->sam_miss_streak == 0) {
                    want = ng_cap;
                } else if (am.match_len >= 9 && am.consistent && st->sam_streak >= 1 && st->sam_budget >= 11) {
                    want = st->sam_budget;
                } else if ((am.match_len >= 6 && am.occ_count == 1) || am.match_len >= 7 || st->sam_streak >= 1) {
                    want = 7;
                } else {
                    want = 5;
                }
                if (want > am.n_draft + 1) want = am.n_draft + 1;
                if (want > ng_cap) want = ng_cap;
                if (want >= 3) {
                    draft[0] = st->mtp_d0;
                    memcpy(draft + 1, ng_aft, (size_t)(want - 1) * sizeof(int32_t));
                    nc_spec_fill_sam_plan(cur_tok, draft, want, out);
                    return 1;
                }
            }
        }
    }

    if (!st->mtp_has_d0) {
        nc_sam_flush_mtp_root(c, radix, st, 1, k_draft, prev_mtp_cb, gpu_mtp);
        if (c->use_ngram && ng_cap > 2) {
            int think_ok = (!st->in_think) || (dm.consistent && (dm.occ_count == 1 || dm.match_len >= 10));
            if (dm.n_draft >= 3 && ng_dir[0] == st->mtp_d0 && think_ok &&
                dm.match_len >= min_dir && (dm.consistent || (!st->in_think && dm.match_len >= 5))) {
                int want = (dm.match_len >= 10 && dm.occ_count == 1 && st->sam_miss_streak == 0) ? ng_cap
                         : ((dm.match_len >= 8 && (dm.consistent || st->sam_streak >= 1) && st->sam_budget >= 11)
                            ? st->sam_budget : ((dm.match_len >= 6 || (dm.match_len >= 5 && dm.occ_count == 1) || st->sam_streak >= 1) ? 7 : 5));
                if (want > dm.n_draft) want = dm.n_draft;
                if (want > ng_cap) want = ng_cap;
                if (want >= 3) {
                    nc_spec_fill_sam_plan(cur_tok, ng_dir, want, out);
                    return 1;
                }
            }
            if (allow_seed) {
                am = nc_sam_draft_after(&c->sam, &st->mtp_d0, 1, 3, ng_cap - 1, ng_aft);
                if (am.n_draft >= 2 && am.match_len >= c->ngram_seed_min + pen &&
                    (am.consistent || am.match_len >= 7)) {
                    int want = (am.match_len >= 10 && am.occ_count == 1 && st->sam_miss_streak == 0) ? ng_cap
                             : ((am.match_len >= 9 && am.consistent && st->sam_streak >= 1 && st->sam_budget >= 11)
                                ? st->sam_budget : (((am.match_len >= 6 && am.occ_count == 1) || am.match_len >= 7 || st->sam_streak >= 1) ? 7 : 5));
                    if (want > am.n_draft + 1) want = am.n_draft + 1;
                    if (want > ng_cap) want = ng_cap;
                    if (want >= 3) {
                        draft[0] = st->mtp_d0;
                        memcpy(draft + 1, ng_aft, (size_t)(want - 1) * sizeof(int32_t));
                        nc_spec_fill_sam_plan(cur_tok, draft, want, out);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static int nc_sam_update_after_verify(nc_ctx_t *c, nc_hybrid_spec_t *st, const int32_t *acc_pred,
                                      int k, int cur_d, int from_sam, uint32_t pos)
{
    uint32_t n_acc = (uint32_t)(k + 1);
    for (uint32_t j = 0; j < n_acc; j++) {
        if (acc_pred[j] == 34) st->in_think = 1;
        else if (acc_pred[j] == 35) st->in_think = 0;
    }
    if (c->use_ngram) {
        nc_sam_append_batch(&c->sam, acc_pred, n_acc);
    }
    if (from_sam) {
        st->sam_steps++;
        st->sam_drafted += cur_d;
        st->sam_accepted += k;
    } else {
        st->tree_steps++;
        st->tree_drafted += cur_d;
        st->tree_accepted += k;
    }
    if (c->ngram_trace) {
        fprintf(stderr, "[sam_trace] pos=%u src=%s d=%d k=%d mlen=%d occ=%d streak=%d bud=%d pend=%u\n",
                pos, from_sam ? "SAM" : "TREE", cur_d, k, c->sam.last_match_len,
                c->sam.last_match_occ, st->sam_streak, st->sam_budget, st->mtp_pending);
    }
    if (from_sam) {
        if (k >= 6 && cur_d >= 7) {
            st->sam_streak++;
            st->sam_miss_streak = 0;
            st->sam_budget = c->ngram_max_draft;
        } else if (k >= 5 && cur_d >= 5) {
            st->sam_streak++;
            st->sam_miss_streak = 0;
            int nb = (c->sam.last_match_len >= 10 && c->sam.last_match_occ <= 2) ? c->ngram_max_draft
                   : ((st->sam_budget < 11) ? 11 : c->ngram_max_draft);
            if (nb > c->ngram_max_draft) nb = c->ngram_max_draft;
            st->sam_budget = nb;
        } else if (k >= 4 && k * 2 >= cur_d) {
            st->sam_streak++;
            st->sam_miss_streak = 0;
            if (st->sam_streak >= 2 && st->sam_budget < 11) {
                int nb = 11;
                if (nb > c->ngram_max_draft) nb = c->ngram_max_draft;
                st->sam_budget = nb;
            }
        } else if (k >= 3) {
            st->sam_miss_streak = 0;
            if (st->sam_budget > 7) st->sam_budget = 7;
        } else if (k >= 2) {
            st->sam_streak = 0;
            st->sam_miss_streak = 0;
            st->sam_budget = 7;
        } else {
            st->sam_streak = 0;
            st->sam_miss_streak++;
            st->sam_budget = 7;
        }
    } else {
        st->sam_streak = 0;
        if (st->sam_miss_streak > 0) st->sam_miss_streak--;
        if (st->sam_budget > 7) st->sam_budget = 7;
    }
    int avail = (c->sam.last_match_end >= 0 && c->sam.last_match_end < (int32_t)c->sam.seq_len - 1)
              ? ((int32_t)c->sam.seq_len - 1 - c->sam.last_match_end) : 0;
    int lazy_req = st->in_think ? 9 : c->ngram_lazy_min;
    return (avail >= 6 && st->sam_miss_streak == 0) &&
           ((from_sam && k >= 4 && c->sam.last_match_len >= lazy_req) ||
            (k >= 3 && c->sam.last_match_len >= lazy_req + 1 && c->sam.last_match_occ <= 4));
}

@interface NCEngineBox : NSObject {
@public
    nc_ctx_t c;
}
@end
@implementation NCEngineBox
@end

typedef struct {
    const int32_t *prompt_ids;
    size_t n_prompt;
    nc_gen_params_t params;
    nc_gen_stats_t stats;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int32_t *tok_ids;
    double *tok_dt;
    size_t tok_head;
    size_t tok_tail;
    size_t tok_cap;
    int done;
    int cancelled;
    int rc;
    int slot;
    uint32_t pos;
    int32_t next_tok;
    int n_gen;
    int max_new;
    float temp;
    float top_p;
    int do_sample;
    uint64_t rng;
    double t_pf;
    double t_dec0;
    double gpu_dec;
    int stop_reason;
    size_t cached_prefix;
    size_t new_prefill;
} nc_req_t;

struct nc_engine {
    void *box;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t worker;
    int shutdown;
    nc_req_t *pending[64];
    int n_pending;
    char dev_name[128];
    char quant_name[32];
    int32_t *live_ids;
    size_t live_len;
    size_t live_cap;
    nc_radix_cache_t *radix;
};

static void *nc_worker_main(void *arg);

static void nc_find_system_boundaries(const int32_t *ids, size_t n_prompt,
                                      size_t *out_sys_end, size_t *out_tools_end)
{
    size_t hdr_end = 0;
    size_t sys_end = 0;
    size_t scan_lim = n_prompt < 16384 ? n_prompt : 16384;
    for (size_t i = 0; i < scan_lim; i++) {
        if (ids[i] == 3) {
            break;
        }
        if (ids[i] == 18 && sys_end == 0) {
            sys_end = i + 1;
        }
        if (ids[i] == 6 || ids[i] == 37) {
            hdr_end = i + 1;
        }
    }
    if (sys_end < 32 || sys_end >= n_prompt) sys_end = 0;
    if (hdr_end < 32 || hdr_end >= n_prompt) hdr_end = 0;
    if (sys_end > 0 && hdr_end > 0 && (hdr_end - sys_end) < 128) sys_end = 0;
    *out_sys_end = sys_end;
    *out_tools_end = hdr_end;
}

nc_engine_t *nc_engine_create(const char *model_dir, const char *shader_path,
                              uint32_t max_ctx, int n_draft)
{
    @autoreleasepool {
        NCEngineBox *box = [NCEngineBox new];
        if (!box) return NULL;
        const char *dbg_env = getenv("MLXASM_NC_DEBUG");
        int eff_draft = (dbg_env && atoi(dbg_env) > 0) ? 0 : n_draft;
        if (nc_init(&box->c, model_dir, shader_path, max_ctx, eff_draft) != 0) {
            nc_destroy(&box->c);
            return NULL;
        }
        nc_alloc_scratch(&box->c, 64);
        nc_engine_t *eng = calloc(1, sizeof(nc_engine_t));
        if (!eng) {
            nc_destroy(&box->c);
            return NULL;
        }
        eng->box = (void *)CFBridgingRetain(box);
        pthread_mutex_init(&eng->mu, NULL);
        pthread_cond_init(&eng->cv, NULL);
        snprintf(eng->dev_name, sizeof(eng->dev_name), "%s", box->c.dev.name.UTF8String);
        const char *qn = box->c.qmode == NC_Q_BF16 ? "BF16+MXFP4"
                       : (box->c.qmode == NC_Q_Q8 ? "Q8+MXFP4" : "Q4A+MXFP4");
        snprintf(eng->quant_name, sizeof(eng->quant_name), "%s", qn);
        eng->live_cap = box->c.max_ctx;
        eng->live_ids = malloc(eng->live_cap * sizeof(int32_t));

        nc_radix_hw_t rhw;
        memset(&rhw, 0, sizeof(rhw));
        rhw.max_ctx = box->c.max_ctx;
        for (int li = 0; li < NC_NLAYERS; li++) {
            nc_layer_t *ly = &box->c.layers[li];
            if (ly->kind == '*' && ly->k_cache && ly->v_cache && rhw.n_kv_bufs + 2 <= NC_RADIX_MAX_KV_BUFS) {
                size_t kv_div = (box->c.kv_mode == NC_KV_FP16) ? ((size_t)box->c.max_ctx * NC_MAX_SLOTS) : (size_t)box->c.max_ctx;
                rhw.kv_bufs[rhw.n_kv_bufs].ptr = ly->k_cache.contents;
                rhw.kv_bufs[rhw.n_kv_bufs].stride = ly->k_cache.length / kv_div;
                rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 0;
                rhw.n_kv_bufs++;
                rhw.kv_bufs[rhw.n_kv_bufs].ptr = ly->v_cache.contents;
                rhw.kv_bufs[rhw.n_kv_bufs].stride = ly->v_cache.length / kv_div;
                rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 0;
                rhw.n_kv_bufs++;
                if (ly->k_scale && ly->v_scale && rhw.n_kv_bufs + 2 <= NC_RADIX_MAX_KV_BUFS) {
                    rhw.kv_bufs[rhw.n_kv_bufs].ptr = ly->k_scale.contents;
                    rhw.kv_bufs[rhw.n_kv_bufs].stride = ly->k_scale.length / box->c.max_ctx;
                    rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 0;
                    rhw.n_kv_bufs++;
                    rhw.kv_bufs[rhw.n_kv_bufs].ptr = ly->v_scale.contents;
                    rhw.kv_bufs[rhw.n_kv_bufs].stride = ly->v_scale.length / box->c.max_ctx;
                    rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 0;
                    rhw.n_kv_bufs++;
                }
            }
        }
        if (box->c.use_mtp && box->c.mtp_layer.k_cache && box->c.mtp_layer.v_cache &&
            rhw.n_kv_bufs + 2 <= NC_RADIX_MAX_KV_BUFS) {
            rhw.kv_bufs[rhw.n_kv_bufs].ptr = box->c.mtp_layer.k_cache.contents;
            rhw.kv_bufs[rhw.n_kv_bufs].stride = box->c.mtp_layer.k_cache.length / box->c.max_ctx;
            rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 1;
            rhw.n_kv_bufs++;
            rhw.kv_bufs[rhw.n_kv_bufs].ptr = box->c.mtp_layer.v_cache.contents;
            rhw.kv_bufs[rhw.n_kv_bufs].stride = box->c.mtp_layer.v_cache.length / box->c.max_ctx;
            rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 1;
            rhw.n_kv_bufs++;
            if (box->c.mtp_layer.k_scale && box->c.mtp_layer.v_scale &&
                rhw.n_kv_bufs + 2 <= NC_RADIX_MAX_KV_BUFS) {
                rhw.kv_bufs[rhw.n_kv_bufs].ptr = box->c.mtp_layer.k_scale.contents;
                rhw.kv_bufs[rhw.n_kv_bufs].stride = box->c.mtp_layer.k_scale.length / box->c.max_ctx;
                rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 1;
                rhw.n_kv_bufs++;
                rhw.kv_bufs[rhw.n_kv_bufs].ptr = box->c.mtp_layer.v_scale.contents;
                rhw.kv_bufs[rhw.n_kv_bufs].stride = box->c.mtp_layer.v_scale.length / box->c.max_ctx;
                rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 1;
                rhw.n_kv_bufs++;
            }
        }
        rhw.n_gdp = box->c.n_gdp;
        rhw.gdp_s_bytes = (size_t)NC_GDP_H * NC_GDP_V * NC_GDP_K * sizeof(float);
        rhw.gdp_c_bytes = (size_t)NC_GDP_QKV_C * 3 * sizeof(float);
        rhw.h_final_bytes = (size_t)NC_DIM * sizeof(float);
        for (int g = 0; g < box->c.n_gdp; g++) {
            nc_layer_t *ly = &box->c.layers[box->c.gdp_layers[g]];
            rhw.gdp_S[g] = ly->gdp_S.contents;
            rhw.gdp_conv[g] = ly->gdp_conv.contents;
        }
        size_t kv_mb = 1024;
        const char *kv_env = getenv("MLXASM_RADIX_KV_MB");
        if (kv_env && atoi(kv_env) >= 64) kv_mb = (size_t)atoi(kv_env);
        rhw.max_kv_bytes = kv_mb * 1024ULL * 1024ULL;
        int gdn_slots = 32;
        const char *gdn_env = getenv("MLXASM_RADIX_GDN_SLOTS");
        if (gdn_env && atoi(gdn_env) >= 4) gdn_slots = atoi(gdn_env);
        rhw.max_gdn_slots = gdn_slots;
        eng->radix = nc_radix_create(&rhw);
        pthread_create(&eng->worker, NULL, nc_worker_main, eng);
        return eng;
    }
}

void nc_engine_destroy(nc_engine_t *eng)
{
    if (!eng) return;
    pthread_mutex_lock(&eng->mu);
    eng->shutdown = 1;
    pthread_cond_broadcast(&eng->cv);
    pthread_mutex_unlock(&eng->mu);
    pthread_join(eng->worker, NULL);
    nc_radix_destroy(eng->radix);
    eng->radix = NULL;
    free(eng->live_ids);
    @autoreleasepool {
        if (eng->box) {
            NCEngineBox *box = (__bridge_transfer NCEngineBox *)eng->box;
            nc_destroy(&box->c);
            eng->box = NULL;
        }
    }
    pthread_cond_destroy(&eng->cv);
    pthread_mutex_destroy(&eng->mu);
    free(eng);
}

uint32_t nc_engine_max_ctx(const nc_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    return box->c.max_ctx;
}

const char *nc_engine_device_name(const nc_engine_t *eng)
{
    return eng ? eng->dev_name : "";
}

const char *nc_engine_quant_name(const nc_engine_t *eng)
{
    return eng ? eng->quant_name : "";
}

int nc_engine_use_mtp(const nc_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    return box->c.use_mtp;
}

int nc_engine_n_draft(const nc_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    return box->c.n_draft;
}

size_t nc_engine_tokenize(const nc_engine_t *eng, const char *text, size_t len,
                          int32_t *out_ids, size_t max_out, int allow_special)
{
    if (!eng || !eng->box) return 0;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    return tekken_encode(&box->c.tk, text, len, out_ids, max_out, allow_special);
}

size_t nc_engine_detokenize(const nc_engine_t *eng, int32_t id, char *buf, size_t cap)
{
    if (!eng || !eng->box) return 0;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    return tekken_decode(&box->c.tk, id, buf, cap);
}

static inline int nc_calc_draft(int n_draft, int n_gen, int max_new, uint32_t pos, uint32_t max_ctx)
{
    int rem = max_new - n_gen;
    if (rem <= 0 || pos >= max_ctx) return -1;
    int d = n_draft;
    if (d > rem - 1) d = rem - 1;
    if (pos + (uint32_t)d >= max_ctx) d = (int)(max_ctx - pos) - 1;
    if (d < 0) d = 0;
    return d;
}

static int nc_engine_generate_single(nc_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                                     const nc_gen_params_t *params, nc_token_cb cb, void *user_ctx,
                                     nc_gen_stats_t *out_stats)
{
    if (!eng || !eng->box || !prompt_ids || n_prompt == 0) return -1;
    @autoreleasepool {
        NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
        nc_ctx_t *c = &box->c;
        if (n_prompt >= c->max_ctx) {
            return -1;
        }

        int max_new = (params && params->max_tokens > 0) ? params->max_tokens : 2048;
        float temp = params ? params->temperature : 0.0f;
        float top_p = (params && params->top_p > 0.0f) ? params->top_p : 1.0f;
        int do_sample = (temp > 1e-5f);
        uint64_t rng = (params && params->seed != 0) ? params->seed : 0;
        if (rng == 0) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            rng = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uint64_t)(uintptr_t)&rng;
            if (rng == 0) rng = 0x9e3779b97f4a7c15ULL;
        }

        nc_radix_match_t rmatch = { NULL, 0, 0 };
        if (eng->radix) {
            rmatch = nc_radix_match(eng->radix, prompt_ids, n_prompt);
        }
        size_t cached_prefix = rmatch.cached_len;
        nc_radix_restore_stats_t rstats = {0};
        if (rmatch.best_node) {
            nc_radix_pin_path(rmatch.best_node);
        }

        double t_pf0 = nc_now();
        double gpu_pf = 0.0;
        int32_t next = -1;
        uint32_t k_draft = do_sample ? NC_DRAFT_TOPK_SAMPLE : NC_DRAFT_TOPK_GREEDY;
        if (c->use_mtp) nc_draft_shortlist_prepare(c, prompt_ids, n_prompt);

        if (rmatch.best_node && cached_prefix > 0) {
            nc_alloc_scratch(c, (n_prompt > cached_prefix) ? (n_prompt - cached_prefix) : 64);
            if (nc_radix_restore(eng->radix, rmatch.best_node, (float *)c->b_h_final.contents, &rstats) != 0) {
                nc_reset_states(c);
                nc_radix_mark_gdn_dirty(eng->radix);
                cached_prefix = 0;
                nc_alloc_scratch(c, n_prompt);
            } else {
                c->gdp_rep_parity = 0;
                c->gdp_pending_n = 0;
                c->gdp_commit_n = 0;
            }
        } else {
            nc_reset_states(c);
            if (eng->radix) nc_radix_mark_gdn_dirty(eng->radix);
            cached_prefix = 0;
            nc_alloc_scratch(c, n_prompt);
        }

        if (eng->live_ids) {
            memcpy(eng->live_ids, prompt_ids, n_prompt * sizeof(int32_t));
            eng->live_len = n_prompt;
        }
        size_t new_prefill = n_prompt - cached_prefix;
        uint32_t pos = (uint32_t)cached_prefix;

        if (new_prefill == 0) {
            next = nc_run_lm_head_only(c, &gpu_pf);
            if (do_sample) {
                nc_dist_t d0;
                nc_build_dist((const float *)c->b_logits.contents, temp, top_p, &d0);
                next = nc_sample_dist(&d0, &rng);
            }
            if (c->use_mtp) {
                nc_draft_shortlist_add(c, next);
                if (eng->radix) nc_radix_mark_dirty_mtp(eng->radix, pos - 1, 1);
                nc_mtp_step_root(c, &next, 1, pos - 1, c->b_h_final, 0, 1, k_draft, -1, 0, NULL, NULL, &gpu_pf);
            }
        } else {
            if (c->use_mtp && cached_prefix > 0) {
                if (eng->radix) nc_radix_mark_dirty_mtp(eng->radix, pos - 1, 1);
                nc_mtp_step_root(c, &prompt_ids[pos], 1, pos - 1, c->b_h_final, 0, 0, k_draft, -1, 0, NULL, NULL, &gpu_pf);
            }
            size_t sys_end = 0, tools_end = 0;
            nc_find_system_boundaries(prompt_ids, n_prompt, &sys_end, &tools_end);
            size_t lcp_split = (rmatch.lcp_len > cached_prefix && rmatch.lcp_len < n_prompt) ? rmatch.lcp_len : 0;
            size_t last_ckpt_pos = cached_prefix;
            int32_t *mtp_ids = c->use_mtp ? malloc(c->pf_chunk * sizeof(int32_t)) : NULL;

            while (pos < n_prompt) {
                size_t end = (size_t)pos + c->pf_chunk;
                if (end > n_prompt) end = n_prompt;
                int want_ckpt = 0;
                int ckpt_prio = NC_RADIX_PRIO_STRIDE;

                if (sys_end > (size_t)pos && sys_end <= end && sys_end < n_prompt) {
                    end = sys_end;
                    want_ckpt = 1;
                    ckpt_prio = NC_RADIX_PRIO_SYSTEM;
                }
                if (tools_end > (size_t)pos && tools_end <= end && tools_end < n_prompt) {
                    end = tools_end;
                    want_ckpt = 1;
                    ckpt_prio = NC_RADIX_PRIO_SYSTEM;
                }
                if (lcp_split > (size_t)pos && lcp_split <= end && lcp_split < n_prompt) {
                    if (lcp_split < end) {
                        end = lcp_split;
                        want_ckpt = 1;
                        ckpt_prio = NC_RADIX_PRIO_BRANCH;
                    } else {
                        want_ckpt = 1;
                        if (ckpt_prio < NC_RADIX_PRIO_BRANCH) ckpt_prio = NC_RADIX_PRIO_BRANCH;
                    }
                }
                if (!want_ckpt && end < n_prompt) {
                    size_t scan_lo = (size_t)pos + 256;
                    if (scan_lo < end) {
                        for (size_t i = end; i > scan_lo; i--) {
                            int32_t tid = prompt_ids[i - 1];
                            if (tid == 4 || tid == 8 || tid == 2) {
                                end = i;
                                want_ckpt = 1;
                                ckpt_prio = NC_RADIX_PRIO_BRANCH;
                                break;
                            }
                        }
                    }
                }
                if (!want_ckpt && end < n_prompt && (end - last_ckpt_pos >= 2048)) {
                    want_ckpt = 1;
                    ckpt_prio = NC_RADIX_PRIO_STRIDE;
                }
                int is_last = (end == n_prompt);
                if (is_last) {
                    want_ckpt = 1;
                    ckpt_prio = (n_prompt >= 64) ? NC_RADIX_PRIO_PROMPT : NC_RADIX_PRIO_STRIDE;
                }

                uint32_t chunk = (uint32_t)(end - pos);
                int save_h_mode = c->use_mtp ? 1 : (want_ckpt ? 2 : 0);
                if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, chunk);
                next = nc_forward_chunk(c, prompt_ids + pos, chunk, pos, is_last, save_h_mode, &gpu_pf);
                if (is_last && do_sample) {
                    nc_dist_t d0;
                    nc_build_dist((const float *)c->b_logits.contents, temp, top_p, &d0);
                    next = nc_sample_dist(&d0, &rng);
                }
                if (c->use_mtp) {
                    if (is_last) nc_draft_shortlist_add(c, next);
                    for (uint32_t i = 0; i < chunk; i++) {
                        size_t g = (size_t)pos + i + 1;
                        mtp_ids[i] = (g < n_prompt) ? prompt_ids[g] : next;
                    }
                    if (eng->radix) nc_radix_mark_dirty_mtp(eng->radix, pos, chunk);
                    nc_mtp_step_root(c, mtp_ids, chunk, pos, c->b_h_final, 0, is_last, k_draft, -1, 0, NULL, NULL, &gpu_pf);
                }
                pos += chunk;
                if (want_ckpt && eng->radix) {
                    size_t h_idx = (!c->debug && (c->use_mtp || c->cb_splits <= 1)) ? (size_t)(chunk - 1) : 0;
                    const float *h_last = (const float *)c->b_h_final.contents + h_idx * NC_DIM;
                    nc_radix_insert(eng->radix, prompt_ids, pos, h_last, ckpt_prio);
                    last_ckpt_pos = pos;
                }
            }
            free(mtp_ids);
        }
        if (rmatch.best_node) {
            nc_radix_unpin_path(rmatch.best_node);
        }
        nc_shrink_scratch_for_decode(c);
        double t_pf = nc_now() - t_pf0;

        double t_dec0 = nc_now();
        double gpu_dec = 0.0;
        double gpu_ver = 0.0;
        double gpu_mtp = 0.0;
        int n_gen = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        int stop_reason = 0;
        size_t last_dec_ckpt = n_prompt;
        char piece[256];
        float sample_delta = do_sample ? fmaxf(20.0f * temp, 16.0f) : 0.0f;
        if (c->sent_seq > 0xF0000000u || c->ver_sent_seq > 0xF0000000u) {
            c->sent_seq = 0;
            c->ver_sent_seq = 0;
            memset(c->b_sentinel.contents, 0, 16);
        }
        volatile _Atomic uint32_t *sent_ptr = (volatile _Atomic uint32_t *)c->b_sentinel.contents;

        if (!c->use_mtp) {
            id<MTLCommandBuffer> cur_cb = nil;
            id<MTLCommandBuffer> pre_cb = nil;
            id<MTLCommandBuffer> prev_cb = nil;
            uint32_t cur_seq = 0;
            int aborted = 0;
            for (int step = 0; step < max_new; step++) {
                if (next < 0 || next == c->tk.eos_id) { stop_reason = 1; break; }
                int has_next = (step + 1 < max_new && pos < c->max_ctx);
                if (has_next && !c->debug && c->cb_splits <= 1) {
                    if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, 1);
                    nc_fill_embed_cpu(c, &next, 1);
                    cur_seq = c->use_spin ? ++c->sent_seq : 0;
                    if (pre_cb) {
                        cur_cb = pre_cb;
                        pre_cb = nil;
                    } else {
                        cur_cb = nc_build_model_cb(c, 1, pos, 0, 1, 0, -1, cur_seq, sample_delta);
                    }
                    [cur_cb commit];
                    nc_gdp_on_model_commit(c, 1, 0);
                    if (eng->live_ids && pos < eng->live_cap) {
                        eng->live_ids[pos] = next;
                        eng->live_len = (size_t)pos + 1;
                    }
                }
                size_t bl = tekken_decode(&c->tk, next, piece, sizeof(piece));
                n_gen++;
                if (cb && cb(next, piece, bl, n_gen, nc_now() - t_dec0, user_ctx) != 0) {
                    stop_reason = 2;
                    aborted = 1;
                }
                if (!has_next) break;
                if (!aborted && c->use_preencode && !c->debug && c->cb_splits <= 1 &&
                    step + 2 < max_new && pos + 1 < c->max_ctx) {
                    pre_cb = nc_build_model_cb(c, 1, pos + 1, 0, 1, 0, -1,
                                               c->use_spin ? (c->sent_seq + 1) : 0, sample_delta);
                }
                if (cur_cb) {
                    if (c->use_spin) nc_spin_wait_cb(cur_cb, &sent_ptr[0], cur_seq);
                    else [cur_cb waitUntilCompleted];
                    nc_collect_gpu_time(prev_cb, &gpu_dec);
                    prev_cb = cur_cb;
                    cur_cb = nil;
                    if (aborted) break;
                    next = *(const int32_t *)c->b_argmax_out.contents;
                    if (do_sample) {
                        nc_dist_t dn;
                        nc_build_dist_fast(c, 0, temp, top_p, &dn);
                        next = nc_sample_dist(&dn, &rng);
                    }
                } else {
                    if (aborted) break;
                    int32_t feed_tok = next;
                    if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, 1);
                    next = nc_forward_chunk_ex(c, &feed_tok, 1, pos, 1, 0, sample_delta, &gpu_dec);
                    if (eng->live_ids && pos < eng->live_cap) {
                        eng->live_ids[pos] = feed_tok;
                        eng->live_len = (size_t)pos + 1;
                    }
                    if (do_sample) {
                        nc_dist_t dn;
                        nc_build_dist_fast(c, 0, temp, top_p, &dn);
                        next = nc_sample_dist(&dn, &rng);
                    }
                }
                pos++;
                if (eng->radix && eng->live_ids && eng->live_len - last_dec_ckpt >= 1024 &&
                    eng->live_len <= eng->live_cap) {
                    if (prev_cb) [prev_cb waitUntilCompleted];
                    nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                    (const float *)c->b_h_final.contents, NC_RADIX_PRIO_DECODE);
                    last_dec_ckpt = eng->live_len;
                }
            }
            pre_cb = nil;
            nc_collect_gpu_time(prev_cb, &gpu_dec);
            prev_cb = nil;
            if (eng->radix && eng->live_ids && eng->live_len > last_dec_ckpt &&
                eng->live_len <= eng->live_cap) {
                nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                (const float *)c->b_h_final.contents, NC_RADIX_PRIO_DECODE);
            }
        } else {
            id<MTLCommandBuffer> prev_ver_cb = nil;
            id<MTLCommandBuffer> prev_mtp_cb = nil;
            int n_verify_steps = 0;
            int sum_tree_t = 0;
            int sum_rounds = 0;
            nc_hybrid_spec_t sst;
            memset(&sst, 0, sizeof(sst));
            if (next < 0 || next == c->tk.eos_id) {
                stop_reason = 1;
            } else if (max_new > 0) {
                if (c->use_ngram) nc_sam_state_init(c, &sst, prompt_ids, n_prompt, next, pos);
                size_t bl = tekken_decode(&c->tk, next, piece, sizeof(piece));
                n_gen++;
                int aborted = (cb && cb(next, piece, bl, n_gen, nc_now() - t_dec0, user_ctx) != 0);
                if (aborted) stop_reason = 2;
                int32_t cur_tok = next;
                int hint_t = 0;
                while (!aborted && n_gen < max_new && pos < c->max_ctx &&
                       cur_tok >= 0 && cur_tok != c->tk.eos_id) {
                    int stop_loop = 0;
                    @autoreleasepool {
                    int rem = max_new - n_gen;
                    int max_t_rem = (int)(c->max_ctx - pos);
                    int max_depth_rem = rem - 1;
                    if (max_depth_rem > max_t_rem - 1) max_depth_rem = max_t_rem - 1;
                    if (max_depth_rem <= 0 || max_t_rem <= 1) {
                        if (c->use_ngram && sst.mtp_pending > 0) {
                            nc_sam_flush_mtp_root(c, eng->radix, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                        }
                        if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, 1);
                        int32_t nt = nc_forward_chunk_ex(c, &cur_tok, 1, pos, 1, 0, sample_delta, &gpu_ver);
                        if (eng->live_ids && pos < eng->live_cap) {
                            eng->live_ids[pos] = cur_tok;
                            eng->live_len = (size_t)pos + 1;
                        }
                        if (do_sample) {
                            nc_dist_t dn;
                            nc_build_dist_fast(c, 0, temp, top_p, &dn);
                            nt = nc_sample_dist(&dn, &rng);
                        }
                        pos++;
                        if (eng->radix && eng->live_ids && eng->live_len > last_dec_ckpt &&
                            eng->live_len <= eng->live_cap) {
                            if (prev_ver_cb) [prev_ver_cb waitUntilCompleted];
                            if (prev_mtp_cb) [prev_mtp_cb waitUntilCompleted];
                            nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                            (const float *)c->b_h_final.contents, NC_RADIX_PRIO_DECODE);
                            last_dec_ckpt = eng->live_len;
                        }
                        if (nt < 0 || nt == c->tk.eos_id) { stop_reason = 1; stop_loop = 1; }
                        else {
                            size_t bl2 = tekken_decode(&c->tk, nt, piece, sizeof(piece));
                            n_gen++;
                            if (cb && cb(nt, piece, bl2, n_gen, nc_now() - t_dec0, user_ctx) != 0) {
                                stop_reason = 2;
                            }
                            stop_loop = 1;
                        }
                    } else {

                    id<MTLCommandBuffer> pre_cbs[NC_MAX_SPEC_T + 1] = { nil };
                    uint32_t pre_seqs[NC_MAX_SPEC_T + 1] = { 0 };
                    nc_tree_plan_t plan;
                    int got_sam = c->use_ngram
                        ? nc_spec_try_sam_plan(c, eng->radix, &sst, cur_tok, max_depth_rem, max_t_rem,
                                               k_draft, &prev_mtp_cb, &gpu_mtp, &plan)
                        : 0;
                    if (!got_sam) {
                        nc_spec_build_tree(c, eng->radix, pos, cur_tok, max_depth_rem, max_t_rem, hint_t,
                                           do_sample, temp, top_p, sample_delta, &rng,
                                           pre_cbs, pre_seqs, &prev_mtp_cb, &gpu_mtp, &plan);
                        hint_t = plan.T;
                    }
                    uint32_t T_v = (uint32_t)plan.T;
                    int32_t v_pred[NC_MAX_SPEC_T];
                    if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, T_v);
                    nc_forward_verify_tree(c, plan.v_ids, T_v, pos, plan.is_tree,
                                           plan.v_parent, plan.tmeta, plan.v_tree_mask,
                                           sample_delta, v_pred,
                                           pre_cbs, pre_seqs, &prev_ver_cb, &gpu_ver);
                    n_verify_steps++;
                    sum_tree_t += plan.T;
                    sum_rounds += plan.rounds_used;
                    total_drafted += plan.max_depth;

                    int win_path[NC_MAX_SPEC_T];
                    int32_t acc_pred[NC_MAX_SPEC_T];
                    int n_acc = nc_spec_verify_tree(c, &plan, v_pred, do_sample, temp, top_p, &rng,
                                                    win_path, acc_pred);
                    int k = n_acc - 1;
                    total_accepted += k;

                    int will_stop = (n_gen + n_acc >= max_new) || (pos + (uint32_t)n_acc >= c->max_ctx);
                    for (int j = 0; j < n_acc; j++) {
                        nc_draft_shortlist_add(c, acc_pred[j]);
                        if (acc_pred[j] < 0 || acc_pred[j] == c->tk.eos_id) { will_stop = 1; break; }
                    }
                    int strong_match = c->use_ngram
                        ? nc_sam_update_after_verify(c, &sst, acc_pred, k,
                                                     plan.from_sam ? (plan.T - 1) : plan.max_depth,
                                                     plan.from_sam, pos)
                        : 0;

                    if (!will_stop) {
                        int win_node = win_path[n_acc - 1];
                        if (c->gdn_mode > 0) nc_set_gdp_commit_path_i(c, win_path, (uint32_t)n_acc);
                        size_t next_live_len = (size_t)pos + (size_t)n_acc;
                        int want_dec_ckpt = (eng->radix && eng->live_ids && next_live_len <= eng->live_cap &&
                            (next_live_len - last_dec_ckpt >= 1024 ||
                             (n_acc > 0 && plan.v_ids[win_node] == 35 && next_live_len > last_dec_ckpt + 32)));
                        int contig = 1;
                        for (int j = 0; j < n_acc; j++) {
                            if (win_path[j] != j) { contig = 0; break; }
                        }
                        int do_lazy = (c->use_ngram && c->ngram_lazy_mtp && c->gdn_mode > 0 &&
                                       !want_dec_ckpt && (max_new - (n_gen + n_acc)) > 1 &&
                                       strong_match && contig);
                        if (do_lazy) {
                            int cb_abort = 0;
                            int emitted = 0;
                            for (int j = 0; j < n_acc; j++) {
                                int32_t tid = acc_pred[j];
                                size_t bl2 = tekken_decode(&c->tk, tid, piece, sizeof(piece));
                                n_gen++;
                                if (cb && cb(tid, piece, bl2, n_gen, nc_now() - t_dec0, user_ctx) != 0) {
                                    stop_reason = 2;
                                    cb_abort = 1;
                                    break;
                                }
                                emitted++;
                            }
                            if (cb_abort) {
                                uint32_t m_acc = (uint32_t)((emitted + 1 <= n_acc) ? (emitted + 1) : n_acc);
                                int32_t v_win[NC_MAX_SPEC_T];
                                for (uint32_t j = 0; j < m_acc; j++) v_win[j] = plan.v_ids[win_path[j]];
                                nc_set_gdp_commit_path_i(c, win_path, m_acc);
                                if (sst.mtp_pending > 0) {
                                    nc_sam_flush_mtp_root(c, eng->radix, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                                }
                                if (m_acc > 1u && eng->radix) nc_radix_mark_dirty_mtp(eng->radix, pos, m_acc - 1u);
                                nc_mtp_finalize_state(c, pos, plan.T, plan.is_tree, win_path, v_win, m_acc,
                                                      &prev_mtp_cb, &gpu_mtp);
                                if (eng->live_ids) {
                                    for (uint32_t j = 0; j < m_acc && pos + j < eng->live_cap; j++) {
                                        eng->live_ids[pos + j] = v_win[j];
                                    }
                                    eng->live_len = (size_t)pos + m_acc;
                                }
                                pos += m_acc;
                                if (eng->radix && eng->live_ids && eng->live_len > last_dec_ckpt &&
                                    eng->live_len <= eng->live_cap) {
                                    if (prev_ver_cb) [prev_ver_cb waitUntilCompleted];
                                    if (prev_mtp_cb) [prev_mtp_cb waitUntilCompleted];
                                    if (c->gdp_commit_n > 0u) nc_run_gdp_commit_only(c, &gpu_mtp);
                                    int wn = win_path[m_acc - 1u];
                                    const float *h_last = (const float *)c->b_h_final.contents + (size_t)wn * NC_DIM;
                                    nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                                    h_last, NC_RADIX_PRIO_DECODE);
                                    last_dec_ckpt = eng->live_len;
                                }
                                stop_loop = 1;
                            } else {
                                if (sst.mtp_pending + (uint32_t)n_acc > NC_MTP_PENDING_CAP) {
                                    nc_sam_flush_mtp_root(c, eng->radix, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                                }
                                memcpy((float *)c->b_mtp_pending_h.contents + (size_t)sst.mtp_pending * NC_DIM,
                                       c->b_h_final.contents, (size_t)n_acc * NC_DIM * sizeof(float));
                                memcpy(sst.mtp_pending_ids + sst.mtp_pending, acc_pred, (size_t)n_acc * sizeof(int32_t));
                                sst.mtp_pending += (uint32_t)n_acc;
                                sst.mtp_has_d0 = 0;
                                sst.mtp_lazy_skips++;
                                if (eng->live_ids) {
                                    for (int j = 0; j < n_acc && pos + (uint32_t)j < eng->live_cap; j++) {
                                        eng->live_ids[pos + (uint32_t)j] = plan.v_ids[win_path[j]];
                                    }
                                    eng->live_len = next_live_len;
                                }
                                pos += (uint32_t)n_acc;
                                cur_tok = acc_pred[k];
                            }
                        } else {
                        int rollback_slot = (c->gdn_mode > 0)
                            ? (want_dec_ckpt ? -2 : -1)
                            : ((win_node < plan.T - 1) ? win_node : -1);
                        id<MTLBuffer> h_src_buf = c->b_h_final;
                        const int32_t *m_ids = acc_pred;
                        uint32_t m_cnt = (uint32_t)n_acc;
                        uint32_t m_pos = pos;
                        int m_compact = (plan.is_tree && !contig);
                        if (!contig) {
                            const float *hf = (const float *)c->b_h_final.contents;
                            float *hd = (float *)c->b_mtp_h.contents;
                            for (int j = 0; j < n_acc; j++) {
                                memcpy(hd + (size_t)j * NC_DIM, hf + (size_t)win_path[j] * NC_DIM, NC_DIM * sizeof(float));
                            }
                            h_src_buf = c->b_mtp_h;
                        }
                        if (c->use_ngram && sst.mtp_pending > 0) {
                            if (sst.mtp_pending + (uint32_t)n_acc > NC_MTP_PENDING_CAP) {
                                nc_sam_flush_mtp_root(c, eng->radix, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                            }
                            memcpy((float *)c->b_mtp_pending_h.contents + (size_t)sst.mtp_pending * NC_DIM,
                                   h_src_buf.contents, (size_t)n_acc * NC_DIM * sizeof(float));
                            memcpy(sst.mtp_pending_ids + sst.mtp_pending, acc_pred, (size_t)n_acc * sizeof(int32_t));
                            m_ids = sst.mtp_pending_ids;
                            m_cnt = sst.mtp_pending + (uint32_t)n_acc;
                            m_pos = sst.mtp_pos;
                            h_src_buf = c->b_mtp_pending_h;
                            m_compact = 0;
                            sst.mtp_pos = m_pos + m_cnt;
                            sst.mtp_pending = 0;
                        }
                        if (eng->radix) nc_radix_mark_dirty_mtp(eng->radix, m_pos, m_cnt);
                        uint32_t root_seq = 0;
                        id<MTLCommandBuffer> root_cb = nc_mtp_step_root_launch(
                            c, m_ids, m_cnt, m_pos, h_src_buf, 0, 1, k_draft,
                            rollback_slot, m_compact, win_path, c->use_spin ? &root_seq : NULL);

                        int cb_abort = 0;
                        for (int j = 0; j < n_acc; j++) {
                            int32_t tid = acc_pred[j];
                            size_t bl2 = tekken_decode(&c->tk, tid, piece, sizeof(piece));
                            n_gen++;
                            if (cb && cb(tid, piece, bl2, n_gen, nc_now() - t_dec0, user_ctx) != 0) {
                                stop_reason = 2;
                                cb_abort = 1;
                                break;
                            }
                        }
                        if (eng->live_ids) {
                            for (int j = 0; j < n_acc && pos + (uint32_t)j < eng->live_cap; j++) {
                                eng->live_ids[pos + (uint32_t)j] = plan.v_ids[win_path[j]];
                            }
                            eng->live_len = next_live_len;
                        }
                        nc_mtp_step_root_wait(c, root_cb, root_seq, &prev_mtp_cb, &gpu_mtp);
                        pos += (uint32_t)n_acc;
                        cur_tok = acc_pred[k];
                        if (c->use_ngram) {
                            sst.mtp_d0 = nc_draft_root_top1(c);
                            sst.mtp_has_d0 = 1;
                            sst.mtp_pos = pos;
                        }
                        if (eng->radix && eng->live_ids && eng->live_len <= eng->live_cap &&
                            (cb_abort || want_dec_ckpt)) {
                            if (prev_ver_cb) [prev_ver_cb waitUntilCompleted];
                            if (prev_mtp_cb) [prev_mtp_cb waitUntilCompleted];
                            if (c->gdn_mode > 0 && c->gdp_commit_n > 0u) nc_run_gdp_commit_only(c, &gpu_mtp);
                            const float *h_last = (const float *)c->b_h_final.contents + (size_t)win_node * NC_DIM;
                            nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                            h_last, NC_RADIX_PRIO_DECODE);
                            last_dec_ckpt = eng->live_len;
                        }
                        if (cb_abort) stop_loop = 1;
                        }
                    } else {

                    int stop = 0;
                    int emitted = 0;
                    for (int j = 0; j < n_acc; j++) {
                        int32_t tid = acc_pred[j];
                        if (tid < 0 || tid == c->tk.eos_id) { stop_reason = 1; stop = 1; break; }
                        size_t bl2 = tekken_decode(&c->tk, tid, piece, sizeof(piece));
                        n_gen++;
                        if (cb && cb(tid, piece, bl2, n_gen, nc_now() - t_dec0, user_ctx) != 0) {
                            stop_reason = 2;
                            stop = 1;
                            break;
                        }
                        emitted++;
                        if (n_gen >= max_new) { stop = 1; break; }
                    }

                    if (stop) {
                        uint32_t m_acc = (uint32_t)((emitted + 1 <= n_acc) ? (emitted + 1) : n_acc);
                        int32_t v_win[NC_MAX_SPEC_T];
                        for (uint32_t j = 0; j < m_acc; j++) v_win[j] = plan.v_ids[win_path[j]];
                        if (c->gdn_mode > 0) nc_set_gdp_commit_path_i(c, win_path, m_acc);
                        if (c->use_ngram && sst.mtp_pending > 0) {
                            nc_sam_flush_mtp_root(c, eng->radix, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                        }
                        if (m_acc > 1u && eng->radix) nc_radix_mark_dirty_mtp(eng->radix, pos, m_acc - 1u);
                        nc_mtp_finalize_state(c, pos, plan.T, plan.is_tree, win_path, v_win, m_acc,
                                              &prev_mtp_cb, &gpu_mtp);
                        if (eng->live_ids) {
                            for (uint32_t j = 0; j < m_acc && pos + j < eng->live_cap; j++) {
                                eng->live_ids[pos + j] = v_win[j];
                            }
                            eng->live_len = (size_t)pos + m_acc;
                        }
                        pos += m_acc;
                        if (eng->radix && eng->live_ids && eng->live_len > last_dec_ckpt &&
                            eng->live_len <= eng->live_cap) {
                            if (prev_ver_cb) [prev_ver_cb waitUntilCompleted];
                            if (prev_mtp_cb) [prev_mtp_cb waitUntilCompleted];
                            if (c->gdn_mode > 0 && c->gdp_commit_n > 0u) nc_run_gdp_commit_only(c, &gpu_mtp);
                            int wn = win_path[m_acc - 1u];
                            const float *h_last = (const float *)c->b_h_final.contents + (size_t)wn * NC_DIM;
                            nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                            h_last, NC_RADIX_PRIO_DECODE);
                            last_dec_ckpt = eng->live_len;
                        }
                        stop_loop = 1;
                    } else {

                    int win_node = win_path[n_acc - 1];
                    if (c->gdn_mode > 0) nc_set_gdp_commit_path_i(c, win_path, (uint32_t)n_acc);
                    size_t next_live_len = (size_t)pos + (size_t)n_acc;
                    int want_dec_ckpt = (eng->radix && eng->live_ids && next_live_len <= eng->live_cap &&
                        (next_live_len - last_dec_ckpt >= 1024 ||
                         (n_acc > 0 && plan.v_ids[win_node] == 35 && next_live_len > last_dec_ckpt + 32)));
                    int rollback_slot = (c->gdn_mode > 0)
                        ? (want_dec_ckpt ? -2 : -1)
                        : ((win_node < plan.T - 1) ? win_node : -1);
                    int contig = 1;
                    for (int j = 0; j < n_acc; j++) {
                        if (win_path[j] != j) { contig = 0; break; }
                    }
                    id<MTLBuffer> h_src_buf = c->b_h_final;
                    if (!contig) {
                        const float *hf = (const float *)c->b_h_final.contents;
                        float *hd = (float *)c->b_mtp_h.contents;
                        for (int j = 0; j < n_acc; j++) {
                            memcpy(hd + (size_t)j * NC_DIM, hf + (size_t)win_path[j] * NC_DIM, NC_DIM * sizeof(float));
                        }
                        h_src_buf = c->b_mtp_h;
                    }
                    if (c->use_ngram && sst.mtp_pending > 0) {
                        nc_sam_flush_mtp_root(c, eng->radix, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                    }
                    if (eng->radix) nc_radix_mark_dirty_mtp(eng->radix, pos, (uint32_t)n_acc);
                    nc_mtp_step_root(c, acc_pred, (uint32_t)n_acc, pos, h_src_buf, 0, 1, k_draft,
                                     rollback_slot, (plan.is_tree && !contig), win_path, &prev_mtp_cb, &gpu_mtp);
                    if (eng->live_ids) {
                        for (int j = 0; j < n_acc && pos + (uint32_t)j < eng->live_cap; j++) {
                            eng->live_ids[pos + (uint32_t)j] = plan.v_ids[win_path[j]];
                        }
                        eng->live_len = next_live_len;
                    }
                    pos += (uint32_t)n_acc;
                    cur_tok = acc_pred[k];
                    if (c->use_ngram) {
                        sst.mtp_d0 = nc_draft_root_top1(c);
                        sst.mtp_has_d0 = 1;
                        sst.mtp_pos = pos;
                    }
                    if (want_dec_ckpt) {
                        if (prev_ver_cb) [prev_ver_cb waitUntilCompleted];
                        if (prev_mtp_cb) [prev_mtp_cb waitUntilCompleted];
                        if (c->gdn_mode > 0 && c->gdp_commit_n > 0u) nc_run_gdp_commit_only(c, &gpu_mtp);
                        const float *h_last = (const float *)c->b_h_final.contents + (size_t)win_node * NC_DIM;
                        nc_radix_insert(eng->radix, eng->live_ids, eng->live_len,
                                        h_last, NC_RADIX_PRIO_DECODE);
                        last_dec_ckpt = eng->live_len;
                    }
                    }
                    }
                    }
                    }
                    if (stop_loop) break;
                }
            }
            nc_collect_gpu_time(prev_ver_cb, &gpu_ver);
            nc_collect_gpu_time(prev_mtp_cb, &gpu_mtp);
            prev_ver_cb = nil;
            prev_mtp_cb = nil;
            if (c->gdn_mode > 0 && c->gdp_commit_n > 0u) nc_run_gdp_commit_only(c, &gpu_mtp);
            gpu_dec = gpu_ver + gpu_mtp;
            if (c->tree_stats && n_verify_steps > 0) {
                fprintf(stderr, "[spec] steps=%d tok/step=%.2f avg_T=%.2f avg_rnd=%.2f sam=%d/%d[%d] tree=%d/%d[%d] lazy=%d ver=%.1fms mtp=%.1fms extra=%u%s\n",
                        n_verify_steps, (double)(total_accepted + n_verify_steps) / n_verify_steps,
                        (double)sum_tree_t / n_verify_steps, (double)sum_rounds / n_verify_steps,
                        sst.sam_accepted, sst.sam_drafted, sst.sam_steps,
                        sst.tree_accepted, sst.tree_drafted, sst.tree_steps, sst.mtp_lazy_skips,
                        gpu_ver * 1e3, gpu_mtp * 1e3, c->draft_n_extra, c->draft_use_full ? " (full)" : "");
            }
        }
        double t_dec = nc_now() - t_dec0;

        int dec_steps = n_gen > 1 ? (n_gen - 1) : 1;
        double pf_tps = (double)new_prefill / (t_pf > 0.0 ? t_pf : 1e-9);
        double dec_tps = (double)dec_steps / (t_dec > 0.0 ? t_dec : 1e-9);
        if (cached_prefix > 0) {
            fprintf(stderr, "[nemochonk] prefill: %zu cached + %zu new = %zu total (%.1f ms, %.1f tok/s, restore=%.2f ms kv=%zu/%zu) | decode: %d tok (%.1f tok/s)\n",
                    cached_prefix, new_prefill, n_prompt, t_pf * 1e3, pf_tps,
                    rstats.restore_sec * 1e3, rstats.copied_kv_tokens, cached_prefix, n_gen, dec_tps);
        } else {
            fprintf(stderr, "[nemochonk] prefill: %zu cached + %zu new = %zu total (%.1f ms, %.1f tok/s) | decode: %d tok (%.1f tok/s)\n",
                    cached_prefix, new_prefill, n_prompt, t_pf * 1e3, pf_tps, n_gen, dec_tps);
        }

        if (out_stats) {
            out_stats->prompt_tokens = n_prompt;
            out_stats->cached_tokens = cached_prefix;
            out_stats->gen_tokens = n_gen;
            out_stats->prefill_sec = t_pf;
            out_stats->decode_sec = t_dec;
            out_stats->prefill_tps = pf_tps;
            out_stats->decode_tps = dec_tps;
            out_stats->gpu_decode_tps = (double)dec_steps / (gpu_dec > 0.0 ? gpu_dec : 1e-9);
            out_stats->accept_rate = total_drafted > 0 ? (100.0 * total_accepted / total_drafted) : 0.0;
            out_stats->stop_reason = stop_reason;
        }
    }
    return 0;
}

static int nc_req_push_token(nc_req_t *r, int32_t tid, double dt)
{
    pthread_mutex_lock(&r->mu);
    if (r->cancelled) {
        pthread_mutex_unlock(&r->mu);
        return 1;
    }
    if (r->tok_tail >= r->tok_cap) {
        size_t ncap = r->tok_cap ? r->tok_cap * 2 : 256;
        int32_t *ni = realloc(r->tok_ids, ncap * sizeof(int32_t));
        double *nd = realloc(r->tok_dt, ncap * sizeof(double));
        if (!ni || !nd) {
            if (ni) r->tok_ids = ni;
            if (nd) r->tok_dt = nd;
            pthread_mutex_unlock(&r->mu);
            return 1;
        }
        r->tok_ids = ni;
        r->tok_dt = nd;
        r->tok_cap = ncap;
    }
    r->tok_ids[r->tok_tail] = tid;
    r->tok_dt[r->tok_tail] = dt;
    r->tok_tail++;
    pthread_cond_signal(&r->cv);
    pthread_mutex_unlock(&r->mu);
    return 0;
}

static int nc_single_cb_bridge(int32_t token_id, const char *piece, size_t piece_len,
                               int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)piece;
    (void)piece_len;
    (void)n_gen;
    return nc_req_push_token((nc_req_t *)user_ctx, token_id, elapsed_sec);
}

static void nc_req_finish(nc_req_t *r, int rc)
{
    double t_dec = nc_now() - r->t_dec0;
    if (t_dec < 0.0) t_dec = 0.0;
    int dec_steps = r->n_gen > 1 ? (r->n_gen - 1) : 1;
    double pf_tps = (double)r->new_prefill / (r->t_pf > 0.0 ? r->t_pf : 1e-9);
    double dec_tps = (double)dec_steps / (t_dec > 0.0 ? t_dec : 1e-9);
    pthread_mutex_lock(&r->mu);
    r->stats.prompt_tokens = r->n_prompt;
    r->stats.cached_tokens = r->cached_prefix;
    r->stats.gen_tokens = r->n_gen;
    r->stats.prefill_sec = r->t_pf;
    r->stats.decode_sec = t_dec;
    r->stats.prefill_tps = pf_tps;
    r->stats.decode_tps = dec_tps;
    r->stats.gpu_decode_tps = (double)dec_steps / (r->gpu_dec > 0.0 ? r->gpu_dec : 1e-9);
    r->stats.accept_rate = 0.0;
    r->stats.stop_reason = r->stop_reason;
    r->rc = rc;
    r->done = 1;
    pthread_cond_signal(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

static void nc_init_req_state(nc_req_t *r)
{
    r->max_new = (r->params.max_tokens > 0) ? r->params.max_tokens : 2048;
    r->temp = r->params.temperature;
    r->top_p = (r->params.top_p > 0.0f) ? r->params.top_p : 1.0f;
    r->do_sample = (r->temp > 1e-5f);
    r->rng = r->params.seed;
    if (r->rng == 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        r->rng = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uint64_t)(uintptr_t)r;
        if (r->rng == 0) r->rng = 0x9e3779b97f4a7c15ULL;
    }
}

static void *nc_worker_main(void *arg)
{
    nc_engine_t *eng = (nc_engine_t *)arg;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    nc_ctx_t *c = &box->c;
    nc_req_t *active[NC_MAX_SLOTS];
    memset(active, 0, sizeof(active));
    int n_active = 0;

    for (;;) {
        @autoreleasepool {
            pthread_mutex_lock(&eng->mu);
            while (!eng->shutdown && n_active == 0 && eng->n_pending == 0) {
                pthread_cond_wait(&eng->cv, &eng->mu);
            }
            if (eng->shutdown && n_active == 0) {
                pthread_mutex_unlock(&eng->mu);
                break;
            }

            if (n_active == 0 && eng->n_pending == 1) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 2000000L;
                if (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1000000000L;
                }
                while (!eng->shutdown && eng->n_pending == 1) {
                    if (pthread_cond_timedwait(&eng->cv, &eng->mu, &ts) != 0) break;
                }
            }

            if (n_active == 0 && eng->n_pending == 1) {
                nc_req_t *r = eng->pending[0];
                eng->n_pending = 0;
                pthread_mutex_unlock(&eng->mu);
                int rc = nc_engine_generate_single(eng, r->prompt_ids, r->n_prompt,
                                                   &r->params, nc_single_cb_bridge, r, &r->stats);
                pthread_mutex_lock(&r->mu);
                r->rc = rc;
                r->done = 1;
                pthread_cond_signal(&r->cv);
                pthread_mutex_unlock(&r->mu);
                continue;
            }

            nc_req_t *admitted[NC_MAX_SLOTS];
            int n_admitted = 0;
            while (eng->n_pending > 0 && n_active < NC_MAX_SLOTS) {
                int free_s = -1;
                for (int s = 0; s < NC_MAX_SLOTS; s++) {
                    if (!active[s]) { free_s = s; break; }
                }
                if (free_s < 0) break;
                nc_req_t *r = eng->pending[0];
                for (int i = 1; i < eng->n_pending; i++) eng->pending[i - 1] = eng->pending[i];
                eng->n_pending--;
                r->slot = free_s;
                active[free_s] = r;
                n_active++;
                admitted[n_admitted++] = r;
            }
            pthread_mutex_unlock(&eng->mu);

            int can_batch_pf = (n_admitted >= 2);
            size_t total_pf_t = 0;
            for (int a = 0; a < n_admitted; a++) {
                if (admitted[a]->n_prompt >= c->max_ctx) can_batch_pf = 0;
                total_pf_t += admitted[a]->n_prompt;
            }
            if (total_pf_t == 0 || total_pf_t > 1024 || total_pf_t > c->pf_chunk) can_batch_pf = 0;

            if (can_batch_pf) {
                int32_t pf_ids[1024];
                uint32_t pf_slots[NC_MAX_SLOTS];
                uint32_t pf_offs[NC_MAX_SLOTS];
                uint32_t pf_lens[NC_MAX_SLOTS];
                int32_t pf_preds[NC_MAX_SLOTS];
                uint32_t *tok_slots = (uint32_t *)c->b_pf_slots.contents;
                uint32_t *tok_pos = (uint32_t *)c->b_pf_pos.contents;
                uint32_t cur_off = 0;
                for (int a = 0; a < n_admitted; a++) {
                    nc_req_t *r = admitted[a];
                    nc_init_req_state(r);
                    if (r->slot == 0) eng->live_len = 0;
                    nc_reset_states_slot(c, (uint32_t)r->slot);
                    r->cached_prefix = 0;
                    r->new_prefill = r->n_prompt;
                    pf_slots[a] = (uint32_t)r->slot;
                    pf_offs[a] = cur_off;
                    pf_lens[a] = (uint32_t)r->n_prompt;
                    for (uint32_t i = 0; i < (uint32_t)r->n_prompt; i++) {
                        pf_ids[cur_off + i] = r->prompt_ids[i];
                        tok_slots[cur_off + i] = (uint32_t)r->slot;
                        tok_pos[cur_off + i] = i;
                    }
                    cur_off += (uint32_t)r->n_prompt;
                }
                nc_alloc_scratch(c, total_pf_t);
                double t_pf0 = nc_now();
                double gpu_pf = 0.0;
                nc_forward_prefill_batch(c, pf_ids, (uint32_t)total_pf_t, (uint32_t)n_admitted,
                                         pf_slots, pf_offs, pf_lens, pf_preds, &gpu_pf);
                double t_pf = nc_now() - t_pf0;
                double t_dec0 = nc_now();
                for (int a = 0; a < n_admitted; a++) {
                    nc_req_t *r = admitted[a];
                    int32_t next = pf_preds[a];
                    if (r->do_sample) {
                        nc_dist_t d0;
                        nc_build_dist((const float *)c->b_logits.contents + (size_t)a * NC_VOCAB,
                                      r->temp, r->top_p, &d0);
                        next = nc_sample_dist(&d0, &r->rng);
                    }
                    r->t_pf = t_pf;
                    r->t_dec0 = t_dec0;
                    r->pos = (uint32_t)r->n_prompt;
                    if (next < 0 || next == c->tk.eos_id) {
                        r->stop_reason = 1;
                        active[r->slot] = NULL;
                        n_active--;
                        nc_req_finish(r, 0);
                    } else {
                        r->n_gen = 1;
                        if (nc_req_push_token(r, next, nc_now() - r->t_dec0) != 0) {
                            r->stop_reason = 2;
                            active[r->slot] = NULL;
                            n_active--;
                            nc_req_finish(r, 0);
                        } else if (r->n_gen >= r->max_new || r->pos >= c->max_ctx) {
                            r->stop_reason = 0;
                            active[r->slot] = NULL;
                            n_active--;
                            nc_req_finish(r, 0);
                        } else {
                            r->next_tok = next;
                        }
                    }
                }
            } else {
            for (int a = 0; a < n_admitted; a++) {
                nc_req_t *r = admitted[a];
                if (r->n_prompt >= c->max_ctx) {
                    active[r->slot] = NULL;
                    n_active--;
                    nc_req_finish(r, -1);
                    continue;
                }
                nc_init_req_state(r);
                if (r->slot == 0) eng->live_len = 0;
                nc_reset_states_slot(c, (uint32_t)r->slot);
                r->cached_prefix = 0;
                r->new_prefill = r->n_prompt;
                nc_alloc_scratch(c, r->n_prompt);

                double t_pf0 = nc_now();
                double gpu_pf = 0.0;
                int32_t next = -1;
                uint32_t pos = 0;
                while (pos < r->n_prompt) {
                    uint32_t chunk = (uint32_t)(r->n_prompt - pos);
                    if (chunk > c->pf_chunk) chunk = c->pf_chunk;
                    int is_last = (pos + chunk == r->n_prompt);
                    next = nc_forward_chunk_slot(c, r->prompt_ids + pos, chunk, pos, is_last,
                                                 (uint32_t)r->slot, &gpu_pf);
                    if (is_last && r->do_sample) {
                        nc_dist_t d0;
                        nc_build_dist((const float *)c->b_logits.contents, r->temp, r->top_p, &d0);
                        next = nc_sample_dist(&d0, &r->rng);
                    }
                    pos += chunk;
                }
                r->t_pf = nc_now() - t_pf0;
                r->t_dec0 = nc_now();
                r->pos = pos;
                if (next < 0 || next == c->tk.eos_id) {
                    r->stop_reason = 1;
                    active[r->slot] = NULL;
                    n_active--;
                    nc_req_finish(r, 0);
                } else {
                    r->n_gen = 1;
                    if (nc_req_push_token(r, next, nc_now() - r->t_dec0) != 0) {
                        r->stop_reason = 2;
                        active[r->slot] = NULL;
                        n_active--;
                        nc_req_finish(r, 0);
                    } else if (r->n_gen >= r->max_new || r->pos >= c->max_ctx) {
                        r->stop_reason = 0;
                        active[r->slot] = NULL;
                        n_active--;
                        nc_req_finish(r, 0);
                    } else {
                        r->next_tok = next;
                    }
                }
            }
            }

            if (n_active > 0) {
                int32_t b_ids[NC_MAX_SLOTS];
                uint32_t b_slots[NC_MAX_SLOTS];
                uint32_t b_pos[NC_MAX_SLOTS];
                int32_t b_preds[NC_MAX_SLOTS];
                nc_req_t *b_reqs[NC_MAX_SLOTS];
                uint32_t B = 0;
                for (int s = 0; s < NC_MAX_SLOTS; s++) {
                    if (active[s]) {
                        b_reqs[B] = active[s];
                        b_ids[B] = active[s]->next_tok;
                        b_slots[B] = (uint32_t)s;
                        b_pos[B] = active[s]->pos;
                        B++;
                    }
                }
                double gpu_step = 0.0;
                nc_forward_batch(c, b_ids, b_slots, b_pos, B, b_preds, &gpu_step);
                for (uint32_t b = 0; b < B; b++) {
                    nc_req_t *r = b_reqs[b];
                    r->pos++;
                    r->gpu_dec += gpu_step / (double)B;
                    int32_t nt = b_preds[b];
                    if (r->do_sample) {
                        nc_dist_t dn;
                        nc_build_dist((const float *)c->b_logits.contents + (size_t)b * NC_VOCAB,
                                      r->temp, r->top_p, &dn);
                        nt = nc_sample_dist(&dn, &r->rng);
                    }
                    if (nt < 0 || nt == c->tk.eos_id) {
                        r->stop_reason = 1;
                        active[r->slot] = NULL;
                        n_active--;
                        nc_req_finish(r, 0);
                    } else {
                        r->n_gen++;
                        if (nc_req_push_token(r, nt, nc_now() - r->t_dec0) != 0) {
                            r->stop_reason = 2;
                            active[r->slot] = NULL;
                            n_active--;
                            nc_req_finish(r, 0);
                        } else if (r->n_gen >= r->max_new || r->pos >= c->max_ctx) {
                            r->stop_reason = 0;
                            active[r->slot] = NULL;
                            n_active--;
                            nc_req_finish(r, 0);
                        } else {
                            r->next_tok = nt;
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

int nc_engine_generate(nc_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                       const nc_gen_params_t *params, nc_token_cb cb, void *user_ctx,
                       nc_gen_stats_t *out_stats)
{
    if (!eng || !eng->box || !prompt_ids || n_prompt == 0) return -1;
    NCEngineBox *box = (__bridge NCEngineBox *)eng->box;
    nc_ctx_t *c = &box->c;

    nc_req_t req;
    memset(&req, 0, sizeof(req));
    req.prompt_ids = prompt_ids;
    req.n_prompt = n_prompt;
    if (params) req.params = *params;
    pthread_mutex_init(&req.mu, NULL);
    pthread_cond_init(&req.cv, NULL);

    pthread_mutex_lock(&eng->mu);
    while (eng->n_pending >= 64 && !eng->shutdown) {
        pthread_cond_wait(&eng->cv, &eng->mu);
    }
    if (eng->shutdown) {
        pthread_mutex_unlock(&eng->mu);
        pthread_cond_destroy(&req.cv);
        pthread_mutex_destroy(&req.mu);
        return -1;
    }
    eng->pending[eng->n_pending++] = &req;
    pthread_cond_broadcast(&eng->cv);
    pthread_mutex_unlock(&eng->mu);

    char piece[256];
    int emitted = 0;
    for (;;) {
        pthread_mutex_lock(&req.mu);
        while (req.tok_head == req.tok_tail && !req.done) {
            pthread_cond_wait(&req.cv, &req.mu);
        }
        if (req.tok_head < req.tok_tail) {
            int32_t tid = req.tok_ids[req.tok_head];
            double dt = req.tok_dt[req.tok_head];
            req.tok_head++;
            pthread_mutex_unlock(&req.mu);
            emitted++;
            size_t bl = tekken_decode(&c->tk, tid, piece, sizeof(piece));
            if (cb && cb(tid, piece, bl, emitted, dt, user_ctx) != 0) {
                pthread_mutex_lock(&req.mu);
                req.cancelled = 1;
                pthread_mutex_unlock(&req.mu);
            }
        } else if (req.done) {
            pthread_mutex_unlock(&req.mu);
            break;
        } else {
            pthread_mutex_unlock(&req.mu);
        }
    }

    if (out_stats) *out_stats = req.stats;
    int rc = req.rc;
    free(req.tok_ids);
    free(req.tok_dt);
    pthread_cond_destroy(&req.cv);
    pthread_mutex_destroy(&req.mu);
    return rc;
}

int mlxasm_run_nemochonk(const char *model_dir, const char *shader_path,
                         const char *prompt, int max_new, int raw,
                         int n_draft, uint32_t max_ctx)
{
    @autoreleasepool {
        nc_ctx_t c = {0};
        const char *dbg_env = getenv("MLXASM_NC_DEBUG");
        int eff_draft = (dbg_env && atoi(dbg_env) > 0) ? 0 : n_draft;
        if (nc_init(&c, model_dir, shader_path, max_ctx, eff_draft) != 0) return -1;

        size_t max_prompt_tok = c.max_ctx > 65536u ? (size_t)c.max_ctx : 65536u;
        int32_t *prompt_ids = malloc(max_prompt_tok * sizeof(int32_t));
        size_t n_prompt = 0;

        const char *bench_pf = getenv("MLXASM_BENCH_PF");
        if (bench_pf && atoi(bench_pf) > 0) {
            n_prompt = (size_t)atoi(bench_pf);
            if (n_prompt > max_prompt_tok) n_prompt = max_prompt_tok;
            prompt_ids[0] = c.tk.bos_id;
            for (size_t i = 1; i < n_prompt; i++) prompt_ids[i] = 1000 + (int32_t)((i * 37) % 50000);
        } else {
            size_t plen = strlen(prompt);
            char *fmt = malloc(plen + 128);
            if (raw) {
                snprintf(fmt, plen + 128, "<s>%s", prompt);
            } else {
                snprintf(fmt, plen + 128, "<s>[INST]%s[/INST]", prompt);
            }
            n_prompt = tekken_encode(&c.tk, fmt, strlen(fmt), prompt_ids, max_prompt_tok, 1);
            free(fmt);
        }
        fprintf(stderr, "Prompt tokens: %zu | Max new: %d\n", n_prompt, max_new);
        nc_alloc_scratch(&c, n_prompt);

        if (c.profile == 3) {
            nc_reset_states(&c);
            uint32_t sweep_pos[] = { 1024u, 8192u, 16384u, 32768u, 65536u, 100000u, 200000u, 300000u };
            int32_t dtok = 13125;
            int32_t v8[8] = { 13125, 13125, 13125, 13125, 13125, 13125, 13125, 13125 };
            int32_t vp[8] = { 0 };
            for (size_t si = 0; si < sizeof(sweep_pos) / sizeof(sweep_pos[0]); si++) {
                uint32_t sp = sweep_pos[si];
                if (sp + 8u >= c.max_ctx) continue;
                nc_profile_step(&c, &dtok, 1, sp);
                nc_profile_step(&c, v8, 4, sp);
                nc_profile_step(&c, v8, 6, sp);
                if (c.use_mtp) {
                    double gv4 = 0.0, gv6 = 0.0, gm = 0.0;
                    nc_forward_verify(&c, v8, 4, sp, vp, NULL);
                    if (c.gdn_mode > 0) nc_set_gdp_commit_linear(&c, 3u);
                    nc_forward_verify(&c, v8, 4, sp, vp, &gv4);
                    nc_forward_verify(&c, v8, 6, sp, vp, NULL);
                    if (c.gdn_mode > 0) nc_set_gdp_commit_linear(&c, 3u);
                    nc_forward_verify(&c, v8, 6, sp, vp, &gv6);
                    nc_mtp_step(&c, &dtok, 1, sp, c.b_h_final, 0, 1, -1, &gm);
                    fprintf(stderr, "[sweep pos=%u] verify_T4=%.2fms | verify_T6=%.2fms | mtp_T1=%.2fms\n",
                            sp, gv4 * 1e3, gv6 * 1e3, gm * 1e3);
                }
            }
            nc_reset_states(&c);
            free(prompt_ids);
            return 0;
        } else if (c.profile) {
            nc_reset_states(&c);
            uint32_t pt = n_prompt > c.pf_chunk ? c.pf_chunk : (uint32_t)n_prompt;
            nc_profile_step(&c, prompt_ids, pt, 0);
            int32_t dtok = 13125;
            nc_profile_step(&c, &dtok, 1, pt);
            if (c.use_mtp) {
                int32_t v4[4] = { 13125, 13125, 13125, 13125 };
                int32_t vp[4] = { 0, 0, 0, 0 };
                double gv = 0.0, gm = 0.0;
                nc_profile_step(&c, v4, 4, pt);
                if (c.gdn_mode > 0) {
                    nc_forward_verify(&c, v4, 4, pt, vp, NULL);
                    nc_set_gdp_commit_linear(&c, 3u);
                    nc_forward_verify(&c, v4, 4, pt, vp, &gv);
                    nc_mtp_step(&c, &dtok, 1, pt, c.b_h_final, 0, 1, -1, &gm);
                    fprintf(stderr, "[profile MTP] verify_T4+rep3=%.2fms | mtp_T1=%.2fms\n", gv * 1e3, gm * 1e3);
                } else {
                    nc_forward_verify(&c, v4, 4, pt, vp, &gv);
                    nc_mtp_step(&c, &dtok, 1, pt, c.b_h_final, 0, 1, 0, &gm);
                    fprintf(stderr, "[profile MTP] verify_T4=%.2fms | mtp_T1+rollback=%.2fms\n", gv * 1e3, gm * 1e3);
                }
            }
            nc_reset_states(&c);
        }

        float cli_temp = 0.0f;
        float cli_top_p = 1.0f;
        uint64_t cli_rng = 0x9e3779b97f4a7c15ULL;
        if (getenv("MLXASM_TEMP")) cli_temp = (float)atof(getenv("MLXASM_TEMP"));
        if (getenv("MLXASM_TOP_P")) cli_top_p = (float)atof(getenv("MLXASM_TOP_P"));
        if (getenv("MLXASM_SEED")) cli_rng = (uint64_t)strtoull(getenv("MLXASM_SEED"), NULL, 10);
        int cli_sample = (cli_temp > 1e-5f);
        float sample_delta = cli_sample ? fmaxf(20.0f * cli_temp, 16.0f) : 0.0f;
        uint32_t k_draft = cli_sample ? NC_DRAFT_TOPK_SAMPLE : NC_DRAFT_TOPK_GREEDY;
        if (c.use_mtp) nc_draft_shortlist_prepare(&c, prompt_ids, n_prompt);

        double t_pf0 = nc_now();
        double gpu_pf = 0.0;
        int32_t next = -1;
        uint32_t pos = 0;
        int32_t *mtp_ids = c.use_mtp ? malloc(c.pf_chunk * sizeof(int32_t)) : NULL;
        while (pos < n_prompt) {
            uint32_t chunk = (uint32_t)(n_prompt - pos);
            if (chunk > c.pf_chunk) chunk = c.pf_chunk;
            int is_last = (pos + chunk == n_prompt);
            next = nc_forward_chunk(&c, prompt_ids + pos, chunk, pos, is_last, c.use_mtp, &gpu_pf);
            if (is_last && cli_sample) {
                nc_dist_t d0;
                nc_build_dist((const float *)c.b_logits.contents, cli_temp, cli_top_p, &d0);
                next = nc_sample_dist(&d0, &cli_rng);
            }
            if (c.use_mtp) {
                if (is_last) nc_draft_shortlist_add(&c, next);
                for (uint32_t i = 0; i < chunk; i++) {
                    size_t g = (size_t)pos + i + 1;
                    mtp_ids[i] = (g < n_prompt) ? prompt_ids[g] : next;
                }
                nc_mtp_step_root(&c, mtp_ids, chunk, pos, c.b_h_final, 0, is_last, k_draft, -1, 0, NULL, NULL, &gpu_pf);
            }
            pos += chunk;
        }
        double t_pf = nc_now() - t_pf0;
        free(mtp_ids);
        nc_shrink_scratch_for_decode(&c);

        nc_hybrid_spec_t sst;
        memset(&sst, 0, sizeof(sst));
        if (c.use_mtp && c.use_ngram && next >= 0 && next != c.tk.eos_id && max_new > 0) {
            nc_sam_state_init(&c, &sst, prompt_ids, n_prompt, next, pos);
        }
        free(prompt_ids);

        double t_dec0 = nc_now();
        double gpu_dec = 0.0;
        double gpu_ver = 0.0;
        double gpu_mtp = 0.0;
        int n_gen = 0;
        int n_verify_steps = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        int sum_tree_t = 0;
        int sum_rounds = 0;
        char piece[256];
        volatile _Atomic uint32_t *sent_ptr = (volatile _Atomic uint32_t *)c.b_sentinel.contents;

        if (!c.use_mtp) {
            id<MTLCommandBuffer> cur_cb = nil;
            id<MTLCommandBuffer> pre_cb = nil;
            id<MTLCommandBuffer> prev_cb = nil;
            uint32_t cur_seq = 0;
            for (int step = 0; step < max_new; step++) {
                if (next < 0 || next == c.tk.eos_id) break;
                int has_next = (step + 1 < max_new && pos < c.max_ctx);
                if (has_next && !c.debug && c.cb_splits <= 1) {
                    nc_fill_embed_cpu(&c, &next, 1);
                    cur_seq = c.use_spin ? ++c.sent_seq : 0;
                    if (pre_cb) {
                        cur_cb = pre_cb;
                        pre_cb = nil;
                    } else {
                        cur_cb = nc_build_model_cb(&c, 1, pos, 0, 1, 0, -1, cur_seq, sample_delta);
                    }
                    [cur_cb commit];
                    nc_gdp_on_model_commit(&c, 1, 0);
                }
                size_t bl = tekken_decode(&c.tk, next, piece, sizeof(piece));
                fwrite(piece, 1, bl, stdout);
                fflush(stdout);
                n_gen++;
                if (!has_next) break;
                if (c.use_preencode && !c.debug && c.cb_splits <= 1 &&
                    step + 2 < max_new && pos + 1 < c.max_ctx) {
                    pre_cb = nc_build_model_cb(&c, 1, pos + 1, 0, 1, 0, -1,
                                               c.use_spin ? (c.sent_seq + 1) : 0, sample_delta);
                }
                if (cur_cb) {
                    if (c.use_spin) nc_spin_wait_cb(cur_cb, &sent_ptr[0], cur_seq);
                    else [cur_cb waitUntilCompleted];
                    nc_collect_gpu_time(prev_cb, &gpu_dec);
                    prev_cb = cur_cb;
                    cur_cb = nil;
                    next = *(const int32_t *)c.b_argmax_out.contents;
                    if (cli_sample) {
                        nc_dist_t dn;
                        nc_build_dist_fast(&c, 0, cli_temp, cli_top_p, &dn);
                        next = nc_sample_dist(&dn, &cli_rng);
                    }
                } else {
                    next = nc_forward_chunk_ex(&c, &next, 1, pos, 1, 0, sample_delta, &gpu_dec);
                    if (cli_sample) {
                        nc_dist_t dn;
                        nc_build_dist_fast(&c, 0, cli_temp, cli_top_p, &dn);
                        next = nc_sample_dist(&dn, &cli_rng);
                    }
                }
                pos++;
            }
            pre_cb = nil;
            nc_collect_gpu_time(prev_cb, &gpu_dec);
            prev_cb = nil;
        } else {
            id<MTLCommandBuffer> prev_ver_cb = nil;
            id<MTLCommandBuffer> prev_mtp_cb = nil;
            if (next >= 0 && next != c.tk.eos_id && max_new > 0) {
                size_t bl = tekken_decode(&c.tk, next, piece, sizeof(piece));
                fwrite(piece, 1, bl, stdout);
                fflush(stdout);
                n_gen++;
                int32_t cur_tok = next;
                int hint_t = 0;
                while (n_gen < max_new && pos < c.max_ctx && cur_tok >= 0 && cur_tok != c.tk.eos_id) {
                    int stop_loop = 0;
                    @autoreleasepool {
                    int rem = max_new - n_gen;
                    int max_t_rem = (int)(c.max_ctx - pos);
                    int max_depth_rem = rem - 1;
                    if (max_depth_rem > max_t_rem - 1) max_depth_rem = max_t_rem - 1;
                    if (max_depth_rem <= 0 || max_t_rem <= 1) {
                        int32_t nt = nc_forward_chunk_ex(&c, &cur_tok, 1, pos, 1, 0, sample_delta, &gpu_ver);
                        if (cli_sample) {
                            nc_dist_t dn;
                            nc_build_dist_fast(&c, 0, cli_temp, cli_top_p, &dn);
                            nt = nc_sample_dist(&dn, &cli_rng);
                        }
                        pos++;
                        if (nt >= 0 && nt != c.tk.eos_id) {
                            size_t bl2 = tekken_decode(&c.tk, nt, piece, sizeof(piece));
                            fwrite(piece, 1, bl2, stdout);
                            fflush(stdout);
                            n_gen++;
                        }
                        stop_loop = 1;
                    } else {

                    id<MTLCommandBuffer> pre_cbs[NC_MAX_SPEC_T + 1] = { nil };
                    uint32_t pre_seqs[NC_MAX_SPEC_T + 1] = { 0 };
                    nc_tree_plan_t plan;
                    int got_sam = c.use_ngram
                        ? nc_spec_try_sam_plan(&c, NULL, &sst, cur_tok, max_depth_rem, max_t_rem,
                                               k_draft, &prev_mtp_cb, &gpu_mtp, &plan)
                        : 0;
                    if (!got_sam) {
                        nc_spec_build_tree(&c, NULL, pos, cur_tok, max_depth_rem, max_t_rem, hint_t,
                                           cli_sample, cli_temp, cli_top_p, sample_delta, &cli_rng,
                                           pre_cbs, pre_seqs, &prev_mtp_cb, &gpu_mtp, &plan);
                        hint_t = plan.T;
                    }
                    uint32_t T_v = (uint32_t)plan.T;
                    int32_t v_pred[NC_MAX_SPEC_T];
                    nc_forward_verify_tree(&c, plan.v_ids, T_v, pos, plan.is_tree,
                                           plan.v_parent, plan.tmeta, plan.v_tree_mask,
                                           sample_delta, v_pred,
                                           pre_cbs, pre_seqs, &prev_ver_cb, &gpu_ver);
                    n_verify_steps++;
                    sum_tree_t += plan.T;
                    sum_rounds += plan.rounds_used;
                    total_drafted += plan.max_depth;

                    int win_path[NC_MAX_SPEC_T];
                    int32_t acc_pred[NC_MAX_SPEC_T];
                    int n_acc = nc_spec_verify_tree(&c, &plan, v_pred, cli_sample, cli_temp, cli_top_p, &cli_rng,
                                                    win_path, acc_pred);
                    int k = n_acc - 1;
                    total_accepted += k;

                    int will_stop = (n_gen + n_acc >= max_new) || (pos + (uint32_t)n_acc >= c.max_ctx);
                    for (int j = 0; j < n_acc; j++) {
                        nc_draft_shortlist_add(&c, acc_pred[j]);
                        if (acc_pred[j] < 0 || acc_pred[j] == c.tk.eos_id) { will_stop = 1; break; }
                    }
                    int strong_match = c.use_ngram
                        ? nc_sam_update_after_verify(&c, &sst, acc_pred, k,
                                                     plan.from_sam ? (plan.T - 1) : plan.max_depth,
                                                     plan.from_sam, pos)
                        : 0;

                    if (!will_stop) {
                        int win_node = win_path[n_acc - 1];
                        if (c.gdn_mode > 0) nc_set_gdp_commit_path_i(&c, win_path, (uint32_t)n_acc);
                        int contig = 1;
                        for (int j = 0; j < n_acc; j++) {
                            if (win_path[j] != j) { contig = 0; break; }
                        }
                        int do_lazy = (c.use_ngram && c.ngram_lazy_mtp && c.gdn_mode > 0 &&
                                       (max_new - (n_gen + n_acc)) > 1 && strong_match && contig);
                        if (do_lazy) {
                            for (int j = 0; j < n_acc; j++) {
                                size_t bl2 = tekken_decode(&c.tk, acc_pred[j], piece, sizeof(piece));
                                fwrite(piece, 1, bl2, stdout);
                                n_gen++;
                            }
                            fflush(stdout);
                            if (sst.mtp_pending + (uint32_t)n_acc > NC_MTP_PENDING_CAP) {
                                nc_sam_flush_mtp_root(&c, NULL, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                            }
                            memcpy((float *)c.b_mtp_pending_h.contents + (size_t)sst.mtp_pending * NC_DIM,
                                   c.b_h_final.contents, (size_t)n_acc * NC_DIM * sizeof(float));
                            memcpy(sst.mtp_pending_ids + sst.mtp_pending, acc_pred, (size_t)n_acc * sizeof(int32_t));
                            sst.mtp_pending += (uint32_t)n_acc;
                            sst.mtp_has_d0 = 0;
                            sst.mtp_lazy_skips++;
                            pos += (uint32_t)n_acc;
                            cur_tok = acc_pred[k];
                        } else {
                        int rollback_slot = (c.gdn_mode == 0 && win_node < plan.T - 1) ? win_node : -1;
                        id<MTLBuffer> h_src_buf = c.b_h_final;
                        const int32_t *m_ids = acc_pred;
                        uint32_t m_cnt = (uint32_t)n_acc;
                        uint32_t m_pos = pos;
                        int m_compact = (plan.is_tree && !contig);
                        if (!contig) {
                            const float *hf = (const float *)c.b_h_final.contents;
                            float *hd = (float *)c.b_mtp_h.contents;
                            for (int j = 0; j < n_acc; j++) {
                                memcpy(hd + (size_t)j * NC_DIM, hf + (size_t)win_path[j] * NC_DIM, NC_DIM * sizeof(float));
                            }
                            h_src_buf = c.b_mtp_h;
                        }
                        if (c.use_ngram && sst.mtp_pending > 0) {
                            if (sst.mtp_pending + (uint32_t)n_acc > NC_MTP_PENDING_CAP) {
                                nc_sam_flush_mtp_root(&c, NULL, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                            }
                            memcpy((float *)c.b_mtp_pending_h.contents + (size_t)sst.mtp_pending * NC_DIM,
                                   h_src_buf.contents, (size_t)n_acc * NC_DIM * sizeof(float));
                            memcpy(sst.mtp_pending_ids + sst.mtp_pending, acc_pred, (size_t)n_acc * sizeof(int32_t));
                            m_ids = sst.mtp_pending_ids;
                            m_cnt = sst.mtp_pending + (uint32_t)n_acc;
                            m_pos = sst.mtp_pos;
                            h_src_buf = c.b_mtp_pending_h;
                            m_compact = 0;
                            sst.mtp_pos = m_pos + m_cnt;
                            sst.mtp_pending = 0;
                        }
                        uint32_t root_seq = 0;
                        id<MTLCommandBuffer> root_cb = nc_mtp_step_root_launch(
                            &c, m_ids, m_cnt, m_pos, h_src_buf, 0, 1, k_draft,
                            rollback_slot, m_compact, win_path, c.use_spin ? &root_seq : NULL);
                        for (int j = 0; j < n_acc; j++) {
                            size_t bl2 = tekken_decode(&c.tk, acc_pred[j], piece, sizeof(piece));
                            fwrite(piece, 1, bl2, stdout);
                            n_gen++;
                        }
                        fflush(stdout);
                        nc_mtp_step_root_wait(&c, root_cb, root_seq, &prev_mtp_cb, &gpu_mtp);
                        pos += (uint32_t)n_acc;
                        cur_tok = acc_pred[k];
                        if (c.use_ngram) {
                            sst.mtp_d0 = nc_draft_root_top1(&c);
                            sst.mtp_has_d0 = 1;
                            sst.mtp_pos = pos;
                        }
                        }
                    } else {

                    int stop = 0;
                    for (int j = 0; j < n_acc; j++) {
                        int32_t tid = acc_pred[j];
                        if (tid < 0 || tid == c.tk.eos_id) { stop = 1; break; }
                        size_t bl2 = tekken_decode(&c.tk, tid, piece, sizeof(piece));
                        fwrite(piece, 1, bl2, stdout);
                        n_gen++;
                        if (n_gen >= max_new) { stop = 1; break; }
                    }
                    fflush(stdout);
                    if (stop) {
                        stop_loop = 1;
                    } else {

                    int win_node = win_path[n_acc - 1];
                    if (c.gdn_mode > 0) nc_set_gdp_commit_path_i(&c, win_path, (uint32_t)n_acc);
                    int rollback_slot = (c.gdn_mode == 0 && win_node < plan.T - 1) ? win_node : -1;
                    int contig = 1;
                    for (int j = 0; j < n_acc; j++) {
                        if (win_path[j] != j) { contig = 0; break; }
                    }
                    id<MTLBuffer> h_src_buf = c.b_h_final;
                    if (!contig) {
                        const float *hf = (const float *)c.b_h_final.contents;
                        float *hd = (float *)c.b_mtp_h.contents;
                        for (int j = 0; j < n_acc; j++) {
                            memcpy(hd + (size_t)j * NC_DIM, hf + (size_t)win_path[j] * NC_DIM, NC_DIM * sizeof(float));
                        }
                        h_src_buf = c.b_mtp_h;
                    }
                    if (c.use_ngram && sst.mtp_pending > 0) {
                        nc_sam_flush_mtp_root(&c, NULL, &sst, 0, k_draft, &prev_mtp_cb, &gpu_mtp);
                    }
                    nc_mtp_step_root(&c, acc_pred, (uint32_t)n_acc, pos, h_src_buf, 0, 1, k_draft,
                                     rollback_slot, (plan.is_tree && !contig), win_path, &prev_mtp_cb, &gpu_mtp);
                    pos += (uint32_t)n_acc;
                    cur_tok = acc_pred[k];
                    if (c.use_ngram) {
                        sst.mtp_d0 = nc_draft_root_top1(&c);
                        sst.mtp_has_d0 = 1;
                        sst.mtp_pos = pos;
                    }
                    }
                    }
                    }
                    }
                    if (stop_loop) break;
                }
            }
            nc_collect_gpu_time(prev_ver_cb, &gpu_ver);
            nc_collect_gpu_time(prev_mtp_cb, &gpu_mtp);
            prev_ver_cb = nil;
            prev_mtp_cb = nil;
            gpu_dec = gpu_ver + gpu_mtp;
        }
        double t_dec = nc_now() - t_dec0;
        printf("\n");

        int dec_steps = n_gen > 1 ? (n_gen - 1) : 1;
        fprintf(stderr, "[perf] prefill: %.1f tok/s (%.1f ms, GPU %.1f tok/s) | decode: %.1f tok/s (%.2f ms/tok, GPU %.1f tok/s, %d tok)",
                (double)n_prompt / (t_pf > 0 ? t_pf : 1e-9), t_pf * 1e3,
                (double)n_prompt / (gpu_pf > 0 ? gpu_pf : 1e-9),
                (double)dec_steps / (t_dec > 0 ? t_dec : 1e-9), (t_dec * 1e3) / dec_steps,
                (double)dec_steps / (gpu_dec > 0 ? gpu_dec : 1e-9), n_gen);
        if (c.use_mtp && n_verify_steps > 0) {
            if (c.use_ngram) {
                fprintf(stderr, " | SPEC: %.2f tok/step (%d/%d = %.1f%%, avgT=%.2f rnd=%.2f sam=%d/%d[%d] tree=%d/%d[%d] lazy=%d, ver=%.1fms mtp=%.1fms, ex=%u%s)",
                        (double)(total_accepted + n_verify_steps) / n_verify_steps,
                        total_accepted, total_drafted,
                        total_drafted > 0 ? 100.0 * total_accepted / total_drafted : 0.0,
                        (double)sum_tree_t / n_verify_steps, (double)sum_rounds / n_verify_steps,
                        sst.sam_accepted, sst.sam_drafted, sst.sam_steps,
                        sst.tree_accepted, sst.tree_drafted, sst.tree_steps, sst.mtp_lazy_skips,
                        gpu_ver * 1e3, gpu_mtp * 1e3, c.draft_n_extra, c.draft_use_full ? "F" : "");
            } else {
                fprintf(stderr, " | MTP-%d: %.2f tok/step (%d/%d = %.1f%%, avgT=%.2f rnd=%.2f, ver=%.1fms mtp=%.1fms, ex=%u%s)",
                        c.n_draft, (double)(total_accepted + n_verify_steps) / n_verify_steps,
                        total_accepted, total_drafted,
                        total_drafted > 0 ? 100.0 * total_accepted / total_drafted : 0.0,
                        (double)sum_tree_t / n_verify_steps, (double)sum_rounds / n_verify_steps,
                        gpu_ver * 1e3, gpu_mtp * 1e3, c.draft_n_extra, c.draft_use_full ? "F" : "");
            }
        }
        fprintf(stderr, "\n");

        nc_destroy(&c);
        return 0;
    }
}
