#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../minicpmo.h"
#include "../ngram_sam.h"

#define MCPO_MAX_WINDOWS 64
#define MCPO_PF_CHUNK 512u
#define MCPO_ARGMAX_PARTS 8192u
#define MCPO_GQA_MAX_SPLITS 8u
#define MCPO_MAX_WORK_TILES 2048u
#define MCPO_MAX_VERIFY 8u
#define MCPO_BARRIER(enc, is_ser) do { if (!(is_ser)) [(enc) memoryBarrierWithScope:MTLBarrierScopeBuffers]; } while (0)

typedef struct {
    id<MTLBuffer> buf;
    NSUInteger off;
    uint32_t ggml_type;
    int is_q4a;
    uint32_t rows;
    uint32_t cols;
} mcpo_slice_t;

typedef struct {
    id<MTLBuffer> win_buf[MCPO_MAX_WINDOWS];
    uint64_t win_start[MCPO_MAX_WINDOWS];
    uint64_t win_len[MCPO_MAX_WINDOWS];
    int n_windows;
} mcpo_mmap_wins_t;

typedef struct {
    int is_gdn;
    mcpo_slice_t attn_norm;
    mcpo_slice_t post_norm;
    mcpo_slice_t attn_qkv;
    mcpo_slice_t attn_gate;
    mcpo_slice_t ba_f16;
    mcpo_slice_t ssm_a;
    mcpo_slice_t ssm_dt;
    mcpo_slice_t ssm_conv1d;
    mcpo_slice_t ssm_norm;
    mcpo_slice_t ssm_out;
    mcpo_slice_t attn_q;
    mcpo_slice_t attn_k;
    mcpo_slice_t attn_v;
    mcpo_slice_t attn_o;
    mcpo_slice_t attn_q_norm;
    mcpo_slice_t attn_k_norm;
    mcpo_slice_t router_f16;
    mcpo_slice_t ffn_gate_exps;
    mcpo_slice_t ffn_up_exps;
    mcpo_slice_t ffn_down_exps;
    mcpo_slice_t ffn_gate_shexp;
    mcpo_slice_t ffn_up_shexp;
    mcpo_slice_t ffn_down_shexp;
    id<MTLBuffer> conv_state;
    id<MTLBuffer> conv_state_alt;
    int conv_parity;
    id<MTLBuffer> ssm_state;
    id<MTLBuffer> v_conv_win;
    id<MTLBuffer> v_conv_out;
    id<MTLBuffer> v_bg;
    id<MTLBuffer> k_cache;
    id<MTLBuffer> v_cache;
} mcpo_gpu_layer_t;

typedef struct {
    mcpo_slice_t ln1w, ln1b;
    mcpo_slice_t qw, qb, kw, kb, vw, vb, ow, ob;
    mcpo_slice_t ln2w, ln2b;
    mcpo_slice_t fc1w, fc1b, fc2w, fc2b;
} mcpo_gpu_vit_layer_t;

typedef struct {
    gguf_file_t gguf;
    mcpo_vision_cfg_t cfg;
    mcpo_mmap_wins_t wins;
    mcpo_slice_t patch_w, patch_b, pos_emb;
    mcpo_gpu_vit_layer_t *layers;
    int has_merger;
    mcpo_slice_t m_ln1w, m_ln1b;
    mcpo_slice_t m_qw, m_qb, m_kw, m_kb, m_vw, m_vb, m_ow, m_ob;
    mcpo_slice_t m_dlnw, m_dlnb, m_f1w, m_f1b, m_f2w, m_f2b;
    mcpo_slice_t post_lnw, post_lnb;
    mcpo_slice_t mm_nw, mm_nb, mm_uw, mm_ub, mm_dw, mm_db;
    uint32_t scratch_seq;
    id<MTLBuffer> b_patches;
    id<MTLBuffer> b_hidden;
    id<MTLBuffer> b_normed;
    id<MTLBuffer> b_q;
    id<MTLBuffer> b_k;
    id<MTLBuffer> b_v;
    id<MTLBuffer> b_ao;
    id<MTLBuffer> b_mlp;
    id<MTLBuffer> b_m4;
    id<MTLBuffer> b_m4n;
    id<MTLBuffer> b_mres;
    id<MTLBuffer> b_out;
} mcpo_gpu_vision_t;

typedef struct {
    mcpo_slice_t ln1w, ln1b;
    mcpo_slice_t qw, qb, kw, vw, vb, ow, ob;
    mcpo_slice_t ln2w, ln2b;
    mcpo_slice_t m0w, m0b, m2w, m2b;
} mcpo_gpu_aud_layer_t;

typedef struct {
    gguf_file_t gguf;
    mcpo_audio_cfg_t cfg;
    mcpo_mmap_wins_t wins;
    mcpo_slice_t c1w, c1b, c2w, c2b, pos_emb;
    mcpo_gpu_aud_layer_t *layers;
    mcpo_slice_t post_lnw, post_lnb;
    mcpo_slice_t p1w, p1b, p2w, p2b;
    uint32_t scratch_frames;
    id<MTLBuffer> b_mel;
    id<MTLBuffer> b_im2col;
    id<MTLBuffer> b_c1;
    id<MTLBuffer> b_hidden;
    id<MTLBuffer> b_normed;
    id<MTLBuffer> b_q;
    id<MTLBuffer> b_k;
    id<MTLBuffer> b_v;
    id<MTLBuffer> b_ao;
    id<MTLBuffer> b_mlp;
    id<MTLBuffer> b_proj;
    id<MTLBuffer> b_pool;
} mcpo_gpu_audio_t;

struct mcpo_metal_engine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLLibrary> m4lib;
    id residency_set;
    char dev_name[128];
    int metal4_active;
    int metal4_i8_active;
    int can_serial_m1;
    mcpo_weight_mode_t weight_mode;
    double load_sec;
    uint64_t weight_bytes;

    gguf_file_t gguf;
    ai_tokenizer_t tok;
    mcpo_llm_cfg_t cfg;
    mcpo_mmap_wins_t llm_wins;
    uint32_t max_ctx;
    uint32_t max_batch;
    uint32_t pos;
    int logits_valid;
    uint32_t last_out_rows;

    mcpo_slice_t tok_embd;
    mcpo_slice_t output_norm;
    mcpo_slice_t output;
    mcpo_gpu_layer_t *layers;
    NSMutableArray<id<MTLBuffer>> *owned_bufs;

    id<MTLBuffer> b_tok_ids;
    id<MTLBuffer> b_x;
    id<MTLBuffer> b_xn;
    id<MTLBuffer> b_qkv;
    id<MTLBuffer> b_conv;
    id<MTLBuffer> b_z;
    id<MTLBuffer> b_alpha;
    id<MTLBuffer> b_beta;
    id<MTLBuffer> b_bg;
    id<MTLBuffer> b_gdn_raw;
    id<MTLBuffer> b_gdn_rms;
    id<MTLBuffer> b_gdn_out;
    id<MTLBuffer> b_qfull;
    id<MTLBuffer> b_qrot;
    id<MTLBuffer> b_kcur;
    id<MTLBuffer> b_vcur;
    id<MTLBuffer> b_attn_out;
    id<MTLBuffer> b_gqa_part_out;
    id<MTLBuffer> b_gqa_part_ml;
    id<MTLBuffer> b_rlogits;
    id<MTLBuffer> b_router_done;
    id<MTLBuffer> b_top_ids;
    id<MTLBuffer> b_top_w;
    id<MTLBuffer> b_moe_act;
    id<MTLBuffer> b_slot_out;
    id<MTLBuffer> b_shexp_g;
    id<MTLBuffer> b_shexp_u;
    id<MTLBuffer> b_shexp_out;
    id<MTLBuffer> b_bucket_tok;
    id<MTLBuffer> b_bucket_slot;
    id<MTLBuffer> b_work_tiles;
    id<MTLBuffer> b_ind_gu;
    id<MTLBuffer> b_ind_dn;
    id<MTLBuffer> b_n_uniq;
    id<MTLBuffer> b_u_exp;
    id<MTLBuffer> b_u_mask;
    id<MTLBuffer> b_u_slot;
    id<MTLBuffer> b_logits;
    id<MTLBuffer> b_arg_vals;
    id<MTLBuffer> b_arg_idxs;
    id<MTLBuffer> b_arg_out;
    id<MTLBuffer> b_tok_ring;
    id<MTLBuffer> b_i8_codes;
    id<MTLBuffer> b_i8_scales;

    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_rmsnorm;
    id<MTLComputePipelineState> p_add;
    id<MTLComputePipelineState> p_gemv_q4a[4];
    id<MTLComputePipelineState> p_gemv_q4a_nt1_rms;
    id<MTLComputePipelineState> p_gemv_q4a_nt1_4r_sk4;
    id<MTLComputePipelineState> p_gemv_q4a_nt1_2r_sk4;
    id<MTLComputePipelineState> p_gdn_in_proj_q4a_nt1_rms;
    id<MTLComputePipelineState> p_gqa_qkv_q4a_nt1_rms;
    id<MTLComputePipelineState> p_gdn_in_proj_q4k_nt1_rms;
    id<MTLComputePipelineState> p_gdn_in_proj_q6k_q4k_nt1_rms;
    id<MTLComputePipelineState> p_gqa_qkv_q4k_nt1_rms;
    id<MTLComputePipelineState> p_gqa_qkv_q4k_q6k_nt1_rms;
    id<MTLComputePipelineState> p_mm_q4a_nt8;
    id<MTLComputePipelineState> p_mm_q4a_nt8_32r;
    id<MTLComputePipelineState> p_gemv_q6_k[4];
    id<MTLComputePipelineState> p_gemv_q6_k_nt1_rms;
    id<MTLComputePipelineState> p_gemv_q4_k[4];
    id<MTLComputePipelineState> p_gemv_q4_k_nt1_rms;
    id<MTLComputePipelineState> p_gemv_q8_0[4];
    id<MTLComputePipelineState> p_gemv_q8_0_nt1_rms;
    id<MTLComputePipelineState> p_gemv_q4_0;
    id<MTLComputePipelineState> p_gemv_f16;
    id<MTLComputePipelineState> p_gemv_bf16;
    id<MTLComputePipelineState> p_gemv_f32;
    id<MTLComputePipelineState> p_lm_arg_q4a_nt1;
    id<MTLComputePipelineState> p_lm_arg_q6_k_nt1;
    id<MTLComputePipelineState> p_lm_arg_q4_k_nt1;
    id<MTLComputePipelineState> p_lm_arg_q8_0_nt1;
    id<MTLComputePipelineState> p_lm_arg_q4a_nt1_rms;
    id<MTLComputePipelineState> p_lm_arg_q6_k_nt1_rms;
    id<MTLComputePipelineState> p_lm_arg_q4_k_nt1_rms;
    id<MTLComputePipelineState> p_lm_arg_q8_0_nt1_rms;
    id<MTLComputePipelineState> p_lm_arg_q4a;
    id<MTLComputePipelineState> p_lm_arg_q4a_mm;
    id<MTLComputePipelineState> p_lm_arg_q6_k;
    id<MTLComputePipelineState> p_lm_arg_q4_k;
    id<MTLComputePipelineState> p_lm_arg_q8_0;
    id<MTLComputePipelineState> p_gdn_ba_proj;
    id<MTLComputePipelineState> p_gdn_ba_proj_rms;
    id<MTLComputePipelineState> p_gdn_ba_act;
    id<MTLComputePipelineState> p_gdn_conv_step;
    id<MTLComputePipelineState> p_gdn_conv_step128;
    id<MTLComputePipelineState> p_gdn_conv_pf_par;
    id<MTLComputePipelineState> p_gdn_conv_pf128;
    id<MTLComputePipelineState> p_gdn_conv_commit;
    id<MTLComputePipelineState> p_gdn_conv_pf;
    id<MTLComputePipelineState> p_gdn_rec_dec128;
    id<MTLComputePipelineState> p_gdn_rec_dec128_fused;
    id<MTLComputePipelineState> p_gdn_conv_rec_dec128_fused;
    id<MTLComputePipelineState> p_ssm_out_q4a_nt1;
    id<MTLComputePipelineState> p_ssm_out_q4a_nt1_4r_sk4;
    id<MTLComputePipelineState> p_ssm_out_q4a_nt1_2r_sk4;
    id<MTLComputePipelineState> p_ssm_out_q4_k_nt1;
    id<MTLComputePipelineState> p_ssm_out_q6_k_nt1;
    id<MTLComputePipelineState> p_gdn_rec_pf128;
    id<MTLComputePipelineState> p_gdn_rec_pf128_8r;
    id<MTLComputePipelineState> p_gdn_rec;
    id<MTLComputePipelineState> p_gdn_conv_verify;
    id<MTLComputePipelineState> p_gdn_rec_verify128;
    id<MTLComputePipelineState> p_gdn_rec_verify;
    id<MTLComputePipelineState> p_gdn_commit_conv;
    id<MTLComputePipelineState> p_gdn_commit_ssm128;
    id<MTLComputePipelineState> p_gdn_commit_ssm;
    id<MTLComputePipelineState> p_gdn_norm;
    id<MTLComputePipelineState> p_qk_rope_kv;
    id<MTLComputePipelineState> p_gqa_splitk;
    id<MTLComputePipelineState> p_gqa_combine;
    id<MTLComputePipelineState> p_gqa_1split;
    id<MTLComputePipelineState> p_gqa_1s_256_8sg;
    id<MTLComputePipelineState> p_gqa_1s_256_16sg;
    id<MTLComputePipelineState> p_gqa_qk_1s_256_8sg;
    id<MTLComputePipelineState> p_gqa_qk_1s_256_16sg;
    id<MTLComputePipelineState> p_gqa_pf;
    id<MTLComputePipelineState> p_pf_gqa_8h;
    id<MTLComputePipelineState> p_router_fused_m1;
    id<MTLComputePipelineState> p_router_fused_m1_rms;
    id<MTLComputePipelineState> p_router_fused_m1_rms_sk4;
    id<MTLComputePipelineState> p_router_gemv_f16;
    id<MTLComputePipelineState> p_router_topk;
    id<MTLComputePipelineState> p_moe_gu_q4a_m1_rt;
    id<MTLComputePipelineState> p_moe_gu_q4a_m1_rt_4r_sk4;
    id<MTLComputePipelineState> p_moe_gu_q4_k_m1_rt;
    id<MTLComputePipelineState> p_moe_gu_q8_0_m1_rt;
    id<MTLComputePipelineState> p_moe_gu_q4_k;
    id<MTLComputePipelineState> p_moe_gu_q8_0;
    id<MTLComputePipelineState> p_moe_gu_q4a;
    id<MTLComputePipelineState> p_moe_gu_f16;
    id<MTLComputePipelineState> p_moe_gu_bf16;
    id<MTLComputePipelineState> p_moe_gu_f32;
    id<MTLComputePipelineState> p_moe_dn_q6_k;
    id<MTLComputePipelineState> p_moe_dn_q6_k_e3;
    id<MTLComputePipelineState> p_moe_dn_q4_k;
    id<MTLComputePipelineState> p_moe_dn_q4_k_e3;
    id<MTLComputePipelineState> p_moe_dn_q8_0;
    id<MTLComputePipelineState> p_moe_dn_q4a;
    id<MTLComputePipelineState> p_moe_dn_q4a_e3;
    id<MTLComputePipelineState> p_moe_dn_f16;
    id<MTLComputePipelineState> p_moe_dn_bf16;
    id<MTLComputePipelineState> p_moe_dn_f32;
    id<MTLComputePipelineState> p_moe_dedup_small;
    id<MTLComputePipelineState> p_moe_gu_dedup_q4a;
    id<MTLComputePipelineState> p_moe_dn_dedup_q4a;
    id<MTLComputePipelineState> p_mm_moe_gu_dedup_q4a;
    id<MTLComputePipelineState> p_mm_moe_dn_dedup_q4a;
    id<MTLComputePipelineState> p_moe_gu_dedup_q4_k;
    id<MTLComputePipelineState> p_moe_dn_dedup_q6_k;
    id<MTLComputePipelineState> p_moe_gu_dedup_q8_0;
    id<MTLComputePipelineState> p_moe_dn_dedup_q8_0;
    id<MTLComputePipelineState> p_argmax1;
    id<MTLComputePipelineState> p_argmax2;
    id<MTLComputePipelineState> p_gemm_f16_m3[4];
    id<MTLComputePipelineState> p_gemm_f16_m3_32[4];
    id<MTLComputePipelineState> p_gemm_q4a_m3;
    id<MTLComputePipelineState> p_gemm_q8_0_m3;
    id<MTLComputePipelineState> p_gemm_q4_k_m3;
    id<MTLComputePipelineState> p_gemm_q6_k_m3;
    id<MTLComputePipelineState> p_moe_bucket_tiles;
    id<MTLComputePipelineState> p_pf_moe_gu_q4a;
    id<MTLComputePipelineState> p_pf_moe_gu_q4_k;
    id<MTLComputePipelineState> p_pf_moe_gu_q8_0;
    id<MTLComputePipelineState> p_pf_moe_dn_q4a;
    id<MTLComputePipelineState> p_pf_moe_dn_q6_k;
    id<MTLComputePipelineState> p_pf_moe_dn_q4_k;
    id<MTLComputePipelineState> p_pf_moe_dn_q8_0;
    id<MTLComputePipelineState> p_swiglu_pair;
    id<MTLComputePipelineState> p_moe_reduce_add;
    id<MTLComputePipelineState> p_layernorm;
    id<MTLComputePipelineState> p_sdpa_bidir_tc;
    id<MTLComputePipelineState> p_sdpa_bidir;
    id<MTLComputePipelineState> p_vis_win2x2;
    id<MTLComputePipelineState> p_vis_merge2x2;
    id<MTLComputePipelineState> p_vis_add_pos;
    id<MTLComputePipelineState> p_aud_im2col;
    id<MTLComputePipelineState> p_aud_add_pos;
    id<MTLComputePipelineState> p_aud_avgpool;

    id<MTLComputePipelineState> p_m4_gemm_f16[4];
    id<MTLComputePipelineState> p_m4_gemm_f16_128x64[4];
    id<MTLComputePipelineState> p_m4_gemm_f16_64x64[4];
    id<MTLComputePipelineState> p_m4_gemm_q4a;
    id<MTLComputePipelineState> p_m4_gemm_q4a_sk;
    id<MTLComputePipelineState> p_m4_gemm_q8_0;
    id<MTLComputePipelineState> p_m4_gemm_q4_k;
    id<MTLComputePipelineState> p_m4_gemm_q6_k;
    id<MTLComputePipelineState> p_m4_pf_moe_gu_q4a;
    id<MTLComputePipelineState> p_m4_pf_moe_dn_q4a;
    id<MTLComputePipelineState> p_m4_pf_moe_gu_q4_k;
    id<MTLComputePipelineState> p_m4_pf_moe_dn_q6_k;
    id<MTLComputePipelineState> p_m4_pf_moe_dn_q4_k;
    id<MTLComputePipelineState> p_m4_pf_moe_gu_q8_0;
    id<MTLComputePipelineState> p_m4_pf_moe_dn_q8_0;
    id<MTLComputePipelineState> p_m4_pf_shexp_gu_q4a;
    id<MTLComputePipelineState> p_m4_pf_shexp_gu_q4_k;
    id<MTLComputePipelineState> p_m4_pf_shexp_gu_q8_0;
    id<MTLComputePipelineState> p_m4_pf_shexp_dn_q4a;
    id<MTLComputePipelineState> p_m4_pf_shexp_dn_q6_k;
    id<MTLComputePipelineState> p_m4_pf_shexp_dn_q4_k;
    id<MTLComputePipelineState> p_m4_pf_shexp_dn_q8_0;
    id<MTLComputePipelineState> p_m4_moe_gu_dedup_q4a;
    id<MTLComputePipelineState> p_m4_moe_dn_dedup_q4a;
    id<MTLComputePipelineState> p_m4_lm_argmax_q4a;
    id<MTLComputePipelineState> p_m4_pf_gqa_8h;
    id<MTLComputePipelineState> p_m4_sdpa_bidir_2;
    id<MTLComputePipelineState> p_m4_sdpa_bidir_3;
    id<MTLComputePipelineState> p_m4_i8_q64;
    id<MTLComputePipelineState> p_m4_i8_gemm_q4a;
    id<MTLComputePipelineState> p_m4_i8_pf_shexp_gu_q4a;
    id<MTLComputePipelineState> p_m4_i8_pf_shexp_dn_q4a;
    id<MTLComputePipelineState> p_m4_i8_pf_moe_gu_q4a;
    id<MTLComputePipelineState> p_m4_i8_pf_moe_dn_q4a;

    mcpo_gpu_vision_t *vision;
    mcpo_gpu_audio_t *audio;
};

static void rset_init_once(mcpo_metal_engine_t *e)
{
    if (!e || !e->dev || !e->queue || e->residency_set) return;
    const char *no_rset = getenv("MCPO_NO_RESIDENCY");
    if (no_rset && atoi(no_rset) > 0) return;
    if (@available(macOS 15.0, *)) {
        NSMutableSet<NSValue *> *seen = [NSMutableSet new];
        NSMutableArray<id<MTLBuffer>> *allocs = [NSMutableArray new];
        for (id<MTLBuffer> b in e->owned_bufs) {
            NSValue *k = [NSValue valueWithPointer:(__bridge const void *)b];
            if (![seen containsObject:k]) {
                [seen addObject:k];
                [allocs addObject:b];
            }
        }
        const char *eager = getenv("MCPO_EAGER_RESIDENCY");
        int pin_mmap = (eager && atoi(eager) > 0);
        if (pin_mmap && e->weight_mode != MCPO_W_Q4A) {
            for (int i = 0; i < e->llm_wins.n_windows; i++) {
                id<MTLBuffer> b = e->llm_wins.win_buf[i];
                if (!b) continue;
                NSValue *k = [NSValue valueWithPointer:(__bridge const void *)b];
                if (![seen containsObject:k]) {
                    [seen addObject:k];
                    [allocs addObject:b];
                }
            }
        }
        if (pin_mmap && e->vision) {
            for (int i = 0; i < e->vision->wins.n_windows; i++) {
                id<MTLBuffer> b = e->vision->wins.win_buf[i];
                if (!b) continue;
                NSValue *k = [NSValue valueWithPointer:(__bridge const void *)b];
                if (![seen containsObject:k]) {
                    [seen addObject:k];
                    [allocs addObject:b];
                }
            }
        }
        if (pin_mmap && e->audio) {
            for (int i = 0; i < e->audio->wins.n_windows; i++) {
                id<MTLBuffer> b = e->audio->wins.win_buf[i];
                if (!b) continue;
                NSValue *k = [NSValue valueWithPointer:(__bridge const void *)b];
                if (![seen containsObject:k]) {
                    [seen addObject:k];
                    [allocs addObject:b];
                }
            }
        }
        if ([allocs count] == 0) return;
        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = [allocs count];
        NSError *rerr = nil;
        id<MTLResidencySet> rset = [e->dev newResidencySetWithDescriptor:desc error:&rerr];
        if (!rset) return;
        for (id<MTLBuffer> b in allocs) {
            [rset addAllocation:b];
        }
        [rset commit];
        [rset requestResidency];
        [e->queue addResidencySet:rset];
        e->residency_set = rset;
    }
}

static id<MTLBuffer> alloc_buf(mcpo_metal_engine_t *e, size_t bytes)
{
    if (bytes == 0) bytes = 64;
    id<MTLBuffer> b = [e->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b) {
        [e->owned_bufs addObject:b];
    }
    return b;
}

static NSString *find_shader_path(const char *shader_dir, const char *filename,
                                  time_t *out_mtime, int *out_found)
{
    NSString *paths[4];
    int np = 0;
    if (shader_dir && shader_dir[0]) {
        paths[np++] = [NSString stringWithFormat:@"%s/%s", shader_dir, filename];
    }
    paths[np++] = [NSString stringWithFormat:@"src/metal/%s", filename];
    paths[np++] = [NSString stringWithFormat:@"./%s", filename];
    NSString *exe_dir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    if (exe_dir) {
        paths[np++] = [NSString stringWithFormat:@"%@/../../src/metal/%s", exe_dir, filename];
    }
    for (int i = 0; i < np; i++) {
        struct stat st;
        if (stat([paths[i] UTF8String], &st) == 0 && S_ISREG(st.st_mode)) {
            if (out_mtime) *out_mtime = st.st_mtime;
            if (out_found) *out_found = 1;
            return paths[i];
        }
    }
    if (out_mtime) *out_mtime = 0;
    if (out_found) *out_found = 0;
    return nil;
}

static NSString *find_fresh_metallib(const char *shader_dir, const char *base_name,
                                     time_t src_mtime, int has_src)
{
    const char *no_mlib = getenv("MCPO_NO_METALLIB");
    if (no_mlib && atoi(no_mlib) > 0) return nil;
    NSString *paths[6];
    int np = 0;
    if (shader_dir && shader_dir[0]) {
        paths[np++] = [NSString stringWithFormat:@"%s/%s.metallib", shader_dir, base_name];
    }
    paths[np++] = [NSString stringWithFormat:@"build/%s.metallib", base_name];
    paths[np++] = [NSString stringWithFormat:@"src/metal/%s.metallib", base_name];
    paths[np++] = [NSString stringWithFormat:@"./%s.metallib", base_name];
    NSString *exe_dir = [[[NSBundle mainBundle] executablePath] stringByDeletingLastPathComponent];
    if (exe_dir) {
        paths[np++] = [NSString stringWithFormat:@"%@/%s.metallib", exe_dir, base_name];
        paths[np++] = [NSString stringWithFormat:@"%@/../../src/metal/%s.metallib", exe_dir, base_name];
    }
    for (int i = 0; i < np; i++) {
        struct stat st;
        if (stat([paths[i] UTF8String], &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0) {
            if (!has_src || st.st_mtime >= src_mtime) {
                return paths[i];
            }
        }
    }
    return nil;
}

static id<MTLLibrary> load_metal_lib(id<MTLDevice> dev, const char *shader_dir,
                                     const char *base_name, MTLLanguageVersion lang_ver,
                                     int is_m4, int log_errors)
{
    NSString *metal_file = [NSString stringWithFormat:@"%s.metal", base_name];
    time_t src_mtime = 0;
    int has_src = 0;
    NSString *src_path = find_shader_path(shader_dir, [metal_file UTF8String], &src_mtime, &has_src);
    NSString *mlib_path = is_m4 ? nil : find_fresh_metallib(shader_dir, base_name, src_mtime, has_src);

    if (mlib_path) {
        @try {
            NSError *err = nil;
            NSURL *url = [NSURL fileURLWithPath:mlib_path];
            id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
            if (lib) return lib;
        } @catch (NSException *ex) {
            (void)ex;
        }
    }

    if (!src_path) return nil;
    NSError *rerr = nil;
    NSString *src = [NSString stringWithContentsOfFile:src_path encoding:NSUTF8StringEncoding error:&rerr];
    if (!src) return nil;

    @try {
        MTLCompileOptions *copts = [MTLCompileOptions new];
        if (lang_ver != 0) copts.languageVersion = lang_ver;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:copts error:&err];
        if (!lib && log_errors) {
            fprintf(stderr, "minicpmo: %s compile failed: %s\n",
                    base_name, [[err localizedDescription] UTF8String]);
        }
        return lib;
    } @catch (NSException *ex) {
        if (is_m4 && log_errors) {
            fprintf(stderr, "minicpmo: metal4 unavailable: %s\n", [[ex reason] UTF8String]);
        }
        return nil;
    }
}

static id<MTLComputePipelineState> make_pso_spec(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                 NSString *name, int has_epi, uint32_t epi)
{
    if (!lib) return nil;
    NSError *err = nil;
    id<MTLFunction> fn = nil;
    if (has_epi) {
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        [fc setConstantValue:&epi type:MTLDataTypeUInt atIndex:0];
        fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    } else {
        fn = [lib newFunctionWithName:name];
    }
    if (!fn) {
        fprintf(stderr, "minicpmo: missing kernel %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "minicpmo: pso %s failed: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static int probe_metal4_kernel(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                               id<MTLLibrary> m4lib, NSString *name)
{
    id<MTLComputePipelineState> pso = make_pso_spec(dev, m4lib, name, 0, 0u);
    if (!pso) return 0;
    id<MTLBuffer> out = [dev newBufferWithLength:32 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    memset([out contents], 0xFF, 32 * sizeof(uint32_t));
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) return 0;
    const uint32_t *res = (const uint32_t *)[out contents];
    uint32_t bad = 0;
    for (int i = 0; i < 32; i++) bad |= res[i];
    return bad == 0;
}

typedef struct {
    id<MTLComputePipelineState> __strong *slot;
    __unsafe_unretained id<MTLLibrary> lib;
    const char *name;
    int has_epi;
    uint32_t epi;
} mcpo_pso_spec_t;

static size_t tensor_nbytes(const gguf_tensor_t *t)
{
    if (!t || t->ndims == 0) return 0;
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t->ndims; d++) rows *= t->dims[d];
    return (size_t)rows * mcpo_ggml_row_bytes(t->ggml_type, (size_t)t->dims[0]);
}

static int map_gguf_windows(mcpo_metal_engine_t *e, const gguf_file_t *g, mcpo_mmap_wins_t *w)
{
    for (int i = 0; i < MCPO_MAX_WINDOWS; i++) {
        w->win_buf[i] = nil;
        w->win_start[i] = 0;
        w->win_len[i] = 0;
    }
    w->n_windows = 0;
    size_t page = (size_t)getpagesize();
    uint64_t max_win = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    if (e->dev.maxBufferLength > 0 && e->dev.maxBufferLength < max_win) {
        max_win = (e->dev.maxBufferLength / page) * page;
    }
    uint64_t data_off = (uint64_t)g->data_offset;
    uint64_t file_sz = (uint64_t)g->mmap_size;

    uint64_t cur_s = 0, cur_e = 0;
    int has_cur = 0;

    typedef struct { uint64_t a, b; } span_t;
    span_t *spans = (span_t *)malloc((size_t)(g->n_tensors + 1) * sizeof(span_t));
    size_t ns = 0;
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        size_t nb = tensor_nbytes(&g->tensors[i]);
        if (nb == 0) continue;
        uint64_t a = data_off + g->tensors[i].offset;
        uint64_t b = a + nb;
        if (b > file_sz) b = file_sz;
        spans[ns].a = (a / page) * page;
        spans[ns].b = ((b + page - 1) / page) * page;
        if (spans[ns].b > file_sz) spans[ns].b = file_sz;
        ns++;
    }
    for (size_t i = 1; i < ns; i++) {
        span_t key = spans[i];
        size_t j = i;
        while (j > 0 && spans[j - 1].a > key.a) {
            spans[j] = spans[j - 1];
            j--;
        }
        spans[j] = key;
    }

    for (size_t i = 0; i < ns; i++) {
        uint64_t a = spans[i].a;
        uint64_t b = spans[i].b;
        if (!has_cur) {
            cur_s = a;
            cur_e = b;
            has_cur = 1;
        } else if (b - cur_s <= max_win) {
            if (b > cur_e) cur_e = b;
        } else {
            if (w->n_windows >= MCPO_MAX_WINDOWS) { free(spans); return -1; }
            uint64_t len = cur_e - cur_s;
            id<MTLBuffer> mb = [e->dev newBufferWithBytesNoCopy:(uint8_t *)g->mmap_base + cur_s
                                                         length:(NSUInteger)len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
            if (!mb) { free(spans); return -1; }
            w->win_start[w->n_windows] = cur_s;
            w->win_len[w->n_windows] = len;
            w->win_buf[w->n_windows] = mb;
            w->n_windows++;
            cur_s = a;
            cur_e = b;
        }
    }
    if (has_cur) {
        if (w->n_windows >= MCPO_MAX_WINDOWS) { free(spans); return -1; }
        uint64_t len = cur_e - cur_s;
        id<MTLBuffer> mb = [e->dev newBufferWithBytesNoCopy:(uint8_t *)g->mmap_base + cur_s
                                                     length:(NSUInteger)len
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
        if (!mb) { free(spans); return -1; }
        w->win_start[w->n_windows] = cur_s;
        w->win_len[w->n_windows] = len;
        w->win_buf[w->n_windows] = mb;
        w->n_windows++;
    }
    free(spans);
    return 0;
}

static int slice_from_tensor(const gguf_file_t *g, const mcpo_mmap_wins_t *w,
                             const gguf_tensor_t *t, mcpo_slice_t *out)
{
    out->buf = nil;
    out->off = 0;
    out->ggml_type = 0;
    out->is_q4a = 0;
    out->rows = 0;
    out->cols = 0;
    if (!t) return -1;
    uint64_t abs_off = (uint64_t)g->data_offset + t->offset;
    size_t nb = tensor_nbytes(t);
    for (int i = 0; i < w->n_windows; i++) {
        if (abs_off >= w->win_start[i] && abs_off + nb <= w->win_start[i] + w->win_len[i]) {
            out->buf = w->win_buf[i];
            out->off = (NSUInteger)(abs_off - w->win_start[i]);
            out->ggml_type = t->ggml_type;
            out->is_q4a = 0;
            out->cols = (uint32_t)t->dims[0];
            out->rows = (t->ndims >= 2) ? (uint32_t)t->dims[1] : 1u;
            return 0;
        }
    }
    return -1;
}

static int copy_slice_owned(mcpo_metal_engine_t *e, const gguf_file_t *g,
                            const gguf_tensor_t *t, mcpo_slice_t *out)
{
    out->buf = nil;
    out->off = 0;
    out->ggml_type = 0;
    out->is_q4a = 0;
    out->rows = 0;
    out->cols = 0;
    if (!t) return -1;
    size_t nb = tensor_nbytes(t);
    id<MTLBuffer> buf = alloc_buf(e, nb);
    if (!buf) return -1;
    memcpy([buf contents], gguf_tensor_data(g, t), nb);
    out->buf = buf;
    out->off = 0;
    out->ggml_type = t->ggml_type;
    out->is_q4a = 0;
    out->cols = (uint32_t)t->dims[0];
    out->rows = (t->ndims >= 2) ? (uint32_t)t->dims[1] : 1u;
    return 0;
}

static int slice_llm_by_name(mcpo_metal_engine_t *e, const gguf_file_t *g,
                             const mcpo_mmap_wins_t *w, const char *name, mcpo_slice_t *out)
{
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) return -1;
    if (e->weight_mode == MCPO_W_Q4A) return copy_slice_owned(e, g, t, out);
    return slice_from_tensor(g, w, t, out);
}

static int slice_llm_layer(mcpo_metal_engine_t *e, const gguf_file_t *g,
                           const mcpo_mmap_wins_t *w, uint32_t l, const char *suf, mcpo_slice_t *out)
{
    char nm[128];
    snprintf(nm, sizeof(nm), "blk.%u.%s", l, suf);
    return slice_llm_by_name(e, g, w, nm, out);
}

static int slice_by_name(const gguf_file_t *g, const mcpo_mmap_wins_t *w,
                         const char *name, mcpo_slice_t *out)
{
    return slice_from_tensor(g, w, gguf_find_tensor(g, name), out);
}

static int slice_layer_t(const gguf_file_t *g, const mcpo_mmap_wins_t *w,
                         uint32_t l, const char *suf, mcpo_slice_t *out)
{
    char nm[128];
    snprintf(nm, sizeof(nm), "blk.%u.%s", l, suf);
    return slice_by_name(g, w, nm, out);
}

static int build_router_f16(mcpo_metal_engine_t *e, const gguf_file_t *g, uint32_t l, mcpo_slice_t *out)
{
    char nm1[128], nm2[128];
    snprintf(nm1, sizeof(nm1), "blk.%u.ffn_gate_inp.weight", l);
    snprintf(nm2, sizeof(nm2), "blk.%u.ffn_gate_inp_shexp.weight", l);
    const gguf_tensor_t *t1 = gguf_find_tensor(g, nm1);
    const gguf_tensor_t *t2 = gguf_find_tensor(g, nm2);
    if (!t1 || !t2) return -1;
    uint32_t dim = (uint32_t)t1->dims[0];
    uint32_t n_exp = (uint32_t)t1->dims[1];
    uint32_t total_rows = n_exp + 1u;
    size_t bytes = (size_t)total_rows * dim * sizeof(uint16_t);
    id<MTLBuffer> buf = alloc_buf(e, bytes);
    if (!buf) return -1;
    uint16_t *dst = (uint16_t *)[buf contents];
    float *tmp = (float *)malloc(dim * sizeof(float));
    if (!tmp) return -1;

    const uint8_t *s1 = (const uint8_t *)gguf_tensor_data(g, t1);
    size_t rb1 = mcpo_ggml_row_bytes(t1->ggml_type, dim);
    for (uint32_t r = 0; r < n_exp; r++) {
        mcpo_dequant_row(s1 + (size_t)r * rb1, t1->ggml_type, dim, tmp);
        for (uint32_t c = 0; c < dim; c++) dst[(size_t)r * dim + c] = mcpo_f32_to_fp16(tmp[c]);
    }
    const uint8_t *s2 = (const uint8_t *)gguf_tensor_data(g, t2);
    mcpo_dequant_row(s2, t2->ggml_type, dim, tmp);
    for (uint32_t c = 0; c < dim; c++) dst[(size_t)n_exp * dim + c] = mcpo_f32_to_fp16(tmp[c]);
    free(tmp);

    out->buf = buf;
    out->off = 0;
    out->ggml_type = GGUF_TYPE_F16;
    out->is_q4a = 0;
    out->rows = total_rows;
    out->cols = dim;
    e->weight_bytes += bytes;
    return 0;
}

static int build_ba_f16(mcpo_metal_engine_t *e, const gguf_file_t *g, uint32_t l, mcpo_slice_t *out)
{
    char nm1[128], nm2[128];
    snprintf(nm1, sizeof(nm1), "blk.%u.ssm_alpha.weight", l);
    snprintf(nm2, sizeof(nm2), "blk.%u.ssm_beta.weight", l);
    const gguf_tensor_t *t1 = gguf_find_tensor(g, nm1);
    const gguf_tensor_t *t2 = gguf_find_tensor(g, nm2);
    if (!t1 || !t2) return -1;
    uint32_t dim = (uint32_t)t1->dims[0];
    uint32_t hv = (uint32_t)t1->dims[1];
    size_t bytes = (size_t)(2u * hv) * dim * sizeof(uint16_t);
    id<MTLBuffer> buf = alloc_buf(e, bytes);
    if (!buf) return -1;
    uint16_t *dst = (uint16_t *)[buf contents];
    float *tmp = (float *)malloc(dim * sizeof(float));
    if (!tmp) return -1;

    const uint8_t *s1 = (const uint8_t *)gguf_tensor_data(g, t1);
    size_t rb1 = mcpo_ggml_row_bytes(t1->ggml_type, dim);
    for (uint32_t r = 0; r < hv; r++) {
        mcpo_dequant_row(s1 + (size_t)r * rb1, t1->ggml_type, dim, tmp);
        for (uint32_t c = 0; c < dim; c++) dst[(size_t)r * dim + c] = mcpo_f32_to_fp16(tmp[c]);
    }
    const uint8_t *s2 = (const uint8_t *)gguf_tensor_data(g, t2);
    size_t rb2 = mcpo_ggml_row_bytes(t2->ggml_type, dim);
    for (uint32_t r = 0; r < hv; r++) {
        mcpo_dequant_row(s2 + (size_t)r * rb2, t2->ggml_type, dim, tmp);
        for (uint32_t c = 0; c < dim; c++) dst[(size_t)(hv + r) * dim + c] = mcpo_f32_to_fp16(tmp[c]);
    }
    free(tmp);

    out->buf = buf;
    out->off = 0;
    out->ggml_type = GGUF_TYPE_F16;
    out->is_q4a = 0;
    out->rows = 2u * hv;
    out->cols = dim;
    e->weight_bytes += bytes;
    return 0;
}

static int repack_slice_q4a(mcpo_metal_engine_t *e, const gguf_file_t *g,
                            const gguf_tensor_t *t, uint32_t n_slices,
                            mcpo_slice_t *out)
{
    if (!t || t->ndims < 2) return -1;
    size_t k = (size_t)t->dims[0];
    size_t n_rows = (size_t)t->dims[1];
    if ((k % 64u) != 0) return -1;
    size_t slice_q4a_bytes = mcpo_q4a_matrix_bytes(n_rows, k);
    size_t total_bytes = (size_t)n_slices * slice_q4a_bytes;
    id<MTLBuffer> buf = alloc_buf(e, total_bytes);
    if (!buf) return -1;

    const uint8_t *src_base = (const uint8_t *)gguf_tensor_data(g, t);
    size_t src_slice_bytes = n_rows * mcpo_ggml_row_bytes(t->ggml_type, k);
    uint8_t *dst_base = (uint8_t *)[buf contents];
    size_t n_strips = (n_rows + 31u) / 32u;
    uint32_t gtype = t->ggml_type;

    if (n_slices > 1) {
        dispatch_apply(n_slices, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t si) {
            mcpo_quantize_matrix_to_q4a(src_base + si * src_slice_bytes, gtype, n_rows, k,
                                        dst_base + si * slice_q4a_bytes);
        });
    } else {
        dispatch_apply(n_strips, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t st) {
            mcpo_quantize_rows_to_q4a(src_base, gtype, n_rows, k, st, dst_base);
        });
    }

    out->buf = buf;
    out->off = 0;
    out->ggml_type = t->ggml_type;
    out->is_q4a = 1;
    out->rows = (uint32_t)n_rows;
    out->cols = (uint32_t)k;
    e->weight_bytes += total_bytes;
    return 0;
}

static int load_matrix_slice(mcpo_metal_engine_t *e, const gguf_file_t *g,
                             const mcpo_mmap_wins_t *w, const char *name,
                             uint32_t n_slices, int allow_q4a, mcpo_slice_t *out)
{
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) return -1;
    if (allow_q4a && e->weight_mode == MCPO_W_Q4A && (t->dims[0] % 64u) == 0 && t->ggml_type != GGUF_TYPE_F32) {
        return repack_slice_q4a(e, g, t, n_slices, out);
    }
    if (e->weight_mode == MCPO_W_Q4A) {
        if (copy_slice_owned(e, g, t, out) != 0) return -1;
    } else {
        if (slice_from_tensor(g, w, t, out) != 0) return -1;
    }
    e->weight_bytes += tensor_nbytes(t);
    return 0;
}

static uint32_t nt_bucket(uint32_t M)
{
    if (M <= 1u) return 0u;
    if (M <= 2u) return 1u;
    if (M <= 4u) return 2u;
    return 3u;
}

static void encode_gemv_or_gemm(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                const mcpo_slice_t *W, id<MTLBuffer> X, NSUInteger x_off,
                                id<MTLBuffer> Y, NSUInteger y_off,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t add_res)
{
    if (M >= 9u) {
        if (e->metal4_active) {
            if (W->is_q4a && M <= 16u && e->p_m4_gemm_q4a_sk) {
                uint32_t cfg[4] = { M, N, K, add_res };
                [enc setComputePipelineState:e->p_m4_gemm_q4a_sk];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:X offset:x_off atIndex:1];
                [enc setBuffer:W->buf offset:W->off atIndex:2];
                [enc setBuffer:Y offset:y_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            id<MTLComputePipelineState> pso = nil;
            if (W->is_q4a) pso = e->p_m4_gemm_q4a;
            else if (W->ggml_type == GGUF_TYPE_Q8_0) pso = e->p_m4_gemm_q8_0;
            else if (W->ggml_type == GGUF_TYPE_Q4_K) pso = e->p_m4_gemm_q4_k;
            else if (W->ggml_type == GGUF_TYPE_Q6_K) pso = e->p_m4_gemm_q6_k;
            if (pso) {
                uint32_t cfg[4] = { M, N, K, add_res };
                [enc setComputePipelineState:pso];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:X offset:x_off atIndex:1];
                [enc setBuffer:W->buf offset:W->off atIndex:2];
                [enc setBuffer:Y offset:y_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 127u) / 128u, (M + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        id<MTLComputePipelineState> pso = nil;
        if (W->is_q4a) pso = e->p_gemm_q4a_m3;
        else if (W->ggml_type == GGUF_TYPE_Q8_0) pso = e->p_gemm_q8_0_m3;
        else if (W->ggml_type == GGUF_TYPE_Q4_K) pso = e->p_gemm_q4_k_m3;
        else if (W->ggml_type == GGUF_TYPE_Q6_K) pso = e->p_gemm_q6_k_m3;
        if (pso) {
            uint32_t cfg[4] = { M, N, K, add_res };
            [enc setComputePipelineState:pso];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:X offset:x_off atIndex:1];
            [enc setBuffer:W->buf offset:W->off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (W->ggml_type == GGUF_TYPE_F16) {
            uint32_t cfg[5] = { M, N, K, 0u, add_res };
            id<MTLComputePipelineState> pso_f16 = e->metal4_active ? e->p_m4_gemm_f16[0] : e->p_gemm_f16_m3[0];
            uint32_t n_tile = e->metal4_active ? 128u : 64u;
            uint32_t m_tile = e->metal4_active ? 32u : 64u;
            [enc setComputePipelineState:pso_f16];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:X offset:x_off atIndex:1];
            [enc setBuffer:W->buf offset:W->off atIndex:2];
            [enc setBuffer:X offset:0 atIndex:3];
            [enc setBuffer:Y offset:y_off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + n_tile - 1u) / n_tile, (M + m_tile - 1u) / m_tile, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }

    if (M <= 8u) {
        uint32_t bkt = nt_bucket(M);
        uint32_t cfg[4] = { N, K, add_res, M };
        if (W->is_q4a) {
            if (M >= 2u && e->metal4_active && e->p_m4_gemm_q4a_sk) {
                uint32_t m4_cfg[4] = { M, N, K, add_res };
                [enc setComputePipelineState:e->p_m4_gemm_q4a_sk];
                [enc setBytes:m4_cfg length:sizeof(m4_cfg) atIndex:0];
                [enc setBuffer:X offset:x_off atIndex:1];
                [enc setBuffer:W->buf offset:W->off atIndex:2];
                [enc setBuffer:Y offset:y_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (M >= 2u && (K & 127u) == 0u && e->p_mm_q4a_nt8) {
                if (N <= 2048u && (K & 255u) == 0u && e->p_mm_q4a_nt8_32r) {
                    [enc setComputePipelineState:e->p_mm_q4a_nt8_32r];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                    [enc setBuffer:W->buf offset:W->off atIndex:1];
                    [enc setBuffer:X offset:x_off atIndex:2];
                    [enc setBuffer:Y offset:y_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:e->p_mm_q4a_nt8];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                    [enc setBuffer:W->buf offset:W->off atIndex:1];
                    [enc setBuffer:X offset:x_off atIndex:2];
                    [enc setBuffer:Y offset:y_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 7u) / 8u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                return;
            }
            [enc setComputePipelineState:e->p_gemv_q4a[bkt]];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:W->buf offset:W->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            if (bkt == 0u) {
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            return;
        }
        id<MTLComputePipelineState> pso_nt = nil;
        uint32_t tg_thr = 128u;
        if (W->ggml_type == GGUF_TYPE_Q6_K) { pso_nt = e->p_gemv_q6_k[bkt]; if (bkt == 0u) tg_thr = 64u; }
        else if (W->ggml_type == GGUF_TYPE_Q4_K) pso_nt = e->p_gemv_q4_k[bkt];
        else if (W->ggml_type == GGUF_TYPE_Q8_0) pso_nt = e->p_gemv_q8_0[bkt];
        if (pso_nt) {
            [enc setComputePipelineState:pso_nt];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:W->buf offset:W->off atIndex:1];
            [enc setBuffer:X offset:x_off atIndex:2];
            [enc setBuffer:Y offset:y_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
            return;
        }
    }

    uint32_t cfg[3] = { N, K, add_res };
    id<MTLComputePipelineState> pso = nil;
    switch (W->ggml_type) {
        case GGUF_TYPE_Q4_0: pso = e->p_gemv_q4_0; break;
        case GGUF_TYPE_F16:  pso = e->p_gemv_f16; break;
        case GGUF_TYPE_BF16: pso = e->p_gemv_bf16; break;
        case GGUF_TYPE_F32:  pso = e->p_gemv_f32; break;
        default: return;
    }
    [enc setComputePipelineState:pso];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:W->buf offset:W->off atIndex:1];
    [enc setBuffer:X offset:x_off atIndex:2];
    [enc setBuffer:Y offset:y_off atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int can_gemv_nt1_rms(const mcpo_slice_t *W)
{
    if (W->is_q4a) return 1;
    return W->ggml_type == GGUF_TYPE_Q6_K || W->ggml_type == GGUF_TYPE_Q4_K || W->ggml_type == GGUF_TYPE_Q8_0;
}

static void encode_gemv_nt1_rms(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                const mcpo_slice_t *W, id<MTLBuffer> X, const mcpo_slice_t *Wn,
                                id<MTLBuffer> Y, uint32_t N, uint32_t K, uint32_t add_res, uint32_t eps_bits)
{
    uint32_t cfg[4] = { N, K, add_res, eps_bits };
    id<MTLComputePipelineState> pso = nil;
    uint32_t tg_thr = 128u;
    if (W->is_q4a) { pso = e->p_gemv_q4a_nt1_rms; tg_thr = 64u; }
    else if (W->ggml_type == GGUF_TYPE_Q6_K) { pso = e->p_gemv_q6_k_nt1_rms; tg_thr = 64u; }
    else if (W->ggml_type == GGUF_TYPE_Q4_K) { pso = e->p_gemv_q4_k_nt1_rms; tg_thr = 128u; }
    else if (W->ggml_type == GGUF_TYPE_Q8_0) { pso = e->p_gemv_q8_0_nt1_rms; tg_thr = 128u; }
    [enc setComputePipelineState:pso];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:W->buf offset:W->off atIndex:1];
    [enc setBuffer:X offset:0 atIndex:2];
    [enc setBuffer:Wn->buf offset:Wn->off atIndex:3];
    [enc setBuffer:Y offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_thr, 1, 1)];
}

static void encode_f16_linear(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                              const mcpo_slice_t *W, const mcpo_slice_t *B,
                              id<MTLBuffer> A, NSUInteger a_off,
                              id<MTLBuffer> C, NSUInteger c_off,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t epilogue, uint32_t add_res)
{
    uint32_t cfg[5] = { M, N, K, B ? 1u : 0u, add_res };
    id<MTLComputePipelineState> pso = nil;
    uint32_t n_tile = 64u;
    uint32_t m_tile = 64u;
    if (e->metal4_active) {
        if (M > 64u && e->p_m4_gemm_f16_128x64[epilogue]) {
            pso = e->p_m4_gemm_f16_128x64[epilogue];
            n_tile = 64u;
            m_tile = 128u;
        } else if (M > 32u && e->p_m4_gemm_f16_64x64[epilogue]) {
            pso = e->p_m4_gemm_f16_64x64[epilogue];
            n_tile = 64u;
            m_tile = 64u;
        } else {
            pso = e->p_m4_gemm_f16[epilogue];
            n_tile = 128u;
            m_tile = 32u;
        }
    } else {
        uint32_t tg64 = ((N + 63u) >> 6) * ((M + 63u) >> 6);
        if (tg64 < 2048u && e->p_gemm_f16_m3_32[epilogue]) {
            pso = e->p_gemm_f16_m3_32[epilogue];
            n_tile = 32u;
            m_tile = 32u;
        } else {
            pso = e->p_gemm_f16_m3[epilogue];
        }
    }
    [enc setComputePipelineState:pso];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:A offset:a_off atIndex:1];
    [enc setBuffer:W->buf offset:W->off atIndex:2];
    [enc setBuffer:(B ? B->buf : A) offset:(B ? B->off : 0) atIndex:3];
    [enc setBuffer:C offset:c_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + n_tile - 1u) / n_tile, (M + m_tile - 1u) / m_tile, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_i8_quantize64(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> src, uint32_t n_elems)
{
    uint32_t n_groups = n_elems >> 6;
    [enc setComputePipelineState:e->p_m4_i8_q64];
    [enc setBytes:&n_groups length:4 atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBuffer:e->b_i8_codes offset:0 atIndex:2];
    [enc setBuffer:e->b_i8_scales offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_i8_gemm_q4a(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                               const mcpo_slice_t *W, id<MTLBuffer> Y, NSUInteger y_off,
                               uint32_t M, uint32_t N, uint32_t K, uint32_t add_res)
{
    uint32_t cfg[4] = { M, N, K, add_res };
    [enc setComputePipelineState:e->p_m4_i8_gemm_q4a];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:e->b_i8_codes offset:0 atIndex:1];
    [enc setBuffer:e->b_i8_scales offset:0 atIndex:2];
    [enc setBuffer:W->buf offset:W->off atIndex:3];
    [enc setBuffer:Y offset:y_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((N + 127u) / 128u, (M + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline id<MTLBuffer> gdn_conv_cur(const mcpo_gpu_layer_t *ly)
{
    return (ly->conv_parity && ly->conv_state_alt) ? ly->conv_state_alt : ly->conv_state;
}

static inline id<MTLBuffer> gdn_conv_alt(const mcpo_gpu_layer_t *ly)
{
    return (ly->conv_parity && ly->conv_state_alt) ? ly->conv_state : ly->conv_state_alt;
}

static void encode_llm_forward_ex(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                                  uint32_t n_tok, uint32_t n_seqs, uint32_t pos0,
                                  int run_lm_head, int run_argmax, int need_logits, int is_verify,
                                  int is_serial, id<MTLBuffer> arg_out_buf, NSUInteger arg_out_off)
{
    const mcpo_llm_cfg_t *cfg = &e->cfg;
    uint32_t total_tok = n_tok * n_seqs;
    uint32_t D = cfg->n_embd;
    uint32_t HK = cfg->ssm_group_count;
    uint32_t HV = cfg->ssm_dt_rank;
    uint32_t SD = cfg->ssm_state_size;
    uint32_t qkv_dim = (2u * HK + HV) * SD;
    uint32_t v_dim = HV * SD;
    uint32_t full_q_dim = cfg->n_heads * cfg->head_dim * 2u;
    uint32_t kv_dim = cfg->n_kv_heads * cfg->head_dim;
    uint32_t n_ff = cfg->n_ff_exp;
    uint32_t topk = cfg->n_experts_used;

    uint32_t eps_bits;
    memcpy(&eps_bits, &cfg->rms_eps, 4);
    uint32_t theta_bits;
    memcpy(&theta_bits, &cfg->rope_theta, 4);

    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        mcpo_gpu_layer_t *ly = &e->layers[l];
        uint32_t rms_cfg[2] = { D, eps_bits };
        int fuse_attn_rms = (total_tok == 1u) && (ly->is_gdn
            ? (can_gemv_nt1_rms(&ly->attn_qkv) && can_gemv_nt1_rms(&ly->attn_gate))
            : (can_gemv_nt1_rms(&ly->attn_q) && can_gemv_nt1_rms(&ly->attn_k) && can_gemv_nt1_rms(&ly->attn_v)));
        if (!fuse_attn_rms) {
            [enc setComputePipelineState:e->p_rmsnorm];
            [enc setBytes:rms_cfg length:sizeof(rms_cfg) atIndex:0];
            [enc setBuffer:e->b_x offset:0 atIndex:1];
            [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:2];
            [enc setBuffer:e->b_xn offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(total_tok, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            MCPO_BARRIER(enc, is_serial);
        }

        if (ly->is_gdn) {
            id<MTLBuffer> bg_dst = is_verify ? ly->v_bg : e->b_bg;
            if (fuse_attn_rms) {
                if (ly->attn_qkv.is_q4a && ly->attn_gate.is_q4a && e->p_gdn_in_proj_q4a_nt1_rms) {
                    uint32_t gip_cfg[5] = { qkv_dim, v_dim, HV, D, eps_bits };
                    uint32_t ntg = ((qkv_dim + 7u) >> 3) + ((v_dim + 7u) >> 3) + ((HV + 1u) >> 1);
                    [enc setComputePipelineState:e->p_gdn_in_proj_q4a_nt1_rms];
                    [enc setBytes:gip_cfg length:sizeof(gip_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_qkv.buf offset:ly->attn_qkv.off atIndex:1];
                    [enc setBuffer:ly->attn_gate.buf offset:ly->attn_gate.off atIndex:2];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:6];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:7];
                    [enc setBuffer:e->b_qkv offset:0 atIndex:8];
                    [enc setBuffer:e->b_z offset:0 atIndex:9];
                    [enc setBuffer:bg_dst offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (!ly->attn_qkv.is_q4a && !ly->attn_gate.is_q4a &&
                           (ly->attn_qkv.ggml_type == GGUF_TYPE_Q4_K || ly->attn_qkv.ggml_type == GGUF_TYPE_Q6_K) &&
                           ly->attn_gate.ggml_type == GGUF_TYPE_Q4_K &&
                           e->p_gdn_in_proj_q4k_nt1_rms && e->p_gdn_in_proj_q6k_q4k_nt1_rms) {
                    id<MTLComputePipelineState> p_gip = (ly->attn_qkv.ggml_type == GGUF_TYPE_Q6_K)
                        ? e->p_gdn_in_proj_q6k_q4k_nt1_rms : e->p_gdn_in_proj_q4k_nt1_rms;
                    uint32_t gip_cfg[5] = { qkv_dim, v_dim, HV, D, eps_bits };
                    uint32_t ntg = ((HV + 3u) >> 2) + ((qkv_dim + 7u) >> 3) + ((v_dim + 7u) >> 3);
                    [enc setComputePipelineState:p_gip];
                    [enc setBytes:gip_cfg length:sizeof(gip_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_qkv.buf offset:ly->attn_qkv.off atIndex:1];
                    [enc setBuffer:ly->attn_gate.buf offset:ly->attn_gate.off atIndex:2];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:6];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:7];
                    [enc setBuffer:e->b_qkv offset:0 atIndex:8];
                    [enc setBuffer:e->b_z offset:0 atIndex:9];
                    [enc setBuffer:bg_dst offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemv_nt1_rms(e, enc, &ly->attn_qkv, e->b_x, &ly->attn_norm, e->b_qkv, qkv_dim, D, 0u, eps_bits);
                    encode_gemv_nt1_rms(e, enc, &ly->attn_gate, e->b_x, &ly->attn_norm, e->b_z, v_dim, D, 0u, eps_bits);
                    uint32_t bp_cfg[3] = { HV, D, eps_bits };
                    [enc setComputePipelineState:e->p_gdn_ba_proj_rms];
                    [enc setBytes:bp_cfg length:sizeof(bp_cfg) atIndex:0];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:1];
                    [enc setBuffer:e->b_x offset:0 atIndex:2];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:4];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:5];
                    [enc setBuffer:bg_dst offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((HV + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            } else {
                uint32_t bp_cfg[2] = { HV, D };
                if (total_tok >= 32u && e->metal4_i8_active && ly->attn_qkv.is_q4a && ly->attn_gate.is_q4a) {
                    encode_i8_quantize64(e, enc, e->b_xn, total_tok * D);
                    [enc setComputePipelineState:e->p_gdn_ba_proj];
                    [enc setBytes:bp_cfg length:sizeof(bp_cfg) atIndex:0];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:1];
                    [enc setBuffer:e->b_xn offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:3];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:4];
                    [enc setBuffer:bg_dst offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((HV + 3u) / 4u, total_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_i8_gemm_q4a(e, enc, &ly->attn_qkv, e->b_qkv, 0, total_tok, qkv_dim, D, 0u);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_gate, e->b_z, 0, total_tok, v_dim, D, 0u);
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->attn_qkv, e->b_xn, 0, e->b_qkv, 0, total_tok, qkv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_gate, e->b_xn, 0, e->b_z, 0, total_tok, v_dim, D, 0u);
                    [enc setComputePipelineState:e->p_gdn_ba_proj];
                    [enc setBytes:bp_cfg length:sizeof(bp_cfg) atIndex:0];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:1];
                    [enc setBuffer:e->b_xn offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:3];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:4];
                    [enc setBuffer:bg_dst offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((HV + 3u) / 4u, total_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            MCPO_BARRIER(enc, is_serial);

            if (is_verify) {
                uint32_t c_cfg[6] = { HK, HV, SD, cfg->ssm_conv_kernel, eps_bits, n_tok };
                [enc setComputePipelineState:e->p_gdn_conv_verify];
                [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
                [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                [enc setBuffer:ly->v_conv_win offset:0 atIndex:4];
                [enc setBuffer:ly->v_conv_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t r_cfg[5] = { HK, HV, SD, n_tok, (uint32_t)cfg->gdn_head_tiled };
                if (SD == 128u) {
                    [enc setComputePipelineState:e->p_gdn_rec_verify128];
                    [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                    [enc setBuffer:ly->v_conv_out offset:0 atIndex:1];
                    [enc setBuffer:ly->v_bg offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16u, HV, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:e->p_gdn_rec_verify];
                    [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                    [enc setBuffer:ly->v_conv_out offset:0 atIndex:1];
                    [enc setBuffer:ly->v_bg offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((SD + 3u) / 4u, HV, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t ng_cfg[3] = { HV, SD, eps_bits };
                [enc setComputePipelineState:e->p_gdn_norm];
                [enc setBytes:ng_cfg length:sizeof(ng_cfg) atIndex:0];
                [enc setBuffer:e->b_gdn_raw offset:0 atIndex:1];
                [enc setBuffer:ly->ssm_norm.buf offset:ly->ssm_norm.off atIndex:2];
                [enc setBuffer:e->b_z offset:0 atIndex:3];
                [enc setBuffer:e->b_gdn_out offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(HV, total_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemv_or_gemm(e, enc, &ly->ssm_out, e->b_gdn_out, 0, e->b_x, 0, total_tok, D, v_dim, 1u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
            int use_fused_gdn = (SD == 128u && n_tok == 1u && n_seqs == 1u &&
                                 (ly->ssm_out.is_q4a ||
                                  ly->ssm_out.ggml_type == GGUF_TYPE_Q6_K ||
                                  (ly->ssm_out.ggml_type == GGUF_TYPE_Q4_K && (v_dim & 255u) == 0u &&
                                   e->p_ssm_out_q4_k_nt1 != nil)));
            int use_fused_conv_rec = use_fused_gdn && cfg->ssm_conv_kernel == 4u &&
                                     e->p_gdn_conv_rec_dec128_fused != nil && ly->conv_state_alt != nil;
            if (!use_fused_conv_rec) {
                if (n_tok == 1u) {
                    uint32_t c_cfg[5] = { HK, HV, SD, cfg->ssm_conv_kernel, eps_bits };
                    if (SD == 128u && cfg->ssm_conv_kernel == 4u && e->p_gdn_conv_step128) {
                        [enc setComputePipelineState:e->p_gdn_conv_step128];
                        [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
                        [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                        [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                        [enc setBuffer:e->b_conv offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, n_seqs, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:e->p_gdn_conv_step];
                        [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
                        [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                        [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                        [enc setBuffer:e->b_conv offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((2u * HK + HV + 1u) / 2u, n_seqs, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    }
                    MCPO_BARRIER(enc, is_serial);
                } else {
                    uint32_t c_cfg[6] = { HK, HV, SD, cfg->ssm_conv_kernel, eps_bits, n_tok };
                    if (SD == 128u && cfg->ssm_conv_kernel == 4u && e->p_gdn_conv_pf128) {
                        [enc setComputePipelineState:e->p_gdn_conv_pf128];
                        [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
                        [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                        [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                        [enc setBuffer:e->b_conv offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, (n_tok + 15u) / 16u, n_seqs)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else {
                        [enc setComputePipelineState:e->p_gdn_conv_pf_par];
                        [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
                        [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                        [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                        [enc setBuffer:e->b_conv offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, n_tok, n_seqs)
                            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t cc_cfg[3] = { qkv_dim, cfg->ssm_conv_kernel - 1u, n_tok };
                    [enc setComputePipelineState:e->p_gdn_conv_commit];
                    [enc setBytes:cc_cfg length:sizeof(cc_cfg) atIndex:0];
                    [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                    [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(qkv_dim, n_seqs, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            uint32_t r_cfg[5] = { HK, HV, SD, n_tok, (uint32_t)cfg->gdn_head_tiled };
            if (use_fused_gdn) {
                if (use_fused_conv_rec) {
                    uint32_t cr_cfg[6] = { HK, HV, SD, cfg->ssm_conv_kernel, (uint32_t)cfg->gdn_head_tiled, eps_bits };
                    [enc setComputePipelineState:e->p_gdn_conv_rec_dec128_fused];
                    [enc setBytes:cr_cfg length:sizeof(cr_cfg) atIndex:0];
                    [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                    [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                    [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                    [enc setBuffer:gdn_conv_alt(ly) offset:0 atIndex:4];
                    [enc setBuffer:e->b_bg offset:0 atIndex:5];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:6];
                    [enc setBuffer:ly->ssm_norm.buf offset:ly->ssm_norm.off atIndex:7];
                    [enc setBuffer:e->b_z offset:0 atIndex:8];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:9];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(8u, HV, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    ly->conv_parity ^= 1;
                } else {
                    [enc setComputePipelineState:e->p_gdn_rec_dec128_fused];
                    [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                    [enc setBuffer:e->b_conv offset:0 atIndex:1];
                    [enc setBuffer:e->b_bg offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                    [enc setBuffer:ly->ssm_norm.buf offset:ly->ssm_norm.off atIndex:4];
                    [enc setBuffer:e->b_z offset:0 atIndex:5];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:6];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(32u, HV, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                MCPO_BARRIER(enc, is_serial);

                uint32_t so_cfg[4] = { D, v_dim, 1u, eps_bits };
                if (ly->ssm_out.is_q4a && v_dim >= 2048u && e->p_ssm_out_q4a_nt1_4r_sk4) {
                    uint32_t rtg = e->metal4_active ? 2u : 4u;
                    id<MTLComputePipelineState> p_so = e->metal4_active
                        ? e->p_ssm_out_q4a_nt1_2r_sk4 : e->p_ssm_out_q4a_nt1_4r_sk4;
                    [enc setComputePipelineState:p_so];
                    [enc setBytes:so_cfg length:sizeof(so_cfg) atIndex:0];
                    [enc setBuffer:ly->ssm_out.buf offset:ly->ssm_out.off atIndex:1];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((D + rtg - 1u) / rtg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (!ly->ssm_out.is_q4a && ly->ssm_out.ggml_type == GGUF_TYPE_Q4_K &&
                           (v_dim & 255u) == 0u && e->p_ssm_out_q4_k_nt1) {
                    [enc setComputePipelineState:e->p_ssm_out_q4_k_nt1];
                    [enc setBytes:so_cfg length:sizeof(so_cfg) atIndex:0];
                    [enc setBuffer:ly->ssm_out.buf offset:ly->ssm_out.off atIndex:1];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    id<MTLComputePipelineState> p_so = ly->ssm_out.is_q4a ? e->p_ssm_out_q4a_nt1 : e->p_ssm_out_q6_k_nt1;
                    [enc setComputePipelineState:p_so];
                    [enc setBytes:so_cfg length:sizeof(so_cfg) atIndex:0];
                    [enc setBuffer:ly->ssm_out.buf offset:ly->ssm_out.off atIndex:1];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7u) / 8u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                MCPO_BARRIER(enc, is_serial);
            } else {
                if (SD == 128u && n_tok == 1u) {
                    [enc setComputePipelineState:e->p_gdn_rec_dec128];
                    [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                    [enc setBuffer:e->b_conv offset:0 atIndex:1];
                    [enc setBuffer:e->b_bg offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(32u, HV, n_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (SD == 128u && n_tok >= 2u) {
                    int use_8r = e->metal4_active && e->p_gdn_rec_pf128_8r != nil;
                    [enc setComputePipelineState:(use_8r ? e->p_gdn_rec_pf128_8r : e->p_gdn_rec_pf128)];
                    [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                    [enc setBuffer:e->b_conv offset:0 atIndex:1];
                    [enc setBuffer:e->b_bg offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(use_8r ? 4u : 8u, HV, n_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:e->p_gdn_rec];
                    [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                    [enc setBuffer:e->b_conv offset:0 atIndex:1];
                    [enc setBuffer:e->b_bg offset:0 atIndex:2];
                    [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((SD + 3u) / 4u, HV, n_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                MCPO_BARRIER(enc, is_serial);

                uint32_t ng_cfg[3] = { HV, SD, eps_bits };
                [enc setComputePipelineState:e->p_gdn_norm];
                [enc setBytes:ng_cfg length:sizeof(ng_cfg) atIndex:0];
                [enc setBuffer:e->b_gdn_raw offset:0 atIndex:1];
                [enc setBuffer:ly->ssm_norm.buf offset:ly->ssm_norm.off atIndex:2];
                [enc setBuffer:e->b_z offset:0 atIndex:3];
                [enc setBuffer:e->b_gdn_out offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(HV, total_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                MCPO_BARRIER(enc, is_serial);

                if (total_tok >= 32u && e->metal4_i8_active && ly->ssm_out.is_q4a) {
                    encode_i8_quantize64(e, enc, e->b_gdn_out, total_tok * v_dim);
                    MCPO_BARRIER(enc, is_serial);
                    encode_i8_gemm_q4a(e, enc, &ly->ssm_out, e->b_x, 0, total_tok, D, v_dim, 1u);
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->ssm_out, e->b_gdn_out, 0, e->b_x, 0, total_tok, D, v_dim, 1u);
                }
                MCPO_BARRIER(enc, is_serial);
            }
            }
        } else {
            if (fuse_attn_rms) {
                if (ly->attn_q.is_q4a && ly->attn_k.is_q4a && ly->attn_v.is_q4a && e->p_gqa_qkv_q4a_nt1_rms) {
                    uint32_t gq_cfg[4] = { full_q_dim, kv_dim, D, eps_bits };
                    uint32_t ntg = ((full_q_dim + 7u) >> 3) + 2u * ((kv_dim + 7u) >> 3);
                    [enc setComputePipelineState:e->p_gqa_qkv_q4a_nt1_rms];
                    [enc setBytes:gq_cfg length:sizeof(gq_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_q.buf offset:ly->attn_q.off atIndex:1];
                    [enc setBuffer:ly->attn_k.buf offset:ly->attn_k.off atIndex:2];
                    [enc setBuffer:ly->attn_v.buf offset:ly->attn_v.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:6];
                    [enc setBuffer:e->b_kcur offset:0 atIndex:7];
                    [enc setBuffer:e->b_vcur offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (!ly->attn_q.is_q4a && !ly->attn_k.is_q4a && !ly->attn_v.is_q4a &&
                           ly->attn_q.ggml_type == GGUF_TYPE_Q4_K && ly->attn_k.ggml_type == GGUF_TYPE_Q4_K &&
                           (ly->attn_v.ggml_type == GGUF_TYPE_Q4_K || ly->attn_v.ggml_type == GGUF_TYPE_Q6_K) &&
                           e->p_gqa_qkv_q4k_nt1_rms && e->p_gqa_qkv_q4k_q6k_nt1_rms) {
                    id<MTLComputePipelineState> p_gq = (ly->attn_v.ggml_type == GGUF_TYPE_Q6_K)
                        ? e->p_gqa_qkv_q4k_q6k_nt1_rms : e->p_gqa_qkv_q4k_nt1_rms;
                    uint32_t gq_cfg[4] = { full_q_dim, kv_dim, D, eps_bits };
                    uint32_t ntg = ((full_q_dim + 7u) >> 3) + 2u * ((kv_dim + 7u) >> 3);
                    [enc setComputePipelineState:p_gq];
                    [enc setBytes:gq_cfg length:sizeof(gq_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_q.buf offset:ly->attn_q.off atIndex:1];
                    [enc setBuffer:ly->attn_k.buf offset:ly->attn_k.off atIndex:2];
                    [enc setBuffer:ly->attn_v.buf offset:ly->attn_v.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:6];
                    [enc setBuffer:e->b_kcur offset:0 atIndex:7];
                    [enc setBuffer:e->b_vcur offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemv_nt1_rms(e, enc, &ly->attn_q, e->b_x, &ly->attn_norm, e->b_qfull, full_q_dim, D, 0u, eps_bits);
                    encode_gemv_nt1_rms(e, enc, &ly->attn_k, e->b_x, &ly->attn_norm, e->b_kcur, kv_dim, D, 0u, eps_bits);
                    encode_gemv_nt1_rms(e, enc, &ly->attn_v, e->b_x, &ly->attn_norm, e->b_vcur, kv_dim, D, 0u, eps_bits);
                }
            } else {
                if (total_tok >= 32u && e->metal4_i8_active &&
                    ly->attn_q.is_q4a && ly->attn_k.is_q4a && ly->attn_v.is_q4a) {
                    encode_i8_quantize64(e, enc, e->b_xn, total_tok * D);
                    MCPO_BARRIER(enc, is_serial);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_q, e->b_qfull, 0, total_tok, full_q_dim, D, 0u);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_k, e->b_kcur, 0, total_tok, kv_dim, D, 0u);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_v, e->b_vcur, 0, total_tok, kv_dim, D, 0u);
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->attn_q, e->b_xn, 0, e->b_qfull, 0, total_tok, full_q_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_k, e->b_xn, 0, e->b_kcur, 0, total_tok, kv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_v, e->b_xn, 0, e->b_vcur, 0, total_tok, kv_dim, D, 0u);
                }
            }
            MCPO_BARRIER(enc, is_serial);

            uint32_t n_kv_1 = pos0 + 1u;
            uint32_t n_splits_1 = e->metal4_active
                ? ((n_kv_1 > 1024u) ? 4u : ((n_kv_1 > 768u) ? 2u : 1u))
                : ((n_kv_1 > 1024u) ? MCPO_GQA_MAX_SPLITS : ((n_kv_1 > 768u) ? 4u : 1u));
            int use_fused_qk_gqa = (n_tok == 1u && n_splits_1 == 1u && cfg->head_dim == 256u &&
                                    cfg->rope_dim <= 256u && e->p_gqa_qk_1s_256_16sg != nil &&
                                    e->p_gqa_qk_1s_256_8sg != nil);

            if (use_fused_qk_gqa) {
                uint32_t fq_cfg[8] = {
                    cfg->n_heads, cfg->n_kv_heads, n_kv_1, e->max_ctx,
                    cfg->rope_dim, theta_bits, eps_bits, pos0
                };
                id<MTLComputePipelineState> p_fq = e->metal4_active
                    ? e->p_gqa_qk_1s_256_8sg : e->p_gqa_qk_1s_256_16sg;
                uint32_t fq_thr = e->metal4_active ? 256u : 512u;
                [enc setComputePipelineState:p_fq];
                [enc setBytes:fq_cfg length:sizeof(fq_cfg) atIndex:0];
                [enc setBuffer:e->b_qfull offset:0 atIndex:1];
                [enc setBuffer:e->b_kcur offset:0 atIndex:2];
                [enc setBuffer:e->b_vcur offset:0 atIndex:3];
                [enc setBuffer:ly->attn_q_norm.buf offset:ly->attn_q_norm.off atIndex:4];
                [enc setBuffer:ly->attn_k_norm.buf offset:ly->attn_k_norm.off atIndex:5];
                [enc setBuffer:ly->k_cache offset:0 atIndex:6];
                [enc setBuffer:ly->v_cache offset:0 atIndex:7];
                [enc setBuffer:e->b_attn_out offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads, n_seqs, 1)
                    threadsPerThreadgroup:MTLSizeMake(fq_thr, 1, 1)];
                MCPO_BARRIER(enc, is_serial);
            } else {
            uint32_t qk_cfg[9] = {
                cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, cfg->rope_dim,
                theta_bits, eps_bits, pos0, e->max_ctx, n_tok
            };
            [enc setComputePipelineState:e->p_qk_rope_kv];
            [enc setBytes:qk_cfg length:sizeof(qk_cfg) atIndex:0];
            [enc setBuffer:e->b_qfull offset:0 atIndex:1];
            [enc setBuffer:e->b_kcur offset:0 atIndex:2];
            [enc setBuffer:e->b_vcur offset:0 atIndex:3];
            [enc setBuffer:ly->attn_q_norm.buf offset:ly->attn_q_norm.off atIndex:4];
            [enc setBuffer:ly->attn_k_norm.buf offset:ly->attn_k_norm.off atIndex:5];
            [enc setBuffer:e->b_qrot offset:0 atIndex:6];
            [enc setBuffer:ly->k_cache offset:0 atIndex:7];
            [enc setBuffer:ly->v_cache offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads + cfg->n_kv_heads, n_tok, n_seqs)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            MCPO_BARRIER(enc, is_serial);

            if (n_tok == 1u) {
                uint32_t n_kv = n_kv_1;
                uint32_t n_splits = n_splits_1;
                uint32_t gqa_cfg[6] = {
                    cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, n_kv, e->max_ctx, n_splits
                };
                if (n_splits == 1u) {
                    id<MTLComputePipelineState> p_g1 = e->p_gqa_1split;
                    uint32_t g1_thr = 256u;
                    if (cfg->head_dim == 256u && e->p_gqa_1s_256_16sg && e->p_gqa_1s_256_8sg) {
                        if (e->metal4_active) {
                            p_g1 = e->p_gqa_1s_256_8sg;
                            g1_thr = 256u;
                        } else {
                            p_g1 = e->p_gqa_1s_256_16sg;
                            g1_thr = 512u;
                        }
                    }
                    [enc setComputePipelineState:p_g1];
                    [enc setBytes:gqa_cfg length:sizeof(gqa_cfg) atIndex:0];
                    [enc setBuffer:e->b_qrot offset:0 atIndex:1];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:2];
                    [enc setBuffer:ly->k_cache offset:0 atIndex:3];
                    [enc setBuffer:ly->v_cache offset:0 atIndex:4];
                    [enc setBuffer:e->b_attn_out offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads, n_seqs, 1)
                        threadsPerThreadgroup:MTLSizeMake(g1_thr, 1, 1)];
                    MCPO_BARRIER(enc, is_serial);
                } else {
                    [enc setComputePipelineState:e->p_gqa_splitk];
                    [enc setBytes:gqa_cfg length:sizeof(gqa_cfg) atIndex:0];
                    [enc setBuffer:e->b_qrot offset:0 atIndex:1];
                    [enc setBuffer:ly->k_cache offset:0 atIndex:2];
                    [enc setBuffer:ly->v_cache offset:0 atIndex:3];
                    [enc setBuffer:e->b_gqa_part_out offset:0 atIndex:4];
                    [enc setBuffer:e->b_gqa_part_ml offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads, n_splits, n_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    MCPO_BARRIER(enc, is_serial);

                    [enc setComputePipelineState:e->p_gqa_combine];
                    [enc setBytes:gqa_cfg length:sizeof(gqa_cfg) atIndex:0];
                    [enc setBuffer:e->b_gqa_part_out offset:0 atIndex:1];
                    [enc setBuffer:e->b_gqa_part_ml offset:0 atIndex:2];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:3];
                    [enc setBuffer:e->b_attn_out offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads, n_seqs, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    MCPO_BARRIER(enc, is_serial);
                }
            } else {
                uint32_t pf_cfg[6] = {
                    cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, pos0, e->max_ctx, n_tok
                };
                if (cfg->n_heads == 16u && cfg->n_kv_heads == 2u && cfg->head_dim == 256u) {
                    id<MTLComputePipelineState> p_gqa = (e->metal4_active && e->p_m4_pf_gqa_8h)
                        ? e->p_m4_pf_gqa_8h : e->p_pf_gqa_8h;
                    [enc setComputePipelineState:p_gqa];
                    [enc setBytes:pf_cfg length:sizeof(pf_cfg) atIndex:0];
                    [enc setBuffer:e->b_qrot offset:0 atIndex:1];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:2];
                    [enc setBuffer:ly->k_cache offset:0 atIndex:3];
                    [enc setBuffer:ly->v_cache offset:0 atIndex:4];
                    [enc setBuffer:e->b_attn_out offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(2u, (n_tok + 1u) / 2u, n_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:e->p_gqa_pf];
                    [enc setBytes:pf_cfg length:sizeof(pf_cfg) atIndex:0];
                    [enc setBuffer:e->b_qrot offset:0 atIndex:1];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:2];
                    [enc setBuffer:ly->k_cache offset:0 atIndex:3];
                    [enc setBuffer:ly->v_cache offset:0 atIndex:4];
                    [enc setBuffer:e->b_attn_out offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads, n_tok, n_seqs)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            }

            if (total_tok >= 32u && e->metal4_i8_active && ly->attn_o.is_q4a) {
                encode_i8_quantize64(e, enc, e->b_attn_out, total_tok * cfg->n_heads * cfg->head_dim);
                MCPO_BARRIER(enc, is_serial);
                encode_i8_gemm_q4a(e, enc, &ly->attn_o, e->b_x, 0, total_tok, D, cfg->n_heads * cfg->head_dim, 1u);
            } else if (total_tok == 1u && ly->attn_o.is_q4a && (cfg->n_heads * cfg->head_dim) >= 2048u &&
                       e->p_gemv_q4a_nt1_4r_sk4) {
                uint32_t ao_cfg[3] = { D, cfg->n_heads * cfg->head_dim, 1u };
                uint32_t rtg = e->metal4_active ? 2u : 4u;
                id<MTLComputePipelineState> p_ao = e->metal4_active
                    ? e->p_gemv_q4a_nt1_2r_sk4 : e->p_gemv_q4a_nt1_4r_sk4;
                [enc setComputePipelineState:p_ao];
                [enc setBytes:ao_cfg length:sizeof(ao_cfg) atIndex:0];
                [enc setBuffer:ly->attn_o.buf offset:ly->attn_o.off atIndex:1];
                [enc setBuffer:e->b_attn_out offset:0 atIndex:2];
                [enc setBuffer:e->b_x offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((D + rtg - 1u) / rtg, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                encode_gemv_or_gemm(e, enc, &ly->attn_o, e->b_attn_out, 0, e->b_x, 0,
                                    total_tok, D, cfg->n_heads * cfg->head_dim, 1u);
            }
            MCPO_BARRIER(enc, is_serial);
        }

        int use_i8_moe = (total_tok >= 32u && e->metal4_i8_active && cfg->n_ff_shexp == n_ff &&
                          ly->ffn_gate_exps.is_q4a && ly->ffn_up_exps.is_q4a && ly->ffn_down_exps.is_q4a &&
                          ly->ffn_gate_shexp.is_q4a && ly->ffn_up_shexp.is_q4a && ly->ffn_down_shexp.is_q4a);

        int fuse_m1_rt = 0;
        if (total_tok == 1u) {
            uint32_t rg_cfg[3] = { cfg->n_experts, D, eps_bits };
            id<MTLComputePipelineState> p_rt = e->metal4_active ? e->p_router_fused_m1_rms : e->p_router_fused_m1_rms_sk4;
            uint32_t rt_thr = e->metal4_active ? 32u : 128u;
            [enc setComputePipelineState:p_rt];
            [enc setBytes:rg_cfg length:sizeof(rg_cfg) atIndex:0];
            [enc setBuffer:ly->router_f16.buf offset:ly->router_f16.off atIndex:1];
            [enc setBuffer:e->b_x offset:0 atIndex:2];
            [enc setBuffer:ly->post_norm.buf offset:ly->post_norm.off atIndex:3];
            [enc setBuffer:e->b_rlogits offset:0 atIndex:4];
            [enc setBuffer:e->b_xn offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cfg->n_experts + 1u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(rt_thr, 1, 1)];
            MCPO_BARRIER(enc, is_serial);
            if (ly->ffn_gate_exps.is_q4a ||
                ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q4_K ||
                ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q8_0) {
                fuse_m1_rt = 1;
            }
        } else {
            [enc setComputePipelineState:e->p_rmsnorm];
            [enc setBytes:rms_cfg length:sizeof(rms_cfg) atIndex:0];
            [enc setBuffer:e->b_x offset:0 atIndex:1];
            [enc setBuffer:ly->post_norm.buf offset:ly->post_norm.off atIndex:2];
            [enc setBuffer:e->b_xn offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(total_tok, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            if (total_tok <= 8u) {
                uint32_t rg_cfg[3] = { cfg->n_experts, D, total_tok };
                [enc setComputePipelineState:e->p_router_gemv_f16];
                [enc setBytes:rg_cfg length:sizeof(rg_cfg) atIndex:0];
                [enc setBuffer:ly->router_f16.buf offset:ly->router_f16.off atIndex:1];
                [enc setBuffer:e->b_xn offset:0 atIndex:2];
                [enc setBuffer:e->b_rlogits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((cfg->n_experts + 1u + 3u) / 4u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                encode_f16_linear(e, enc, &ly->router_f16, NULL, e->b_xn, 0, e->b_rlogits, 0,
                                  total_tok, cfg->n_experts + 1u, D, 0u, 0u);
                if (use_i8_moe) {
                    encode_i8_quantize64(e, enc, e->b_xn, total_tok * D);
                }
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (!fuse_m1_rt) {
            uint32_t tk_cfg[2] = { cfg->n_experts, topk };
            [enc setComputePipelineState:e->p_router_topk];
            [enc setBytes:tk_cfg length:sizeof(tk_cfg) atIndex:0];
            [enc setBuffer:e->b_rlogits offset:0 atIndex:1];
            [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
            [enc setBuffer:e->b_top_w offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(total_tok, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        id<MTLComputePipelineState> pf_gu = nil;
        id<MTLComputePipelineState> pf_dn = nil;
        int pf_dn_m4 = 0;
        if (total_tok >= 9u) {
            if (ly->ffn_gate_exps.is_q4a) {
                pf_gu = e->metal4_active ? e->p_m4_pf_moe_gu_q4a : e->p_pf_moe_gu_q4a;
            } else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q4_K) {
                pf_gu = e->metal4_active ? e->p_m4_pf_moe_gu_q4_k : e->p_pf_moe_gu_q4_k;
            } else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q8_0) {
                pf_gu = e->metal4_active ? e->p_m4_pf_moe_gu_q8_0 : e->p_pf_moe_gu_q8_0;
            }
            if (ly->ffn_down_exps.is_q4a) {
                pf_dn = e->metal4_active ? e->p_m4_pf_moe_dn_q4a : e->p_pf_moe_dn_q4a;
                pf_dn_m4 = e->metal4_active;
            } else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q6_K) {
                pf_dn = e->metal4_active ? e->p_m4_pf_moe_dn_q6_k : e->p_pf_moe_dn_q6_k;
                pf_dn_m4 = e->metal4_active;
            } else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q4_K) {
                pf_dn = e->metal4_active ? e->p_m4_pf_moe_dn_q4_k : e->p_pf_moe_dn_q4_k;
                pf_dn_m4 = e->metal4_active;
            } else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q8_0) {
                pf_dn = e->metal4_active ? e->p_m4_pf_moe_dn_q8_0 : e->p_pf_moe_dn_q8_0;
                pf_dn_m4 = e->metal4_active;
            }
        }

        if (pf_gu && pf_dn) {
            id<MTLComputePipelineState> m4_sh_gu = nil;
            id<MTLComputePipelineState> m4_sh_dn = nil;
            if (e->metal4_active && cfg->n_ff_shexp == n_ff) {
                if (ly->ffn_gate_shexp.is_q4a && ly->ffn_up_shexp.is_q4a) m4_sh_gu = e->p_m4_pf_shexp_gu_q4a;
                else if (ly->ffn_gate_shexp.ggml_type == GGUF_TYPE_Q4_K && ly->ffn_up_shexp.ggml_type == GGUF_TYPE_Q4_K) m4_sh_gu = e->p_m4_pf_shexp_gu_q4_k;
                else if (ly->ffn_gate_shexp.ggml_type == GGUF_TYPE_Q8_0 && ly->ffn_up_shexp.ggml_type == GGUF_TYPE_Q8_0) m4_sh_gu = e->p_m4_pf_shexp_gu_q8_0;
                if (ly->ffn_down_shexp.is_q4a) m4_sh_dn = e->p_m4_pf_shexp_dn_q4a;
                else if (ly->ffn_down_shexp.ggml_type == GGUF_TYPE_Q6_K) m4_sh_dn = e->p_m4_pf_shexp_dn_q6_k;
                else if (ly->ffn_down_shexp.ggml_type == GGUF_TYPE_Q4_K) m4_sh_dn = e->p_m4_pf_shexp_dn_q4_k;
                else if (ly->ffn_down_shexp.ggml_type == GGUF_TYPE_Q8_0) m4_sh_dn = e->p_m4_pf_shexp_dn_q8_0;
            }
            int fuse_m4_shexp = (m4_sh_gu != nil && m4_sh_dn != nil);

            uint32_t dn_tile_n = pf_dn_m4 ? 128u : 64u;
            uint32_t b_cfg[6] = { total_tok, cfg->n_experts, topk, n_ff, D, dn_tile_n };
            [enc setComputePipelineState:e->p_moe_bucket_tiles];
            [enc setBytes:b_cfg length:sizeof(b_cfg) atIndex:0];
            [enc setBuffer:e->b_top_ids offset:0 atIndex:1];
            [enc setBuffer:e->b_bucket_tok offset:0 atIndex:2];
            [enc setBuffer:e->b_bucket_slot offset:0 atIndex:3];
            [enc setBuffer:e->b_work_tiles offset:0 atIndex:4];
            [enc setBuffer:e->b_ind_gu offset:0 atIndex:5];
            [enc setBuffer:e->b_ind_dn offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (use_i8_moe && fuse_m4_shexp) {
                uint32_t sgu_cfg[4] = { total_tok, n_ff, D, topk };
                [enc setComputePipelineState:e->p_m4_i8_pf_shexp_gu_q4a];
                [enc setBytes:sgu_cfg length:sizeof(sgu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:1];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:2];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:3];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:4];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + 31u) / 32u, (total_tok + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t gu_cfg[3] = { n_ff, D, topk };
                [enc setComputePipelineState:e->p_m4_i8_pf_moe_gu_q4a];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:3];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:5];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:6];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:7];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_i8_quantize64(e, enc, e->b_moe_act, total_tok * (topk + 1u) * n_ff);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t dn_cfg[3] = { D, n_ff, topk };
                [enc setComputePipelineState:e->p_m4_i8_pf_moe_dn_q4a];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:2];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:3];
                [enc setBuffer:e->b_top_w offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:5];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:6];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:7];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t sdn_cfg[4] = { total_tok, D, n_ff, topk };
                [enc setComputePipelineState:e->p_m4_i8_pf_shexp_dn_q4a];
                [enc setBytes:sdn_cfg length:sizeof(sdn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:1];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:2];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:3];
                [enc setBuffer:e->b_top_w offset:0 atIndex:4];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 127u) / 128u, (total_tok + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t red_cfg[4] = { D, total_tok, topk, 0u };
                [enc setComputePipelineState:e->p_moe_reduce_add];
                [enc setBytes:red_cfg length:sizeof(red_cfg) atIndex:0];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:1];
                [enc setBuffer:e->b_shexp_out offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_x offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D >> 2, total_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else if (fuse_m4_shexp) {
                uint32_t sgu_cfg[4] = { total_tok, n_ff, D, topk };
                [enc setComputePipelineState:m4_sh_gu];
                [enc setBytes:sgu_cfg length:sizeof(sgu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:1];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:2];
                [enc setBuffer:e->b_xn offset:0 atIndex:3];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + 31u) / 32u, (total_tok + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t gu_cfg[3] = { n_ff, D, topk };
                [enc setComputePipelineState:pf_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:e->b_xn offset:0 atIndex:3];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:5];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:6];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t sdn_cfg[4] = { total_tok, D, n_ff, topk };
                [enc setComputePipelineState:m4_sh_dn];
                [enc setBytes:sdn_cfg length:sizeof(sdn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:1];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((D + 127u) / 128u, (total_tok + 31u) / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t dn_cfg[3] = { D, n_ff, topk };
                [enc setComputePipelineState:pf_dn];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:5];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:6];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t red_cfg[4] = { D, total_tok, topk, 0u };
                [enc setComputePipelineState:e->p_moe_reduce_add];
                [enc setBytes:red_cfg length:sizeof(red_cfg) atIndex:0];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:1];
                [enc setBuffer:e->b_shexp_out offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_x offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D >> 2, total_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                encode_gemv_or_gemm(e, enc, &ly->ffn_gate_shexp, e->b_xn, 0, e->b_shexp_g, 0,
                                    total_tok, cfg->n_ff_shexp, D, 0u);
                encode_gemv_or_gemm(e, enc, &ly->ffn_up_shexp, e->b_xn, 0, e->b_shexp_u, 0,
                                    total_tok, cfg->n_ff_shexp, D, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t gu_cfg[3] = { n_ff, D, topk };
                [enc setComputePipelineState:pf_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:e->b_xn offset:0 atIndex:3];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:5];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:6];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_gu indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                uint32_t sw_n = total_tok * cfg->n_ff_shexp;
                [enc setComputePipelineState:e->p_swiglu_pair];
                [enc setBytes:&sw_n length:4 atIndex:0];
                [enc setBuffer:e->b_shexp_g offset:0 atIndex:1];
                [enc setBuffer:e->b_shexp_u offset:0 atIndex:2];
                [enc setBuffer:e->b_shexp_g offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(sw_n, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t dn_cfg[3] = { D, n_ff, topk };
                [enc setComputePipelineState:pf_dn];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:5];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:6];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_dn indirectBufferOffset:0
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encode_gemv_or_gemm(e, enc, &ly->ffn_down_shexp, e->b_shexp_g, 0, e->b_shexp_out, 0,
                                    total_tok, D, cfg->n_ff_shexp, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t red_cfg[4] = { D, total_tok, topk, 1u };
                [enc setComputePipelineState:e->p_moe_reduce_add];
                [enc setBytes:red_cfg length:sizeof(red_cfg) atIndex:0];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:1];
                [enc setBuffer:e->b_shexp_out offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_x offset:0 atIndex:4];
                [enc dispatchThreads:MTLSizeMake(D >> 2, total_tok, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        } else if (total_tok >= 2u && total_tok <= 8u &&
                   ((ly->ffn_gate_exps.is_q4a && ly->ffn_down_exps.is_q4a) ||
                    (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q4_K && ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q6_K) ||
                    (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q8_0 && ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q8_0))) {
            id<MTLComputePipelineState> p_gu = nil;
            id<MTLComputePipelineState> p_dn = nil;
            uint32_t gu_tile_n = 8u, dn_tile_n = 4u;
            if (ly->ffn_gate_exps.is_q4a) {
                if (e->metal4_active && e->p_m4_moe_gu_dedup_q4a) {
                    p_gu = e->p_m4_moe_gu_dedup_q4a;
                    gu_tile_n = 32u;
                } else if ((D & 127u) == 0u && e->p_mm_moe_gu_dedup_q4a) {
                    p_gu = e->p_mm_moe_gu_dedup_q4a;
                    gu_tile_n = 32u;
                } else {
                    p_gu = e->p_moe_gu_dedup_q4a;
                }
                if (e->metal4_active && e->p_m4_moe_dn_dedup_q4a) {
                    p_dn = e->p_m4_moe_dn_dedup_q4a;
                    dn_tile_n = 64u;
                } else if ((n_ff & 127u) == 0u && e->p_mm_moe_dn_dedup_q4a) {
                    p_dn = e->p_mm_moe_dn_dedup_q4a;
                    dn_tile_n = 64u;
                } else {
                    p_dn = e->p_moe_dn_dedup_q4a;
                }
            } else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q4_K) {
                p_gu = e->p_moe_gu_dedup_q4_k;
                p_dn = e->p_moe_dn_dedup_q6_k;
            } else {
                p_gu = e->p_moe_gu_dedup_q8_0;
                p_dn = e->p_moe_dn_dedup_q8_0;
            }

            uint32_t d_cfg[7] = { total_tok, cfg->n_experts, topk, n_ff, D, gu_tile_n, dn_tile_n };
            [enc setComputePipelineState:e->p_moe_dedup_small];
            [enc setBytes:d_cfg length:sizeof(d_cfg) atIndex:0];
            [enc setBuffer:e->b_top_ids offset:0 atIndex:1];
            [enc setBuffer:e->b_n_uniq offset:0 atIndex:2];
            [enc setBuffer:e->b_u_exp offset:0 atIndex:3];
            [enc setBuffer:e->b_u_mask offset:0 atIndex:4];
            [enc setBuffer:e->b_u_slot offset:0 atIndex:5];
            [enc setBuffer:e->b_ind_gu offset:0 atIndex:6];
            [enc setBuffer:e->b_ind_dn offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t gu_cfg[3] = { n_ff, D, topk };
            [enc setComputePipelineState:p_gu];
            [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
            [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
            [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
            [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:3];
            [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:4];
            [enc setBuffer:e->b_xn offset:0 atIndex:5];
            [enc setBuffer:e->b_u_exp offset:0 atIndex:6];
            [enc setBuffer:e->b_u_mask offset:0 atIndex:7];
            [enc setBuffer:e->b_u_slot offset:0 atIndex:8];
            [enc setBuffer:e->b_moe_act offset:0 atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_gu indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t dn_cfg[3] = { D, n_ff, topk };
            [enc setComputePipelineState:p_dn];
            [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
            [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
            [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:2];
            [enc setBuffer:e->b_moe_act offset:0 atIndex:3];
            [enc setBuffer:e->b_u_exp offset:0 atIndex:4];
            [enc setBuffer:e->b_u_mask offset:0 atIndex:5];
            [enc setBuffer:e->b_u_slot offset:0 atIndex:6];
            [enc setBuffer:e->b_top_w offset:0 atIndex:7];
            [enc setBuffer:e->b_slot_out offset:0 atIndex:8];
            [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_dn indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t red_cfg[4] = { D, total_tok, topk, 0u };
            [enc setComputePipelineState:e->p_moe_reduce_add];
            [enc setBytes:red_cfg length:sizeof(red_cfg) atIndex:0];
            [enc setBuffer:e->b_slot_out offset:0 atIndex:1];
            [enc setBuffer:e->b_shexp_out offset:0 atIndex:2];
            [enc setBuffer:e->b_top_w offset:0 atIndex:3];
            [enc setBuffer:e->b_x offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D >> 2, total_tok, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            if (fuse_m1_rt) {
                uint32_t gu_cfg[4] = { n_ff, D, topk, cfg->n_experts };
                id<MTLComputePipelineState> p_gu = nil;
                uint32_t gu_tg = 128u;
                uint32_t gu_rtg = 8u;
                if (ly->ffn_gate_exps.is_q4a) {
                    if (D >= 1024u && e->p_moe_gu_q4a_m1_rt_4r_sk4) {
                        p_gu = e->p_moe_gu_q4a_m1_rt_4r_sk4;
                        gu_tg = 128u;
                        gu_rtg = 4u;
                    } else {
                        p_gu = e->p_moe_gu_q4a_m1_rt;
                        gu_tg = 64u;
                    }
                }
                else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q4_K) { p_gu = e->p_moe_gu_q4_k_m1_rt; gu_tg = 128u; }
                else { p_gu = e->p_moe_gu_q8_0_m1_rt; gu_tg = 128u; }
                [enc setComputePipelineState:p_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:3];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:4];
                [enc setBuffer:e->b_xn offset:0 atIndex:5];
                [enc setBuffer:e->b_rlogits offset:0 atIndex:6];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:7];
                [enc setBuffer:e->b_top_w offset:0 atIndex:8];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + gu_rtg - 1u) / gu_rtg, topk + 1u, 1)
                    threadsPerThreadgroup:MTLSizeMake(gu_tg, 1, 1)];
                MCPO_BARRIER(enc, is_serial);
            } else {
                uint32_t gu_cfg[3] = { n_ff, D, topk };
                id<MTLComputePipelineState> p_gu = nil;
                uint32_t gu_tg = 128u;
                if (ly->ffn_gate_exps.is_q4a) { p_gu = e->p_moe_gu_q4a; gu_tg = 64u; }
                else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q4_K) { p_gu = e->p_moe_gu_q4_k; gu_tg = 128u; }
                else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_Q8_0) p_gu = e->p_moe_gu_q8_0;
                else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_F32) p_gu = e->p_moe_gu_f32;
                else if (ly->ffn_gate_exps.ggml_type == GGUF_TYPE_BF16) p_gu = e->p_moe_gu_bf16;
                else p_gu = e->p_moe_gu_f16;
                [enc setComputePipelineState:p_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:3];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:4];
                [enc setBuffer:e->b_xn offset:0 atIndex:5];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:6];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + 7u) / 8u, topk + 1u, total_tok)
                    threadsPerThreadgroup:MTLSizeMake(gu_tg, 1, 1)];
                MCPO_BARRIER(enc, is_serial);
            }

            uint32_t dn_cfg[3] = { D, n_ff, topk };
            id<MTLComputePipelineState> p_dn = nil;
            uint32_t dn_rows_tg = 4u;
            uint32_t dn_tg = 128u;
            if (ly->ffn_down_exps.is_q4a) {
                if (e->p_moe_dn_q4a_e3) { p_dn = e->p_moe_dn_q4a_e3; dn_tg = 96u; }
                else { p_dn = e->p_moe_dn_q4a; dn_tg = 64u; }
            }
            else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q6_K) {
                if (e->p_moe_dn_q6_k_e3) { p_dn = e->p_moe_dn_q6_k_e3; dn_tg = 96u; dn_rows_tg = 2u; }
                else { p_dn = e->p_moe_dn_q6_k; dn_tg = 64u; }
            }
            else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q4_K) {
                if (e->p_moe_dn_q4_k_e3) { p_dn = e->p_moe_dn_q4_k_e3; dn_tg = 96u; dn_rows_tg = 2u; }
                else { p_dn = e->p_moe_dn_q4_k; }
            }
            else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q8_0) p_dn = e->p_moe_dn_q8_0;
            else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_F32) p_dn = e->p_moe_dn_f32;
            else if (ly->ffn_down_exps.ggml_type == GGUF_TYPE_BF16) p_dn = e->p_moe_dn_bf16;
            else p_dn = e->p_moe_dn_f16;
            [enc setComputePipelineState:p_dn];
            [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
            [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
            [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:2];
            [enc setBuffer:e->b_moe_act offset:0 atIndex:3];
            [enc setBuffer:e->b_top_ids offset:0 atIndex:4];
            [enc setBuffer:e->b_top_w offset:0 atIndex:5];
            [enc setBuffer:e->b_x offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((D + dn_rows_tg - 1u) / dn_rows_tg, total_tok, 1)
                threadsPerThreadgroup:MTLSizeMake(dn_tg, 1, 1)];
            MCPO_BARRIER(enc, is_serial);
        }
    }

    if (run_lm_head) {
        uint32_t out_rows = is_verify ? n_tok : ((n_tok == 1u) ? n_seqs : 1u);
        e->last_out_rows = out_rows;
        NSUInteger x_last_off = (is_verify || n_tok == 1u) ? 0 : (NSUInteger)((size_t)(n_tok - 1u) * D * sizeof(float));

        id<MTLComputePipelineState> p_fused_rms = nil;
        if (run_argmax && !need_logits && out_rows == 1u && D <= 2048u && !e->output.is_q4a) {
            if (e->output.ggml_type == GGUF_TYPE_Q4_K) p_fused_rms = e->p_lm_arg_q4_k_nt1_rms;
            else if (e->output.ggml_type == GGUF_TYPE_Q8_0) p_fused_rms = e->p_lm_arg_q8_0_nt1_rms;
        }

        if (p_fused_rms) {
            uint32_t lm_cfg[3] = { cfg->vocab_size, D, eps_bits };
            uint32_t max_parts = (cfg->vocab_size + 7u) >> 3;
            if (max_parts < 1u) max_parts = 1u;
            uint32_t cap_parts = e->metal4_active ? 240u : 1024u;
            uint32_t n_parts = max_parts < cap_parts ? max_parts : cap_parts;
            [enc setComputePipelineState:p_fused_rms];
            [enc setBytes:lm_cfg length:sizeof(lm_cfg) atIndex:0];
            [enc setBuffer:e->output.buf offset:e->output.off atIndex:1];
            [enc setBuffer:e->b_x offset:x_last_off atIndex:2];
            [enc setBuffer:e->output_norm.buf offset:e->output_norm.off atIndex:3];
            [enc setBuffer:e->b_xn offset:0 atIndex:4];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:5];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            MCPO_BARRIER(enc, is_serial);

            [enc setComputePipelineState:e->p_argmax2];
            [enc setBytes:&n_parts length:4 atIndex:0];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:1];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:2];
            [enc setBuffer:arg_out_buf offset:arg_out_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            e->logits_valid = 0;
        } else {
        uint32_t rms_cfg[2] = { D, eps_bits };
        [enc setComputePipelineState:e->p_rmsnorm];
        [enc setBytes:rms_cfg length:sizeof(rms_cfg) atIndex:0];
        [enc setBuffer:e->b_x offset:x_last_off atIndex:1];
        [enc setBuffer:e->output_norm.buf offset:e->output_norm.off atIndex:2];
        [enc setBuffer:e->b_xn offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(out_rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        MCPO_BARRIER(enc, is_serial);

        id<MTLComputePipelineState> p_fused = nil;
        int use_mm_arg = 0;
        int use_m4_arg = 0;
        if (run_argmax && !need_logits && out_rows <= 8u) {
            if (out_rows == 1u) {
                if (e->output.is_q4a) p_fused = e->p_lm_arg_q4a_nt1;
                else if (e->output.ggml_type == GGUF_TYPE_Q6_K) p_fused = e->p_lm_arg_q6_k_nt1;
                else if (e->output.ggml_type == GGUF_TYPE_Q4_K) p_fused = e->p_lm_arg_q4_k_nt1;
                else if (e->output.ggml_type == GGUF_TYPE_Q8_0) p_fused = e->p_lm_arg_q8_0_nt1;
            } else {
                if (e->output.is_q4a) {
                    if (e->metal4_active && e->p_m4_lm_argmax_q4a) {
                        p_fused = e->p_m4_lm_argmax_q4a;
                        use_m4_arg = 1;
                    } else if ((D & 127u) == 0u && e->p_lm_arg_q4a_mm) {
                        p_fused = e->p_lm_arg_q4a_mm;
                        use_mm_arg = 1;
                    } else {
                        p_fused = e->p_lm_arg_q4a;
                    }
                }
                else if (e->output.ggml_type == GGUF_TYPE_Q6_K) p_fused = e->p_lm_arg_q6_k;
                else if (e->output.ggml_type == GGUF_TYPE_Q4_K) p_fused = e->p_lm_arg_q4_k;
                else if (e->output.ggml_type == GGUF_TYPE_Q8_0) p_fused = e->p_lm_arg_q8_0;
            }
        }

        if (p_fused) {
            uint32_t lm_cfg[3] = { cfg->vocab_size, D, out_rows };
            uint32_t max_parts = use_m4_arg ? ((cfg->vocab_size + 127u) >> 7)
                               : (use_mm_arg ? ((cfg->vocab_size + 63u) >> 6)
                               : (e->output.is_q4a && out_rows == 1u ? ((cfg->vocab_size + 31u) >> 5)
                               : ((cfg->vocab_size + 7u) >> 3)));
            if (max_parts < 1u) max_parts = 1u;
            uint32_t cap_parts = (out_rows == 1u && (e->output.is_q4a || e->output.ggml_type == GGUF_TYPE_Q6_K))
                ? (e->output.is_q4a ? MCPO_ARGMAX_PARTS : 4096u)
                : (e->metal4_active ? 240u : 1024u);
            uint32_t n_parts = max_parts < cap_parts ? max_parts : cap_parts;
            uint32_t lm_thr = (out_rows == 1u) ? 64u : 128u;
            [enc setComputePipelineState:p_fused];
            [enc setBytes:lm_cfg length:sizeof(lm_cfg) atIndex:0];
            [enc setBuffer:e->output.buf offset:e->output.off atIndex:1];
            [enc setBuffer:e->b_xn offset:0 atIndex:2];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:3];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(lm_thr, 1, 1)];
            MCPO_BARRIER(enc, is_serial);

            [enc setComputePipelineState:e->p_argmax2];
            [enc setBytes:&n_parts length:4 atIndex:0];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:1];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:2];
            [enc setBuffer:arg_out_buf offset:arg_out_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(out_rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            e->logits_valid = 0;
        } else {
            encode_gemv_or_gemm(e, enc, &e->output, e->b_xn, 0, e->b_logits, 0, out_rows, cfg->vocab_size, D, 0u);
            e->logits_valid = 1;
            if (run_argmax) {
                MCPO_BARRIER(enc, is_serial);
                uint32_t vsz = cfg->vocab_size;
                uint32_t n_parts = 64u;
                [enc setComputePipelineState:e->p_argmax1];
                [enc setBytes:&vsz length:4 atIndex:0];
                [enc setBuffer:e->b_logits offset:0 atIndex:1];
                [enc setBuffer:e->b_arg_vals offset:0 atIndex:2];
                [enc setBuffer:e->b_arg_idxs offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_parts, out_rows, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                MCPO_BARRIER(enc, is_serial);

                [enc setComputePipelineState:e->p_argmax2];
                [enc setBytes:&n_parts length:4 atIndex:0];
                [enc setBuffer:e->b_arg_vals offset:0 atIndex:1];
                [enc setBuffer:e->b_arg_idxs offset:0 atIndex:2];
                [enc setBuffer:arg_out_buf offset:arg_out_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(out_rows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        }
    }
}

static void encode_llm_forward(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                               uint32_t n_tok, uint32_t n_seqs, uint32_t pos0,
                               int run_lm_head, int run_argmax, int need_logits, int is_verify)
{
    encode_llm_forward_ex(e, enc, n_tok, n_seqs, pos0, run_lm_head, run_argmax, need_logits, is_verify,
                          0, e->b_arg_out, 0u);
}

static id<MTLCommandBuffer> submit_decode_cb(mcpo_metal_engine_t *e, uint32_t batch_size,
                                             id<MTLBuffer> tok_buf, NSUInteger tok_off,
                                             id<MTLBuffer> arg_buf, NSUInteger arg_off,
                                             uint32_t step_pos)
{
    id<MTLCommandBuffer> cb = nil;
    @autoreleasepool {
        uint32_t D = e->cfg.n_embd;
        uint32_t rb = (uint32_t)mcpo_ggml_row_bytes(e->tok_embd.ggml_type, D);
        int use_serial = (batch_size == 1u && e->can_serial_m1);
        cb = [e->queue commandBufferWithUnretainedReferences];
        if (!cb) return nil;
        id<MTLComputeCommandEncoder> enc = use_serial
            ? [cb computeCommandEncoder]
            : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t ecfg[3] = { D, e->tok_embd.ggml_type, rb };
        [enc setComputePipelineState:e->p_embed];
        [enc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
        [enc setBuffer:e->tok_embd.buf offset:e->tok_embd.off atIndex:1];
        [enc setBuffer:tok_buf offset:tok_off atIndex:2];
        [enc setBuffer:e->b_x offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        MCPO_BARRIER(enc, use_serial);
        encode_llm_forward_ex(e, enc, 1u, batch_size, step_pos, 1, 1, 0, 0, use_serial, arg_buf, arg_off);
        [enc endEncoding];
        [cb commit];
    }
    return cb;
}

static mcpo_gpu_vision_t *load_gpu_vision(mcpo_metal_engine_t *e, const char *path)
{
    mcpo_gpu_vision_t *v = (mcpo_gpu_vision_t *)calloc(1, sizeof(*v));
    if (!v) return NULL;
    if (gguf_open(&v->gguf, path) != 0 || mcpo_parse_vision_cfg(&v->gguf, &v->cfg) != 0) {
        gguf_close(&v->gguf);
        free(v);
        return NULL;
    }
    if (map_gguf_windows(e, &v->gguf, &v->wins) != 0) {
        gguf_close(&v->gguf);
        free(v);
        return NULL;
    }
    int ok = 0;
    ok |= slice_by_name(&v->gguf, &v->wins, "v.patch_embd.weight", &v->patch_w);
    ok |= slice_by_name(&v->gguf, &v->wins, "v.patch_embd.bias", &v->patch_b);
    ok |= slice_by_name(&v->gguf, &v->wins, "v.position_embd.weight", &v->pos_emb);
    ok |= slice_by_name(&v->gguf, &v->wins, "v.post_ln.weight", &v->post_lnw);
    ok |= slice_by_name(&v->gguf, &v->wins, "v.post_ln.bias", &v->post_lnb);
    ok |= slice_by_name(&v->gguf, &v->wins, "mm.input_norm.weight", &v->mm_nw);
    ok |= slice_by_name(&v->gguf, &v->wins, "mm.input_norm.bias", &v->mm_nb);
    ok |= slice_by_name(&v->gguf, &v->wins, "mm.up.weight", &v->mm_uw);
    ok |= slice_by_name(&v->gguf, &v->wins, "mm.up.bias", &v->mm_ub);
    ok |= slice_by_name(&v->gguf, &v->wins, "mm.down.weight", &v->mm_dw);
    ok |= slice_by_name(&v->gguf, &v->wins, "mm.down.bias", &v->mm_db);

    v->layers = (mcpo_gpu_vit_layer_t *)calloc(v->cfg.n_layers, sizeof(mcpo_gpu_vit_layer_t));
    for (uint32_t l = 0; l < v->cfg.n_layers; l++) {
        mcpo_gpu_vit_layer_t *ly = &v->layers[l];
        char nm[96];
        snprintf(nm, sizeof(nm), "v.blk.%u.ln1.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->ln1w);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln1.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->ln1b);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_q.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->qw);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_q.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->qb);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_k.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->kw);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_k.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->kb);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_v.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->vw);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_v.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->vb);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_out.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->ow);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_out.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->ob);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln2.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->ln2w);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln2.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &ly->ln2b);
        mcpo_slice_t fdw, fdb, fuw, fub;
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_down.weight", l); ok |= slice_by_name(&v->gguf, &v->wins, nm, &fdw);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_down.bias", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &fdb);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_up.weight", l);   ok |= slice_by_name(&v->gguf, &v->wins, nm, &fuw);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_up.bias", l);     ok |= slice_by_name(&v->gguf, &v->wins, nm, &fub);
        if (fdw.cols == v->cfg.n_embd) {
            ly->fc1w = fdw; ly->fc1b = fdb; ly->fc2w = fuw; ly->fc2b = fub;
        } else {
            ly->fc1w = fuw; ly->fc1b = fub; ly->fc2w = fdw; ly->fc2b = fdb;
        }
    }
    if (gguf_find_tensor(&v->gguf, "v.vit_merger.ln1.weight")) {
        v->has_merger = 1;
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ln1.weight", &v->m_ln1w);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ln1.bias", &v->m_ln1b);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_q.weight", &v->m_qw);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_q.bias", &v->m_qb);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_k.weight", &v->m_kw);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_k.bias", &v->m_kb);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_v.weight", &v->m_vw);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_v.bias", &v->m_vb);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_out.weight", &v->m_ow);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.attn_out.bias", &v->m_ob);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ds_ln.weight", &v->m_dlnw);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ds_ln.bias", &v->m_dlnb);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ds_ffn_up.weight", &v->m_f1w);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ds_ffn_up.bias", &v->m_f1b);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ds_ffn_down.weight", &v->m_f2w);
        ok |= slice_by_name(&v->gguf, &v->wins, "v.vit_merger.ds_ffn_down.bias", &v->m_f2b);
    }
    if (ok != 0) {
        free(v->layers);
        gguf_close(&v->gguf);
        free(v);
        return NULL;
    }
    return v;
}

static mcpo_gpu_audio_t *load_gpu_audio(mcpo_metal_engine_t *e, const char *path)
{
    mcpo_gpu_audio_t *a = (mcpo_gpu_audio_t *)calloc(1, sizeof(*a));
    if (!a) return NULL;
    if (gguf_open(&a->gguf, path) != 0 || mcpo_parse_audio_cfg(&a->gguf, &a->cfg) != 0) {
        gguf_close(&a->gguf);
        free(a);
        return NULL;
    }
    if (map_gguf_windows(e, &a->gguf, &a->wins) != 0) {
        gguf_close(&a->gguf);
        free(a);
        return NULL;
    }
    int ok = 0;
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.conv1.weight", &a->c1w);
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.conv1.bias", &a->c1b);
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.conv2.weight", &a->c2w);
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.conv2.bias", &a->c2b);
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.positional_embedding", &a->pos_emb);
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.ln_post.weight", &a->post_lnw);
    ok |= slice_by_name(&a->gguf, &a->wins, "encoder.ln_post.bias", &a->post_lnb);
    ok |= slice_by_name(&a->gguf, &a->wins, "audio_projector.linear1.weight", &a->p1w);
    ok |= slice_by_name(&a->gguf, &a->wins, "audio_projector.linear1.bias", &a->p1b);
    ok |= slice_by_name(&a->gguf, &a->wins, "audio_projector.linear2.weight", &a->p2w);
    ok |= slice_by_name(&a->gguf, &a->wins, "audio_projector.linear2.bias", &a->p2b);

    a->layers = (mcpo_gpu_aud_layer_t *)calloc(a->cfg.n_layers, sizeof(mcpo_gpu_aud_layer_t));
    for (uint32_t l = 0; l < a->cfg.n_layers; l++) {
        mcpo_gpu_aud_layer_t *ly = &a->layers[l];
        char nm[96];
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn_ln.weight", l); ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->ln1w);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn_ln.bias", l);   ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->ln1b);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.query.weight", l); ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->qw);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.query.bias", l);   ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->qb);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.key.weight", l);   ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->kw);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.value.weight", l); ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->vw);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.value.bias", l);   ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->vb);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.out.weight", l);   ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->ow);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.out.bias", l);     ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->ob);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp_ln.weight", l); ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->ln2w);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp_ln.bias", l);   ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->ln2b);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.0.weight", l);  ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->m0w);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.0.bias", l);    ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->m0b);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.2.weight", l);  ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->m2w);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.2.bias", l);    ok |= slice_by_name(&a->gguf, &a->wins, nm, &ly->m2b);
    }
    if (ok != 0) {
        free(a->layers);
        gguf_close(&a->gguf);
        free(a);
        return NULL;
    }
    return a;
}

mcpo_metal_engine_t *mcpo_metal_create(const char *gguf_path, const mcpo_opts_t *opts)
{
    double t0 = mcpo_now_sec();
    mcpo_metal_engine_t *e = (mcpo_metal_engine_t *)calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->owned_bufs = [NSMutableArray new];
    e->weight_mode = opts ? opts->weight_mode : MCPO_W_NATIVE;
    e->max_ctx = (opts && opts->max_ctx > 0) ? opts->max_ctx : 4096u;
    e->max_batch = (opts && opts->max_batch > 0) ? opts->max_batch : 8u;
    mcpo_metal4_mode_t m4mode = opts ? opts->metal4_mode : MCPO_M4_AUTO;
    const char *sdir = opts ? opts->shader_dir : NULL;

    e->dev = MTLCreateSystemDefaultDevice();
    if (!e->dev) { free(e); return NULL; }
    snprintf(e->dev_name, sizeof(e->dev_name), "%s", [[e->dev name] UTF8String]);
    e->queue = [e->dev newCommandQueue];
    if (!e->queue) { mcpo_metal_destroy(e); return NULL; }

    MTLLanguageVersion m3_ver = (MTLLanguageVersion)0;
    if (@available(macOS 15.0, *)) {
        m3_ver = MTLLanguageVersion3_2;
    }
    const MTLLanguageVersion m4_ver = (MTLLanguageVersion)(4u << 16);
    __block id<MTLLibrary> lib3 = nil;
    __block id<MTLLibrary> lib4_cand = nil;

    if (m4mode != MCPO_M4_OFF) {
        dispatch_group_t grp = dispatch_group_create();
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_group_async(grp, q, ^{
            @autoreleasepool {
                lib3 = load_metal_lib(e->dev, sdir, "minicpmo", m3_ver, 0, 1);
            }
        });
        dispatch_group_async(grp, q, ^{
            @autoreleasepool {
                lib4_cand = load_metal_lib(e->dev, sdir, "minicpmo_metal4", m4_ver, 1,
                                           m4mode == MCPO_M4_ON);
            }
        });
        dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    } else {
        lib3 = load_metal_lib(e->dev, sdir, "minicpmo", m3_ver, 0, 1);
    }

    e->lib = lib3;
    if (!e->lib) {
        fprintf(stderr, "minicpmo: cannot load minicpmo.metal\n");
        mcpo_metal_destroy(e);
        return NULL;
    }

    if (lib4_cand) {
        if (probe_metal4_kernel(e->dev, e->queue, lib4_cand, @"mcpo_m4_layout_probe")) {
            e->m4lib = lib4_cand;
        } else if (m4mode == MCPO_M4_ON) {
            fprintf(stderr, "minicpmo: metal4 layout probe mismatch\n");
        }
    }
    e->metal4_active = (e->m4lib != nil);
    if (m4mode == MCPO_M4_ON && !e->metal4_active) {
        mcpo_metal_destroy(e);
        return NULL;
    }

    int need_omni = (opts && ((opts->vision_path && opts->vision_path[0]) ||
                              (opts->audio_path && opts->audio_path[0])));
    int need_q4a = (e->weight_mode == MCPO_W_Q4A);
    int m4 = e->metal4_active;
    int need_i8 = 0;
    if (m4 && need_q4a) {
        need_i8 = probe_metal4_kernel(e->dev, e->queue, e->m4lib, @"mcpo_m4_layout_probe_i8");
    }

    mcpo_pso_spec_t specs[220];
    int n_specs = 0;
    #define ADD_PSO(SLOT, LIB, NAME) do { \
        specs[n_specs].slot = &(SLOT); \
        specs[n_specs].lib = (LIB); \
        specs[n_specs].name = (NAME); \
        specs[n_specs].has_epi = 0; \
        specs[n_specs].epi = 0u; \
        n_specs++; \
    } while (0)
    #define ADD_PSO_EPI(SLOT, LIB, NAME, EPI) do { \
        specs[n_specs].slot = &(SLOT); \
        specs[n_specs].lib = (LIB); \
        specs[n_specs].name = (NAME); \
        specs[n_specs].has_epi = 1; \
        specs[n_specs].epi = (EPI); \
        n_specs++; \
    } while (0)

    ADD_PSO(e->p_embed, e->lib, "mcpo_embed_lookup");
    ADD_PSO(e->p_rmsnorm, e->lib, "mcpo_rmsnorm");
    ADD_PSO(e->p_add, e->lib, "mcpo_add_f32");
    static const char *const q4a_nt_names[4] = {
        "mcpo_gemv_q4a_nt1", "mcpo_gemv_q4a_nt2", "mcpo_gemv_q4a_nt4", "mcpo_gemv_q4a_nt8"
    };
    static const char *const q6k_nt_names[4] = {
        "mcpo_gemv_q6_k_nt1", "mcpo_gemv_q6_k_nt2", "mcpo_gemv_q6_k_nt4", "mcpo_gemv_q6_k_nt8"
    };
    static const char *const q4k_nt_names[4] = {
        "mcpo_gemv_q4_k_nt1", "mcpo_gemv_q4_k_nt2", "mcpo_gemv_q4_k_nt4", "mcpo_gemv_q4_k_nt8"
    };
    static const char *const q80_nt_names[4] = {
        "mcpo_gemv_q8_0_nt1", "mcpo_gemv_q8_0_nt2", "mcpo_gemv_q8_0_nt4", "mcpo_gemv_q8_0_nt8"
    };
    for (int i = 0; i < 4; i++) {
        if (need_q4a) ADD_PSO(e->p_gemv_q4a[i], e->lib, q4a_nt_names[i]);
        ADD_PSO(e->p_gemv_q6_k[i], e->lib, q6k_nt_names[i]);
        ADD_PSO(e->p_gemv_q4_k[i], e->lib, q4k_nt_names[i]);
        ADD_PSO(e->p_gemv_q8_0[i], e->lib, q80_nt_names[i]);
    }
    if (need_q4a) {
        ADD_PSO(e->p_gemv_q4a_nt1_rms, e->lib, "mcpo_gemv_q4a_nt1_rms");
        ADD_PSO(e->p_gemv_q4a_nt1_4r_sk4, e->lib, "mcpo_gemv_q4a_nt1_4r_sk4");
        ADD_PSO(e->p_gemv_q4a_nt1_2r_sk4, e->lib, "mcpo_gemv_q4a_nt1_2r_sk4");
        ADD_PSO(e->p_gdn_in_proj_q4a_nt1_rms, e->lib, "mcpo_gdn_in_proj_q4a_nt1_rms");
        ADD_PSO(e->p_gqa_qkv_q4a_nt1_rms, e->lib, "mcpo_gqa_qkv_q4a_nt1_rms");
        ADD_PSO(e->p_mm_q4a_nt8, e->lib, "mcpo_mm_q4a_nt8");
        ADD_PSO(e->p_mm_q4a_nt8_32r, e->lib, "mcpo_mm_q4a_nt8_32r");
        ADD_PSO(e->p_lm_arg_q4a_nt1, e->lib, "mcpo_lm_argmax_q4a_nt1");
        ADD_PSO(e->p_lm_arg_q4a_nt1_rms, e->lib, "mcpo_lm_argmax_q4a_nt1_rms");
        ADD_PSO(e->p_lm_arg_q4a, e->lib, "mcpo_lm_argmax_q4a_s1");
        ADD_PSO(e->p_lm_arg_q4a_mm, e->lib, "mcpo_mm_q4a_lm_argmax_s1");
        ADD_PSO(e->p_ssm_out_q4a_nt1, e->lib, "mcpo_ssm_out_q4a_nt1");
        ADD_PSO(e->p_ssm_out_q4a_nt1_4r_sk4, e->lib, "mcpo_ssm_out_q4a_nt1_4r_sk4");
        ADD_PSO(e->p_ssm_out_q4a_nt1_2r_sk4, e->lib, "mcpo_ssm_out_q4a_nt1_2r_sk4");
        ADD_PSO(e->p_moe_gu_q4a_m1_rt, e->lib, "mcpo_moe_gu_q4a_m1_rt");
        ADD_PSO(e->p_moe_gu_q4a_m1_rt_4r_sk4, e->lib, "mcpo_moe_gu_q4a_m1_rt_4r_sk4");
        ADD_PSO(e->p_moe_gu_q4a, e->lib, "mcpo_moe_gu_q4a");
        ADD_PSO(e->p_moe_dn_q4a, e->lib, "mcpo_moe_dn_add_q4a");
        ADD_PSO(e->p_moe_dn_q4a_e3, e->lib, "mcpo_moe_dn_add_q4a_e3");
        ADD_PSO(e->p_moe_gu_dedup_q4a, e->lib, "mcpo_moe_gu_dedup_q4a");
        ADD_PSO(e->p_moe_dn_dedup_q4a, e->lib, "mcpo_moe_dn_dedup_q4a");
        ADD_PSO(e->p_mm_moe_gu_dedup_q4a, e->lib, "mcpo_mm_moe_gu_dedup_q4a");
        ADD_PSO(e->p_mm_moe_dn_dedup_q4a, e->lib, "mcpo_mm_moe_dn_dedup_q4a");
    }
    ADD_PSO(e->p_gdn_in_proj_q4k_nt1_rms, e->lib, "mcpo_gdn_in_proj_q4k_nt1_rms");
    ADD_PSO(e->p_gdn_in_proj_q6k_q4k_nt1_rms, e->lib, "mcpo_gdn_in_proj_q6k_q4k_nt1_rms");
    ADD_PSO(e->p_gqa_qkv_q4k_nt1_rms, e->lib, "mcpo_gqa_qkv_q4k_nt1_rms");
    ADD_PSO(e->p_gqa_qkv_q4k_q6k_nt1_rms, e->lib, "mcpo_gqa_qkv_q4k_q6k_nt1_rms");
    ADD_PSO(e->p_gemv_q6_k_nt1_rms, e->lib, "mcpo_gemv_q6_k_nt1_rms");
    ADD_PSO(e->p_gemv_q4_k_nt1_rms, e->lib, "mcpo_gemv_q4_k_nt1_rms");
    ADD_PSO(e->p_gemv_q8_0_nt1_rms, e->lib, "mcpo_gemv_q8_0_nt1_rms");
    ADD_PSO(e->p_gemv_q4_0, e->lib, "mcpo_gemv_q4_0");
    ADD_PSO(e->p_gemv_f16, e->lib, "mcpo_gemv_f16");
    ADD_PSO(e->p_gemv_bf16, e->lib, "mcpo_gemv_bf16");
    ADD_PSO(e->p_gemv_f32, e->lib, "mcpo_gemv_f32");
    ADD_PSO(e->p_lm_arg_q6_k_nt1, e->lib, "mcpo_lm_argmax_q6_k_nt1");
    ADD_PSO(e->p_lm_arg_q4_k_nt1, e->lib, "mcpo_lm_argmax_q4_k_nt1");
    ADD_PSO(e->p_lm_arg_q8_0_nt1, e->lib, "mcpo_lm_argmax_q8_0_nt1");
    ADD_PSO(e->p_lm_arg_q6_k_nt1_rms, e->lib, "mcpo_lm_argmax_q6_k_nt1_rms");
    ADD_PSO(e->p_lm_arg_q4_k_nt1_rms, e->lib, "mcpo_lm_argmax_q4_k_nt1_rms");
    ADD_PSO(e->p_lm_arg_q8_0_nt1_rms, e->lib, "mcpo_lm_argmax_q8_0_nt1_rms");
    ADD_PSO(e->p_lm_arg_q6_k, e->lib, "mcpo_lm_argmax_q6_k_s1");
    ADD_PSO(e->p_lm_arg_q4_k, e->lib, "mcpo_lm_argmax_q4_k_s1");
    ADD_PSO(e->p_lm_arg_q8_0, e->lib, "mcpo_lm_argmax_q8_0_s1");
    ADD_PSO(e->p_gdn_ba_proj, e->lib, "mcpo_gdn_ba_proj");
    ADD_PSO(e->p_gdn_ba_proj_rms, e->lib, "mcpo_gdn_ba_proj_rms");
    ADD_PSO(e->p_gdn_ba_act, e->lib, "mcpo_gdn_ba_act");
    ADD_PSO(e->p_gdn_conv_step, e->lib, "mcpo_gdn_conv_l2_step");
    ADD_PSO(e->p_gdn_conv_step128, e->lib, "mcpo_gdn_conv_l2_step128");
    ADD_PSO(e->p_gdn_conv_pf_par, e->lib, "mcpo_gdn_conv_l2_pf_par");
    ADD_PSO(e->p_gdn_conv_pf128, e->lib, "mcpo_gdn_conv_l2_pf128");
    ADD_PSO(e->p_gdn_conv_commit, e->lib, "mcpo_gdn_conv_commit");
    ADD_PSO(e->p_gdn_conv_pf, e->lib, "mcpo_gdn_conv_l2_prefill");
    ADD_PSO(e->p_gdn_rec_dec128, e->lib, "mcpo_gdn_rec_dec128");
    ADD_PSO(e->p_gdn_rec_dec128_fused, e->lib, "mcpo_gdn_rec_dec128_fused");
    ADD_PSO(e->p_gdn_conv_rec_dec128_fused, e->lib, "mcpo_gdn_conv_rec_dec128_fused");
    ADD_PSO(e->p_ssm_out_q4_k_nt1, e->lib, "mcpo_ssm_out_q4_k_nt1");
    ADD_PSO(e->p_ssm_out_q6_k_nt1, e->lib, "mcpo_ssm_out_q6_k_nt1");
    ADD_PSO(e->p_gdn_rec_pf128, e->lib, "mcpo_gdn_rec_pf128");
    if (m4) ADD_PSO(e->p_gdn_rec_pf128_8r, e->lib, "mcpo_gdn_rec_pf128_8r");
    ADD_PSO(e->p_gdn_rec, e->lib, "mcpo_gdn_recurrence");
    ADD_PSO(e->p_gdn_conv_verify, e->lib, "mcpo_gdn_conv_l2_verify");
    ADD_PSO(e->p_gdn_rec_verify128, e->lib, "mcpo_gdn_rec_verify128");
    ADD_PSO(e->p_gdn_rec_verify, e->lib, "mcpo_gdn_rec_verify");
    ADD_PSO(e->p_gdn_commit_conv, e->lib, "mcpo_gdn_commit_conv_one");
    ADD_PSO(e->p_gdn_commit_ssm128, e->lib, "mcpo_gdn_commit_ssm_one128");
    ADD_PSO(e->p_gdn_commit_ssm, e->lib, "mcpo_gdn_commit_ssm_one");
    ADD_PSO(e->p_gdn_norm, e->lib, "mcpo_gdn_norm_gated");
    ADD_PSO(e->p_qk_rope_kv, e->lib, "mcpo_qk_norm_rope_kv");
    ADD_PSO(e->p_gqa_splitk, e->lib, "mcpo_gqa_decode_splitk");
    ADD_PSO(e->p_gqa_combine, e->lib, "mcpo_gqa_combine_gate");
    ADD_PSO(e->p_gqa_1split, e->lib, "mcpo_gqa_decode_1split_gate");
    ADD_PSO(e->p_gqa_1s_256_8sg, e->lib, "mcpo_gqa_1s_256_8sg");
    ADD_PSO(e->p_gqa_1s_256_16sg, e->lib, "mcpo_gqa_1s_256_16sg");
    ADD_PSO(e->p_gqa_qk_1s_256_8sg, e->lib, "mcpo_gqa_qk_1s_256_8sg");
    ADD_PSO(e->p_gqa_qk_1s_256_16sg, e->lib, "mcpo_gqa_qk_1s_256_16sg");
    ADD_PSO(e->p_gqa_pf, e->lib, "mcpo_gqa_prefill_gate");
    if (!m4) ADD_PSO(e->p_pf_gqa_8h, e->lib, "mcpo_pf_gqa_8h_m3");
    ADD_PSO(e->p_router_fused_m1, e->lib, "mcpo_router_gemv_f16_m1");
    ADD_PSO(e->p_router_fused_m1_rms, e->lib, "mcpo_router_gemv_f16_m1_rms");
    ADD_PSO(e->p_router_fused_m1_rms_sk4, e->lib, "mcpo_router_gemv_f16_m1_rms_sk4");
    ADD_PSO(e->p_router_gemv_f16, e->lib, "mcpo_router_gemv_f16");
    ADD_PSO(e->p_router_topk, e->lib, "mcpo_router_topk");
    ADD_PSO(e->p_moe_gu_q4_k_m1_rt, e->lib, "mcpo_moe_gu_q4_k_m1_rt");
    ADD_PSO(e->p_moe_gu_q8_0_m1_rt, e->lib, "mcpo_moe_gu_q8_0_m1_rt");
    ADD_PSO(e->p_moe_gu_q4_k, e->lib, "mcpo_moe_gu_q4_k");
    ADD_PSO(e->p_moe_gu_q8_0, e->lib, "mcpo_moe_gu_q8_0");
    ADD_PSO(e->p_moe_gu_f16, e->lib, "mcpo_moe_gu_f16");
    ADD_PSO(e->p_moe_gu_bf16, e->lib, "mcpo_moe_gu_bf16");
    ADD_PSO(e->p_moe_gu_f32, e->lib, "mcpo_moe_gu_f32");
    ADD_PSO(e->p_moe_dn_q6_k, e->lib, "mcpo_moe_dn_add_q6_k");
    ADD_PSO(e->p_moe_dn_q6_k_e3, e->lib, "mcpo_moe_dn_add_q6_k_e3");
    ADD_PSO(e->p_moe_dn_q4_k, e->lib, "mcpo_moe_dn_add_q4_k");
    ADD_PSO(e->p_moe_dn_q4_k_e3, e->lib, "mcpo_moe_dn_add_q4_k_e3");
    ADD_PSO(e->p_moe_dn_q8_0, e->lib, "mcpo_moe_dn_add_q8_0");
    ADD_PSO(e->p_moe_dn_f16, e->lib, "mcpo_moe_dn_add_f16");
    ADD_PSO(e->p_moe_dn_bf16, e->lib, "mcpo_moe_dn_add_bf16");
    ADD_PSO(e->p_moe_dn_f32, e->lib, "mcpo_moe_dn_add_f32");
    ADD_PSO(e->p_moe_dedup_small, e->lib, "mcpo_moe_dedup_small");
    ADD_PSO(e->p_moe_gu_dedup_q4_k, e->lib, "mcpo_moe_gu_dedup_q4_k");
    ADD_PSO(e->p_moe_dn_dedup_q6_k, e->lib, "mcpo_moe_dn_dedup_q6_k");
    ADD_PSO(e->p_moe_gu_dedup_q8_0, e->lib, "mcpo_moe_gu_dedup_q8_0");
    ADD_PSO(e->p_moe_dn_dedup_q8_0, e->lib, "mcpo_moe_dn_dedup_q8_0");
    ADD_PSO(e->p_argmax1, e->lib, "mcpo_argmax_stage1");
    ADD_PSO(e->p_argmax2, e->lib, "mcpo_argmax_stage2");
    ADD_PSO(e->p_moe_bucket_tiles, e->lib, "mcpo_moe_bucket_tiles");
    ADD_PSO(e->p_swiglu_pair, e->lib, "mcpo_swiglu_pair");
    ADD_PSO(e->p_moe_reduce_add, e->lib, "mcpo_moe_reduce_add");

    if (!m4) {
        uint32_t epi_cnt = need_omni ? 4u : 1u;
        for (uint32_t i = 0; i < epi_cnt; i++) {
            ADD_PSO_EPI(e->p_gemm_f16_m3[i], e->lib, "mcpo_gemm_f16_m3", i);
            ADD_PSO_EPI(e->p_gemm_f16_m3_32[i], e->lib, "mcpo_gemm_f16_m3_32", i);
        }
        if (need_q4a) {
            ADD_PSO(e->p_gemm_q4a_m3, e->lib, "mcpo_gemm_q4a_m3");
            ADD_PSO(e->p_pf_moe_gu_q4a, e->lib, "mcpo_pf_moe_gu_q4a");
            ADD_PSO(e->p_pf_moe_dn_q4a, e->lib, "mcpo_pf_moe_dn_q4a");
        }
        ADD_PSO(e->p_gemm_q8_0_m3, e->lib, "mcpo_gemm_q8_0_m3");
        ADD_PSO(e->p_gemm_q4_k_m3, e->lib, "mcpo_gemm_q4_k_m3");
        ADD_PSO(e->p_gemm_q6_k_m3, e->lib, "mcpo_gemm_q6_k_m3");
        ADD_PSO(e->p_pf_moe_gu_q4_k, e->lib, "mcpo_pf_moe_gu_q4_k");
        ADD_PSO(e->p_pf_moe_gu_q8_0, e->lib, "mcpo_pf_moe_gu_q8_0");
        ADD_PSO(e->p_pf_moe_dn_q6_k, e->lib, "mcpo_pf_moe_dn_q6_k");
        ADD_PSO(e->p_pf_moe_dn_q4_k, e->lib, "mcpo_pf_moe_dn_q4_k");
        ADD_PSO(e->p_pf_moe_dn_q8_0, e->lib, "mcpo_pf_moe_dn_q8_0");
    }

    if (need_omni) {
        ADD_PSO(e->p_layernorm, e->lib, "mcpo_layernorm_f32");
        if (!m4) ADD_PSO(e->p_sdpa_bidir_tc, e->lib, "mcpo_sdpa_bidir_tc");
        ADD_PSO(e->p_sdpa_bidir, e->lib, "mcpo_sdpa_bidir");
        ADD_PSO(e->p_vis_win2x2, e->lib, "mcpo_vision_win2x2_attn");
        ADD_PSO(e->p_vis_merge2x2, e->lib, "mcpo_vision_merge2x2");
        ADD_PSO(e->p_vis_add_pos, e->lib, "mcpo_vision_add_pos");
        ADD_PSO(e->p_aud_im2col, e->lib, "mcpo_audio_im2col");
        ADD_PSO(e->p_aud_add_pos, e->lib, "mcpo_audio_add_pos");
        ADD_PSO(e->p_aud_avgpool, e->lib, "mcpo_audio_avgpool");
    }

    if (m4) {
        uint32_t epi_cnt = need_omni ? 4u : 1u;
        for (uint32_t i = 0; i < epi_cnt; i++) {
            ADD_PSO_EPI(e->p_m4_gemm_f16[i], e->m4lib, "mcpo_m4_gemm_f16", i);
            ADD_PSO_EPI(e->p_m4_gemm_f16_128x64[i], e->m4lib, "mcpo_m4_gemm_f16_128x64", i);
            ADD_PSO_EPI(e->p_m4_gemm_f16_64x64[i], e->m4lib, "mcpo_m4_gemm_f16_64x64", i);
        }
        if (need_q4a) {
            ADD_PSO(e->p_m4_gemm_q4a, e->m4lib, "mcpo_m4_gemm_q4a");
            ADD_PSO(e->p_m4_gemm_q4a_sk, e->m4lib, "mcpo_m4_gemm_q4a_sk");
            ADD_PSO(e->p_m4_pf_moe_gu_q4a, e->m4lib, "mcpo_m4_pf_moe_gu_q4a");
            ADD_PSO(e->p_m4_pf_moe_dn_q4a, e->m4lib, "mcpo_m4_pf_moe_dn_q4a");
            ADD_PSO(e->p_m4_pf_shexp_gu_q4a, e->m4lib, "mcpo_m4_pf_shexp_gu_q4a");
            ADD_PSO(e->p_m4_pf_shexp_dn_q4a, e->m4lib, "mcpo_m4_pf_shexp_dn_q4a");
            ADD_PSO(e->p_m4_moe_gu_dedup_q4a, e->m4lib, "mcpo_m4_moe_gu_dedup_q4a");
            ADD_PSO(e->p_m4_moe_dn_dedup_q4a, e->m4lib, "mcpo_m4_moe_dn_dedup_q4a");
            ADD_PSO(e->p_m4_lm_argmax_q4a, e->m4lib, "mcpo_m4_lm_argmax_q4a");
        }
        ADD_PSO(e->p_m4_gemm_q8_0, e->m4lib, "mcpo_m4_gemm_q8_0");
        ADD_PSO(e->p_m4_gemm_q4_k, e->m4lib, "mcpo_m4_gemm_q4_k");
        ADD_PSO(e->p_m4_gemm_q6_k, e->m4lib, "mcpo_m4_gemm_q6_k");
        ADD_PSO(e->p_m4_pf_moe_gu_q4_k, e->m4lib, "mcpo_m4_pf_moe_gu_q4_k");
        ADD_PSO(e->p_m4_pf_moe_dn_q6_k, e->m4lib, "mcpo_m4_pf_moe_dn_q6_k");
        ADD_PSO(e->p_m4_pf_moe_dn_q4_k, e->m4lib, "mcpo_m4_pf_moe_dn_q4_k");
        ADD_PSO(e->p_m4_pf_moe_gu_q8_0, e->m4lib, "mcpo_m4_pf_moe_gu_q8_0");
        ADD_PSO(e->p_m4_pf_moe_dn_q8_0, e->m4lib, "mcpo_m4_pf_moe_dn_q8_0");
        ADD_PSO(e->p_m4_pf_shexp_gu_q4_k, e->m4lib, "mcpo_m4_pf_shexp_gu_q4_k");
        ADD_PSO(e->p_m4_pf_shexp_gu_q8_0, e->m4lib, "mcpo_m4_pf_shexp_gu_q8_0");
        ADD_PSO(e->p_m4_pf_shexp_dn_q6_k, e->m4lib, "mcpo_m4_pf_shexp_dn_q6_k");
        ADD_PSO(e->p_m4_pf_shexp_dn_q4_k, e->m4lib, "mcpo_m4_pf_shexp_dn_q4_k");
        ADD_PSO(e->p_m4_pf_shexp_dn_q8_0, e->m4lib, "mcpo_m4_pf_shexp_dn_q8_0");
        ADD_PSO(e->p_m4_pf_gqa_8h, e->m4lib, "mcpo_m4_pf_gqa_8h");
        if (need_omni) {
            ADD_PSO(e->p_m4_sdpa_bidir_2, e->m4lib, "mcpo_m4_sdpa_bidir_2");
            ADD_PSO(e->p_m4_sdpa_bidir_3, e->m4lib, "mcpo_m4_sdpa_bidir_3");
        }
        if (need_i8) {
            ADD_PSO(e->p_m4_i8_q64, e->m4lib, "mcpo_m4_i8_quantize64");
            ADD_PSO(e->p_m4_i8_gemm_q4a, e->m4lib, "mcpo_m4_i8_gemm_q4a");
            ADD_PSO(e->p_m4_i8_pf_shexp_gu_q4a, e->m4lib, "mcpo_m4_i8_pf_shexp_gu_q4a");
            ADD_PSO(e->p_m4_i8_pf_shexp_dn_q4a, e->m4lib, "mcpo_m4_i8_pf_shexp_dn_q4a");
            ADD_PSO(e->p_m4_i8_pf_moe_gu_q4a, e->m4lib, "mcpo_m4_i8_pf_moe_gu_q4a");
            ADD_PSO(e->p_m4_i8_pf_moe_dn_q4a, e->m4lib, "mcpo_m4_i8_pf_moe_dn_q4a");
        }
    }
    #undef ADD_PSO
    #undef ADD_PSO_EPI

    const mcpo_pso_spec_t *sp_arr = specs;
    dispatch_apply((size_t)n_specs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
        @autoreleasepool {
            const mcpo_pso_spec_t *sp = &sp_arr[idx];
            *(sp->slot) = make_pso_spec(
                e->dev, sp->lib, [NSString stringWithUTF8String:sp->name],
                sp->has_epi, sp->epi);
        }
    });
    if (need_i8) {
        e->metal4_i8_active = (e->p_m4_i8_q64 != nil && e->p_m4_i8_gemm_q4a != nil &&
                               e->p_m4_i8_pf_shexp_gu_q4a != nil && e->p_m4_i8_pf_shexp_dn_q4a != nil &&
                               e->p_m4_i8_pf_moe_gu_q4a != nil && e->p_m4_i8_pf_moe_dn_q4a != nil);
    }

    if (gguf_open(&e->gguf, gguf_path) != 0 || mcpo_parse_llm_cfg(&e->gguf, &e->cfg) != 0) {
        mcpo_metal_destroy(e);
        return NULL;
    }
    if (e->gguf.vocab_size > 0) ai_tokenizer_init(&e->tok, &e->gguf);
    if (e->weight_mode != MCPO_W_Q4A) {
        if (map_gguf_windows(e, &e->gguf, &e->llm_wins) != 0) {
            mcpo_metal_destroy(e);
            return NULL;
        }
    }

    int ok = 0;
    ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, "token_embd.weight", 1, 0, &e->tok_embd);
    ok |= slice_llm_by_name(e, &e->gguf, &e->llm_wins, "output_norm.weight", &e->output_norm);
    if (gguf_find_tensor(&e->gguf, "output.weight")) {
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, "output.weight", 1, 1, &e->output);
    } else {
        e->output = e->tok_embd;
    }

    uint32_t nl = e->cfg.n_layers;
    uint32_t qkv_dim = (2u * e->cfg.ssm_group_count + e->cfg.ssm_dt_rank) * e->cfg.ssm_state_size;
    uint32_t hist = e->cfg.ssm_conv_kernel - 1u;
    e->layers = (mcpo_gpu_layer_t *)calloc(nl, sizeof(mcpo_gpu_layer_t));

    for (uint32_t l = 0; l < nl; l++) {
        mcpo_gpu_layer_t *ly = &e->layers[l];
        ly->is_gdn = mcpo_llm_layer_is_gdn(&e->cfg, l);
        char nm[128];
        ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "attn_norm.weight", &ly->attn_norm);
        ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "post_attention_norm.weight", &ly->post_norm);
        ok |= build_router_f16(e, &e->gguf, l, &ly->router_f16);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", l);
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, e->cfg.n_experts, 1, &ly->ffn_gate_exps);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", l);
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, e->cfg.n_experts, 1, &ly->ffn_up_exps);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", l);
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, e->cfg.n_experts, 1, &ly->ffn_down_exps);

        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", l);
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->ffn_gate_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", l);
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->ffn_up_shexp);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", l);
        ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->ffn_down_shexp);

        if (ly->is_gdn) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->attn_qkv);
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->attn_gate);
            ok |= build_ba_f16(e, &e->gguf, l, &ly->ba_f16);
            ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "ssm_a", &ly->ssm_a);
            ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "ssm_dt.bias", &ly->ssm_dt);
            ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "ssm_conv1d.weight", &ly->ssm_conv1d);
            ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "ssm_norm.weight", &ly->ssm_norm);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->ssm_out);

            size_t csz = (size_t)e->max_batch * hist * qkv_dim * sizeof(float);
            size_t csz_alt = (size_t)hist * qkv_dim * sizeof(float);
            size_t ssz = (size_t)e->max_batch * e->cfg.ssm_dt_rank * e->cfg.ssm_state_size *
                         e->cfg.ssm_state_size * sizeof(uint16_t);
            ly->conv_state = alloc_buf(e, csz);
            ly->conv_state_alt = alloc_buf(e, csz_alt);
            ly->conv_parity = 0;
            ly->ssm_state = alloc_buf(e, ssz);
            ly->v_conv_win = alloc_buf(e, (size_t)(hist + MCPO_MAX_VERIFY) * qkv_dim * sizeof(float));
            ly->v_conv_out = alloc_buf(e, (size_t)MCPO_MAX_VERIFY * qkv_dim * sizeof(float));
            ly->v_bg = alloc_buf(e, (size_t)MCPO_MAX_VERIFY * 2u * e->cfg.ssm_dt_rank * sizeof(float));
        } else {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->attn_q);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->attn_k);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->attn_v);
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
            ok |= load_matrix_slice(e, &e->gguf, &e->llm_wins, nm, 1, 1, &ly->attn_o);
            ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "attn_q_norm.weight", &ly->attn_q_norm);
            ok |= slice_llm_layer(e, &e->gguf, &e->llm_wins, l, "attn_k_norm.weight", &ly->attn_k_norm);

            size_t kvsz = (size_t)e->max_batch * e->max_ctx * e->cfg.n_kv_heads * e->cfg.head_dim * sizeof(uint16_t);
            ly->k_cache = alloc_buf(e, kvsz);
            ly->v_cache = alloc_buf(e, kvsz);
        }
    }

    if (ok != 0) {
        mcpo_metal_destroy(e);
        return NULL;
    }

    int all_fused = 1;
    for (uint32_t l = 0; l < nl; l++) {
        const mcpo_gpu_layer_t *ly = &e->layers[l];
        if (ly->is_gdn) {
            int q4a_ok = ly->attn_qkv.is_q4a && ly->attn_gate.is_q4a && e->p_gdn_in_proj_q4a_nt1_rms != nil;
            int qk_ok = !ly->attn_qkv.is_q4a && !ly->attn_gate.is_q4a &&
                        (ly->attn_qkv.ggml_type == GGUF_TYPE_Q4_K || ly->attn_qkv.ggml_type == GGUF_TYPE_Q6_K) &&
                        ly->attn_gate.ggml_type == GGUF_TYPE_Q4_K &&
                        e->p_gdn_in_proj_q4k_nt1_rms != nil && e->p_gdn_in_proj_q6k_q4k_nt1_rms != nil;
            if (!q4a_ok && !qk_ok) all_fused = 0;
        } else {
            int q4a_ok = ly->attn_q.is_q4a && ly->attn_k.is_q4a && ly->attn_v.is_q4a && e->p_gqa_qkv_q4a_nt1_rms != nil;
            int qk_ok = !ly->attn_q.is_q4a && !ly->attn_k.is_q4a && !ly->attn_v.is_q4a &&
                        ly->attn_q.ggml_type == GGUF_TYPE_Q4_K && ly->attn_k.ggml_type == GGUF_TYPE_Q4_K &&
                        (ly->attn_v.ggml_type == GGUF_TYPE_Q4_K || ly->attn_v.ggml_type == GGUF_TYPE_Q6_K) &&
                        e->p_gqa_qkv_q4k_nt1_rms != nil && e->p_gqa_qkv_q4k_q6k_nt1_rms != nil;
            if (!q4a_ok && !qk_ok) all_fused = 0;
        }
    }
    e->can_serial_m1 = all_fused;

    uint32_t max_t = MCPO_PF_CHUNK > e->max_batch ? MCPO_PF_CHUNK : e->max_batch;
    uint32_t D = e->cfg.n_embd;
    uint32_t HV = e->cfg.ssm_dt_rank;
    uint32_t v_dim = HV * e->cfg.ssm_state_size;
    uint32_t full_q_dim = e->cfg.n_heads * e->cfg.head_dim * 2u;
    uint32_t kv_dim = e->cfg.n_kv_heads * e->cfg.head_dim;
    uint32_t topk = e->cfg.n_experts_used;

    e->b_tok_ids = alloc_buf(e, (size_t)max_t * sizeof(int32_t));
    e->b_x = alloc_buf(e, (size_t)max_t * D * sizeof(float));
    e->b_xn = alloc_buf(e, (size_t)max_t * D * sizeof(float));
    e->b_qkv = alloc_buf(e, (size_t)max_t * qkv_dim * sizeof(float));
    e->b_conv = alloc_buf(e, (size_t)max_t * qkv_dim * sizeof(float));
    e->b_z = alloc_buf(e, (size_t)max_t * v_dim * sizeof(float));
    e->b_alpha = alloc_buf(e, (size_t)max_t * HV * sizeof(float));
    e->b_beta = alloc_buf(e, (size_t)max_t * HV * sizeof(float));
    e->b_bg = alloc_buf(e, (size_t)max_t * 2u * HV * sizeof(float));
    e->b_gdn_raw = alloc_buf(e, (size_t)max_t * v_dim * sizeof(float));
    e->b_gdn_rms = alloc_buf(e, (size_t)max_t * HV * 32u * sizeof(float));
    e->b_gdn_out = alloc_buf(e, (size_t)max_t * v_dim * sizeof(float));
    e->b_qfull = alloc_buf(e, (size_t)max_t * full_q_dim * sizeof(float));
    e->b_qrot = alloc_buf(e, (size_t)max_t * e->cfg.n_heads * e->cfg.head_dim * sizeof(float));
    e->b_kcur = alloc_buf(e, (size_t)max_t * kv_dim * sizeof(float));
    e->b_vcur = alloc_buf(e, (size_t)max_t * kv_dim * sizeof(float));
    e->b_attn_out = alloc_buf(e, (size_t)max_t * e->cfg.n_heads * e->cfg.head_dim * sizeof(float));
    e->b_gqa_part_out = alloc_buf(e, (size_t)e->max_batch * e->cfg.n_heads * MCPO_GQA_MAX_SPLITS * e->cfg.head_dim * sizeof(float));
    e->b_gqa_part_ml = alloc_buf(e, (size_t)e->max_batch * e->cfg.n_heads * MCPO_GQA_MAX_SPLITS * 2u * sizeof(float));
    e->b_rlogits = alloc_buf(e, (size_t)max_t * (e->cfg.n_experts + 1u) * sizeof(float));
    e->b_router_done = alloc_buf(e, (size_t)e->cfg.n_layers * sizeof(uint32_t));
    memset([e->b_router_done contents], 0, [e->b_router_done length]);
    e->b_top_ids = alloc_buf(e, (size_t)max_t * topk * sizeof(int32_t));
    e->b_top_w = alloc_buf(e, (size_t)max_t * (topk + 1u) * sizeof(float));
    e->b_moe_act = alloc_buf(e, (size_t)max_t * (topk + 1u) * e->cfg.n_ff_exp * sizeof(float));
    e->b_slot_out = alloc_buf(e, (size_t)max_t * (topk + 1u) * D * sizeof(float));
    e->b_shexp_g = alloc_buf(e, (size_t)max_t * e->cfg.n_ff_shexp * sizeof(float));
    e->b_shexp_u = alloc_buf(e, (size_t)max_t * e->cfg.n_ff_shexp * sizeof(float));
    e->b_shexp_out = alloc_buf(e, (size_t)max_t * D * sizeof(float));
    e->b_bucket_tok = alloc_buf(e, (size_t)max_t * topk * sizeof(uint32_t));
    e->b_bucket_slot = alloc_buf(e, (size_t)max_t * topk * sizeof(uint32_t));
    e->b_work_tiles = alloc_buf(e, (size_t)MCPO_MAX_WORK_TILES * 4u * sizeof(uint32_t));
    e->b_ind_gu = alloc_buf(e, 4u * sizeof(uint32_t));
    e->b_ind_dn = alloc_buf(e, 4u * sizeof(uint32_t));
    e->b_n_uniq = alloc_buf(e, 4u * sizeof(uint32_t));
    e->b_u_exp = alloc_buf(e, (size_t)(e->cfg.n_experts + 2u) * sizeof(int32_t));
    e->b_u_mask = alloc_buf(e, (size_t)(e->cfg.n_experts + 2u) * sizeof(uint32_t));
    e->b_u_slot = alloc_buf(e, (size_t)(e->cfg.n_experts + 2u) * 8u * sizeof(uint32_t));
    uint32_t max_out = e->max_batch > MCPO_MAX_VERIFY ? e->max_batch : MCPO_MAX_VERIFY;
    e->b_logits = alloc_buf(e, (size_t)max_out * e->cfg.vocab_size * sizeof(float));
    e->b_arg_vals = alloc_buf(e, (size_t)max_out * MCPO_ARGMAX_PARTS * sizeof(float));
    e->b_arg_idxs = alloc_buf(e, (size_t)max_out * MCPO_ARGMAX_PARTS * sizeof(int32_t));
    e->b_arg_out = alloc_buf(e, (size_t)max_out * sizeof(int32_t));
    e->b_tok_ring = alloc_buf(e, 4u * 256u);
    if (e->metal4_i8_active) {
        size_t i8_max = (size_t)max_t * D;
        size_t s_v = (size_t)max_t * v_dim;
        size_t s_ao = (size_t)max_t * e->cfg.n_heads * e->cfg.head_dim;
        size_t s_ma = (size_t)max_t * (topk + 1u) * e->cfg.n_ff_exp;
        if (s_v > i8_max) i8_max = s_v;
        if (s_ao > i8_max) i8_max = s_ao;
        if (s_ma > i8_max) i8_max = s_ma;
        e->b_i8_codes = alloc_buf(e, i8_max);
        e->b_i8_scales = alloc_buf(e, ((i8_max + 63u) / 64u) * 2u * sizeof(float));
    }

    if (opts && opts->vision_path && opts->vision_path[0]) {
        e->vision = load_gpu_vision(e, opts->vision_path);
    }
    if (opts && opts->audio_path && opts->audio_path[0]) {
        e->audio = load_gpu_audio(e, opts->audio_path);
    }

    rset_init_once(e);
    mcpo_metal_reset(e);
    e->load_sec = mcpo_now_sec() - t0;
    return e;
}

static void clear_wins(mcpo_mmap_wins_t *w)
{
    if (!w) return;
    for (int i = 0; i < MCPO_MAX_WINDOWS; i++) {
        w->win_buf[i] = nil;
    }
    w->n_windows = 0;
}

static void clear_layer_refs(mcpo_gpu_layer_t *ly)
{
    ly->attn_norm.buf = nil; ly->post_norm.buf = nil;
    ly->attn_qkv.buf = nil; ly->attn_gate.buf = nil; ly->ba_f16.buf = nil;
    ly->ssm_a.buf = nil; ly->ssm_dt.buf = nil; ly->ssm_conv1d.buf = nil;
    ly->ssm_norm.buf = nil; ly->ssm_out.buf = nil;
    ly->attn_q.buf = nil; ly->attn_k.buf = nil; ly->attn_v.buf = nil; ly->attn_o.buf = nil;
    ly->attn_q_norm.buf = nil; ly->attn_k_norm.buf = nil;
    ly->router_f16.buf = nil;
    ly->ffn_gate_exps.buf = nil; ly->ffn_up_exps.buf = nil; ly->ffn_down_exps.buf = nil;
    ly->ffn_gate_shexp.buf = nil; ly->ffn_up_shexp.buf = nil; ly->ffn_down_shexp.buf = nil;
    ly->conv_state = nil; ly->conv_state_alt = nil; ly->ssm_state = nil;
    ly->v_conv_win = nil; ly->v_conv_out = nil; ly->v_bg = nil;
    ly->k_cache = nil; ly->v_cache = nil;
}

static void clear_vision_refs(mcpo_gpu_vision_t *v)
{
    if (!v) return;
    if (v->layers) {
        for (uint32_t i = 0; i < v->cfg.n_layers; i++) {
            mcpo_gpu_vit_layer_t *ly = &v->layers[i];
            ly->ln1w.buf = nil; ly->ln1b.buf = nil;
            ly->qw.buf = nil; ly->qb.buf = nil; ly->kw.buf = nil; ly->kb.buf = nil;
            ly->vw.buf = nil; ly->vb.buf = nil; ly->ow.buf = nil; ly->ob.buf = nil;
            ly->ln2w.buf = nil; ly->ln2b.buf = nil;
            ly->fc1w.buf = nil; ly->fc1b.buf = nil; ly->fc2w.buf = nil; ly->fc2b.buf = nil;
        }
    }
    v->patch_w.buf = nil; v->patch_b.buf = nil; v->pos_emb.buf = nil;
    v->m_ln1w.buf = nil; v->m_ln1b.buf = nil;
    v->m_qw.buf = nil; v->m_qb.buf = nil; v->m_kw.buf = nil; v->m_kb.buf = nil;
    v->m_vw.buf = nil; v->m_vb.buf = nil; v->m_ow.buf = nil; v->m_ob.buf = nil;
    v->m_dlnw.buf = nil; v->m_dlnb.buf = nil;
    v->m_f1w.buf = nil; v->m_f1b.buf = nil; v->m_f2w.buf = nil; v->m_f2b.buf = nil;
    v->post_lnw.buf = nil; v->post_lnb.buf = nil;
    v->mm_nw.buf = nil; v->mm_nb.buf = nil;
    v->mm_uw.buf = nil; v->mm_ub.buf = nil; v->mm_dw.buf = nil; v->mm_db.buf = nil;
    v->b_patches = nil; v->b_hidden = nil; v->b_normed = nil;
    v->b_q = nil; v->b_k = nil; v->b_v = nil; v->b_ao = nil;
    v->b_mlp = nil; v->b_m4 = nil; v->b_m4n = nil; v->b_mres = nil; v->b_out = nil;
    clear_wins(&v->wins);
}

static void clear_audio_refs(mcpo_gpu_audio_t *a)
{
    if (!a) return;
    if (a->layers) {
        for (uint32_t i = 0; i < a->cfg.n_layers; i++) {
            mcpo_gpu_aud_layer_t *ly = &a->layers[i];
            ly->ln1w.buf = nil; ly->ln1b.buf = nil;
            ly->qw.buf = nil; ly->qb.buf = nil; ly->kw.buf = nil;
            ly->vw.buf = nil; ly->vb.buf = nil; ly->ow.buf = nil; ly->ob.buf = nil;
            ly->ln2w.buf = nil; ly->ln2b.buf = nil;
            ly->m0w.buf = nil; ly->m0b.buf = nil; ly->m2w.buf = nil; ly->m2b.buf = nil;
        }
    }
    a->c1w.buf = nil; a->c1b.buf = nil; a->c2w.buf = nil; a->c2b.buf = nil; a->pos_emb.buf = nil;
    a->post_lnw.buf = nil; a->post_lnb.buf = nil;
    a->p1w.buf = nil; a->p1b.buf = nil; a->p2w.buf = nil; a->p2b.buf = nil;
    a->b_mel = nil; a->b_im2col = nil; a->b_c1 = nil; a->b_hidden = nil; a->b_normed = nil;
    a->b_q = nil; a->b_k = nil; a->b_v = nil; a->b_ao = nil;
    a->b_mlp = nil; a->b_proj = nil; a->b_pool = nil;
    clear_wins(&a->wins);
}

void mcpo_metal_destroy(mcpo_metal_engine_t *e)
{
    if (!e) return;
    @autoreleasepool {
        if (e->residency_set) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)e->residency_set;
                [e->queue removeResidencySet:rset];
                [rset endResidency];
            }
            e->residency_set = nil;
        }
        if (e->vision) clear_vision_refs(e->vision);
        if (e->audio) clear_audio_refs(e->audio);
        if (e->layers) {
            for (uint32_t l = 0; l < e->cfg.n_layers; l++) clear_layer_refs(&e->layers[l]);
        }
        e->tok_embd.buf = nil;
        e->output_norm.buf = nil;
        e->output.buf = nil;
        clear_wins(&e->llm_wins);
        e->b_tok_ids = nil; e->b_x = nil; e->b_xn = nil; e->b_qkv = nil; e->b_conv = nil;
        e->b_z = nil; e->b_alpha = nil; e->b_beta = nil; e->b_bg = nil;
        e->b_gdn_raw = nil; e->b_gdn_rms = nil; e->b_gdn_out = nil;
        e->b_qfull = nil; e->b_qrot = nil; e->b_kcur = nil; e->b_vcur = nil;
        e->b_attn_out = nil; e->b_gqa_part_out = nil; e->b_gqa_part_ml = nil;
        e->b_rlogits = nil; e->b_router_done = nil; e->b_top_ids = nil; e->b_top_w = nil;
        e->b_moe_act = nil; e->b_slot_out = nil; e->b_shexp_g = nil; e->b_shexp_u = nil;
        e->b_shexp_out = nil; e->b_bucket_tok = nil; e->b_bucket_slot = nil;
        e->b_work_tiles = nil; e->b_ind_gu = nil; e->b_ind_dn = nil;
        e->b_n_uniq = nil; e->b_u_exp = nil; e->b_u_mask = nil; e->b_u_slot = nil;
        e->b_logits = nil; e->b_arg_vals = nil; e->b_arg_idxs = nil; e->b_arg_out = nil;
        e->b_tok_ring = nil;
        e->b_i8_codes = nil; e->b_i8_scales = nil;
        e->owned_bufs = nil;
        e->lib = nil;
        e->m4lib = nil;
        e->queue = nil;
        e->dev = nil;
    }
    if (e->vision) {
        free(e->vision->layers);
        gguf_close(&e->vision->gguf);
        free(e->vision);
    }
    if (e->audio) {
        free(e->audio->layers);
        gguf_close(&e->audio->gguf);
        free(e->audio);
    }
    free(e->layers);
    ai_tokenizer_free(&e->tok);
    gguf_close(&e->gguf);
    free(e);
}

void mcpo_metal_reset(mcpo_metal_engine_t *e)
{
    if (!e) return;
    e->pos = 0;
    e->logits_valid = 0;
    e->last_out_rows = 1u;
    if (e->b_router_done) memset([e->b_router_done contents], 0, [e->b_router_done length]);
    for (uint32_t l = 0; l < e->cfg.n_layers; l++) {
        mcpo_gpu_layer_t *ly = &e->layers[l];
        if (ly->conv_state) memset([ly->conv_state contents], 0, [ly->conv_state length]);
        if (ly->conv_state_alt) memset([ly->conv_state_alt contents], 0, [ly->conv_state_alt length]);
        ly->conv_parity = 0;
        if (ly->ssm_state) memset([ly->ssm_state contents], 0, [ly->ssm_state length]);
    }
}

const mcpo_llm_cfg_t *mcpo_metal_llm_cfg(const mcpo_metal_engine_t *e) { return e ? &e->cfg : NULL; }
const ai_tokenizer_t *mcpo_metal_tokenizer(const mcpo_metal_engine_t *e) { return e ? &e->tok : NULL; }
const char *mcpo_metal_device_name(const mcpo_metal_engine_t *e) { return e ? e->dev_name : ""; }
int mcpo_metal_is_metal4(const mcpo_metal_engine_t *e) { return e ? e->metal4_active : 0; }
double mcpo_metal_load_sec(const mcpo_metal_engine_t *e) { return e ? e->load_sec : 0.0; }
uint64_t mcpo_metal_weight_bytes(const mcpo_metal_engine_t *e) { return e ? e->weight_bytes : 0; }
int mcpo_metal_has_vision(const mcpo_metal_engine_t *e) { return e && e->vision != NULL; }
int mcpo_metal_has_audio(const mcpo_metal_engine_t *e) { return e && e->audio != NULL; }

int mcpo_metal_embed_tokens(const mcpo_metal_engine_t *e, const int32_t *tokens, size_t n_tok,
                            float *out_embeds)
{
    if (!e || !tokens || !out_embeds || n_tok == 0) return -1;
    uint32_t D = e->cfg.n_embd;
    const uint8_t *base = (const uint8_t *)gguf_tensor_data(&e->gguf, gguf_find_tensor(&e->gguf, "token_embd.weight"));
    size_t rb = mcpo_ggml_row_bytes(e->tok_embd.ggml_type, D);
    for (size_t i = 0; i < n_tok; i++) {
        int32_t tid = tokens[i];
        if (tid < 0 || (uint32_t)tid >= e->cfg.vocab_size) return -1;
        mcpo_dequant_row(base + (size_t)tid * rb, e->tok_embd.ggml_type, D, out_embeds + i * D);
    }
    return 0;
}

int mcpo_metal_prefill_tokens(mcpo_metal_engine_t *e, const int32_t *tokens, size_t n_tok,
                              int32_t *out_next_tok)
{
    if (!e || !tokens || n_tok == 0) return -1;
    if (e->pos + n_tok > e->max_ctx) return -1;
    uint32_t D = e->cfg.n_embd;
    uint32_t rb = (uint32_t)mcpo_ggml_row_bytes(e->tok_embd.ggml_type, D);
    size_t done = 0;
    while (done < n_tok) {
        uint32_t chunk = (uint32_t)((n_tok - done) > MCPO_PF_CHUNK ? MCPO_PF_CHUNK : (n_tok - done));
        int is_last = (done + chunk == n_tok);
        memcpy([e->b_tok_ids contents], tokens + done, chunk * sizeof(int32_t));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            uint32_t ecfg[3] = { D, e->tok_embd.ggml_type, rb };
            [enc setComputePipelineState:e->p_embed];
            [enc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
            [enc setBuffer:e->tok_embd.buf offset:e->tok_embd.off atIndex:1];
            [enc setBuffer:e->b_tok_ids offset:0 atIndex:2];
            [enc setBuffer:e->b_x offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, chunk, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_llm_forward(e, enc, chunk, 1u, e->pos, is_last, is_last && out_next_tok != NULL,
                               out_next_tok == NULL, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
        }
        e->pos += chunk;
        done += chunk;
    }
    if (out_next_tok) *out_next_tok = ((const int32_t *)[e->b_arg_out contents])[0];
    return 0;
}

int mcpo_metal_prefill_embeds(mcpo_metal_engine_t *e, const float *embeds, size_t n_tok,
                              int32_t *out_next_tok)
{
    if (!e || !embeds || n_tok == 0) return -1;
    if (e->pos + n_tok > e->max_ctx) return -1;
    uint32_t D = e->cfg.n_embd;
    size_t done = 0;
    while (done < n_tok) {
        uint32_t chunk = (uint32_t)((n_tok - done) > MCPO_PF_CHUNK ? MCPO_PF_CHUNK : (n_tok - done));
        int is_last = (done + chunk == n_tok);
        memcpy([e->b_x contents], embeds + done * D, (size_t)chunk * D * sizeof(float));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_llm_forward(e, enc, chunk, 1u, e->pos, is_last, is_last && out_next_tok != NULL,
                               out_next_tok == NULL, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
        }
        e->pos += chunk;
        done += chunk;
    }
    if (out_next_tok) *out_next_tok = ((const int32_t *)[e->b_arg_out contents])[0];
    return 0;
}

int mcpo_metal_decode_step(mcpo_metal_engine_t *e, int32_t token_id, int32_t *out_next_tok)
{
    if (!e || e->pos >= e->max_ctx) return -1;
    uint32_t D = e->cfg.n_embd;
    uint32_t rb = (uint32_t)mcpo_ggml_row_bytes(e->tok_embd.ggml_type, D);
    ((int32_t *)[e->b_tok_ids contents])[0] = token_id;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t ecfg[3] = { D, e->tok_embd.ggml_type, rb };
        [enc setComputePipelineState:e->p_embed];
        [enc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
        [enc setBuffer:e->tok_embd.buf offset:e->tok_embd.off atIndex:1];
        [enc setBuffer:e->b_tok_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_x offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_llm_forward(e, enc, 1u, 1u, e->pos, 1, out_next_tok != NULL, out_next_tok == NULL, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
    }
    e->pos++;
    if (out_next_tok) *out_next_tok = ((const int32_t *)[e->b_arg_out contents])[0];
    return 0;
}

int mcpo_metal_get_logits(mcpo_metal_engine_t *e, float *out_logits)
{
    if (!e || !out_logits) return -1;
    if (!e->logits_valid) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t rows = e->last_out_rows ? e->last_out_rows : 1u;
            encode_gemv_or_gemm(e, enc, &e->output, e->b_xn, 0, e->b_logits, 0,
                                rows, e->cfg.vocab_size, e->cfg.n_embd, 0u);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
        }
        e->logits_valid = 1;
    }
    memcpy(out_logits, [e->b_logits contents], (size_t)e->cfg.vocab_size * sizeof(float));
    return 0;
}

static int mcpo_metal_verify_tokens(mcpo_metal_engine_t *e, const int32_t *vtoks, uint32_t nt,
                                    int32_t *out_ver)
{
    if (!e || !vtoks || !out_ver || nt < 2u || nt > MCPO_MAX_VERIFY) return -1;
    if (e->pos + nt > e->max_ctx) return -1;
    uint32_t D = e->cfg.n_embd;
    uint32_t rb = (uint32_t)mcpo_ggml_row_bytes(e->tok_embd.ggml_type, D);
    memcpy([e->b_tok_ids contents], vtoks, nt * sizeof(int32_t));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        uint32_t ecfg[3] = { D, e->tok_embd.ggml_type, rb };
        [enc setComputePipelineState:e->p_embed];
        [enc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
        [enc setBuffer:e->tok_embd.buf offset:e->tok_embd.off atIndex:1];
        [enc setBuffer:e->b_tok_ids offset:0 atIndex:2];
        [enc setBuffer:e->b_x offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, nt, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_llm_forward(e, enc, nt, 1u, e->pos, 1, 1, 0, 1);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
    }
    memcpy(out_ver, [e->b_arg_out contents], nt * sizeof(int32_t));
    return 0;
}

static int mcpo_metal_commit_gdn(mcpo_metal_engine_t *e, uint32_t nt, uint32_t n_commit, int wait_sync)
{
    if (!e || n_commit == 0u || n_commit > nt) return -1;
    const mcpo_llm_cfg_t *cfg = &e->cfg;
    uint32_t HK = cfg->ssm_group_count;
    uint32_t HV = cfg->ssm_dt_rank;
    uint32_t SD = cfg->ssm_state_size;
    uint32_t qkv_dim = (2u * HK + HV) * SD;
    uint32_t hist = cfg->ssm_conv_kernel - 1u;
    uint32_t cc_cfg[4] = { qkv_dim, hist, nt, n_commit };
    uint32_t cs_cfg[5] = { HK, HV, SD, n_commit, (uint32_t)cfg->gdn_head_tiled };

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (uint32_t l = 0; l < cfg->n_layers; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (!ly->is_gdn) continue;
            [enc setComputePipelineState:e->p_gdn_commit_conv];
            [enc setBytes:cc_cfg length:sizeof(cc_cfg) atIndex:0];
            [enc setBuffer:ly->v_conv_win offset:0 atIndex:1];
            [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(qkv_dim, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (SD == 128u) {
                [enc setComputePipelineState:e->p_gdn_commit_ssm128];
                [enc setBytes:cs_cfg length:sizeof(cs_cfg) atIndex:0];
                [enc setBuffer:ly->v_conv_out offset:0 atIndex:1];
                [enc setBuffer:ly->v_bg offset:0 atIndex:2];
                [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16u, HV, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                [enc setComputePipelineState:e->p_gdn_commit_ssm];
                [enc setBytes:cs_cfg length:sizeof(cs_cfg) atIndex:0];
                [enc setBuffer:ly->v_conv_out offset:0 atIndex:1];
                [enc setBuffer:ly->v_bg offset:0 atIndex:2];
                [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((SD + 3u) / 4u, HV, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        if (wait_sync) {
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
        }
    }
    return 0;
}

int mcpo_metal_generate(mcpo_metal_engine_t *e, const int32_t *prompt_ids, size_t n_prompt,
                        const mcpo_gen_params_t *params, mcpo_token_cb cb, void *user_ctx,
                        mcpo_gen_stats_t *out_stats)
{
    if (!e || !prompt_ids || n_prompt == 0 || !params) return -1;
    mcpo_metal_reset(e);
    uint64_t rng = params->seed ? params->seed : 0x123456789ABCDEFULL;
    int greedy = (params->temperature <= 0.0f);
    int use_sam = (greedy && params->sam_k > 0);
    int sam_max_k = params->sam_k;
    if (sam_max_k > (int)(MCPO_MAX_VERIFY - 1u)) sam_max_k = (int)(MCPO_MAX_VERIFY - 1u);

    double t0 = mcpo_now_sec();
    int32_t next_tok = 0;
    if (mcpo_metal_prefill_tokens(e, prompt_ids, n_prompt, greedy ? &next_tok : NULL) != 0) return -1;
    if (!greedy) {
        next_tok = mcpo_sample_token((const float *)[e->b_logits contents], e->cfg.vocab_size, params, &rng);
    }
    double t_pf = mcpo_now_sec() - t0;

    int gen = 0;
    int stop_reason = 0;
    int sam_steps = 0;
    double dec_t0 = mcpo_now_sec();
    char piece[512];

    if (use_sam) {
        nc_sam_t sam;
        if (nc_sam_init(&sam, n_prompt + (size_t)params->max_tokens + 64u) != 0) return -1;
        nc_sam_sync_prompt(&sam, prompt_ids, n_prompt);

        if ((uint32_t)next_tok == e->cfg.eos_id || (uint32_t)next_tok == e->cfg.pad_id) {
            stop_reason = 1;
        } else {
            gen = 1;
            nc_sam_append(&sam, next_tok);
            if (cb) {
                size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, next_tok, piece, sizeof(piece)) : 0;
                if (cb(next_tok, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) stop_reason = 2;
            }
        }

        int suf_cooldown = 0;
        int32_t draft[MCPO_MAX_VERIFY];
        int32_t vtoks[MCPO_MAX_VERIFY];
        int32_t ver[MCPO_MAX_VERIFY];

        while (stop_reason == 0 && gen < params->max_tokens && e->pos < e->max_ctx) {
            int rem_tok = params->max_tokens - gen;
            int rem_ctx = (int)(e->max_ctx - e->pos) - 1;
            int max_d = sam_max_k;
            if (rem_tok < max_d) max_d = rem_tok;
            if (rem_ctx < max_d) max_d = rem_ctx;

            int nd = 0;
            if (max_d >= 3) {
                nc_sam_match_t sm = nc_sam_draft_direct(&sam, 6, max_d, draft);
                nd = sm.n_draft;
                if (suf_cooldown > 0 && sm.match_len < 10) nd = 0;
                if (nd < 3) nd = 0;
            }

            if (nd == 0) {
                int32_t cur = next_tok;
                if (mcpo_metal_decode_step(e, cur, &next_tok) != 0) {
                    nc_sam_free(&sam);
                    return -1;
                }
                sam_steps++;
                if (suf_cooldown > 0) suf_cooldown--;
                if ((uint32_t)next_tok == e->cfg.eos_id || (uint32_t)next_tok == e->cfg.pad_id) {
                    stop_reason = 1;
                    break;
                }
                gen++;
                nc_sam_append(&sam, next_tok);
                if (cb) {
                    size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, next_tok, piece, sizeof(piece)) : 0;
                    if (cb(next_tok, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) {
                        stop_reason = 2;
                        break;
                    }
                }
            } else {
                uint32_t nt = 1u + (uint32_t)nd;
                vtoks[0] = next_tok;
                for (int k = 0; k < nd; k++) vtoks[1 + k] = draft[k];
                if (mcpo_metal_verify_tokens(e, vtoks, nt, ver) != 0) {
                    nc_sam_free(&sam);
                    return -1;
                }
                sam_steps++;

                uint32_t n_commit = 1u;
                int all_matched = 1;
                for (int k = 0; k < nd; k++) {
                    int32_t tk = ver[k];
                    if ((uint32_t)tk == e->cfg.eos_id || (uint32_t)tk == e->cfg.pad_id) {
                        stop_reason = 1;
                        all_matched = 0;
                        break;
                    }
                    gen++;
                    nc_sam_append(&sam, tk);
                    if (cb) {
                        size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, tk, piece, sizeof(piece)) : 0;
                        if (cb(tk, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) {
                            stop_reason = 2;
                            all_matched = 0;
                            break;
                        }
                    }
                    if (gen >= params->max_tokens) {
                        all_matched = 0;
                        break;
                    }
                    if (tk == draft[k]) {
                        n_commit++;
                    } else {
                        next_tok = tk;
                        all_matched = 0;
                        break;
                    }
                }
                if (all_matched && stop_reason == 0 && gen < params->max_tokens) {
                    int32_t bonus = ver[nd];
                    if ((uint32_t)bonus == e->cfg.eos_id || (uint32_t)bonus == e->cfg.pad_id) {
                        stop_reason = 1;
                    } else {
                        gen++;
                        nc_sam_append(&sam, bonus);
                        next_tok = bonus;
                        if (cb) {
                            size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, bonus, piece, sizeof(piece)) : 0;
                            if (cb(bonus, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) {
                                stop_reason = 2;
                            }
                        }
                    }
                }
                e->pos += n_commit;
                int will_stop = (stop_reason != 0 || gen >= params->max_tokens || e->pos >= e->max_ctx);
                if (mcpo_metal_commit_gdn(e, nt, n_commit, will_stop) != 0) {
                    nc_sam_free(&sam);
                    return -1;
                }
                if (n_commit == 1u) suf_cooldown = 2;
                else if (suf_cooldown > 0) suf_cooldown--;
            }
        }
        nc_sam_free(&sam);
    } else if (greedy) {
        if ((uint32_t)next_tok == e->cfg.eos_id || (uint32_t)next_tok == e->cfg.pad_id) {
            stop_reason = 1;
        } else {
            gen = 1;
            if (cb) {
                size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, next_tok, piece, sizeof(piece)) : 0;
                if (cb(next_tok, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) stop_reason = 2;
            }
        }
        if (stop_reason == 0 && gen < params->max_tokens && e->pos < e->max_ctx) {
            int rem = params->max_tokens - gen;
            int max_rem = (int)(e->max_ctx - e->pos);
            if (rem > max_rem) rem = max_rem;
            uint8_t *ring = (uint8_t *)[e->b_tok_ring contents];
            *(int32_t *)ring = next_tok;
            uint32_t cur_pos = e->pos;
            uint32_t pending_slot = 1u;
            id<MTLCommandBuffer> pending_cb = submit_decode_cb(e, 1u, e->b_tok_ring, 0u,
                                                               e->b_tok_ring, 256u, cur_pos);
            if (!pending_cb) return -1;
            cur_pos++;
            for (int k = 0; k < rem; k++) {
                id<MTLCommandBuffer> next_cb = nil;
                uint32_t next_slot = (pending_slot + 1u) & 3u;
                if (k + 1 < rem) {
                    next_cb = submit_decode_cb(e, 1u, e->b_tok_ring, (NSUInteger)pending_slot * 256u,
                                               e->b_tok_ring, (NSUInteger)next_slot * 256u, cur_pos);
                    if (!next_cb) {
                        [pending_cb waitUntilCompleted];
                        return -1;
                    }
                    cur_pos++;
                }
                [pending_cb waitUntilCompleted];
                MTLCommandBufferStatus st = [pending_cb status];
                pending_cb = nil;
                if (st != MTLCommandBufferStatusCompleted) {
                    if (next_cb) [next_cb waitUntilCompleted];
                    return -1;
                }
                e->pos++;
                int32_t tok = *(const int32_t *)(ring + (size_t)pending_slot * 256u);
                if ((uint32_t)tok == e->cfg.eos_id || (uint32_t)tok == e->cfg.pad_id) {
                    stop_reason = 1;
                    if (next_cb) {
                        [next_cb waitUntilCompleted];
                        e->pos++;
                        next_cb = nil;
                    }
                    break;
                }
                gen++;
                if (cb) {
                    size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, tok, piece, sizeof(piece)) : 0;
                    if (cb(tok, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) {
                        stop_reason = 2;
                        if (next_cb) {
                            [next_cb waitUntilCompleted];
                            e->pos++;
                            next_cb = nil;
                        }
                        break;
                    }
                }
                pending_cb = next_cb;
                pending_slot = next_slot;
            }
        }
    } else {
        for (int step = 0; step < params->max_tokens; step++) {
            if ((uint32_t)next_tok == e->cfg.eos_id || (uint32_t)next_tok == e->cfg.pad_id) {
                stop_reason = 1;
                break;
            }
            gen++;
            if (cb) {
                size_t plen = e->tok.g ? ai_tokenizer_decode_piece(&e->tok, next_tok, piece, sizeof(piece)) : 0;
                if (cb(next_tok, piece, plen, gen, mcpo_now_sec() - t0, user_ctx) != 0) {
                    stop_reason = 2;
                    break;
                }
            }
            if (step + 1 >= params->max_tokens || e->pos >= e->max_ctx) break;
            int32_t cur = next_tok;
            if (mcpo_metal_decode_step(e, cur, NULL) != 0) return -1;
            next_tok = mcpo_sample_token((const float *)[e->b_logits contents], e->cfg.vocab_size, params, &rng);
        }
    }
    double t_dec = mcpo_now_sec() - dec_t0;
    double rss_mb = 0.0, phys_mb = 0.0;
    mcpo_get_mem_mb(&rss_mb, &phys_mb);

    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->prompt_tokens = n_prompt;
        out_stats->gen_tokens = gen;
        out_stats->load_sec = e->load_sec;
        out_stats->prefill_sec = t_pf;
        out_stats->ttft_sec = t_pf;
        out_stats->decode_sec = t_dec;
        out_stats->prefill_tps = t_pf > 0.0 ? ((double)n_prompt / t_pf) : 0.0;
        out_stats->decode_tps = (gen > 1 && t_dec > 0.0) ? ((double)(gen - 1) / t_dec) : 0.0;
        out_stats->peak_rss_mb = rss_mb;
        out_stats->peak_phys_mb = phys_mb;
        out_stats->stop_reason = stop_reason;
        out_stats->sam_steps = sam_steps;
        out_stats->sam_accept_mean = (sam_steps > 0 && gen > 1) ? ((double)(gen - 1) / (double)sam_steps) : 1.0;
    }
    return 0;
}

int mcpo_metal_generate_batch(mcpo_metal_engine_t *e, uint32_t batch_size,
                              const int32_t *prompt_ids, size_t n_prompt,
                              int max_tokens, int32_t *out_tokens,
                              double *out_prefill_sec, double *out_decode_sec,
                              double *out_decode_tps)
{
    if (!e || batch_size == 0 || batch_size > e->max_batch || batch_size > 32u || !prompt_ids || n_prompt == 0 || max_tokens <= 0) {
        return -1;
    }
    mcpo_metal_reset(e);

    double t0 = mcpo_now_sec();
    int32_t first_tok = 0;
    if (mcpo_metal_prefill_tokens(e, prompt_ids, n_prompt, &first_tok) != 0) return -1;

    uint32_t qkv_dim = (2u * e->cfg.ssm_group_count + e->cfg.ssm_dt_rank) * e->cfg.ssm_state_size;
    size_t conv_seq_bytes = (size_t)(e->cfg.ssm_conv_kernel - 1u) * qkv_dim * sizeof(float);
    size_t ssm_seq_bytes = (size_t)e->cfg.ssm_dt_rank * e->cfg.ssm_state_size * e->cfg.ssm_state_size * sizeof(uint16_t);
    size_t kv_seq_bytes = (size_t)e->max_ctx * e->cfg.n_kv_heads * e->cfg.head_dim * sizeof(uint16_t);
    size_t kv_used_bytes = (size_t)e->pos * e->cfg.n_kv_heads * e->cfg.head_dim * sizeof(uint16_t);

    for (uint32_t l = 0; l < e->cfg.n_layers; l++) {
        mcpo_gpu_layer_t *ly = &e->layers[l];
        for (uint32_t s = 1; s < batch_size; s++) {
            if (ly->is_gdn) {
                uint8_t *cp = (uint8_t *)[ly->conv_state contents];
                uint8_t *sp = (uint8_t *)[ly->ssm_state contents];
                memcpy(cp + s * conv_seq_bytes, cp, conv_seq_bytes);
                memcpy(sp + s * ssm_seq_bytes, sp, ssm_seq_bytes);
            } else {
                uint8_t *kp = (uint8_t *)[ly->k_cache contents];
                uint8_t *vp = (uint8_t *)[ly->v_cache contents];
                memcpy(kp + s * kv_seq_bytes, kp, kv_used_bytes);
                memcpy(vp + s * kv_seq_bytes, vp, kv_used_bytes);
            }
        }
    }
    double t_pf = mcpo_now_sec() - t0;

    int32_t cur_toks[32];
    for (uint32_t s = 0; s < batch_size; s++) {
        cur_toks[s] = first_tok;
        if (out_tokens) out_tokens[s * (uint32_t)max_tokens] = first_tok;
    }

    int rem = max_tokens - 1;
    int max_rem = (int)(e->max_ctx - e->pos);
    if (rem > max_rem) rem = max_rem;
    uint8_t *ring = (uint8_t *)[e->b_tok_ring contents];
    memcpy(ring, cur_toks, batch_size * sizeof(int32_t));

    double d0 = mcpo_now_sec();
    int steps_done = 0;
    if (rem > 0) {
        uint32_t cur_pos = e->pos;
        uint32_t pending_slot = 1u;
        id<MTLCommandBuffer> pending_cb = submit_decode_cb(e, batch_size, e->b_tok_ring, 0u,
                                                           e->b_tok_ring, 256u, cur_pos);
        if (!pending_cb) return -1;
        cur_pos++;
        for (int k = 0; k < rem; k++) {
            id<MTLCommandBuffer> next_cb = nil;
            uint32_t next_slot = (pending_slot + 1u) & 3u;
            if (k + 1 < rem) {
                next_cb = submit_decode_cb(e, batch_size, e->b_tok_ring, (NSUInteger)pending_slot * 256u,
                                           e->b_tok_ring, (NSUInteger)next_slot * 256u, cur_pos);
                if (!next_cb) {
                    [pending_cb waitUntilCompleted];
                    return -1;
                }
                cur_pos++;
            }
            [pending_cb waitUntilCompleted];
            MTLCommandBufferStatus st = [pending_cb status];
            pending_cb = nil;
            if (st != MTLCommandBufferStatusCompleted) {
                if (next_cb) [next_cb waitUntilCompleted];
                return -1;
            }
            e->pos++;
            const int32_t *nexts = (const int32_t *)(ring + (size_t)pending_slot * 256u);
            for (uint32_t s = 0; s < batch_size; s++) {
                cur_toks[s] = nexts[s];
                if (out_tokens) out_tokens[s * (uint32_t)max_tokens + (uint32_t)(k + 1)] = nexts[s];
            }
            steps_done++;
            pending_cb = next_cb;
            pending_slot = next_slot;
        }
    }
    double t_dec = mcpo_now_sec() - d0;
    if (out_prefill_sec) *out_prefill_sec = t_pf;
    if (out_decode_sec) *out_decode_sec = t_dec;
    if (out_decode_tps) *out_decode_tps = (t_dec > 0.0) ? ((double)(steps_done * (int)batch_size) / t_dec) : 0.0;
    return 0;
}

static void ensure_vision_scratch(mcpo_metal_engine_t *e, mcpo_gpu_vision_t *v, uint32_t seq)
{
    if (v->scratch_seq >= seq) return;
    const mcpo_vision_cfg_t *cfg = &v->cfg;
    uint32_t P = cfg->patch_size;
    uint32_t D = cfg->n_embd;
    uint32_t F = cfg->n_ff;
    uint32_t patch_in = 3u * P * P;
    uint32_t max_ff = F > cfg->merger_ff ? F : cfg->merger_ff;
    if (cfg->mm_dim > max_ff) max_ff = cfg->mm_dim;

    v->b_patches = alloc_buf(e, (size_t)seq * patch_in * sizeof(float));
    v->b_hidden = alloc_buf(e, (size_t)seq * D * sizeof(float));
    v->b_normed = alloc_buf(e, (size_t)seq * D * sizeof(float));
    v->b_q = alloc_buf(e, (size_t)seq * D * sizeof(float));
    v->b_k = alloc_buf(e, (size_t)seq * D * sizeof(float));
    v->b_v = alloc_buf(e, (size_t)seq * D * sizeof(float));
    v->b_ao = alloc_buf(e, (size_t)seq * D * sizeof(float));
    v->b_mlp = alloc_buf(e, (size_t)seq * max_ff * sizeof(float));
    v->b_m4 = alloc_buf(e, (size_t)(seq / 4u) * (4u * D) * sizeof(float));
    v->b_m4n = alloc_buf(e, (size_t)(seq / 4u) * (4u * D) * sizeof(float));
    v->b_mres = alloc_buf(e, (size_t)(seq / 4u) * D * sizeof(float));
    v->b_out = alloc_buf(e, (size_t)(seq / 16u + 1u) * cfg->out_dim * sizeof(float));
    v->scratch_seq = seq;
}

static void encode_sdpa_bidir(mcpo_metal_engine_t *e, id<MTLComputeCommandEncoder> enc,
                              id<MTLBuffer> b_q, id<MTLBuffer> b_k, id<MTLBuffer> b_v, id<MTLBuffer> b_ao,
                              uint32_t seq, uint32_t n_heads, uint32_t hd)
{
    uint32_t s_cfg[3] = { seq, n_heads, hd };
    if (e->metal4_active && hd <= 80u) {
        id<MTLComputePipelineState> pso = (hd <= 64u) ? e->p_m4_sdpa_bidir_2 : e->p_m4_sdpa_bidir_3;
        if (pso) {
            [enc setComputePipelineState:pso];
            [enc setBytes:s_cfg length:sizeof(s_cfg) atIndex:0];
            [enc setBuffer:b_q offset:0 atIndex:1];
            [enc setBuffer:b_k offset:0 atIndex:2];
            [enc setBuffer:b_v offset:0 atIndex:3];
            [enc setBuffer:b_ao offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_heads, (seq + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }
    if (hd <= 80u) {
        [enc setComputePipelineState:e->p_sdpa_bidir_tc];
        [enc setBytes:s_cfg length:sizeof(s_cfg) atIndex:0];
        [enc setBuffer:b_q offset:0 atIndex:1];
        [enc setBuffer:b_k offset:0 atIndex:2];
        [enc setBuffer:b_v offset:0 atIndex:3];
        [enc setBuffer:b_ao offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, (seq + 31u) / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:e->p_sdpa_bidir];
        [enc setBytes:s_cfg length:sizeof(s_cfg) atIndex:0];
        [enc setBuffer:b_q offset:0 atIndex:1];
        [enc setBuffer:b_k offset:0 atIndex:2];
        [enc setBuffer:b_v offset:0 atIndex:3];
        [enc setBuffer:b_ao offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, seq, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

int mcpo_metal_vision_encode(mcpo_metal_engine_t *e, const float *pixel_chw,
                             uint32_t img_h, uint32_t img_w,
                             float **out_embeds, uint32_t *out_tokens, double *out_sec)
{
    if (!e || !e->vision || !pixel_chw || !out_embeds || !out_tokens) return -1;
    mcpo_gpu_vision_t *v = e->vision;
    const mcpo_vision_cfg_t *cfg = &v->cfg;
    uint32_t P = cfg->patch_size;
    uint32_t D = cfg->n_embd;
    uint32_t F = cfg->n_ff;
    uint32_t H_p = img_h / P;
    uint32_t W_p = img_w / P;
    if (H_p < 4 || W_p < 4 || (H_p % 4) != 0 || (W_p % 4) != 0) return -1;
    uint32_t seq = H_p * W_p;
    uint32_t patch_in = 3u * P * P;
    uint32_t n_final = (H_p / 4u) * (W_p / 4u);

    ensure_vision_scratch(e, v, seq);

    double t0 = mcpo_now_sec();
    float *patches = (float *)[v->b_patches contents];
    for (uint32_t py = 0; py < H_p; py++) {
        for (uint32_t px = 0; px < W_p; px++) {
            float *dst = patches + ((size_t)py * W_p + px) * patch_in;
            for (uint32_t c = 0; c < 3; c++) {
                for (uint32_t dy = 0; dy < P; dy++) {
                    for (uint32_t dx = 0; dx < P; dx++) {
                        dst[(c * P + dy) * P + dx] =
                            pixel_chw[((size_t)c * img_h + py * P + dy) * img_w + px * P + dx];
                    }
                }
            }
        }
    }

    uint32_t eps_bits;
    memcpy(&eps_bits, &cfg->ln_eps, 4);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        encode_f16_linear(e, enc, &v->patch_w, &v->patch_b, v->b_patches, 0, v->b_hidden, 0, seq, D, patch_in, 0u, 0u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t pos_cfg[4] = { H_p, W_p, D, cfg->pos_grid };
        [enc setComputePipelineState:e->p_vis_add_pos];
        [enc setBytes:pos_cfg length:sizeof(pos_cfg) atIndex:0];
        [enc setBuffer:v->b_hidden offset:0 atIndex:1];
        [enc setBuffer:v->pos_emb.buf offset:v->pos_emb.off atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, seq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t cur_h = H_p, cur_w = W_p, cur_seq = seq;

        for (uint32_t l = 0; l < cfg->n_layers; l++) {
            mcpo_gpu_vit_layer_t *ly = &v->layers[l];
            uint32_t ln_cfg[2] = { D, eps_bits };
            [enc setComputePipelineState:e->p_layernorm];
            [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
            [enc setBuffer:v->b_hidden offset:0 atIndex:1];
            [enc setBuffer:ly->ln1w.buf offset:ly->ln1w.off atIndex:2];
            [enc setBuffer:ly->ln1b.buf offset:ly->ln1b.off atIndex:3];
            [enc setBuffer:v->b_normed offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cur_seq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_f16_linear(e, enc, &ly->qw, &ly->qb, v->b_normed, 0, v->b_q, 0, cur_seq, D, D, 0u, 0u);
            encode_f16_linear(e, enc, &ly->kw, &ly->kb, v->b_normed, 0, v->b_k, 0, cur_seq, D, D, 0u, 0u);
            encode_f16_linear(e, enc, &ly->vw, &ly->vb, v->b_normed, 0, v->b_v, 0, cur_seq, D, D, 0u, 0u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_sdpa_bidir(e, enc, v->b_q, v->b_k, v->b_v, v->b_ao, cur_seq, cfg->n_heads, cfg->head_dim);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_f16_linear(e, enc, &ly->ow, &ly->ob, v->b_ao, 0, v->b_hidden, 0, cur_seq, D, D, 0u, 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:e->p_layernorm];
            [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
            [enc setBuffer:v->b_hidden offset:0 atIndex:1];
            [enc setBuffer:ly->ln2w.buf offset:ly->ln2w.off atIndex:2];
            [enc setBuffer:ly->ln2b.buf offset:ly->ln2b.off atIndex:3];
            [enc setBuffer:v->b_normed offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cur_seq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_f16_linear(e, enc, &ly->fc1w, &ly->fc1b, v->b_normed, 0, v->b_mlp, 0, cur_seq, F, D, 2u, 0u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_f16_linear(e, enc, &ly->fc2w, &ly->fc2b, v->b_mlp, 0, v->b_hidden, 0, cur_seq, D, F, 0u, 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (l == cfg->insert_layer_id && v->has_merger) {
                [enc setComputePipelineState:e->p_layernorm];
                [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
                [enc setBuffer:v->b_hidden offset:0 atIndex:1];
                [enc setBuffer:v->m_ln1w.buf offset:v->m_ln1w.off atIndex:2];
                [enc setBuffer:v->m_ln1b.buf offset:v->m_ln1b.off atIndex:3];
                [enc setBuffer:v->b_normed offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(cur_seq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_f16_linear(e, enc, &v->m_qw, &v->m_qb, v->b_normed, 0, v->b_q, 0, cur_seq, D, D, 0u, 0u);
                encode_f16_linear(e, enc, &v->m_kw, &v->m_kb, v->b_normed, 0, v->b_k, 0, cur_seq, D, D, 0u, 0u);
                encode_f16_linear(e, enc, &v->m_vw, &v->m_vb, v->b_normed, 0, v->b_v, 0, cur_seq, D, D, 0u, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t mh = cur_h / 2u, mw = cur_w / 2u;
                uint32_t w_cfg[4] = { cur_h, cur_w, cfg->n_heads, cfg->head_dim };
                [enc setComputePipelineState:e->p_vis_win2x2];
                [enc setBytes:w_cfg length:sizeof(w_cfg) atIndex:0];
                [enc setBuffer:v->b_q offset:0 atIndex:1];
                [enc setBuffer:v->b_k offset:0 atIndex:2];
                [enc setBuffer:v->b_v offset:0 atIndex:3];
                [enc setBuffer:v->b_ao offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(mh * mw, cfg->n_heads, 4) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_f16_linear(e, enc, &v->m_ow, &v->m_ob, v->b_ao, 0, v->b_hidden, 0, cur_seq, D, D, 0u, 1u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t next_seq = mh * mw;
                uint32_t m_cfg[4] = { cur_h, cur_w, D, 1u };
                [enc setComputePipelineState:e->p_vis_merge2x2];
                [enc setBytes:m_cfg length:sizeof(m_cfg) atIndex:0];
                [enc setBuffer:v->b_hidden offset:0 atIndex:1];
                [enc setBuffer:v->b_m4 offset:0 atIndex:2];
                [enc setBuffer:v->b_mres offset:0 atIndex:3];
                [enc dispatchThreads:MTLSizeMake(D, next_seq, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t d4 = 4u * D;
                uint32_t d4_ln[2] = { d4, eps_bits };
                [enc setComputePipelineState:e->p_layernorm];
                [enc setBytes:d4_ln length:sizeof(d4_ln) atIndex:0];
                [enc setBuffer:v->b_m4 offset:0 atIndex:1];
                [enc setBuffer:v->m_dlnw.buf offset:v->m_dlnw.off atIndex:2];
                [enc setBuffer:v->m_dlnb.buf offset:v->m_dlnb.off atIndex:3];
                [enc setBuffer:v->b_m4n offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(next_seq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_f16_linear(e, enc, &v->m_f1w, &v->m_f1b, v->b_m4n, 0, v->b_mlp, 0, next_seq, cfg->merger_ff, d4, 2u, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_f16_linear(e, enc, &v->m_f2w, &v->m_f2b, v->b_mlp, 0, v->b_hidden, 0, next_seq, D, cfg->merger_ff, 0u, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t add_n = next_seq * D;
                [enc setComputePipelineState:e->p_add];
                [enc setBytes:&add_n length:4 atIndex:0];
                [enc setBuffer:v->b_hidden offset:0 atIndex:1];
                [enc setBuffer:v->b_mres offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(add_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                cur_h = mh;
                cur_w = mw;
                cur_seq = next_seq;
            }
        }

        uint32_t ln_cfg[2] = { D, eps_bits };
        [enc setComputePipelineState:e->p_layernorm];
        [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
        [enc setBuffer:v->b_hidden offset:0 atIndex:1];
        [enc setBuffer:v->post_lnw.buf offset:v->post_lnw.off atIndex:2];
        [enc setBuffer:v->post_lnb.buf offset:v->post_lnb.off atIndex:3];
        [enc setBuffer:v->b_normed offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(cur_seq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t oh = cur_h / 2u, ow = cur_w / 2u;
        uint32_t n_out = oh * ow;
        uint32_t m_cfg[4] = { cur_h, cur_w, D, 0u };
        [enc setComputePipelineState:e->p_vis_merge2x2];
        [enc setBytes:m_cfg length:sizeof(m_cfg) atIndex:0];
        [enc setBuffer:v->b_normed offset:0 atIndex:1];
        [enc setBuffer:v->b_m4 offset:0 atIndex:2];
        [enc setBuffer:v->b_mres offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(D, n_out, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t d4 = 4u * D;
        uint32_t d4_ln[2] = { d4, eps_bits };
        [enc setComputePipelineState:e->p_layernorm];
        [enc setBytes:d4_ln length:sizeof(d4_ln) atIndex:0];
        [enc setBuffer:v->b_m4 offset:0 atIndex:1];
        [enc setBuffer:v->mm_nw.buf offset:v->mm_nw.off atIndex:2];
        [enc setBuffer:v->mm_nb.buf offset:v->mm_nb.off atIndex:3];
        [enc setBuffer:v->b_m4n offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_f16_linear(e, enc, &v->mm_uw, &v->mm_ub, v->b_m4n, 0, v->b_mlp, 0, n_out, d4, d4, 1u, 0u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_f16_linear(e, enc, &v->mm_dw, &v->mm_db, v->b_mlp, 0, v->b_out, 0, n_out, cfg->out_dim, d4, 0u, 0u);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
    }

    size_t out_bytes = (size_t)n_final * cfg->out_dim * sizeof(float);
    float *res = (float *)malloc(out_bytes);
    if (!res) return -1;
    memcpy(res, [v->b_out contents], out_bytes);
    *out_embeds = res;
    *out_tokens = n_final;
    if (out_sec) *out_sec = mcpo_now_sec() - t0;
    return 0;
}

static void ensure_audio_scratch(mcpo_metal_engine_t *e, mcpo_gpu_audio_t *a, uint32_t n_frames)
{
    if (a->scratch_frames >= n_frames) return;
    const mcpo_audio_cfg_t *cfg = &a->cfg;
    uint32_t D = cfg->d_model;
    uint32_t F = cfg->n_ff;
    uint32_t t1 = n_frames;
    uint32_t t2 = (t1 + 2u - 3u) / 2u + 1u;
    uint32_t max_w = F > cfg->out_dim ? F : cfg->out_dim;
    size_t col1 = (size_t)t1 * cfg->n_mel * 3u;
    size_t col2 = (size_t)t2 * D * 3u;
    size_t max_col = col1 > col2 ? col1 : col2;

    a->b_mel = alloc_buf(e, (size_t)cfg->n_mel * t1 * sizeof(float));
    a->b_im2col = alloc_buf(e, max_col * sizeof(float));
    a->b_c1 = alloc_buf(e, (size_t)t1 * D * sizeof(float));
    a->b_hidden = alloc_buf(e, (size_t)t2 * D * sizeof(float));
    a->b_normed = alloc_buf(e, (size_t)t2 * D * sizeof(float));
    a->b_q = alloc_buf(e, (size_t)t2 * D * sizeof(float));
    a->b_k = alloc_buf(e, (size_t)t2 * D * sizeof(float));
    a->b_v = alloc_buf(e, (size_t)t2 * D * sizeof(float));
    a->b_ao = alloc_buf(e, (size_t)t2 * D * sizeof(float));
    a->b_mlp = alloc_buf(e, (size_t)t2 * max_w * sizeof(float));
    a->b_proj = alloc_buf(e, (size_t)t2 * cfg->out_dim * sizeof(float));
    a->b_pool = alloc_buf(e, (size_t)t2 * cfg->out_dim * sizeof(float));
    a->scratch_frames = n_frames;
}

int mcpo_metal_audio_encode_mel(mcpo_metal_engine_t *e, const float *mel, uint32_t n_frames,
                                float **out_embeds, uint32_t *out_tokens, double *out_sec)
{
    if (!e || !e->audio || !mel || n_frames < 2 || !out_embeds || !out_tokens) return -1;
    mcpo_gpu_audio_t *a = e->audio;
    const mcpo_audio_cfg_t *cfg = &a->cfg;
    uint32_t D = cfg->d_model;
    uint32_t F = cfg->n_ff;
    uint32_t t1 = n_frames;
    uint32_t t2 = (t1 + 2u - 3u) / 2u + 1u;
    uint32_t step = cfg->pool_step ? cfg->pool_step : 5u;
    uint32_t n_out = t2 / step;
    if (n_out == 0) n_out = 1u;

    ensure_audio_scratch(e, a, n_frames);

    double t0 = mcpo_now_sec();
    memcpy([a->b_mel contents], mel, (size_t)cfg->n_mel * t1 * sizeof(float));

    uint32_t eps_bits;
    memcpy(&eps_bits, &cfg->ln_eps, 4);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [e->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        uint32_t im1_cfg[4] = { cfg->n_mel, t1, 1u, 1u };
        [enc setComputePipelineState:e->p_aud_im2col];
        [enc setBytes:im1_cfg length:sizeof(im1_cfg) atIndex:0];
        [enc setBuffer:a->b_mel offset:0 atIndex:1];
        [enc setBuffer:a->b_im2col offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cfg->n_mel, t1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_f16_linear(e, enc, &a->c1w, &a->c1b, a->b_im2col, 0, a->b_c1, 0,
                          t1, D, cfg->n_mel * 3u, 1u, 0u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t im2_cfg[4] = { D, t1, 2u, 0u };
        [enc setComputePipelineState:e->p_aud_im2col];
        [enc setBytes:im2_cfg length:sizeof(im2_cfg) atIndex:0];
        [enc setBuffer:a->b_c1 offset:0 atIndex:1];
        [enc setBuffer:a->b_im2col offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, t2, 1) threadsPerThreadgroup:MTLSizeMake(64, 2, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_f16_linear(e, enc, &a->c2w, &a->c2b, a->b_im2col, 0, a->b_hidden, 0,
                          t2, D, D * 3u, 1u, 0u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t pos_cfg[3] = { t2, D, cfg->max_source_pos };
        [enc setComputePipelineState:e->p_aud_add_pos];
        [enc setBytes:pos_cfg length:sizeof(pos_cfg) atIndex:0];
        [enc setBuffer:a->b_hidden offset:0 atIndex:1];
        [enc setBuffer:a->pos_emb.buf offset:a->pos_emb.off atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, t2, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t ln_cfg[2] = { D, eps_bits };
        for (uint32_t l = 0; l < cfg->n_layers; l++) {
            mcpo_gpu_aud_layer_t *ly = &a->layers[l];
            [enc setComputePipelineState:e->p_layernorm];
            [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
            [enc setBuffer:a->b_hidden offset:0 atIndex:1];
            [enc setBuffer:ly->ln1w.buf offset:ly->ln1w.off atIndex:2];
            [enc setBuffer:ly->ln1b.buf offset:ly->ln1b.off atIndex:3];
            [enc setBuffer:a->b_normed offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(t2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_f16_linear(e, enc, &ly->qw, &ly->qb, a->b_normed, 0, a->b_q, 0, t2, D, D, 0u, 0u);
            encode_f16_linear(e, enc, &ly->kw, NULL,    a->b_normed, 0, a->b_k, 0, t2, D, D, 0u, 0u);
            encode_f16_linear(e, enc, &ly->vw, &ly->vb, a->b_normed, 0, a->b_v, 0, t2, D, D, 0u, 0u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_sdpa_bidir(e, enc, a->b_q, a->b_k, a->b_v, a->b_ao, t2, cfg->n_heads, cfg->head_dim);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_f16_linear(e, enc, &ly->ow, &ly->ob, a->b_ao, 0, a->b_hidden, 0, t2, D, D, 0u, 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:e->p_layernorm];
            [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
            [enc setBuffer:a->b_hidden offset:0 atIndex:1];
            [enc setBuffer:ly->ln2w.buf offset:ly->ln2w.off atIndex:2];
            [enc setBuffer:ly->ln2b.buf offset:ly->ln2b.off atIndex:3];
            [enc setBuffer:a->b_normed offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(t2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_f16_linear(e, enc, &ly->m0w, &ly->m0b, a->b_normed, 0, a->b_mlp, 0, t2, F, D, 1u, 0u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_f16_linear(e, enc, &ly->m2w, &ly->m2b, a->b_mlp, 0, a->b_hidden, 0, t2, D, F, 0u, 1u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:e->p_layernorm];
        [enc setBytes:ln_cfg length:sizeof(ln_cfg) atIndex:0];
        [enc setBuffer:a->b_hidden offset:0 atIndex:1];
        [enc setBuffer:a->post_lnw.buf offset:a->post_lnw.off atIndex:2];
        [enc setBuffer:a->post_lnb.buf offset:a->post_lnb.off atIndex:3];
        [enc setBuffer:a->b_normed offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(t2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        encode_f16_linear(e, enc, &a->p1w, &a->p1b, a->b_normed, 0, a->b_mlp, 0, t2, cfg->out_dim, D, 3u, 0u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        encode_f16_linear(e, enc, &a->p2w, &a->p2b, a->b_mlp, 0, a->b_proj, 0, t2, cfg->out_dim, cfg->out_dim, 0u, 0u);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t ap_cfg[3] = { t2, cfg->out_dim, step };
        [enc setComputePipelineState:e->p_aud_avgpool];
        [enc setBytes:ap_cfg length:sizeof(ap_cfg) atIndex:0];
        [enc setBuffer:a->b_proj offset:0 atIndex:1];
        [enc setBuffer:a->b_pool offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(cfg->out_dim, n_out, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return -1;
    }

    size_t out_bytes = (size_t)n_out * cfg->out_dim * sizeof(float);
    float *res = (float *)malloc(out_bytes);
    if (!res) return -1;
    memcpy(res, [a->b_pool contents], out_bytes);
    *out_embeds = res;
    *out_tokens = n_out;
    if (out_sec) *out_sec = mcpo_now_sec() - t0;
    return 0;
}

int mcpo_metal_audio_encode_wav(mcpo_metal_engine_t *e, const char *wav_path,
                                float **out_embeds, uint32_t *out_tokens, double *out_sec)
{
    if (!e || !e->audio || !wav_path) return -1;
    double t0 = mcpo_now_sec();
    float *pcm = NULL;
    size_t n_pcm = 0;
    if (mcpo_load_wav_16k(wav_path, &pcm, &n_pcm) != 0) return -1;
    float *mel = NULL;
    uint32_t n_frames = 0;
    int rc = mcpo_audio_wav_to_mel(pcm, n_pcm, e->audio->cfg.mel_filters,
                                   e->audio->cfg.n_mel, e->audio->cfg.n_fft_bins,
                                   &mel, &n_frames);
    free(pcm);
    if (rc != 0) return -1;
    double gpu_sec = 0.0;
    rc = mcpo_metal_audio_encode_mel(e, mel, n_frames, out_embeds, out_tokens, &gpu_sec);
    free(mel);
    if (out_sec) *out_sec = mcpo_now_sec() - t0;
    return rc;
}

int mcpo_metal_bench_kernels(mcpo_metal_engine_t *e)
{
    if (!e) return -1;
    uint32_t N = 8192u, K = 2048u;
    mcpo_slice_t *w = &e->layers[0].attn_qkv;
    if (!w->buf) return -1;

    uint32_t ms[4] = { 1u, 4u, 16u, 256u };
    printf("MiniCPM-o-5_5 Kernel Microbench (%s, metal4=%d, weight_mode=%s)\n",
           e->dev_name, e->metal4_active, e->weight_mode == MCPO_W_Q4A ? "Q4A" : "NATIVE");

    for (int mi = 0; mi < 4; mi++) {
        uint32_t M = ms[mi];
        for (int it = 0; it < 3; it++) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_gemv_or_gemm(e, enc, w, e->b_xn, 0, e->b_qkv, 0, M, N, K, 0u);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
        int reps = (M <= 4u) ? 50 : 20;
        double times[5];
        for (int tr = 0; tr < 5; tr++) {
            double t0 = mcpo_now_sec();
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [e->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                int use_i8 = (M >= 32u && e->metal4_i8_active && w->is_q4a);
                if (use_i8) {
                    encode_i8_quantize64(e, enc, e->b_xn, M * K);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                for (int r = 0; r < reps; r++) {
                    if (use_i8) {
                        encode_i8_gemm_q4a(e, enc, w, e->b_qkv, 0, M, N, K, 0u);
                    } else {
                        encode_gemv_or_gemm(e, enc, w, e->b_xn, 0, e->b_qkv, 0, M, N, K, 0u);
                    }
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            times[tr] = (mcpo_now_sec() - t0) / (double)reps;
        }
        for (int i = 0; i < 5; i++) {
            for (int j = i + 1; j < 5; j++) {
                if (times[j] < times[i]) {
                    double tmp = times[i]; times[i] = times[j]; times[j] = tmp;
                }
            }
        }
        double wbytes = w->is_q4a
            ? (double)mcpo_q4a_matrix_bytes(N, K)
            : (double)N * (double)mcpo_ggml_row_bytes(w->ggml_type, K);
        double flops = 2.0 * (double)M * (double)N * (double)K;
        printf("  M=%3u N=%u K=%u: median=%.3f ms [%.3f, %.3f]  eff_bw=%.1f GB/s  %.2f TFLOP/s\n",
               M, N, K, times[2] * 1e3, times[0] * 1e3, times[4] * 1e3,
               (wbytes / times[2]) / 1e9, (flops / times[2]) / 1e12);
    }

    mcpo_metal_reset(e);
    int32_t seed_tok = 100;
    int32_t dummy_next = 0;
    mcpo_metal_decode_step(e, seed_tok, &dummy_next);

    const mcpo_llm_cfg_t *cfg = &e->cfg;
    uint32_t D = cfg->n_embd;
    uint32_t HK = cfg->ssm_group_count;
    uint32_t HV = cfg->ssm_dt_rank;
    uint32_t SD = cfg->ssm_state_size;
    uint32_t qkv_dim = (2u * HK + HV) * SD;
    uint32_t v_dim = HV * SD;
    uint32_t n_ff = cfg->n_ff_exp;
    uint32_t topk = cfg->n_experts_used;
    uint32_t eps_bits;
    memcpy(&eps_bits, &cfg->rms_eps, 4);

    typedef struct { const char *name; double ms; } prof_t;
    prof_t p_dec[8];
    int n_pd = 0;

    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < cfg->n_layers; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (ly->is_gdn) {
                    encode_gemv_or_gemm(e, enc, &ly->attn_qkv, e->b_xn, 0, e->b_qkv, 0, 1u, qkv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_gate, e->b_xn, 0, e->b_z, 0, 1u, v_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->ssm_out, e->b_gdn_out, 0, e->b_x, 0, 1u, D, v_dim, 1u);
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->attn_q, e->b_xn, 0, e->b_qfull, 0, 1u, cfg->n_heads * cfg->head_dim * 2u, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_k, e->b_xn, 0, e->b_kcur, 0, 1u, cfg->n_kv_heads * cfg->head_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_v, e->b_xn, 0, e->b_vcur, 0, 1u, cfg->n_kv_heads * cfg->head_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_o, e->b_attn_out, 0, e->b_x, 0, 1u, D, cfg->n_heads * cfg->head_dim, 1u);
                }
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "40L_dense_proj(serial)", (mcpo_now_sec() - t0) * 1e3 };
    }
    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            for (uint32_t l = 0; l < cfg->n_layers; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (ly->is_gdn) {
                    encode_gemv_or_gemm(e, enc, &ly->attn_qkv, e->b_xn, 0, e->b_qkv, 0, 1u, qkv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_gate, e->b_xn, 0, e->b_z, 0, 1u, v_dim, D, 0u);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_gemv_or_gemm(e, enc, &ly->ssm_out, e->b_gdn_out, 0, e->b_x, 0, 1u, D, v_dim, 1u);
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->attn_q, e->b_xn, 0, e->b_qfull, 0, 1u, cfg->n_heads * cfg->head_dim * 2u, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_k, e->b_xn, 0, e->b_kcur, 0, 1u, cfg->n_kv_heads * cfg->head_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_v, e->b_xn, 0, e->b_vcur, 0, 1u, cfg->n_kv_heads * cfg->head_dim, D, 0u);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    encode_gemv_or_gemm(e, enc, &ly->attn_o, e->b_attn_out, 0, e->b_x, 0, 1u, D, cfg->n_heads * cfg->head_dim, 1u);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "40L_dense_proj(concur)", (mcpo_now_sec() - t0) * 1e3 };
    }
    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < cfg->n_layers; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (!ly->is_gdn) continue;
                uint32_t c_cfg[5] = { HK, HV, SD, cfg->ssm_conv_kernel, eps_bits };
                [enc setComputePipelineState:e->p_gdn_conv_step];
                [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
                [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                [enc setBuffer:ly->conv_state offset:0 atIndex:3];
                [enc setBuffer:e->b_conv offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((2u * HK + HV + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                uint32_t r_cfg[5] = { HK, HV, SD, 1u, (uint32_t)cfg->gdn_head_tiled };
                [enc setComputePipelineState:e->p_gdn_rec_dec128];
                [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
                [enc setBuffer:e->b_conv offset:0 atIndex:1];
                [enc setBuffer:e->b_bg offset:0 atIndex:2];
                [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
                [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32u, HV, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                uint32_t ng_cfg[3] = { HV, SD, eps_bits };
                [enc setComputePipelineState:e->p_gdn_norm];
                [enc setBytes:ng_cfg length:sizeof(ng_cfg) atIndex:0];
                [enc setBuffer:e->b_gdn_raw offset:0 atIndex:1];
                [enc setBuffer:ly->ssm_norm.buf offset:ly->ssm_norm.off atIndex:2];
                [enc setBuffer:e->b_z offset:0 atIndex:3];
                [enc setBuffer:e->b_gdn_out offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(HV, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "30L_gdn_core", (mcpo_now_sec() - t0) * 1e3 };
    }
    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < cfg->n_layers; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                uint32_t rg_cfg[2] = { cfg->n_experts, D };
                [enc setComputePipelineState:e->p_router_fused_m1];
                [enc setBytes:rg_cfg length:sizeof(rg_cfg) atIndex:0];
                [enc setBuffer:ly->router_f16.buf offset:ly->router_f16.off atIndex:1];
                [enc setBuffer:e->b_xn offset:0 atIndex:2];
                [enc setBuffer:e->b_rlogits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(cfg->n_experts + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                uint32_t tk_cfg[2] = { cfg->n_experts, topk };
                [enc setComputePipelineState:e->p_router_topk];
                [enc setBytes:tk_cfg length:sizeof(tk_cfg) atIndex:0];
                [enc setBuffer:e->b_rlogits offset:0 atIndex:1];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "40L_router+topk", (mcpo_now_sec() - t0) * 1e3 };
    }
    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < cfg->n_layers; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                uint32_t gu_cfg[3] = { n_ff, D, topk };
                id<MTLComputePipelineState> p_gu = ly->ffn_gate_exps.is_q4a ? e->p_moe_gu_q4a : e->p_moe_gu_q4_k;
                uint32_t gu_tg = ly->ffn_gate_exps.is_q4a ? 64u : 128u;
                [enc setComputePipelineState:p_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:3];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:4];
                [enc setBuffer:e->b_xn offset:0 atIndex:5];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:6];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + 7u) / 8u, topk + 1u, 1) threadsPerThreadgroup:MTLSizeMake(gu_tg, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "40L_moe_gu", (mcpo_now_sec() - t0) * 1e3 };
    }
    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (uint32_t l = 0; l < cfg->n_layers; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                uint32_t dn_cfg[3] = { D, n_ff, topk };
                id<MTLComputePipelineState> p_dn = ly->ffn_down_exps.is_q4a ? e->p_moe_dn_q4a : e->p_moe_dn_q6_k;
                [enc setComputePipelineState:p_dn];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:2];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:3];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:4];
                [enc setBuffer:e->b_top_w offset:0 atIndex:5];
                [enc setBuffer:e->b_x offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "40L_moe_dn", (mcpo_now_sec() - t0) * 1e3 };
    }
    {
        double t0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t lm_cfg[3] = { cfg->vocab_size, D, 1u };
            uint32_t n_parts = MCPO_ARGMAX_PARTS;
            id<MTLComputePipelineState> pf = e->output.is_q4a ? e->p_lm_arg_q4a_nt1 : e->p_lm_arg_q6_k_nt1;
            [enc setComputePipelineState:pf];
            [enc setBytes:lm_cfg length:sizeof(lm_cfg) atIndex:0];
            [enc setBuffer:e->output.buf offset:e->output.off atIndex:1];
            [enc setBuffer:e->b_xn offset:0 atIndex:2];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:3];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        p_dec[n_pd++] = (prof_t){ "1L_lm_head", (mcpo_now_sec() - t0) * 1e3 };
    }
    printf("  Decode Stage Profile (M=1):\n");
    for (int i = 0; i < n_pd; i++) {
        printf("    %-24s %.3f ms\n", p_dec[i].name, p_dec[i].ms);
    }
    return 0;
}

static double slice_active_bytes(const mcpo_slice_t *s, uint32_t active_slices)
{
    if (!s || !s->buf) return 0.0;
    if (s->is_q4a) {
        return (double)active_slices * (double)mcpo_q4a_matrix_bytes(s->rows, s->cols);
    }
    return (double)active_slices * (double)s->rows * (double)mcpo_ggml_row_bytes(s->ggml_type, s->cols);
}

static double median_d(double *arr, int n)
{
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (arr[j] < arr[i]) {
                double t = arr[i];
                arr[i] = arr[j];
                arr[j] = t;
            }
        }
    }
    return arr[n / 2];
}

static double time_cb_gpu_ms(mcpo_metal_engine_t *e, int conc, void (^build)(id<MTLComputeCommandEncoder> enc))
{
    for (int w = 0; w < 2; w++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = conc
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            build(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    double ms[7];
    for (int r = 0; r < 7; r++) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = conc
                ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                : [cb computeCommandEncoder];
            build(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ms[r] = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        }
    }
    return median_d(ms, 7);
}

int mcpo_metal_bench_roofline(mcpo_metal_engine_t *e)
{
    if (!e) return -1;
    const mcpo_llm_cfg_t *cfg = &e->cfg;
    uint32_t nl = cfg->n_layers;
    uint32_t D = cfg->n_embd;
    uint32_t HK = cfg->ssm_group_count;
    uint32_t HV = cfg->ssm_dt_rank;
    uint32_t SD = cfg->ssm_state_size;
    uint32_t qkv_dim = (2u * HK + HV) * SD;
    uint32_t v_dim = HV * SD;
    uint32_t full_q_dim = cfg->n_heads * cfg->head_dim * 2u;
    uint32_t kv_dim = cfg->n_kv_heads * cfg->head_dim;
    uint32_t n_ff = cfg->n_ff_exp;
    uint32_t topk = cfg->n_experts_used;
    uint32_t eps_bits, theta_bits;
    memcpy(&eps_bits, &cfg->rms_eps, 4);
    memcpy(&theta_bits, &cfg->rope_theta, 4);

    double spec_bw = 400.0;
    double emp_stream_bw = 360.0;
    double emp_f16_tf = 13.0;
    double emp_i8_tf = 13.0;
    if (strstr(e->dev_name, "M3 Ultra")) {
        spec_bw = 800.0;
        emp_stream_bw = 765.5;
        emp_f16_tf = 17.87;
        emp_i8_tf = 17.87;
    } else if (strstr(e->dev_name, "M5")) {
        spec_bw = 153.6;
        emp_stream_bw = 124.5;
        emp_f16_tf = 13.16;
        emp_i8_tf = 23.23;
    }

    uint32_t n_gdn = 0, n_gqa = 0;
    for (uint32_t l = 0; l < nl; l++) {
        if (e->layers[l].is_gdn) n_gdn++;
        else n_gqa++;
    }

    uint32_t ctx_pos = 128u;
    int32_t *ptoks = (int32_t *)malloc(512u * sizeof(int32_t));
    for (uint32_t i = 0; i < 512u; i++) ptoks[i] = (int32_t)((100u + i) % (cfg->vocab_size ? cfg->vocab_size : 1u));
    mcpo_metal_reset(e);
    int32_t next_tok = 0;
    mcpo_metal_prefill_tokens(e, ptoks, ctx_pos, &next_tok);
    for (int w = 0; w < 3; w++) mcpo_metal_decode_step(e, next_tok, &next_tok);

    double e2e_gpu[31];
    uint32_t rb = (uint32_t)mcpo_ggml_row_bytes(e->tok_embd.ggml_type, D);
    uint8_t *ring = (uint8_t *)[e->b_tok_ring contents];
    *(int32_t *)ring = next_tok;
    double tw0 = mcpo_now_sec();
    uint32_t pslot = 1u;
    id<MTLCommandBuffer> pcb = submit_decode_cb(e, 1u, e->b_tok_ring, 0u, e->b_tok_ring, 256u, ctx_pos);
    for (int r = 0; r < 31; r++) {
        id<MTLCommandBuffer> ncb = nil;
        uint32_t nslot = (pslot + 1u) & 3u;
        if (r + 1 < 31) {
            ncb = submit_decode_cb(e, 1u, e->b_tok_ring, (NSUInteger)pslot * 256u,
                                   e->b_tok_ring, (NSUInteger)nslot * 256u, ctx_pos + (uint32_t)(r + 1));
        }
        [pcb waitUntilCompleted];
        e2e_gpu[r] = ([pcb GPUEndTime] - [pcb GPUStartTime]) * 1e3;
        next_tok = *(const int32_t *)(ring + (size_t)pslot * 256u);
        pcb = ncb;
        pslot = nslot;
    }
    double dec_wall_ms = ((mcpo_now_sec() - tw0) * 1e3) / 31.0;
    double dec_gpu_ms = median_d(e2e_gpu, 31);

    typedef struct {
        const char *name;
        double bytes;
        double flops;
        double ms;
        uint32_t barriers;
    } rf_row_t;
    rf_row_t rows[16];
    int nr = 0;

    {
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t ecfg[3] = { D, e->tok_embd.ggml_type, rb };
            [enc setComputePipelineState:e->p_embed];
            [enc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
            [enc setBuffer:e->tok_embd.buf offset:e->tok_embd.off atIndex:1];
            [enc setBuffer:e->b_tok_ids offset:0 atIndex:2];
            [enc setBuffer:e->b_x offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        rows[nr++] = (rf_row_t){ "embed (1L)", (double)rb + (double)D * 4.0, 0.0, ms, 1u };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (!ly->is_gdn) continue;
            b += slice_active_bytes(&ly->attn_qkv, 1u) + slice_active_bytes(&ly->attn_gate, 1u) + slice_active_bytes(&ly->ba_f16, 1u);
        }
        double fl = 2.0 * (double)n_gdn * (double)D * (double)(qkv_dim + v_dim + 2u * HV);
        int fused_gdn_in = e->can_serial_m1;
        double ms = time_cb_gpu_ms(e, fused_gdn_in ? 0 : 1, ^(id<MTLComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (!ly->is_gdn) continue;
                if (ly->attn_qkv.is_q4a && ly->attn_gate.is_q4a && e->p_gdn_in_proj_q4a_nt1_rms) {
                    uint32_t gip_cfg[5] = { qkv_dim, v_dim, HV, D, eps_bits };
                    uint32_t ntg = ((qkv_dim + 7u) >> 3) + ((v_dim + 7u) >> 3) + ((HV + 1u) >> 1);
                    [enc setComputePipelineState:e->p_gdn_in_proj_q4a_nt1_rms];
                    [enc setBytes:gip_cfg length:sizeof(gip_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_qkv.buf offset:ly->attn_qkv.off atIndex:1];
                    [enc setBuffer:ly->attn_gate.buf offset:ly->attn_gate.off atIndex:2];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:6];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:7];
                    [enc setBuffer:e->b_qkv offset:0 atIndex:8];
                    [enc setBuffer:e->b_z offset:0 atIndex:9];
                    [enc setBuffer:e->b_bg offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (!ly->attn_qkv.is_q4a && !ly->attn_gate.is_q4a &&
                           (ly->attn_qkv.ggml_type == GGUF_TYPE_Q4_K || ly->attn_qkv.ggml_type == GGUF_TYPE_Q6_K) &&
                           ly->attn_gate.ggml_type == GGUF_TYPE_Q4_K &&
                           e->p_gdn_in_proj_q4k_nt1_rms && e->p_gdn_in_proj_q6k_q4k_nt1_rms) {
                    id<MTLComputePipelineState> p_gip = (ly->attn_qkv.ggml_type == GGUF_TYPE_Q6_K)
                        ? e->p_gdn_in_proj_q6k_q4k_nt1_rms : e->p_gdn_in_proj_q4k_nt1_rms;
                    uint32_t gip_cfg[5] = { qkv_dim, v_dim, HV, D, eps_bits };
                    uint32_t ntg = ((HV + 3u) >> 2) + ((qkv_dim + 7u) >> 3) + ((v_dim + 7u) >> 3);
                    [enc setComputePipelineState:p_gip];
                    [enc setBytes:gip_cfg length:sizeof(gip_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_qkv.buf offset:ly->attn_qkv.off atIndex:1];
                    [enc setBuffer:ly->attn_gate.buf offset:ly->attn_gate.off atIndex:2];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:6];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:7];
                    [enc setBuffer:e->b_qkv offset:0 atIndex:8];
                    [enc setBuffer:e->b_z offset:0 atIndex:9];
                    [enc setBuffer:e->b_bg offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemv_nt1_rms(e, enc, &ly->attn_qkv, e->b_x, &ly->attn_norm, e->b_qkv, qkv_dim, D, 0u, eps_bits);
                    encode_gemv_nt1_rms(e, enc, &ly->attn_gate, e->b_x, &ly->attn_norm, e->b_z, v_dim, D, 0u, eps_bits);
                    uint32_t bp_cfg[3] = { HV, D, eps_bits };
                    [enc setComputePipelineState:e->p_gdn_ba_proj_rms];
                    [enc setBytes:bp_cfg length:sizeof(bp_cfg) atIndex:0];
                    [enc setBuffer:ly->ba_f16.buf offset:ly->ba_f16.off atIndex:1];
                    [enc setBuffer:e->b_x offset:0 atIndex:2];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:3];
                    [enc setBuffer:ly->ssm_a.buf offset:ly->ssm_a.off atIndex:4];
                    [enc setBuffer:ly->ssm_dt.buf offset:ly->ssm_dt.off atIndex:5];
                    [enc setBuffer:e->b_bg offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((HV + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
        });
        rows[nr++] = (rf_row_t){ "gdn_in_proj(qkv+g+ba)", b, fl, ms, n_gdn };
    }
    {
        double b = (double)n_gdn * (2.0 * (double)HV * (double)SD * (double)SD * 2.0 +
                   (double)qkv_dim * 4.0 * (double)(cfg->ssm_conv_kernel + 2u * (cfg->ssm_conv_kernel - 1u) + 1u) +
                   (double)(2u * v_dim) * 4.0);
        double fl = (double)n_gdn * ((double)HV * (double)SD * (double)SD * 6.0 +
                    (double)qkv_dim * 2.0 * (double)cfg->ssm_conv_kernel);
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t cr_cfg[6] = { HK, HV, SD, cfg->ssm_conv_kernel, (uint32_t)cfg->gdn_head_tiled, eps_bits };
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (!ly->is_gdn) continue;
                [enc setComputePipelineState:e->p_gdn_conv_rec_dec128_fused];
                [enc setBytes:cr_cfg length:sizeof(cr_cfg) atIndex:0];
                [enc setBuffer:e->b_qkv offset:0 atIndex:1];
                [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
                [enc setBuffer:gdn_conv_cur(ly) offset:0 atIndex:3];
                [enc setBuffer:gdn_conv_alt(ly) offset:0 atIndex:4];
                [enc setBuffer:e->b_bg offset:0 atIndex:5];
                [enc setBuffer:ly->ssm_state offset:0 atIndex:6];
                [enc setBuffer:ly->ssm_norm.buf offset:ly->ssm_norm.off atIndex:7];
                [enc setBuffer:e->b_z offset:0 atIndex:8];
                [enc setBuffer:e->b_gdn_raw offset:0 atIndex:9];
                [enc setBuffer:e->b_gdn_rms offset:0 atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(8u, HV, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        rows[nr++] = (rf_row_t){ "gdn_conv+rec_fused", b, fl, ms, n_gdn };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) if (e->layers[l].is_gdn) b += slice_active_bytes(&e->layers[l].ssm_out, 1u);
        double fl = 2.0 * (double)n_gdn * (double)D * (double)v_dim;
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t so_cfg[4] = { D, v_dim, 1u, eps_bits };
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (!ly->is_gdn) continue;
                if (ly->ssm_out.is_q4a && v_dim >= 2048u) {
                    uint32_t rtg = e->metal4_active ? 2u : 4u;
                    id<MTLComputePipelineState> p_so = e->metal4_active
                        ? e->p_ssm_out_q4a_nt1_2r_sk4 : e->p_ssm_out_q4a_nt1_4r_sk4;
                    [enc setComputePipelineState:p_so];
                    [enc setBytes:so_cfg length:sizeof(so_cfg) atIndex:0];
                    [enc setBuffer:ly->ssm_out.buf offset:ly->ssm_out.off atIndex:1];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((D + rtg - 1u) / rtg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (!ly->ssm_out.is_q4a && ly->ssm_out.ggml_type == GGUF_TYPE_Q4_K &&
                           (v_dim & 255u) == 0u && e->p_ssm_out_q4_k_nt1) {
                    [enc setComputePipelineState:e->p_ssm_out_q4_k_nt1];
                    [enc setBytes:so_cfg length:sizeof(so_cfg) atIndex:0];
                    [enc setBuffer:ly->ssm_out.buf offset:ly->ssm_out.off atIndex:1];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    id<MTLComputePipelineState> p_so = ly->ssm_out.is_q4a ? e->p_ssm_out_q4a_nt1 : e->p_ssm_out_q6_k_nt1;
                    [enc setComputePipelineState:p_so];
                    [enc setBytes:so_cfg length:sizeof(so_cfg) atIndex:0];
                    [enc setBuffer:ly->ssm_out.buf offset:ly->ssm_out.off atIndex:1];
                    [enc setBuffer:e->b_gdn_raw offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc setBuffer:e->b_gdn_rms offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((D + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            }
        });
        rows[nr++] = (rf_row_t){ "gdn_ssm_out", b, fl, ms, n_gdn };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (ly->is_gdn) continue;
            b += slice_active_bytes(&ly->attn_q, 1u) + slice_active_bytes(&ly->attn_k, 1u) + slice_active_bytes(&ly->attn_v, 1u);
        }
        double fl = 2.0 * (double)n_gqa * (double)D * (double)(full_q_dim + 2u * kv_dim);
        int fused_gqa_qkv = e->can_serial_m1;
        double ms = time_cb_gpu_ms(e, fused_gqa_qkv ? 0 : 1, ^(id<MTLComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (ly->is_gdn) continue;
                if (ly->attn_q.is_q4a && ly->attn_k.is_q4a && ly->attn_v.is_q4a && e->p_gqa_qkv_q4a_nt1_rms) {
                    uint32_t gq_cfg[4] = { full_q_dim, kv_dim, D, eps_bits };
                    uint32_t ntg = ((full_q_dim + 7u) >> 3) + 2u * ((kv_dim + 7u) >> 3);
                    [enc setComputePipelineState:e->p_gqa_qkv_q4a_nt1_rms];
                    [enc setBytes:gq_cfg length:sizeof(gq_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_q.buf offset:ly->attn_q.off atIndex:1];
                    [enc setBuffer:ly->attn_k.buf offset:ly->attn_k.off atIndex:2];
                    [enc setBuffer:ly->attn_v.buf offset:ly->attn_v.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:6];
                    [enc setBuffer:e->b_kcur offset:0 atIndex:7];
                    [enc setBuffer:e->b_vcur offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else if (!ly->attn_q.is_q4a && !ly->attn_k.is_q4a && !ly->attn_v.is_q4a &&
                           ly->attn_q.ggml_type == GGUF_TYPE_Q4_K && ly->attn_k.ggml_type == GGUF_TYPE_Q4_K &&
                           (ly->attn_v.ggml_type == GGUF_TYPE_Q4_K || ly->attn_v.ggml_type == GGUF_TYPE_Q6_K) &&
                           e->p_gqa_qkv_q4k_nt1_rms && e->p_gqa_qkv_q4k_q6k_nt1_rms) {
                    id<MTLComputePipelineState> p_gq = (ly->attn_v.ggml_type == GGUF_TYPE_Q6_K)
                        ? e->p_gqa_qkv_q4k_q6k_nt1_rms : e->p_gqa_qkv_q4k_nt1_rms;
                    uint32_t gq_cfg[4] = { full_q_dim, kv_dim, D, eps_bits };
                    uint32_t ntg = ((full_q_dim + 7u) >> 3) + 2u * ((kv_dim + 7u) >> 3);
                    [enc setComputePipelineState:p_gq];
                    [enc setBytes:gq_cfg length:sizeof(gq_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_q.buf offset:ly->attn_q.off atIndex:1];
                    [enc setBuffer:ly->attn_k.buf offset:ly->attn_k.off atIndex:2];
                    [enc setBuffer:ly->attn_v.buf offset:ly->attn_v.off atIndex:3];
                    [enc setBuffer:e->b_x offset:0 atIndex:4];
                    [enc setBuffer:ly->attn_norm.buf offset:ly->attn_norm.off atIndex:5];
                    [enc setBuffer:e->b_qfull offset:0 atIndex:6];
                    [enc setBuffer:e->b_kcur offset:0 atIndex:7];
                    [enc setBuffer:e->b_vcur offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemv_nt1_rms(e, enc, &ly->attn_q, e->b_x, &ly->attn_norm, e->b_qfull, full_q_dim, D, 0u, eps_bits);
                    encode_gemv_nt1_rms(e, enc, &ly->attn_k, e->b_x, &ly->attn_norm, e->b_kcur, kv_dim, D, 0u, eps_bits);
                    encode_gemv_nt1_rms(e, enc, &ly->attn_v, e->b_x, &ly->attn_norm, e->b_vcur, kv_dim, D, 0u, eps_bits);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            }
        });
        rows[nr++] = (rf_row_t){ "gqa_qkv_proj", b, fl, ms, n_gqa };
    }
    {
        uint32_t n_kv = ctx_pos + 1u;
        double b = (double)n_gqa * (2.0 * (double)kv_dim * (double)n_kv * 2.0 + (double)(full_q_dim + 2u * kv_dim) * 4.0);
        double fl = (double)n_gqa * 4.0 * (double)cfg->n_heads * (double)cfg->head_dim * (double)n_kv;
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t fq_cfg[8] = {
                cfg->n_heads, cfg->n_kv_heads, n_kv, e->max_ctx,
                cfg->rope_dim, theta_bits, eps_bits, ctx_pos
            };
            id<MTLComputePipelineState> p_fq = e->metal4_active
                ? e->p_gqa_qk_1s_256_8sg : e->p_gqa_qk_1s_256_16sg;
            uint32_t fq_thr = e->metal4_active ? 256u : 512u;
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (ly->is_gdn) continue;
                [enc setComputePipelineState:p_fq];
                [enc setBytes:fq_cfg length:sizeof(fq_cfg) atIndex:0];
                [enc setBuffer:e->b_qfull offset:0 atIndex:1];
                [enc setBuffer:e->b_kcur offset:0 atIndex:2];
                [enc setBuffer:e->b_vcur offset:0 atIndex:3];
                [enc setBuffer:ly->attn_q_norm.buf offset:ly->attn_q_norm.off atIndex:4];
                [enc setBuffer:ly->attn_k_norm.buf offset:ly->attn_k_norm.off atIndex:5];
                [enc setBuffer:ly->k_cache offset:0 atIndex:6];
                [enc setBuffer:ly->v_cache offset:0 atIndex:7];
                [enc setBuffer:e->b_attn_out offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(cfg->n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(fq_thr, 1, 1)];
            }
        });
        rows[nr++] = (rf_row_t){ "gqa_qk+sdpa_1s(ctx=128)", b, fl, ms, n_gqa };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) if (!e->layers[l].is_gdn) b += slice_active_bytes(&e->layers[l].attn_o, 1u);
        double fl = 2.0 * (double)n_gqa * (double)D * (double)(cfg->n_heads * cfg->head_dim);
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                if (ly->is_gdn) continue;
                if (ly->attn_o.is_q4a && (cfg->n_heads * cfg->head_dim) >= 2048u) {
                    uint32_t ao_cfg[3] = { D, cfg->n_heads * cfg->head_dim, 1u };
                    uint32_t rtg = e->metal4_active ? 2u : 4u;
                    id<MTLComputePipelineState> p_ao = e->metal4_active
                        ? e->p_gemv_q4a_nt1_2r_sk4 : e->p_gemv_q4a_nt1_4r_sk4;
                    [enc setComputePipelineState:p_ao];
                    [enc setBytes:ao_cfg length:sizeof(ao_cfg) atIndex:0];
                    [enc setBuffer:ly->attn_o.buf offset:ly->attn_o.off atIndex:1];
                    [enc setBuffer:e->b_attn_out offset:0 atIndex:2];
                    [enc setBuffer:e->b_x offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((D + rtg - 1u) / rtg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->attn_o, e->b_attn_out, 0, e->b_x, 0, 1u, D, cfg->n_heads * cfg->head_dim, 1u);
                }
            }
        });
        rows[nr++] = (rf_row_t){ "gqa_attn_o", b, fl, ms, n_gqa };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) b += slice_active_bytes(&e->layers[l].router_f16, 1u);
        double fl = 2.0 * (double)nl * (double)(cfg->n_experts + 1u) * (double)D;
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t rg_cfg[3] = { cfg->n_experts, D, eps_bits };
            id<MTLComputePipelineState> p_rt = e->metal4_active ? e->p_router_fused_m1_rms : e->p_router_fused_m1_rms_sk4;
            uint32_t rt_thr = e->metal4_active ? 32u : 128u;
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                [enc setComputePipelineState:p_rt];
                [enc setBytes:rg_cfg length:sizeof(rg_cfg) atIndex:0];
                [enc setBuffer:ly->router_f16.buf offset:ly->router_f16.off atIndex:1];
                [enc setBuffer:e->b_x offset:0 atIndex:2];
                [enc setBuffer:ly->post_norm.buf offset:ly->post_norm.off atIndex:3];
                [enc setBuffer:e->b_rlogits offset:0 atIndex:4];
                [enc setBuffer:e->b_xn offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(cfg->n_experts + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(rt_thr, 1, 1)];
            }
        });
        rows[nr++] = (rf_row_t){ "router_m1+post_norm", b, fl, ms, nl };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            b += slice_active_bytes(&ly->ffn_gate_exps, topk) + slice_active_bytes(&ly->ffn_up_exps, topk)
               + slice_active_bytes(&ly->ffn_gate_shexp, 1u) + slice_active_bytes(&ly->ffn_up_shexp, 1u);
        }
        double fl = 4.0 * (double)nl * (double)(topk + 1u) * (double)n_ff * (double)D;
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t gu_cfg[4] = { n_ff, D, topk, cfg->n_experts };
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                int use_sk4 = (ly->ffn_gate_exps.is_q4a && D >= 1024u);
                id<MTLComputePipelineState> p_gu = use_sk4
                    ? e->p_moe_gu_q4a_m1_rt_4r_sk4
                    : (ly->ffn_gate_exps.is_q4a ? e->p_moe_gu_q4a_m1_rt : e->p_moe_gu_q4_k_m1_rt);
                uint32_t tg = (use_sk4 || !ly->ffn_gate_exps.is_q4a) ? 128u : 64u;
                uint32_t rtg = use_sk4 ? 4u : 8u;
                [enc setComputePipelineState:p_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:3];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:4];
                [enc setBuffer:e->b_xn offset:0 atIndex:5];
                [enc setBuffer:e->b_rlogits offset:0 atIndex:6];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:7];
                [enc setBuffer:e->b_top_w offset:0 atIndex:8];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + rtg - 1u) / rtg, topk + 1u, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            }
        });
        rows[nr++] = (rf_row_t){ "moe_gu+topk (8+1 exp)", b, fl, ms, nl };
    }
    {
        double b = 0.0;
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            b += slice_active_bytes(&ly->ffn_down_exps, topk) + slice_active_bytes(&ly->ffn_down_shexp, 1u);
        }
        double fl = 2.0 * (double)nl * (double)(topk + 1u) * (double)D * (double)n_ff;
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t dn_cfg[3] = { D, n_ff, topk };
            for (uint32_t l = 0; l < nl; l++) {
                mcpo_gpu_layer_t *ly = &e->layers[l];
                id<MTLComputePipelineState> p_dn = ly->ffn_down_exps.is_q4a
                    ? e->p_moe_dn_q4a_e3
                    : (ly->ffn_down_exps.ggml_type == GGUF_TYPE_Q6_K ? e->p_moe_dn_q6_k_e3 : e->p_moe_dn_q4_k_e3);
                uint32_t dn_tg = 96u;
                uint32_t dn_rtg = ly->ffn_down_exps.is_q4a ? 4u : 2u;
                [enc setComputePipelineState:p_dn];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:2];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:3];
                [enc setBuffer:e->b_top_ids offset:0 atIndex:4];
                [enc setBuffer:e->b_top_w offset:0 atIndex:5];
                [enc setBuffer:e->b_x offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((D + dn_rtg - 1u) / dn_rtg, 1, 1) threadsPerThreadgroup:MTLSizeMake(dn_tg, 1, 1)];
            }
        });
        rows[nr++] = (rf_row_t){ "moe_dn (8+1 exp)", b, fl, ms, nl };
    }
    {
        double b = slice_active_bytes(&e->output, 1u);
        double fl = 2.0 * (double)cfg->vocab_size * (double)D;
        double ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t rms_cfg[2] = { D, eps_bits };
            [enc setComputePipelineState:e->p_rmsnorm];
            [enc setBytes:rms_cfg length:sizeof(rms_cfg) atIndex:0];
            [enc setBuffer:e->b_x offset:0 atIndex:1];
            [enc setBuffer:e->output_norm.buf offset:e->output_norm.off atIndex:2];
            [enc setBuffer:e->b_xn offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            uint32_t lm_cfg[3] = { cfg->vocab_size, D, 1u };
            uint32_t max_parts = e->output.is_q4a ? ((cfg->vocab_size + 31u) >> 5) : ((cfg->vocab_size + 7u) >> 3);
            if (max_parts < 1u) max_parts = 1u;
            uint32_t cap_parts = e->output.is_q4a ? MCPO_ARGMAX_PARTS : 4096u;
            uint32_t n_parts = max_parts < cap_parts ? max_parts : cap_parts;
            id<MTLComputePipelineState> pf = e->output.is_q4a ? e->p_lm_arg_q4a_nt1 : e->p_lm_arg_q6_k_nt1;
            [enc setComputePipelineState:pf];
            [enc setBytes:lm_cfg length:sizeof(lm_cfg) atIndex:0];
            [enc setBuffer:e->output.buf offset:e->output.off atIndex:1];
            [enc setBuffer:e->b_xn offset:0 atIndex:2];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:3];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_parts, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setComputePipelineState:e->p_argmax2];
            [enc setBytes:&n_parts length:4 atIndex:0];
            [enc setBuffer:e->b_arg_vals offset:0 atIndex:1];
            [enc setBuffer:e->b_arg_idxs offset:0 atIndex:2];
            [enc setBuffer:e->b_arg_out offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        });
        rows[nr++] = (rf_row_t){ "lm_head+rms+argmax2", b, fl, ms, 3u };
    }

    double sum_b = 0.0, sum_fl = 0.0, sum_ms = 0.0;
    uint32_t sum_bar = 0u;
    for (int i = 0; i < nr; i++) {
        sum_b += rows[i].bytes;
        sum_fl += rows[i].flops;
        sum_ms += rows[i].ms;
        sum_bar += rows[i].barriers;
    }
    double bubble_ms = dec_gpu_ms - sum_ms;
    double host_ms = dec_wall_ms - dec_gpu_ms;
    double theo_spec_ms = (sum_b / (spec_bw * 1e9)) * 1e3;
    double theo_emp_ms = (sum_b / (emp_stream_bw * 1e9)) * 1e3;
    double ach_bw_gpu = (sum_b / (dec_gpu_ms * 1e6));
    double ach_bw_wall = (sum_b / (dec_wall_ms * 1e6));

    printf("\n==================== HARDWARE ROOFLINE AUDIT ====================\n");
    printf("Device: %s (metal4=%d, i8=%d, mode=%s, layers=%u [%u GDN + %u GQA], vocab=%u)\n",
           e->dev_name, e->metal4_active, e->metal4_i8_active,
           e->weight_mode == MCPO_W_Q4A ? "Q4A" : "NATIVE", nl, n_gdn, n_gqa, cfg->vocab_size);
    printf("Hardware peaks: spec_BW=%.1f GB/s | emp_STREAM=%.1f GB/s | emp_FP16=%.2f TFLOP/s | emp_INT8=%.2f TOP/s\n",
           spec_bw, emp_stream_bw, emp_f16_tf, emp_i8_tf);
    printf("\n--- M=1 DECODE ROOFLINE (ctx=%u, %u GPU barriers/tok) ---\n", ctx_pos, sum_bar);
    printf("Active traffic: %.2f MB/tok (%.3f GB) | FLOPs: %.3f GFLOP/tok (AI=%.2f FLOP/B)\n",
           sum_b / 1e6, sum_b / 1e9, sum_fl / 1e9, sum_fl / sum_b);
    printf("Theoretical max: %.3f ms (%.1f tok/s @ %.0f GB/s spec) | %.3f ms (%.1f tok/s @ %.1f GB/s STREAM)\n",
           theo_spec_ms, 1e3 / theo_spec_ms, spec_bw, theo_emp_ms, 1e3 / theo_emp_ms, emp_stream_bw);
    printf("Actual E2E GPU : %.3f ms (%.2f tok/s) -> %.1f GB/s (%.1f%% spec, %.1f%% STREAM)\n",
           dec_gpu_ms, 1e3 / dec_gpu_ms, ach_bw_gpu, 100.0 * ach_bw_gpu / spec_bw, 100.0 * ach_bw_gpu / emp_stream_bw);
    printf("Actual E2E Wall: %.3f ms (%.2f tok/s) -> %.1f GB/s (%.1f%% spec, %.1f%% STREAM)\n",
           dec_wall_ms, 1e3 / dec_wall_ms, ach_bw_wall, 100.0 * ach_bw_wall / spec_bw, 100.0 * ach_bw_wall / emp_stream_bw);
    printf("%-24s %8s %7s %8s %7s %7s %7s\n",
           "Phase", "Act_MB", "ISO_ms", "GB/s", "%Spec", "%STRM", "%Step");
    for (int i = 0; i < nr; i++) {
        double gb = rows[i].ms > 0 ? (rows[i].bytes / (rows[i].ms * 1e6)) : 0.0;
        printf("%-24s %8.2f %7.3f %8.1f %6.1f%% %6.1f%% %6.1f%%\n",
               rows[i].name, rows[i].bytes / 1e6, rows[i].ms, gb,
               100.0 * gb / spec_bw, 100.0 * gb / emp_stream_bw, 100.0 * rows[i].ms / dec_wall_ms);
    }
    printf("%-24s %8s %7.3f %8s %7s %7s %6.1f%%\n", "SUM(isolated phases)", "", sum_ms, "", "", "", 100.0 * sum_ms / dec_wall_ms);
    printf("%-24s %8s %7.3f %8s %7s %7s %6.1f%%\n", "dispatch+barrier bubble", "", bubble_ms, "", "", "", 100.0 * bubble_ms / dec_wall_ms);
    printf("%-24s %8s %7.3f %8s %7s %7s %6.1f%%\n", "host submit+sync", "", host_ms, "", "", "", 100.0 * host_ms / dec_wall_ms);
    printf("%-24s %8.2f %7.3f %8.1f %6.1f%% %6.1f%% %6.1f%%\n",
           "TOTAL E2E WALL", sum_b / 1e6, dec_wall_ms, ach_bw_wall,
           100.0 * ach_bw_wall / spec_bw, 100.0 * ach_bw_wall / emp_stream_bw, 100.0);

    uint32_t M_pf = 512u;
    double pf_gpu[5], pf_wall[5];
    for (int r = 0; r < 5; r++) {
        mcpo_metal_reset(e);
        memcpy([e->b_tok_ids contents], ptoks, M_pf * sizeof(int32_t));
        double tw0 = mcpo_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e->queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            uint32_t ecfg[3] = { D, e->tok_embd.ggml_type, rb };
            [enc setComputePipelineState:e->p_embed];
            [enc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
            [enc setBuffer:e->tok_embd.buf offset:e->tok_embd.off atIndex:1];
            [enc setBuffer:e->b_tok_ids offset:0 atIndex:2];
            [enc setBuffer:e->b_x offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((D + 255u) / 256u, M_pf, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_llm_forward(e, enc, M_pf, 1u, 0u, 1, 1, 0, 0);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            pf_gpu[r] = ([cb GPUEndTime] - [cb GPUStartTime]) * 1e3;
        }
        pf_wall[r] = (mcpo_now_sec() - tw0) * 1e3;
    }
    double pf_gpu_ms = median_d(pf_gpu, 5);
    double pf_wall_ms = median_d(pf_wall, 5);
    double pf_flops_dense = 2.0 * (double)M_pf * (
        (double)n_gdn * ((double)D * (double)(qkv_dim + v_dim + 2u * HV) + (double)v_dim * (double)D) +
        (double)n_gqa * ((double)D * (double)(full_q_dim + 2u * kv_dim) + (double)(cfg->n_heads * cfg->head_dim) * (double)D) +
        (double)nl * (double)(cfg->n_experts + 1u) * (double)D);
    double pf_flops_moe = 2.0 * (double)M_pf * (double)nl * (double)(topk + 1u) * 3.0 * (double)n_ff * (double)D;
    double pf_flops_gdn_rec = (double)M_pf * (double)n_gdn * (double)HV * (double)SD * (double)SD * 6.0;
    double pf_flops_gqa_attn = (double)n_gqa * 2.0 * (double)M_pf * (double)M_pf * (double)cfg->n_heads * (double)cfg->head_dim;
    double pf_flops_lm = 2.0 * (double)cfg->vocab_size * (double)D;
    double pf_flops_tot = pf_flops_dense + pf_flops_moe + pf_flops_gdn_rec + pf_flops_gqa_attn + pf_flops_lm;
    int use_i8_pf = e->metal4_i8_active && e->weight_mode == MCPO_W_Q4A;
    double pf_peak_tf = use_i8_pf ? emp_i8_tf : emp_f16_tf;
    double pf_theo_ms = (pf_flops_tot / (pf_peak_tf * 1e12)) * 1e3;
    double pf_ach_tf = pf_flops_tot / (pf_gpu_ms * 1e9);
    printf("\n--- M=512 PREFILL ROOFLINE ---\n");
    printf("Total FLOPs: %.3f TFLOP (dense=%.3f, moe=%.3f, gdn_rec=%.3f, gqa_attn=%.3f)\n",
           pf_flops_tot / 1e12, pf_flops_dense / 1e12, pf_flops_moe / 1e12,
           pf_flops_gdn_rec / 1e12, pf_flops_gqa_attn / 1e12);
    printf("Compute ceiling: %.2f ms (%.0f tok/s @ %.2f TFLOP/s %s)\n",
           pf_theo_ms, 512.0 * 1e3 / pf_theo_ms, pf_peak_tf, use_i8_pf ? "INT8" : "FP16");
    printf("Actual E2E GPU : %.2f ms (%.1f tok/s) -> %.2f TFLOP/s (%.1f%% of %.2f TFLOP/s peak)\n",
           pf_gpu_ms, 512.0 * 1e3 / pf_gpu_ms, pf_ach_tf, 100.0 * pf_ach_tf / pf_peak_tf, pf_peak_tf);
    printf("Actual E2E Wall: %.2f ms (%.1f tok/s)\n", pf_wall_ms, 512.0 * 1e3 / pf_wall_ms);

    double pf_rec_ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
        uint32_t r_cfg[5] = { HK, HV, SD, M_pf, (uint32_t)cfg->gdn_head_tiled };
        int use_8r = e->metal4_active && e->p_gdn_rec_pf128_8r != nil;
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (!ly->is_gdn) continue;
            [enc setComputePipelineState:(use_8r ? e->p_gdn_rec_pf128_8r : e->p_gdn_rec_pf128)];
            [enc setBytes:r_cfg length:sizeof(r_cfg) atIndex:0];
            [enc setBuffer:e->b_conv offset:0 atIndex:1];
            [enc setBuffer:e->b_bg offset:0 atIndex:2];
            [enc setBuffer:ly->ssm_state offset:0 atIndex:3];
            [enc setBuffer:e->b_gdn_raw offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(use_8r ? 4u : 8u, HV, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    });
    double pf_conv_ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
        uint32_t c_cfg[6] = { HK, HV, SD, cfg->ssm_conv_kernel, eps_bits, M_pf };
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (!ly->is_gdn) continue;
            [enc setComputePipelineState:e->p_gdn_conv_pf128];
            [enc setBytes:c_cfg length:sizeof(c_cfg) atIndex:0];
            [enc setBuffer:e->b_qkv offset:0 atIndex:1];
            [enc setBuffer:ly->ssm_conv1d.buf offset:ly->ssm_conv1d.off atIndex:2];
            [enc setBuffer:ly->conv_state offset:0 atIndex:3];
            [enc setBuffer:e->b_conv offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(2u * HK + HV, (M_pf + 15u) / 16u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    });
    double pf_gqa_ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
        uint32_t pf_cfg[6] = { cfg->n_heads, cfg->n_kv_heads, cfg->head_dim, 0u, e->max_ctx, M_pf };
        id<MTLComputePipelineState> p_gqa = (e->metal4_active && e->p_m4_pf_gqa_8h) ? e->p_m4_pf_gqa_8h : e->p_pf_gqa_8h;
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (ly->is_gdn) continue;
            [enc setComputePipelineState:p_gqa];
            [enc setBytes:pf_cfg length:sizeof(pf_cfg) atIndex:0];
            [enc setBuffer:e->b_qrot offset:0 atIndex:1];
            [enc setBuffer:e->b_qfull offset:0 atIndex:2];
            [enc setBuffer:ly->k_cache offset:0 atIndex:3];
            [enc setBuffer:ly->v_cache offset:0 atIndex:4];
            [enc setBuffer:e->b_attn_out offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2u, (M_pf + 1u) / 2u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    });
    double pf_dense_ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (use_i8_pf) {
                encode_i8_quantize64(e, enc, e->b_xn, M_pf * D);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (ly->is_gdn) {
                    encode_i8_gemm_q4a(e, enc, &ly->attn_qkv, e->b_qkv, 0, M_pf, qkv_dim, D, 0u);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_gate, e->b_z, 0, M_pf, v_dim, D, 0u);
                } else {
                    encode_i8_gemm_q4a(e, enc, &ly->attn_q, e->b_qfull, 0, M_pf, full_q_dim, D, 0u);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_k, e->b_kcur, 0, M_pf, kv_dim, D, 0u);
                    encode_i8_gemm_q4a(e, enc, &ly->attn_v, e->b_vcur, 0, M_pf, kv_dim, D, 0u);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_i8_quantize64(e, enc, e->b_attn_out, M_pf * (ly->is_gdn ? v_dim : cfg->n_heads * cfg->head_dim));
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (ly->is_gdn) encode_i8_gemm_q4a(e, enc, &ly->ssm_out, e->b_x, 0, M_pf, D, v_dim, 1u);
                else encode_i8_gemm_q4a(e, enc, &ly->attn_o, e->b_x, 0, M_pf, D, cfg->n_heads * cfg->head_dim, 1u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                if (ly->is_gdn) {
                    encode_gemv_or_gemm(e, enc, &ly->attn_qkv, e->b_xn, 0, e->b_qkv, 0, M_pf, qkv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_gate, e->b_xn, 0, e->b_z, 0, M_pf, v_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->ssm_out, e->b_gdn_out, 0, e->b_x, 0, M_pf, D, v_dim, 1u);
                } else {
                    encode_gemv_or_gemm(e, enc, &ly->attn_q, e->b_xn, 0, e->b_qfull, 0, M_pf, full_q_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_k, e->b_xn, 0, e->b_kcur, 0, M_pf, kv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_v, e->b_xn, 0, e->b_vcur, 0, M_pf, kv_dim, D, 0u);
                    encode_gemv_or_gemm(e, enc, &ly->attn_o, e->b_attn_out, 0, e->b_x, 0, M_pf, D, cfg->n_heads * cfg->head_dim, 1u);
                }
            }
        }
    });
    double pf_moe_ms = time_cb_gpu_ms(e, 0, ^(id<MTLComputeCommandEncoder> enc) {
        uint32_t dn_tile_n = e->metal4_active ? 128u : 64u;
        uint32_t b_cfg[6] = { M_pf, cfg->n_experts, topk, n_ff, D, dn_tile_n };
        uint32_t gu_cfg[3] = { n_ff, D, topk };
        uint32_t dn_cfg[3] = { D, n_ff, topk };
        uint32_t sgu_cfg[4] = { M_pf, n_ff, D, topk };
        uint32_t sdn_cfg[4] = { M_pf, D, n_ff, topk };
        uint32_t red_cfg[4] = { D, M_pf, topk, 0u };
        [enc setComputePipelineState:e->p_moe_bucket_tiles];
        [enc setBytes:b_cfg length:sizeof(b_cfg) atIndex:0];
        [enc setBuffer:e->b_top_ids offset:0 atIndex:1];
        [enc setBuffer:e->b_bucket_tok offset:0 atIndex:2];
        [enc setBuffer:e->b_bucket_slot offset:0 atIndex:3];
        [enc setBuffer:e->b_work_tiles offset:0 atIndex:4];
        [enc setBuffer:e->b_ind_gu offset:0 atIndex:5];
        [enc setBuffer:e->b_ind_dn offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        for (uint32_t l = 0; l < nl; l++) {
            mcpo_gpu_layer_t *ly = &e->layers[l];
            if (use_i8_pf && ly->ffn_gate_exps.is_q4a) {
                encode_i8_quantize64(e, enc, e->b_xn, M_pf * D);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:e->p_m4_i8_pf_shexp_gu_q4a];
                [enc setBytes:sgu_cfg length:sizeof(sgu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_shexp.buf offset:ly->ffn_gate_shexp.off atIndex:1];
                [enc setBuffer:ly->ffn_up_shexp.buf offset:ly->ffn_up_shexp.off atIndex:2];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:3];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:4];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((n_ff + 31u) / 32u, (M_pf + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:e->p_m4_i8_pf_moe_gu_q4a];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:3];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:5];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:6];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:7];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_i8_quantize64(e, enc, e->b_moe_act, M_pf * (topk + 1u) * n_ff);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:e->p_m4_i8_pf_moe_dn_q4a];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:2];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:3];
                [enc setBuffer:e->b_top_w offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:5];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:6];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:7];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:e->p_m4_i8_pf_shexp_dn_q4a];
                [enc setBytes:sdn_cfg length:sizeof(sdn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_shexp.buf offset:ly->ffn_down_shexp.off atIndex:1];
                [enc setBuffer:e->b_i8_codes offset:0 atIndex:2];
                [enc setBuffer:e->b_i8_scales offset:0 atIndex:3];
                [enc setBuffer:e->b_top_w offset:0 atIndex:4];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((D + 127u) / 128u, (M_pf + 31u) / 32u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                id<MTLComputePipelineState> p_gu = ly->ffn_gate_exps.is_q4a
                    ? (e->metal4_active ? e->p_m4_pf_moe_gu_q4a : e->p_pf_moe_gu_q4a)
                    : (e->metal4_active ? e->p_m4_pf_moe_gu_q4_k : e->p_pf_moe_gu_q4_k);
                id<MTLComputePipelineState> p_dn = ly->ffn_down_exps.is_q4a
                    ? (e->metal4_active ? e->p_m4_pf_moe_dn_q4a : e->p_pf_moe_dn_q4a)
                    : (e->metal4_active ? e->p_m4_pf_moe_dn_q6_k : e->p_pf_moe_dn_q6_k);
                [enc setComputePipelineState:p_gu];
                [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_gate_exps.buf offset:ly->ffn_gate_exps.off atIndex:1];
                [enc setBuffer:ly->ffn_up_exps.buf offset:ly->ffn_up_exps.off atIndex:2];
                [enc setBuffer:e->b_xn offset:0 atIndex:3];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:5];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:6];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:p_dn];
                [enc setBytes:dn_cfg length:sizeof(dn_cfg) atIndex:0];
                [enc setBuffer:ly->ffn_down_exps.buf offset:ly->ffn_down_exps.off atIndex:1];
                [enc setBuffer:e->b_moe_act offset:0 atIndex:2];
                [enc setBuffer:e->b_top_w offset:0 atIndex:3];
                [enc setBuffer:e->b_bucket_tok offset:0 atIndex:4];
                [enc setBuffer:e->b_bucket_slot offset:0 atIndex:5];
                [enc setBuffer:e->b_work_tiles offset:0 atIndex:6];
                [enc setBuffer:e->b_slot_out offset:0 atIndex:7];
                [enc dispatchThreadgroupsWithIndirectBuffer:e->b_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            [enc setComputePipelineState:e->p_moe_reduce_add];
            [enc setBytes:red_cfg length:sizeof(red_cfg) atIndex:0];
            [enc setBuffer:e->b_slot_out offset:0 atIndex:1];
            [enc setBuffer:e->b_shexp_out offset:0 atIndex:2];
            [enc setBuffer:e->b_top_w offset:0 atIndex:3];
            [enc setBuffer:e->b_x offset:0 atIndex:4];
            [enc dispatchThreads:MTLSizeMake(D >> 2, M_pf, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    });
    printf("  Prefill phase breakdown: dense=%.2f ms (%.1f%%, %.2f TF/s) | moe=%.2f ms (%.1f%%, %.2f TF/s) | gdn_conv=%.2f ms (%.1f%%) | gdn_rec=%.2f ms (%.1f%%) | gqa_attn=%.2f ms (%.1f%%, %.2f TF/s) | other/bubble=%.2f ms (%.1f%%)\n",
           pf_dense_ms, 100.0 * pf_dense_ms / pf_gpu_ms, pf_dense_ms > 0 ? (pf_flops_dense / (pf_dense_ms * 1e9)) : 0.0,
           pf_moe_ms, 100.0 * pf_moe_ms / pf_gpu_ms, pf_moe_ms > 0 ? (pf_flops_moe / (pf_moe_ms * 1e9)) : 0.0,
           pf_conv_ms, 100.0 * pf_conv_ms / pf_gpu_ms,
           pf_rec_ms, 100.0 * pf_rec_ms / pf_gpu_ms,
           pf_gqa_ms, 100.0 * pf_gqa_ms / pf_gpu_ms, pf_gqa_ms > 0 ? (pf_flops_gqa_attn / (pf_gqa_ms * 1e9)) : 0.0,
           pf_gpu_ms - (pf_dense_ms + pf_moe_ms + pf_conv_ms + pf_rec_ms + pf_gqa_ms),
           100.0 * (pf_gpu_ms - (pf_dense_ms + pf_moe_ms + pf_conv_ms + pf_rec_ms + pf_gqa_ms)) / pf_gpu_ms);
    printf("=================================================================\n\n");
    free(ptoks);
    return 0;
}
