#ifndef MLX_ASM_GLIMMER_H
#define MLX_ASM_GLIMMER_H

#include <stddef.h>
#include <stdint.h>

#ifdef AI_HAS_METAL

#define GLIMMER_MAX_DRAFT_TARGET_LAYERS 16
#define GLIMMER_MAX_EOS 16

typedef struct glimmer_engine glimmer_engine_t;

typedef struct {
    float    temperature;
    float    top_p;
    int      top_k;
    int      max_tokens;
    uint64_t seed;
} glimmer_gen_params_t;

typedef struct {
    size_t prompt_tokens;
    size_t cached_tokens;
    int    gen_tokens;
    double prefill_sec;
    double decode_sec;
    double prefill_tps;
    double decode_tps;
    double gpu_decode_tps;
    double accept_rate;
    double mean_accept;
    int    stop_reason; /* 0 = length, 1 = eos, 2 = aborted */
} glimmer_gen_stats_t;

typedef int (*glimmer_token_cb)(int32_t token_id, const char *piece, size_t piece_len,
                                int n_gen, double elapsed_sec, void *user_ctx);

typedef struct {
    char     model_type[64];
    char     text_model_type[64];
    char     prefix[32];        /* "language_model.model." or "model." */
    char     head_prefix[32];   /* "lm_head." or "language_model.lm_head." or "model.embed_tokens." */
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t sliding_window;
    uint32_t max_pos_emb;
    float    rms_norm_eps;
    float    post_norm_eps;
    float    qk_scale_factor;
    double   output_multiplier;
    float    logit_softcap;
    float    rope_theta;
    int      quant_bits;
    int      quant_group_size;
    char     quant_mode[32];
    uint32_t n_quant_overrides;
    uint32_t n_tensors;
    uint32_t n_shards;
    int32_t  bos_id;
    int32_t  pad_id;
    int32_t  eos_ids[GLIMMER_MAX_EOS];
    uint32_t n_eos;
    int      tie_word_embeddings;
} glimmer_model_desc_t;

typedef struct {
    char     quant_method[32];
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t sliding_window;
    uint32_t block_size;
    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    int32_t  mask_token_id;
    float    rms_norm_eps;
    float    rope_theta;
    int      is_causal;
    int      quant_bits;
    int      quant_group_size;
    uint32_t target_layer_ids[GLIMMER_MAX_DRAFT_TARGET_LAYERS];
    uint32_t n_target_layers;
    int32_t  eos_ids[GLIMMER_MAX_EOS];
    uint32_t n_eos;
    uint32_t n_tensors;
    uint32_t n_fq4_matrices;
    uint32_t n_bf16_tensors;
} glimmer_draft_desc_t;

/* Header-only inspection (no GPU weight upload; safe on memory-constrained CI/hosts) */
int glimmer_is_model_dir(const char *path);
int glimmer_inspect_model_dir(const char *model_dir, glimmer_model_desc_t *out);
int glimmer_inspect_draft_dir(const char *draft_dir, glimmer_draft_desc_t *out);

/* Engine lifecycle */
glimmer_engine_t *glimmer_engine_create(const char *model_dir, const char *shader_path,
                                        const char *draft_dir, uint32_t max_ctx, int n_draft);
void              glimmer_engine_destroy(glimmer_engine_t *eng);

uint32_t          glimmer_engine_max_ctx(const glimmer_engine_t *eng);
uint32_t          glimmer_engine_vocab_size(const glimmer_engine_t *eng);
const char       *glimmer_engine_device_name(const glimmer_engine_t *eng);
const char       *glimmer_engine_quant_name(const glimmer_engine_t *eng);
int               glimmer_engine_has_draft(const glimmer_engine_t *eng);
int               glimmer_engine_n_draft(const glimmer_engine_t *eng);
int32_t           glimmer_engine_bos_id(const glimmer_engine_t *eng);
int               glimmer_engine_is_eos(const glimmer_engine_t *eng, int32_t id);
int32_t           glimmer_engine_find_token(const glimmer_engine_t *eng, const char *s, size_t len);
size_t            glimmer_engine_tokenize(const glimmer_engine_t *eng, const char *text, size_t len,
                                          int32_t *out_ids, size_t max_out, int allow_special);
size_t            glimmer_engine_detokenize(const glimmer_engine_t *eng, int32_t id,
                                            char *buf, size_t cap);
const float      *glimmer_engine_last_logits(const glimmer_engine_t *eng, uint32_t *out_vocab);

int glimmer_engine_generate(glimmer_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                            const glimmer_gen_params_t *params, glimmer_token_cb cb, void *user_ctx,
                            glimmer_gen_stats_t *out_stats);

/* CLI / HTTP server entry points */
int mlxasm_run_glimmer(const char *model_dir, const char *shader_path, const char *draft_dir,
                       const char *prompt, int max_new, int raw, int n_draft, uint32_t max_ctx);
int mlxasm_serve_glimmer(const char *model_dir, const char *shader_path, const char *draft_dir,
                         const char *host, int port, uint32_t max_ctx, int n_draft);

/* Low-level Metal kernel test harness for tests/test_glimmer.c */
typedef struct glimmer_test_ctx glimmer_test_ctx_t;

glimmer_test_ctx_t *glimmer_test_ctx_create(const char *shader_path);
void                glimmer_test_ctx_destroy(glimmer_test_ctx_t *ctx);

int glimmer_test_affine_matvec(glimmer_test_ctx_t *ctx, int bits, int group_size, int scale_dtype,
                               const uint32_t *w_packed, const void *scales, const void *biases,
                               const float *x, float *y, uint32_t N, uint32_t K);
int glimmer_test_affine_op_off(glimmer_test_ctx_t *ctx, int bits, int group_size, int scale_dtype,
                               const uint32_t *w_packed, const void *scales, const void *biases,
                               const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                               uint32_t w_byte_off, uint32_t s_byte_off);
int glimmer_test_affine_h_op_off(glimmer_test_ctx_t *ctx, int bits, int group_size, int scale_dtype,
                                 const uint32_t *w_packed, const void *scales, const void *biases,
                                 const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                                 uint32_t w_byte_off, uint32_t s_byte_off);
int glimmer_test_affine_embed(glimmer_test_ctx_t *ctx, int bits, int group_size, int scale_dtype,
                              const uint32_t *w_packed, const void *scales, const void *biases,
                              const int32_t *tokens, float *out, uint32_t T, uint32_t vocab, uint32_t hidden);
int glimmer_test_fq4_matvec(glimmer_test_ctx_t *ctx, int group_size,
                            const uint8_t *w_packed, const uint16_t *scales_f16, const uint16_t *offsets_f16,
                            const float *x, float *y, uint32_t N, uint32_t K);
int glimmer_test_fq4_op_off(glimmer_test_ctx_t *ctx, int group_size,
                            const uint8_t *w_packed, const uint16_t *scales_f16, const uint16_t *offsets_f16,
                            const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                            uint32_t w_byte_off);
int glimmer_test_affine4_n16_sb_h(glimmer_test_ctx_t *ctx,
                                  const uint32_t *w_packed, const uint16_t *scales_bf16, const uint16_t *biases_bf16,
                                  const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                                  uint32_t w_byte_off, uint32_t s_byte_off);
int glimmer_test_fq4_ks4_h(glimmer_test_ctx_t *ctx, int group_size,
                           const uint8_t *w_packed, const uint16_t *scales_f16, const uint16_t *offsets_f16,
                           const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                           uint32_t w_byte_off);
int glimmer_test_draft_attn_sk(glimmer_test_ctx_t *ctx,
                               const float *q, const uint16_t *kv_bf16, const float *blk_k, const float *blk_v,
                               float *out, uint32_t rows, uint32_t ctx_len, uint32_t n_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t sliding_window, int is_causal, uint32_t n_splits);
int glimmer_test_gated_attn_sk(glimmer_test_ctx_t *ctx,
                               const float *q, const float *k_cache, const float *v_cache, const float *gate,
                               float *out, uint32_t q_pos, uint32_t n_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t sliding_window, uint32_t n_splits);
int glimmer_test_rmsnorm(glimmer_test_ctx_t *ctx, int mode, int w_dtype,
                         const float *x, const void *w, float *out,
                         uint32_t T, uint32_t hidden, float eps);
int glimmer_test_qk_norm_scale(glimmer_test_ctx_t *ctx, const float *q_in, const float *k_in,
                               float *q_out, float *k_out,
                               uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                               float eps, float qk_scale);
int glimmer_test_rope_half_split(glimmer_test_ctx_t *ctx, const float *in, float *out,
                                 uint32_t T, uint32_t n_heads, uint32_t head_dim,
                                 uint32_t start_pos, float rope_theta);
int glimmer_test_gated_attn(glimmer_test_ctx_t *ctx,
                            const float *q, const float *k_cache, const float *v_cache, const float *gate,
                            float *out, uint32_t q_pos, uint32_t n_heads, uint32_t n_kv_heads,
                            uint32_t head_dim, uint32_t sliding_window);
int glimmer_test_swiglu(glimmer_test_ctx_t *ctx, const float *gate, const float *up, float *out, uint32_t n);
int glimmer_test_softcap(glimmer_test_ctx_t *ctx, float *logits, uint32_t n,
                         double output_multiplier, float softcap);
uint32_t glimmer_test_mg_metal4_caps(glimmer_test_ctx_t *ctx);
int glimmer_test_mg_q4_single(glimmer_test_ctx_t *ctx, int impl_kind, int is_gs64,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t xsum_s64, uint32_t sk,
                              uint32_t apply_softcap, float mult, float softcap,
                              const uint8_t *wp, const uint16_t *wso_f16,
                              const uint16_t *x_bf16, const float *x_sum, float *y_out);
int glimmer_test_mg_q4_multi(glimmer_test_ctx_t *ctx, int impl_kind,
                             uint32_t M, uint32_t K, uint32_t n_projs, const uint32_t *Ns, uint32_t sk,
                             const uint8_t *const *wps, const uint16_t *const *wsos_f16,
                             const uint16_t *x_bf16, const float *x_sum, float *const *ys_out);
int glimmer_test_mg_q4_gu(glimmer_test_ctx_t *ctx, int impl_kind,
                          uint32_t M, uint32_t N, uint32_t K,
                          const uint8_t *wpg, const uint16_t *wsog_f16,
                          const uint8_t *wpu, const uint16_t *wsou_f16,
                          const uint16_t *x_bf16, const float *x_sum,
                          uint16_t *out_bf16, float *x_sum_out);
int glimmer_test_mg_attn_prefill(glimmer_test_ctx_t *ctx, int use_m4,
                                 uint32_t M, uint32_t base_pos, uint32_t is_sliding,
                                 const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
                                 const float *gate, uint16_t *out_bf16, float *x_sum_out);
int glimmer_test_mg_lm_argmax(glimmer_test_ctx_t *ctx, int use_m4,
                              uint32_t M, uint32_t V, uint32_t K,
                              float mult, float softcap,
                              const uint8_t *wp, const uint16_t *wso_f16,
                              const uint16_t *x_bf16, const float *x_sum, uint32_t *arg_out);
int glimmer_test_mg_attn_8row(glimmer_test_ctx_t *ctx, int use_8row, uint32_t is_q4,
                              uint32_t M, uint32_t base_pos, uint32_t is_sliding,
                              uint32_t use_tree_mask, const uint32_t *pos_buf, const uint32_t *tree_msk,
                              const float *q, const float *k_in, const float *v_in,
                              const float *gate, uint16_t *out_bf16, float *x_sum_out);
int glimmer_test_mg_attn_batch_m1(glimmer_test_ctx_t *ctx, int use_batch, uint32_t is_q4,
                                  uint32_t nAct, const uint32_t *positions, uint32_t is_sliding,
                                  const float *q, const float *k_hist, const float *v_hist,
                                  const float *gate, uint16_t *out_bf16, float *x_sum_out);

#endif /* AI_HAS_METAL */
#endif
