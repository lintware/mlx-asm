#ifndef MLX_ASM_MINICPMO_H
#define MLX_ASM_MINICPMO_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "tokenizer.h"

typedef enum {
    MCPO_W_NATIVE = 0,
    MCPO_W_Q4A = 1
} mcpo_weight_mode_t;

typedef enum {
    MCPO_M4_AUTO = 0,
    MCPO_M4_OFF = 1,
    MCPO_M4_ON = 2
} mcpo_metal4_mode_t;

typedef struct {
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t n_ff_exp;
    uint32_t n_ff_shexp;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_state_size;
    uint32_t ssm_group_count;
    uint32_t ssm_dt_rank;
    uint32_t ssm_inner_size;
    uint32_t full_attn_interval;
    uint32_t rope_dim;
    uint32_t rope_sections[4];
    float rope_theta;
    float rms_eps;
    uint32_t context_len;
    uint32_t vocab_size;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
    int gdn_head_tiled;
    int norm_add_one;
    uint32_t n_gdn_layers;
    uint32_t n_attn_layers;
} mcpo_llm_cfg_t;

typedef struct {
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t patch_size;
    uint32_t image_size;
    uint32_t pos_grid;
    uint32_t insert_layer_id;
    uint32_t merger_ff;
    uint32_t mm_dim;
    uint32_t out_dim;
    float ln_eps;
    float norm_mean[3];
    float norm_std[3];
} mcpo_vision_cfg_t;

typedef struct {
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t n_ff;
    uint32_t n_mel;
    uint32_t n_fft_bins;
    uint32_t max_source_pos;
    uint32_t pool_step;
    uint32_t out_dim;
    float ln_eps;
    const float *mel_filters;
} mcpo_audio_cfg_t;

typedef struct {
    uint32_t max_ctx;
    uint32_t max_batch;
    mcpo_weight_mode_t weight_mode;
    mcpo_metal4_mode_t metal4_mode;
    const char *shader_dir;
    const char *vision_path;
    const char *audio_path;
    int n_threads;
} mcpo_opts_t;

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    int max_tokens;
    uint64_t seed;
    int sam_k;
} mcpo_gen_params_t;

typedef struct {
    size_t prompt_tokens;
    int gen_tokens;
    double load_sec;
    double prefill_sec;
    double ttft_sec;
    double decode_sec;
    double prefill_tps;
    double decode_tps;
    double vision_sec;
    double audio_sec;
    double peak_rss_mb;
    double peak_phys_mb;
    int stop_reason;
    int sam_steps;
    double sam_accept_mean;
} mcpo_gen_stats_t;

typedef int (*mcpo_token_cb)(int32_t token_id, const char *piece, size_t piece_len,
                             int n_gen, double elapsed_sec, void *user_ctx);

typedef struct mcpo_cpu_llm mcpo_cpu_llm_t;
typedef struct mcpo_cpu_vision mcpo_cpu_vision_t;
typedef struct mcpo_cpu_audio mcpo_cpu_audio_t;

double mcpo_now_sec(void);
void mcpo_get_mem_mb(double *rss_mb, double *phys_mb);

float mcpo_fp16_to_f32(uint16_t h);
uint16_t mcpo_f32_to_fp16(float f);
float mcpo_bf16_to_f32(uint16_t b);

size_t mcpo_ggml_row_bytes(uint32_t ggml_type, size_t k);
void mcpo_dequant_row(const void *src, uint32_t ggml_type, size_t k, float *dst);

size_t mcpo_q4a_padded_rows(size_t n_rows);
size_t mcpo_q4a_matrix_bytes(size_t n_rows, size_t k);
void mcpo_quantize_rows_to_q4a(const void *src, uint32_t ggml_type,
                               size_t n_rows, size_t k,
                               size_t strip_idx, uint8_t *dst_q4a);
void mcpo_quantize_matrix_to_q4a(const void *src, uint32_t ggml_type,
                                 size_t n_rows, size_t k, uint8_t *dst_q4a);
void mcpo_dequant_row_q4a(const uint8_t *src_q4a, size_t n_rows, size_t k,
                          size_t row, float *dst);

int mcpo_parse_llm_cfg(const gguf_file_t *g, mcpo_llm_cfg_t *cfg);
int mcpo_parse_vision_cfg(const gguf_file_t *g, mcpo_vision_cfg_t *cfg);
int mcpo_parse_audio_cfg(const gguf_file_t *g, mcpo_audio_cfg_t *cfg);

int mcpo_llm_layer_is_gdn(const mcpo_llm_cfg_t *cfg, uint32_t layer);
int mcpo_sample_token(const float *logits, uint32_t vocab_size,
                      const mcpo_gen_params_t *p, uint64_t *rng_state);

size_t mcpo_format_chat_prompt(const char *system_msg, const char *user_msg,
                               int enable_thinking, char *out, size_t cap);

int mcpo_load_wav_16k(const char *path, float **out_pcm, size_t *out_n);
int mcpo_audio_wav_to_mel(const float *pcm, size_t n_samples,
                          const float *mel_filters, uint32_t n_mel, uint32_t n_fft_bins,
                          float **out_mel, uint32_t *out_frames);
int mcpo_load_image_ppm(const char *path, uint8_t **out_rgb, uint32_t *out_w, uint32_t *out_h);
void mcpo_preprocess_image_rgb(const uint8_t *rgb, uint32_t src_w, uint32_t src_h,
                               uint32_t dst_h, uint32_t dst_w,
                               const float mean[3], const float stdv[3],
                               float *out_chw);

mcpo_cpu_llm_t *mcpo_cpu_llm_create(const char *gguf_path, uint32_t max_ctx);
void mcpo_cpu_llm_destroy(mcpo_cpu_llm_t *ctx);
void mcpo_cpu_llm_reset(mcpo_cpu_llm_t *ctx);
const mcpo_llm_cfg_t *mcpo_cpu_llm_cfg(const mcpo_cpu_llm_t *ctx);
int mcpo_cpu_llm_forward_tokens(mcpo_cpu_llm_t *ctx, const int32_t *tokens, size_t n_tok,
                                float *out_logits);
int mcpo_cpu_llm_forward_embeds(mcpo_cpu_llm_t *ctx, const float *embeds, size_t n_tok,
                                float *out_logits);
int mcpo_cpu_llm_embed_token(const mcpo_cpu_llm_t *ctx, int32_t token_id, float *out_emb);

mcpo_cpu_vision_t *mcpo_cpu_vision_create(const char *gguf_path);
void mcpo_cpu_vision_destroy(mcpo_cpu_vision_t *ctx);
const mcpo_vision_cfg_t *mcpo_cpu_vision_cfg(const mcpo_cpu_vision_t *ctx);
int mcpo_cpu_vision_encode(const mcpo_cpu_vision_t *ctx, const float *pixel_chw,
                           uint32_t img_h, uint32_t img_w,
                           float **out_embeds, uint32_t *out_tokens);

mcpo_cpu_audio_t *mcpo_cpu_audio_create(const char *gguf_path);
void mcpo_cpu_audio_destroy(mcpo_cpu_audio_t *ctx);
const mcpo_audio_cfg_t *mcpo_cpu_audio_cfg(const mcpo_cpu_audio_t *ctx);
int mcpo_cpu_audio_encode_mel(const mcpo_cpu_audio_t *ctx, const float *mel,
                              uint32_t n_frames, float **out_embeds, uint32_t *out_tokens);

#ifdef AI_HAS_METAL

typedef struct mcpo_metal_engine mcpo_metal_engine_t;

mcpo_metal_engine_t *mcpo_metal_create(const char *gguf_path, const mcpo_opts_t *opts);
void mcpo_metal_destroy(mcpo_metal_engine_t *eng);
void mcpo_metal_reset(mcpo_metal_engine_t *eng);
const mcpo_llm_cfg_t *mcpo_metal_llm_cfg(const mcpo_metal_engine_t *eng);
const ai_tokenizer_t *mcpo_metal_tokenizer(const mcpo_metal_engine_t *eng);
const char *mcpo_metal_device_name(const mcpo_metal_engine_t *eng);
int mcpo_metal_is_metal4(const mcpo_metal_engine_t *eng);
double mcpo_metal_load_sec(const mcpo_metal_engine_t *eng);
uint64_t mcpo_metal_weight_bytes(const mcpo_metal_engine_t *eng);
int mcpo_metal_has_vision(const mcpo_metal_engine_t *eng);
int mcpo_metal_has_audio(const mcpo_metal_engine_t *eng);

int mcpo_metal_prefill_tokens(mcpo_metal_engine_t *eng, const int32_t *tokens, size_t n_tok,
                              int32_t *out_next_tok);
int mcpo_metal_prefill_embeds(mcpo_metal_engine_t *eng, const float *embeds, size_t n_tok,
                              int32_t *out_next_tok);
int mcpo_metal_embed_tokens(const mcpo_metal_engine_t *eng, const int32_t *tokens, size_t n_tok,
                            float *out_embeds);
int mcpo_metal_decode_step(mcpo_metal_engine_t *eng, int32_t token_id, int32_t *out_next_tok);
int mcpo_metal_get_logits(mcpo_metal_engine_t *eng, float *out_logits);
int mcpo_metal_generate(mcpo_metal_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                        const mcpo_gen_params_t *params, mcpo_token_cb cb, void *user_ctx,
                        mcpo_gen_stats_t *out_stats);
int mcpo_metal_generate_batch(mcpo_metal_engine_t *eng, uint32_t batch_size,
                              const int32_t *prompt_ids, size_t n_prompt,
                              int max_tokens, int32_t *out_tokens,
                              double *out_prefill_sec, double *out_decode_sec,
                              double *out_decode_tps);

int mcpo_metal_vision_encode(mcpo_metal_engine_t *eng, const float *pixel_chw,
                             uint32_t img_h, uint32_t img_w,
                             float **out_embeds, uint32_t *out_tokens, double *out_sec);
int mcpo_metal_audio_encode_mel(mcpo_metal_engine_t *eng, const float *mel, uint32_t n_frames,
                                float **out_embeds, uint32_t *out_tokens, double *out_sec);
int mcpo_metal_audio_encode_wav(mcpo_metal_engine_t *eng, const char *wav_path,
                                float **out_embeds, uint32_t *out_tokens, double *out_sec);
int mcpo_metal_bench_kernels(mcpo_metal_engine_t *eng);
int mcpo_metal_bench_roofline(mcpo_metal_engine_t *eng);

#endif

#endif
