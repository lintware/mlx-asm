#ifndef MLX_ASM_PIXRENDERER_H
#define MLX_ASM_PIXRENDERER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PIXR_ROLE_FIRST_FRAME 0u
#define PIXR_ROLE_STRUCTURE 1u
#define PIXR_ROLE_VIDEO 2u
#define PIXR_ROLE_NO_REFERENCE 3u
#define PIXR_ROLE_NO_STRUCTURE 4u
#define PIXR_ROLE_REFERENCE_IMAGE 5u

#define PIXR_REF_POSITION 0u
#define PIXR_VIDEO_POSITION 16u
#define PIXR_MAX_RANGES 8u
#define PIXR_MAX_WRITES 4u
#define PIXR_MAX_STEPS 8u
#define PIXR_MAX_INTERVAL_MAPS 16u

typedef enum {
    PIXR_W_FP16 = 0,
    PIXR_W_BF16 = 1,
    PIXR_W_Q8_G32 = 2,
    PIXR_W_Q8_MLX = 3
} pixr_weight_mode_t;

typedef enum {
    PIXR_KV_FP16 = 0,
    PIXR_KV_BF16 = 1,
    PIXR_KV_Q8 = 2
} pixr_kv_mode_t;

typedef enum {
    PIXR_M4_AUTO = 0,
    PIXR_M4_OFF = 1,
    PIXR_M4_ON = 2
} pixr_metal4_mode_t;

typedef struct {
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t num_heads;
    uint32_t num_layers;
    uint32_t latent_dim;
    uint32_t text_dim;
    uint32_t text_tokens;
    uint32_t time_dim;
    uint32_t latent_h;
    uint32_t latent_w;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t frame_tokens;
    uint32_t head_dim;
    uint32_t time_rope_dim;
    uint32_t space_rope_dim;
    uint32_t num_basis;
    float shift;
    float eps;
    float last_step;
    uint32_t window_latents;
    uint32_t block_frames;
    uint32_t recent_frames;
    uint32_t max_distance;
    uint32_t num_steps[2];
    uint32_t fast_num_steps[2];
    uint32_t fast_recent_frames;
    int is_converted;
    int converted_bits;
} pixr_config_t;

typedef struct {
    uint32_t start;
    uint32_t count;
} pixr_range_t;

typedef struct {
    uint32_t dst_start;
    uint32_t src_start;
    uint32_t count;
} pixr_write_seg_t;

typedef struct {
    uint32_t block_frames;
    uint32_t recent_frames;
    uint32_t slot_frames;
    uint32_t ring_frames;
    uint32_t allocated_slots;
    uint32_t total_kv_frames;
    uint32_t total_kv_tokens;
    uint32_t frame_tokens;
    int has_max_distance;
    uint32_t max_distance;
    uint32_t offset;
    uint32_t n_writes;
    pixr_write_seg_t writes[PIXR_MAX_WRITES];
    uint32_t n_reads;
    pixr_range_t reads[PIXR_MAX_RANGES];
} pixr_mem_plan_t;

typedef struct {
    pixr_weight_mode_t weight_mode;
    pixr_kv_mode_t kv_mode;
    pixr_metal4_mode_t metal4_mode;
    int gemm_variant;
    int fa_variant;
    int use_residency;
    int profile_passes;
} pixr_engine_opts_t;

typedef struct {
    const float *text;
    uint32_t text_len;
    const uint8_t *first_frame_rgb;
    const uint8_t *reference_image_rgb;
    float strength;
    uint64_t seed;
    int32_t num_frames;
    int fast;
    const float *noise;
    uint32_t noise_frames;
    const float *structure_noise;
    uint32_t structure_noise_frames;
} pixr_stream_opts_t;

typedef struct {
    double total_ms;
    double save_ms;
    double structure_enc_ms;
    double structure_dit_ms;
    double denoise_ms;
    double readout_ms;
    uint32_t out_frames;
} pixr_block_stats_t;

typedef struct {
    char dtype[16];
    uint32_t ndim;
    uint64_t shape[8];
    size_t nbytes;
    void *data;
} pixr_array_t;

void pixr_config_defaults(pixr_config_t *cfg);
int pixr_read_config(const char *weights_dir, pixr_config_t *cfg);
void pixr_engine_opts_defaults(pixr_engine_opts_t *opt);

uint32_t pixr_interval_times(uint32_t num_steps, float shift, float last_step, float *out_times);
float pixr_model_time(float value);
float pixr_structure_relaxation(float strength);
void pixr_sinusoidal_embedding(uint32_t dim, float position, float *out);
void pixr_interval_coefficients(float start, float end, uint32_t num_basis, float shift, float *out);
uint32_t pixr_head_intervals(const pixr_config_t *cfg, float out_pairs[][2], uint32_t max_pairs);
void pixr_contract_interval_head(const uint16_t *basis_w_bf16, const uint16_t *basis_b_bf16,
                                 uint32_t dim, uint32_t out_dim, uint32_t num_basis, float shift,
                                 const float pairs[][2], uint32_t n_pairs,
                                 float *out_map_w, float *out_map_b);

void pixr_rotary_frames(uint32_t head_dim, uint32_t grid_h, uint32_t grid_w,
                        const uint32_t *positions, uint32_t n_pos,
                        float *out_cos, float *out_sin);
void pixr_rotary_time_turn(uint32_t head_dim, uint32_t offset, float *out_cos, float *out_sin);

void pixr_mem_plan_init(pixr_mem_plan_t *p, uint32_t frame_tokens, uint32_t block_frames,
                        uint32_t recent_frames, int has_max_distance, uint32_t max_distance,
                        int32_t total_latent_frames);
void pixr_mem_plan_reference(pixr_mem_plan_t *p);
int pixr_mem_plan_structure(pixr_mem_plan_t *p, uint32_t block, uint32_t frames, uint32_t *out_new_offset);
void pixr_mem_plan_video(pixr_mem_plan_t *p, uint32_t block, uint32_t frames);

void pixr_randn_fill(uint64_t *rng_state, float *out, size_t n);
int pixr_npz_load(const char *npz_path, const char *member_name, pixr_array_t *out);
void pixr_array_free(pixr_array_t *arr);

double pixr_psnr_f32(const float *got, const float *want, size_t n);
double pixr_psnr_u8(const uint8_t *got, const uint8_t *want, size_t n);
double pixr_cosine_f32(const float *got, const float *want, size_t n);
float pixr_max_abs_f32(const float *got, const float *want, size_t n);

void pixr_cpu_adaln(const float *x, const float *shift, const float *scale,
                    uint32_t rows, uint32_t dim, uint32_t frame_tokens, float eps, float *out);
void pixr_cpu_rms_rope_heads(const float *x, const float *weight, const float *cos_tab,
                             const float *sin_tab, uint32_t rows, uint32_t dim,
                             uint32_t heads, float eps, float *out);
void pixr_cpu_quantize_kv_row(const float *x, uint32_t head_dim, uint32_t paired_channels,
                              int8_t *out_q, float *out_scale);
void pixr_cpu_attention(const float *Q, const float *K, const float *V,
                        const pixr_range_t *ranges, uint32_t n_ranges,
                        uint32_t S, uint32_t KT, uint32_t H, uint32_t D, float *out);

#ifdef AI_HAS_METAL
typedef struct pixr_engine pixr_engine_t;
typedef struct pixr_stream pixr_stream_t;

pixr_engine_t *pixr_engine_open(const char *weights_dir, const pixr_engine_opts_t *opt);
void pixr_engine_close(pixr_engine_t *eng);
const pixr_config_t *pixr_engine_config(const pixr_engine_t *eng);
double pixr_engine_weights_gb(const pixr_engine_t *eng);
double pixr_engine_load_sec(const pixr_engine_t *eng);
int pixr_engine_metal4_active(const pixr_engine_t *eng);

pixr_stream_t *pixr_stream_open(pixr_engine_t *eng, const pixr_stream_opts_t *sopt);
void pixr_stream_close(pixr_stream_t *st);
uint32_t pixr_stream_next_frames(const pixr_stream_t *st);
double pixr_stream_memory_gb(const pixr_stream_t *st);
double pixr_stream_peak_gb(const pixr_stream_t *st);
int pixr_stream_render_block(pixr_stream_t *st, const uint8_t *structure_rgb, uint32_t n_frames,
                             float *out_f32, uint8_t *out_u8, pixr_block_stats_t *stats);
int pixr_stream_last_latent(const pixr_stream_t *st, float *out_f32);
int pixr_stream_last_hidden(const pixr_stream_t *st, float *out_f32);

int pixr_engine_bench_kernels(pixr_engine_t *eng);
int pixr_engine_verify_ref(pixr_engine_t *eng, const char *ref_stream_npz,
                           const char *ref_text_npz, int max_blocks);
#endif

#ifdef __cplusplus
}
#endif

#endif
