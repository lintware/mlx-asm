#ifndef MLX_ASM_NEMOCHONK_H
#define MLX_ASM_NEMOCHONK_H

#include <stddef.h>
#include <stdint.h>

#ifdef AI_HAS_METAL

typedef struct nc_engine nc_engine_t;

typedef struct {
    float    temperature;
    float    top_p;
    int      max_tokens;
    uint64_t seed;
} nc_gen_params_t;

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
    int    stop_reason;
} nc_gen_stats_t;

typedef int (*nc_token_cb)(int32_t token_id, const char *piece, size_t piece_len,
                           int n_gen, double elapsed_sec, void *user_ctx);

nc_engine_t *nc_engine_create(const char *model_dir, const char *shader_path,
                              const char *draft_path, uint32_t max_ctx, int n_draft);
void         nc_engine_destroy(nc_engine_t *eng);

uint32_t     nc_engine_max_ctx(const nc_engine_t *eng);
const char  *nc_engine_device_name(const nc_engine_t *eng);
const char  *nc_engine_quant_name(const nc_engine_t *eng);
int          nc_engine_use_mtp(const nc_engine_t *eng);
int          nc_engine_n_draft(const nc_engine_t *eng);
size_t       nc_engine_tokenize(const nc_engine_t *eng, const char *text, size_t len,
                                int32_t *out_ids, size_t max_out, int allow_special);
size_t       nc_engine_detokenize(const nc_engine_t *eng, int32_t id,
                                  char *buf, size_t cap);

int          nc_engine_generate(nc_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                                const nc_gen_params_t *params, nc_token_cb cb, void *user_ctx,
                                nc_gen_stats_t *out_stats);

int mlxasm_run_nemochonk(const char *model_dir, const char *shader_path,
                         const char *draft_path, const char *prompt, int max_new, int raw,
                         int n_draft, uint32_t max_ctx);

int mlxasm_serve_nemochonk(const char *model_dir, const char *shader_path,
                           const char *draft_path, const char *host, int port,
                           uint32_t max_ctx, int n_draft);

#endif

#endif
