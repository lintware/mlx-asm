#ifndef MLX_ASM_TINYASR_H
#define MLX_ASM_TINYASR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TASR_SAMPLE_RATE 16000u
#define TASR_FBANK_BINS 80u
#define TASR_FBANK_WIN 400u
#define TASR_FBANK_SHIFT 160u
#define TASR_FBANK_FFT 512u
#define TASR_MAX_STACKS 16u
#define TASR_MAX_LAYERS 64u
#define TASR_MAX_LANGS 64u
#define TASR_HEAD_K 50u
#define TASR_TDT_MAX_SYM 5u
#define TASR_EOU_TOKEN 12u
#define TASR_VAD_CHUNK 512u
#define TASR_VAD_CTX 64u
#define TASR_VAD_H 128u
#define TASR_ZAP_NUM_FREQS 64u
#define TASR_FW 19u
#define TASR_C3 128u

typedef enum {
    TASR_ARCH_ZIPFORMER2 = 0,
    TASR_ARCH_ZAPFORMER = 1
} tasr_arch_t;

typedef enum {
    TASR_W_FP16 = 0,
    TASR_W_Q4 = 1,
    TASR_W_AUTO = 2
} tasr_weight_mode_t;

typedef enum {
    TASR_M4_AUTO = 0,
    TASR_M4_OFF = 1,
    TASR_M4_ON = 2
} tasr_metal4_mode_t;

typedef enum {
    TASR_DEC_AUTO = 0,
    TASR_DEC_AMX = 1,
    TASR_DEC_I8 = 2,
    TASR_DEC_GPU = 3
} tasr_dec_mode_t;

typedef enum {
    TASR_UNITS_WORD = 0,
    TASR_UNITS_CHAR = 1,
    TASR_UNITS_KHMER = 2
} tasr_units_t;

typedef struct {
    char *name;
    uint8_t is_int;
    uint8_t ndim;
    uint32_t dims[6];
    uint8_t bits;
    uint32_t group;
    uint32_t row_padded;
    uint8_t scale_f16;
    uint64_t raw_off;
    uint64_t raw_len;
    uint64_t scale_off;
    uint64_t scale_len;
} tasr_tensor_meta_t;

typedef struct {
    char *key;
    int32_t val;
} tasr_cfg_kv_t;

typedef struct {
    char *key;
    char *val;
} tasr_text_kv_t;

typedef struct {
    uint8_t *buf;
    size_t len;
    int owns_buf;
    uint32_t version;
    tasr_cfg_kv_t *cfg;
    uint32_t n_cfg;
    tasr_text_kv_t *text;
    uint32_t n_text;
    tasr_tensor_meta_t *tensors;
    uint32_t n_tensors;
    int32_t *ht_slots;
    uint32_t ht_mask;
    char **pieces;
    uint32_t n_pieces;
} tasr_tzf_t;

typedef struct {
    char code[32];
    uint32_t full_stop;
    uint32_t quote_open;
    uint32_t quote_close;
    int has_quotes;
    char *own;
    char *ends;
    char *trim;
    tasr_units_t units;
} tasr_lang_t;

typedef struct {
    tasr_arch_t arch;
    uint32_t n_stacks;
    uint32_t left_context;
    uint32_t chunk;
    uint32_t context;
    uint32_t dec_conv2_k;
    uint32_t dec_dim;
    uint32_t joiner_dim;
    uint32_t pos_dim;
    uint32_t out_ds;
    uint32_t ds_max;
    uint32_t d0;
    uint32_t enc_dim;
    uint32_t vocab;
    uint32_t shared;
    uint32_t lang_size;
    uint32_t first_block_all;
    uint32_t n_langs;
    int has_tdt;
    uint32_t n_dur;
    int has_lstm;
    uint32_t lstm_hidden;
    int has_eou;
    int has_lang_dec;
    float vad_on;
    float vad_off;
    uint32_t encoder_dim[TASR_MAX_STACKS];
    uint32_t num_layers[TASR_MAX_STACKS];
    uint32_t ds_factor[TASR_MAX_STACKS];
    uint32_t num_heads[TASR_MAX_STACKS];
    uint32_t qd[TASR_MAX_STACKS];
    uint32_t vd[TASR_MAX_STACKS];
    uint32_t pd[TASR_MAX_STACKS];
    uint32_t cnn_kernel[TASR_MAX_STACKS];
    tasr_lang_t langs[TASR_MAX_LANGS];
} tasr_config_t;

typedef struct {
    uint32_t id;
    uint32_t frame;
    float logp;
} tasr_token_t;

typedef struct {
    char *text;
    float start;
    float end;
    int join;
} tasr_word_t;

typedef struct {
    tasr_weight_mode_t weight_mode;
    tasr_metal4_mode_t metal4_mode;
    tasr_dec_mode_t dec_mode;
    int use_residency;
    int profile_stages;
} tasr_engine_opts_t;

typedef struct {
    double audio_sec;
    double fbank_ms;
    double embed_ms;
    double encoder_ms;
    double joiner_enc_ms;
    double decode_ms;
    double vad_ms;
    double total_ms;
    double rtfx;
    uint32_t mel_frames;
    uint32_t enc_frames;
    uint32_t n_tokens;
    uint32_t n_decode_steps;
} tasr_stats_t;

typedef struct {
    float window[TASR_FBANK_WIN];
    uint32_t mel_first[TASR_FBANK_BINS];
    uint32_t mel_len[TASR_FBANK_BINS];
    uint32_t mel_off[TASR_FBANK_BINS];
    float *mel_w;
    uint32_t mel_w_total;
    float tw_re[TASR_FBANK_FFT / 2u];
    float tw_im[TASR_FBANK_FFT / 2u];
} tasr_fbank_t;

typedef struct {
    float *w;
    float *b;
    uint32_t cin;
    uint32_t cout;
    uint32_t stride;
} tasr_vad_conv_t;

typedef struct {
    float *basis;
    tasr_vad_conv_t convs[4];
    float *w_ih;
    float *w_hh;
    float *b;
    float *out_w;
    float out_b;
} tasr_vad_t;

typedef struct {
    float h[TASR_VAD_H];
    float c[TASR_VAD_H];
    float ctx[TASR_VAD_CTX];
} tasr_vad_state_t;

typedef struct {
    uint32_t N;
    uint32_t K;
    float *w_f32;
    int8_t *w_i8;
    float *s_i8;
    float *b;
    uint32_t i8_group;
    int has_i8;
} tasr_cpu_lin_t;

typedef struct {
    tasr_cpu_lin_t out;
    uint32_t *ids;
    uint32_t n_ids;
} tasr_lang_out_t;

typedef struct {
    tasr_config_t cfg;
    char **pieces;
    uint32_t n_pieces;
    float *dec_emb_f32;
    int8_t *dec_emb_i8;
    float *dec_emb_s;
    int dec_emb_is_i8;
    float *dec_conv_packed;
    uint32_t k1;
    int has_conv2;
    uint32_t k2;
    float *c2_dw_w;
    float *c2_dw_b;
    tasr_cpu_lin_t c2_in;
    tasr_cpu_lin_t c2_out;
    float c2_gate;
    int has_lstm;
    uint32_t lstm_hidden;
    tasr_cpu_lin_t lstm_ih;
    tasr_cpu_lin_t lstm_hh;
    tasr_cpu_lin_t lstm_proj;
    float lstm_gate;
    float *lang_dec;
    tasr_cpu_lin_t joiner_enc;
    tasr_cpu_lin_t joiner_dec;
    tasr_lang_out_t lang_out[TASR_MAX_LANGS];
    int has_dur;
    tasr_cpu_lin_t dur;
    int has_eou;
    tasr_cpu_lin_t eou_e;
    float *eou_pos;
    tasr_cpu_lin_t eou_att;
    tasr_cpu_lin_t eou_d;
    tasr_cpu_lin_t eou_out0;
    tasr_cpu_lin_t eou_out2;
    tasr_dec_mode_t dec_mode;
} tasr_decoder_t;

typedef struct tasr_cpu_model tasr_cpu_model_t;

void tasr_engine_opts_defaults(tasr_engine_opts_t *opt);

int tasr_tzf_open(const char *path, tasr_tzf_t *out);
int tasr_tzf_open_mem(const uint8_t *data, size_t len, tasr_tzf_t *out);
void tasr_tzf_close(tasr_tzf_t *tzf);
int tasr_tzf_cfg_i32(const tasr_tzf_t *tzf, const char *key, int32_t *out);
const char *tasr_tzf_text(const tasr_tzf_t *tzf, const char *key);
const tasr_tensor_meta_t *tasr_tzf_find(const tasr_tzf_t *tzf, const char *name);
int tasr_tzf_read_f32(const tasr_tzf_t *tzf, const char *name, float *dst, size_t expected_n);
int tasr_tzf_parse_config(const tasr_tzf_t *tzf, tasr_config_t *cfg);
int tasr_find_lang(const tasr_config_t *cfg, const char *lang);
void tasr_config_free(tasr_config_t *cfg);

float tasr_f16_to_f32(uint16_t h);
uint16_t tasr_f32_to_f16(float f);

void tasr_fbank_init(tasr_fbank_t *fb);
void tasr_fbank_free(tasr_fbank_t *fb);
size_t tasr_fbank_num_frames(size_t n_samples);
size_t tasr_fbank_num_ready(size_t n_samples);
void tasr_fbank_frame(const tasr_fbank_t *fb, const float *pcm, size_t off, size_t len,
                      size_t frame_idx, float *out80);
void tasr_fbank_compute(const tasr_fbank_t *fb, const float *pcm, size_t n_samples,
                        size_t lo, size_t hi, float *out);

int tasr_vad_load_onnx(const uint8_t *data, size_t len, tasr_vad_t *vad);
int tasr_vad_load_file(const char *path, tasr_vad_t *vad);
void tasr_vad_free(tasr_vad_t *vad);
void tasr_vad_state_init(tasr_vad_state_t *st);
float tasr_vad_chunk(const tasr_vad_t *vad, tasr_vad_state_t *st, const float *pcm512);
void tasr_vad_run_batch(const tasr_vad_t *vad, const float *pcm, size_t n_chunks, float *out_probs);

int tasr_decoder_load(const tasr_tzf_t *tzf, const tasr_config_t *cfg,
                      tasr_dec_mode_t dec_mode, tasr_decoder_t *dec);
void tasr_decoder_free(tasr_decoder_t *dec);
void tasr_decoder_project_enc(const tasr_decoder_t *dec, const float *enc, uint32_t te, float *out_ep);
uint32_t tasr_decoder_search_ep(const tasr_decoder_t *dec, const float *ep, uint32_t te,
                                uint32_t lang, uint32_t beam,
                                tasr_token_t **out_toks, uint32_t *out_steps);
float tasr_decoder_eou_prob(const tasr_decoder_t *dec, const float *enc, uint32_t te,
                            const tasr_token_t *toks, uint32_t n_toks);
float tasr_decoder_greedy_eou(const tasr_decoder_t *dec, const float *enc, const float *ep,
                              uint32_t te, uint32_t lang, uint32_t *out_steps);

void tasr_tokens_to_words(const tasr_config_t *cfg, char *const *pieces, uint32_t n_pieces,
                          uint32_t lang, const tasr_token_t *toks, uint32_t n_toks,
                          const uint8_t *voiced, size_t n_voiced, double from_sec,
                          int add_end_mark, tasr_word_t **out_words, uint32_t *out_n);
char *tasr_words_join(const tasr_word_t *words, uint32_t n_words);
void tasr_words_free(tasr_word_t *words, uint32_t n_words);

void tasr_eval_wer_cer(const char *ref_text, const char *hyp_text,
                       double *out_wer, double *out_cer,
                       uint32_t *out_w_edits, uint32_t *out_w_ref,
                       uint32_t *out_c_edits, uint32_t *out_c_ref);

int tasr_wav_load(const char *path, float **out_pcm, size_t *out_samples, uint32_t *out_sr);

tasr_cpu_model_t *tasr_cpu_open(const char *model_path, const char *vad_path);
void tasr_cpu_close(tasr_cpu_model_t *m);
const tasr_config_t *tasr_cpu_config(const tasr_cpu_model_t *m);
int tasr_cpu_encode_audio(const tasr_cpu_model_t *m, const float *pcm, size_t n_samples,
                          uint32_t lang, float **out_enc, uint32_t *out_te, tasr_stats_t *stats);
int tasr_cpu_transcribe(const tasr_cpu_model_t *m, const float *pcm, size_t n_samples,
                        const char *lang, uint32_t beam,
                        tasr_word_t **out_words, uint32_t *out_n, tasr_stats_t *stats);

double tasr_cosine_f32(const float *a, const float *b, size_t n);
float tasr_max_abs_f32(const float *a, const float *b, size_t n);

#ifdef AI_HAS_METAL
typedef struct tasr_engine tasr_engine_t;

tasr_engine_t *tasr_engine_open(const char *model_path, const char *vad_path,
                                const tasr_engine_opts_t *opt);
void tasr_engine_close(tasr_engine_t *eng);
const tasr_config_t *tasr_engine_config(const tasr_engine_t *eng);
double tasr_engine_load_sec(const tasr_engine_t *eng);
double tasr_engine_weights_mb(const tasr_engine_t *eng);
double tasr_engine_workspace_mb(const tasr_engine_t *eng);
double tasr_engine_peak_mb(const tasr_engine_t *eng);
int tasr_engine_metal4_active(const tasr_engine_t *eng);
const char *tasr_engine_device_name(const tasr_engine_t *eng);

int tasr_engine_encode_audio(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                             uint32_t lang, float **out_enc, uint32_t *out_te, tasr_stats_t *stats);
int tasr_engine_transcribe_utterance(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                                     const char *lang, uint32_t beam,
                                     tasr_word_t **out_words, uint32_t *out_n, tasr_stats_t *stats);
int tasr_engine_transcribe_file(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                                const char *lang, uint32_t beam,
                                tasr_word_t **out_words, uint32_t *out_n, tasr_stats_t *stats);
int tasr_engine_bench_kernels(tasr_engine_t *eng);
#endif

#ifdef __cplusplus
}
#endif

#endif
