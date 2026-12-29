#define _POSIX_C_SOURCE 200809L
#include "minicpmo.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AI_HAS_METAL
static const char *NANO_PROMPT_NAMES[4] = {
    "lru_cache",
    "json_parser",
    "sql_engine",
    "diff_patch"
};

static const char *NANO_PROMPTS[4] = {
    "Write a complete, thread-safe LRU cache in Python with O(1) get and put methods, type annotations, and unit tests using unittest.",
    "Write a recursive-descent JSON parser in Python from scratch (no json module) supporting objects, arrays, strings with escapes, numbers, booleans, and null.",
    "Implement an in-memory SQL query evaluator in Python supporting SELECT, WHERE with AND/OR, ORDER BY, LIMIT, and GROUP BY with COUNT and SUM.",
    "Implement Myers diff algorithm in Python that takes two lists of strings and returns a unified diff with line numbers and context lines."
};

static void sort_doubles(double *a, int n)
{
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (a[j] < a[i]) {
                double t = a[i];
                a[i] = a[j];
                a[j] = t;
            }
        }
    }
}
#endif

static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s -m MODEL.gguf [options]\n"
            "  -p TEXT             Prompt text\n"
            "  --raw               Do not wrap prompt in chat template\n"
            "  --think             Enable thinking mode in chat template\n"
            "  -n TOKENS           Max tokens to generate (default 128)\n"
            "  --ctx N             Context length (default 4096)\n"
            "  --temp F            Sampling temperature (0 = greedy, default 0)\n"
            "  --sam               Enable lossless SAM suffix speculative decoding (K=7)\n"
            "  --sam-k N           SAM max draft tokens (1..7, 0 = off)\n"
            "  --q4a               Repack weights to interleaved 4-bit Q4A\n"
            "  --metal4 MODE       auto | on | off (default auto)\n"
            "  --shader-dir DIR    Directory holding minicpmo*.metal\n"
            "  --vision PATH       Vision encoder GGUF path\n"
            "  --image PATH        PPM image file to encode with vision tower\n"
            "  --audio PATH        Audio encoder GGUF path\n"
            "  --wav PATH          WAV file to encode with audio tower\n"
            "  --cpu               Use portable C11 CPU engine\n"
            "  --dump-tokens       Print generated token IDs\n"
            "  --dump-logits PATH  Write final logits float32 binary\n"
            "  --bench-nano        Run 4-prompt nanoattention decode suite\n"
            "  --bench-pp N        Benchmark prefill length N (5 repeats)\n"
            "  --bench-tg N        Benchmark generation length N (5 repeats)\n"
            "  --bench-batch B     Benchmark multi-user batch size B\n"
            "  --bench-omni        Benchmark vision and audio towers\n"
            "  --bench-kernels     Benchmark GEMV/GEMM kernel throughput\n"
            "  --bench-roofline    Full per-phase hardware roofline audit\n"
            "  --repeats R         Benchmark repetitions (default 5)\n",
            prog);
}

#ifdef AI_HAS_METAL
typedef struct {
    int print_text;
    int dump_tokens;
    int32_t *ids;
    int cap;
    int count;
} stream_ctx_t;

static int on_token(int32_t tid, const char *piece, size_t plen, int n_gen, double elapsed, void *u)
{
    (void)n_gen;
    (void)elapsed;
    stream_ctx_t *sc = (stream_ctx_t *)u;
    if (sc->ids && sc->count < sc->cap) sc->ids[sc->count++] = tid;
    if (sc->print_text && plen > 0) {
        fwrite(piece, 1, plen, stdout);
        fflush(stdout);
    }
    return 0;
}
#endif

int main(int argc, char **argv)
{
    const char *model_path = NULL;
    const char *prompt = "Explain Mixture-of-Experts in two sentences.";
    const char *shader_dir = NULL;
    const char *vision_path = NULL;
    const char *audio_path = NULL;
    const char *image_path = NULL;
    const char *wav_path = NULL;
    const char *dump_logits = NULL;
    int raw = 0;
    int think = 0;
    int max_tokens = 128;
    uint32_t max_ctx = 4096u;
    float temp = 0.0f;
    int sam_k = 0;
    mcpo_weight_mode_t wmode = MCPO_W_NATIVE;
    mcpo_metal4_mode_t m4mode = MCPO_M4_AUTO;
    int use_cpu = 0;
    int dump_tokens = 0;
    int bench_nano = 0;
    int bench_pp = 0;
    int bench_tg = 0;
    int bench_batch = 0;
    int bench_omni = 0;
    int bench_kernels = 0;
    int bench_roofline = 0;
    int repeats = 5;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--sam") == 0) sam_k = 7;
        else if (strcmp(argv[i], "--sam-k") == 0 && i + 1 < argc) sam_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--raw") == 0) raw = 1;
        else if (strcmp(argv[i], "--think") == 0) think = 1;
        else if (strcmp(argv[i], "--q4a") == 0) wmode = MCPO_W_Q4A;
        else if (strcmp(argv[i], "--metal4") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "off") == 0) m4mode = MCPO_M4_OFF;
            else if (strcmp(m, "on") == 0) m4mode = MCPO_M4_ON;
            else m4mode = MCPO_M4_AUTO;
        } else if (strcmp(argv[i], "--shader-dir") == 0 && i + 1 < argc) shader_dir = argv[++i];
        else if (strcmp(argv[i], "--vision") == 0 && i + 1 < argc) vision_path = argv[++i];
        else if (strcmp(argv[i], "--audio") == 0 && i + 1 < argc) audio_path = argv[++i];
        else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) image_path = argv[++i];
        else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav_path = argv[++i];
        else if (strcmp(argv[i], "--cpu") == 0) use_cpu = 1;
        else if (strcmp(argv[i], "--dump-tokens") == 0) dump_tokens = 1;
        else if (strcmp(argv[i], "--dump-logits") == 0 && i + 1 < argc) dump_logits = argv[++i];
        else if (strcmp(argv[i], "--bench-nano") == 0) bench_nano = 1;
        else if (strcmp(argv[i], "--bench-pp") == 0 && i + 1 < argc) bench_pp = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench-tg") == 0 && i + 1 < argc) bench_tg = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench-batch") == 0 && i + 1 < argc) bench_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bench-omni") == 0) bench_omni = 1;
        else if (strcmp(argv[i], "--bench-kernels") == 0) bench_kernels = 1;
        else if (strcmp(argv[i], "--bench-roofline") == 0) bench_roofline = 1;
        else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) repeats = atoi(argv[++i]);
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        }
    }

    if (!model_path) {
        usage(argv[0]);
        return 1;
    }

#ifndef AI_HAS_METAL
    use_cpu = 1;
    (void)sam_k;
    (void)shader_dir;
    (void)vision_path;
    (void)audio_path;
    (void)image_path;
    (void)wav_path;
    (void)wmode;
    (void)m4mode;
    (void)bench_nano;
    (void)bench_pp;
    (void)bench_tg;
    (void)bench_batch;
    (void)bench_omni;
    (void)bench_kernels;
    (void)bench_roofline;
    (void)repeats;
#endif

    if (use_cpu) {
        double t0 = mcpo_now_sec();
        mcpo_cpu_llm_t *cpu = mcpo_cpu_llm_create(model_path, max_ctx);
        if (!cpu) {
            fprintf(stderr, "minicpmo: failed to load CPU model %s\n", model_path);
            return 1;
        }
        const mcpo_llm_cfg_t *cfg = mcpo_cpu_llm_cfg(cpu);
        fprintf(stderr, "CPU loaded %s: %u layers (%u GDN + %u Attn), D=%u, E=%u top%u, V=%u in %.2fs\n",
                model_path, cfg->n_layers, cfg->n_gdn_layers, cfg->n_attn_layers,
                cfg->n_embd, cfg->n_experts, cfg->n_experts_used, cfg->vocab_size,
                mcpo_now_sec() - t0);

        gguf_file_t gtok;
        ai_tokenizer_t tok;
        int has_tok = 0;
        if (gguf_open(&gtok, model_path) == 0 && gtok.vocab_size > 0) {
            ai_tokenizer_init(&tok, &gtok);
            has_tok = 1;
        }

        char formatted[8192];
        const char *text = prompt;
        if (!raw) {
            mcpo_format_chat_prompt(NULL, prompt, think, formatted, sizeof(formatted));
            text = formatted;
        }
        int32_t ids[4096];
        size_t n_ids = has_tok ? ai_tokenizer_encode(&tok, text, ids, 4096) : 1;
        if (!has_tok) ids[0] = (int32_t)cfg->bos_id;

        float *logits = (float *)malloc((size_t)cfg->vocab_size * sizeof(float));
        mcpo_gen_params_t gp = { temp, 0.95f, 20, max_tokens, 42u, 0 };
        uint64_t rng = 42u;
        double pf0 = mcpo_now_sec();
        mcpo_cpu_llm_forward_tokens(cpu, ids, n_ids, logits);
        double pf_s = mcpo_now_sec() - pf0;
        if (dump_logits) {
            FILE *fp = fopen(dump_logits, "wb");
            if (fp) {
                fwrite(logits, sizeof(float), cfg->vocab_size, fp);
                fclose(fp);
            }
        }
        int32_t next = mcpo_sample_token(logits, cfg->vocab_size, &gp, &rng);
        char piece[512];
        double dec0 = mcpo_now_sec();
        int gen = 0;
        for (int s = 0; s < max_tokens; s++) {
            if ((uint32_t)next == cfg->eos_id || (uint32_t)next == cfg->pad_id) break;
            gen++;
            if (dump_tokens) printf("%d%s", next, (s + 1 < max_tokens) ? "," : "\n");
            else if (has_tok) {
                size_t pl = ai_tokenizer_decode_piece(&tok, next, piece, sizeof(piece));
                fwrite(piece, 1, pl, stdout);
                fflush(stdout);
            }
            if (s + 1 >= max_tokens) break;
            mcpo_cpu_llm_forward_tokens(cpu, &next, 1, logits);
            next = mcpo_sample_token(logits, cfg->vocab_size, &gp, &rng);
        }
        double dec_s = mcpo_now_sec() - dec0;
        if (!dump_tokens) printf("\n");
        fprintf(stderr, "CPU: prompt=%zu (%.2f tok/s, %.1f ms) gen=%d (%.2f tok/s)\n",
                n_ids, n_ids / (pf_s > 0 ? pf_s : 1e-9), pf_s * 1e3,
                gen, (gen > 1 && dec_s > 0) ? ((gen - 1) / dec_s) : 0.0);
        free(logits);
        if (has_tok) {
            ai_tokenizer_free(&tok);
            gguf_close(&gtok);
        }
        mcpo_cpu_llm_destroy(cpu);
        return 0;
    }

#ifdef AI_HAS_METAL
    mcpo_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.max_ctx = max_ctx;
    opts.max_batch = bench_batch > 0 ? (uint32_t)bench_batch : 8u;
    opts.weight_mode = wmode;
    opts.metal4_mode = m4mode;
    opts.shader_dir = shader_dir;
    opts.vision_path = vision_path;
    opts.audio_path = audio_path;

    mcpo_metal_engine_t *eng = mcpo_metal_create(model_path, &opts);
    if (!eng) {
        fprintf(stderr, "minicpmo: failed to initialize Metal engine for %s\n", model_path);
        return 1;
    }
    const mcpo_llm_cfg_t *cfg = mcpo_metal_llm_cfg(eng);
    double rss_mb = 0.0, phys_mb = 0.0;
    mcpo_get_mem_mb(&rss_mb, &phys_mb);
    fprintf(stderr, "Metal engine ready on %s (metal4=%d, mode=%s, weights=%.2f GB, load=%.2fs, phys=%.2f GB, rss=%.2f GB)\n",
            mcpo_metal_device_name(eng), mcpo_metal_is_metal4(eng),
            wmode == MCPO_W_Q4A ? "Q4A" : "NATIVE",
            (double)mcpo_metal_weight_bytes(eng) / 1e9,
            mcpo_metal_load_sec(eng), phys_mb / 1024.0, rss_mb / 1024.0);

    if (bench_kernels) {
        mcpo_metal_bench_kernels(eng);
    }

    if (bench_roofline) {
        mcpo_metal_bench_roofline(eng);
    }

    if (bench_omni) {
        if (mcpo_metal_has_vision(eng)) {
            uint32_t ih = 448u, iw = 448u;
            float *chw = (float *)calloc((size_t)3u * ih * iw, sizeof(float));
            if (image_path) {
                uint8_t *rgb = NULL;
                uint32_t sw = 0, sh = 0;
                if (mcpo_load_image_ppm(image_path, &rgb, &sw, &sh) == 0) {
                    const float mean[3] = {0.5f, 0.5f, 0.5f};
                    const float stdv[3] = {0.5f, 0.5f, 0.5f};
                    mcpo_preprocess_image_rgb(rgb, sw, sh, ih, iw, mean, stdv, chw);
                    free(rgb);
                }
            } else {
                for (size_t i = 0; i < (size_t)3u * ih * iw; i++) chw[i] = sinf((float)i * 0.01f);
            }
            float *vemb = NULL;
            uint32_t vtok = 0;
            double vsec = 0.0;
            mcpo_metal_vision_encode(eng, chw, ih, iw, &vemb, &vtok, &vsec);
            free(vemb);
            double *vt = (double *)malloc((size_t)repeats * sizeof(double));
            for (int r = 0; r < repeats; r++) {
                vemb = NULL;
                mcpo_metal_vision_encode(eng, chw, ih, iw, &vemb, &vtok, &vt[r]);
                free(vemb);
            }
            sort_doubles(vt, repeats);
            printf("OMNI_VISION 448x448 -> %u tokens: median=%.2f ms [%.2f, %.2f] (%d runs)\n",
                   vtok, vt[repeats / 2] * 1e3, vt[0] * 1e3, vt[repeats - 1] * 1e3, repeats);
            free(vt);
            free(chw);
        }
        if (mcpo_metal_has_audio(eng)) {
            uint32_t n_frames = 500u;
            float *mel = (float *)calloc((size_t)80u * n_frames, sizeof(float));
            double *at = (double *)malloc((size_t)repeats * sizeof(double));
            uint32_t atok = 0;
            if (wav_path) {
                float *aemb = NULL;
                double asec = 0.0;
                mcpo_metal_audio_encode_wav(eng, wav_path, &aemb, &atok, &asec);
                free(aemb);
                for (int r = 0; r < repeats; r++) {
                    aemb = NULL;
                    mcpo_metal_audio_encode_wav(eng, wav_path, &aemb, &atok, &at[r]);
                    free(aemb);
                }
                sort_doubles(at, repeats);
                printf("OMNI_AUDIO wav(%s) -> %u tokens: median=%.2f ms [%.2f, %.2f] (%d runs)\n",
                       wav_path, atok, at[repeats / 2] * 1e3, at[0] * 1e3, at[repeats - 1] * 1e3, repeats);
            } else {
                for (size_t i = 0; i < (size_t)80u * n_frames; i++) mel[i] = cosf((float)i * 0.01f);
                float *aemb = NULL;
                double asec = 0.0;
                mcpo_metal_audio_encode_mel(eng, mel, n_frames, &aemb, &atok, &asec);
                free(aemb);
                for (int r = 0; r < repeats; r++) {
                    aemb = NULL;
                    mcpo_metal_audio_encode_mel(eng, mel, n_frames, &aemb, &atok, &at[r]);
                    free(aemb);
                }
                sort_doubles(at, repeats);
                printf("OMNI_AUDIO 5s_mel(%u frames) -> %u tokens: median=%.2f ms [%.2f, %.2f] (%d runs)\n",
                       n_frames, atok, at[repeats / 2] * 1e3, at[0] * 1e3, at[repeats - 1] * 1e3, repeats);
            }
            free(at);
            free(mel);
        }
    }

    if (bench_nano) {
        const ai_tokenizer_t *tok = mcpo_metal_tokenizer(eng);
        mcpo_gen_params_t gp = { 0.0f, 1.0f, 0, max_tokens, 1u, sam_k };
        int32_t ids[4096];
        char formatted[8192];

        mcpo_format_chat_prompt(NULL, NANO_PROMPTS[0], 0, formatted, sizeof(formatted));
        size_t wn = ai_tokenizer_encode(tok, formatted, ids, 4096);
        mcpo_gen_stats_t wst;
        mcpo_metal_generate(eng, ids, wn, &gp, NULL, NULL, &wst);

        double all_dec[64];
        double all_pf[64];
        double all_ttft[64];
        double all_acc[64];
        int total_runs = 0;
        double peak_phys = 0.0, peak_rss = 0.0;

        for (int pi = 0; pi < 4; pi++) {
            mcpo_format_chat_prompt(NULL, NANO_PROMPTS[pi], 0, formatted, sizeof(formatted));
            size_t np = ai_tokenizer_encode(tok, formatted, ids, 4096);
            double decs[16], pfs[16], ttfts[16], accs[16];
            int nrep = repeats > 16 ? 16 : repeats;
            int last_gen = 0;
            for (int r = 0; r < nrep; r++) {
                mcpo_gen_stats_t st;
                if (mcpo_metal_generate(eng, ids, np, &gp, NULL, NULL, &st) != 0) {
                    fprintf(stderr, "bench_nano failed\n");
                    mcpo_metal_destroy(eng);
                    return 1;
                }
                decs[r] = st.decode_tps;
                pfs[r] = st.prefill_tps;
                ttfts[r] = st.ttft_sec * 1e3;
                accs[r] = st.sam_accept_mean;
                last_gen = st.gen_tokens;
                if (total_runs < 64) {
                    all_dec[total_runs] = st.decode_tps;
                    all_pf[total_runs] = st.prefill_tps;
                    all_ttft[total_runs] = st.ttft_sec * 1e3;
                    all_acc[total_runs] = st.sam_accept_mean;
                    total_runs++;
                }
                if (st.peak_phys_mb > peak_phys) peak_phys = st.peak_phys_mb;
                if (st.peak_rss_mb > peak_rss) peak_rss = st.peak_rss_mb;
            }
            sort_doubles(decs, nrep);
            sort_doubles(pfs, nrep);
            sort_doubles(ttfts, nrep);
            sort_doubles(accs, nrep);
            if (sam_k > 0) {
                printf("NANO_PROMPT %-12s prompt=%zu gen=%d  decode=%.2f tok/s [%.2f, %.2f]  acc=%.2f  prefill=%.1f tok/s  ttft=%.2f ms\n",
                       NANO_PROMPT_NAMES[pi], np, last_gen,
                       decs[nrep / 2], decs[0], decs[nrep - 1],
                       accs[nrep / 2], pfs[nrep / 2], ttfts[nrep / 2]);
            } else {
                printf("NANO_PROMPT %-12s prompt=%zu gen=%d  decode=%.2f tok/s [%.2f, %.2f]  prefill=%.1f tok/s  ttft=%.2f ms\n",
                       NANO_PROMPT_NAMES[pi], np, last_gen,
                       decs[nrep / 2], decs[0], decs[nrep - 1],
                       pfs[nrep / 2], ttfts[nrep / 2]);
            }
        }
        sort_doubles(all_dec, total_runs);
        sort_doubles(all_pf, total_runs);
        sort_doubles(all_ttft, total_runs);
        sort_doubles(all_acc, total_runs);
        if (sam_k > 0) {
            printf("NANO_SUMMARY runs=%d decode_median=%.2f tok/s [%.2f, %.2f] acc_median=%.2f prefill_median=%.1f tok/s ttft_median=%.2f ms load=%.2f s peak_phys=%.2f GB peak_rss=%.2f GB\n",
                   total_runs, all_dec[total_runs / 2], all_dec[0], all_dec[total_runs - 1],
                   all_acc[total_runs / 2], all_pf[total_runs / 2], all_ttft[total_runs / 2],
                   mcpo_metal_load_sec(eng), peak_phys / 1024.0, peak_rss / 1024.0);
        } else {
            printf("NANO_SUMMARY runs=%d decode_median=%.2f tok/s [%.2f, %.2f] prefill_median=%.1f tok/s ttft_median=%.2f ms load=%.2f s peak_phys=%.2f GB peak_rss=%.2f GB\n",
                   total_runs, all_dec[total_runs / 2], all_dec[0], all_dec[total_runs - 1],
                   all_pf[total_runs / 2], all_ttft[total_runs / 2],
                   mcpo_metal_load_sec(eng), peak_phys / 1024.0, peak_rss / 1024.0);
        }
    }

    if (bench_pp > 0) {
        uint32_t vsz = mcpo_metal_llm_cfg(eng)->vocab_size;
        uint32_t base = (vsz > 100u) ? 100u : 0u;
        uint32_t span = (vsz > 100u) ? (vsz - 100u) : vsz;
        if (span > 1000u) span = 1000u;
        if (span == 0u) span = 1u;
        int32_t *ptoks = (int32_t *)malloc((size_t)bench_pp * sizeof(int32_t));
        for (int i = 0; i < bench_pp; i++) ptoks[i] = (int32_t)(base + ((uint32_t)i % span));
        int32_t dummy = 0;
        mcpo_metal_reset(eng);
        mcpo_metal_prefill_tokens(eng, ptoks, (size_t)bench_pp, &dummy);
        double *tps = (double *)malloc((size_t)repeats * sizeof(double));
        double *ms = (double *)malloc((size_t)repeats * sizeof(double));
        for (int r = 0; r < repeats; r++) {
            mcpo_metal_reset(eng);
            double t0 = mcpo_now_sec();
            mcpo_metal_prefill_tokens(eng, ptoks, (size_t)bench_pp, &dummy);
            double dt = mcpo_now_sec() - t0;
            tps[r] = (double)bench_pp / dt;
            ms[r] = dt * 1e3;
        }
        sort_doubles(tps, repeats);
        sort_doubles(ms, repeats);
        printf("BENCH_PP n=%d median=%.1f tok/s [%.1f, %.1f] ttft=%.2f ms (%d runs)\n",
               bench_pp, tps[repeats / 2], tps[0], tps[repeats - 1], ms[repeats / 2], repeats);
        free(tps);
        free(ms);
        free(ptoks);
    }

    if (bench_tg > 0) {
        uint32_t vsz = mcpo_metal_llm_cfg(eng)->vocab_size;
        int32_t ptoks[16];
        for (int i = 0; i < 16; i++) ptoks[i] = (int32_t)((200u + (uint32_t)i) % (vsz ? vsz : 1u));
        mcpo_gen_params_t gp = { 0.0f, 1.0f, 0, bench_tg, 1u, sam_k };
        mcpo_gen_stats_t wst;
        mcpo_metal_generate(eng, ptoks, 16, &gp, NULL, NULL, &wst);
        double *tps = (double *)malloc((size_t)repeats * sizeof(double));
        for (int r = 0; r < repeats; r++) {
            mcpo_gen_stats_t st;
            mcpo_metal_generate(eng, ptoks, 16, &gp, NULL, NULL, &st);
            tps[r] = st.decode_tps;
        }
        sort_doubles(tps, repeats);
        printf("BENCH_TG n=%d median=%.2f tok/s [%.2f, %.2f] (%d runs)\n",
               bench_tg, tps[repeats / 2], tps[0], tps[repeats - 1], repeats);
        free(tps);
    }

    if (bench_batch > 0) {
        uint32_t vsz = mcpo_metal_llm_cfg(eng)->vocab_size;
        int32_t ptoks[32];
        for (int i = 0; i < 32; i++) ptoks[i] = (int32_t)((300u + (uint32_t)i) % (vsz ? vsz : 1u));
        double pf_s = 0.0, dec_s = 0.0, dtps = 0.0;
        mcpo_metal_generate_batch(eng, (uint32_t)bench_batch, ptoks, 32, max_tokens, NULL, &pf_s, &dec_s, &dtps);
        double *tps = (double *)malloc((size_t)repeats * sizeof(double));
        for (int r = 0; r < repeats; r++) {
            mcpo_metal_generate_batch(eng, (uint32_t)bench_batch, ptoks, 32, max_tokens, NULL, &pf_s, &dec_s, &tps[r]);
        }
        sort_doubles(tps, repeats);
        printf("BENCH_BATCH B=%d n=%d median=%.2f agg tok/s [%.2f, %.2f] (%.2f tok/s/user) (%d runs)\n",
               bench_batch, max_tokens, tps[repeats / 2], tps[0], tps[repeats - 1],
               tps[repeats / 2] / (double)bench_batch, repeats);
        free(tps);
    }

    if (!bench_nano && !bench_pp && !bench_tg && !bench_batch && !bench_omni && !bench_kernels && !bench_roofline) {
        const ai_tokenizer_t *tok = mcpo_metal_tokenizer(eng);
        char formatted[8192];
        const char *text = prompt;
        if (!raw) {
            mcpo_format_chat_prompt(NULL, prompt, think, formatted, sizeof(formatted));
            text = formatted;
        }
        int32_t ids[4096];
        size_t n_ids = tok->g ? ai_tokenizer_encode(tok, text, ids, 4096) : 1;
        if (!tok->g) ids[0] = (int32_t)cfg->bos_id;

        if ((image_path && mcpo_metal_has_vision(eng)) || (wav_path && mcpo_metal_has_audio(eng))) {
            uint32_t D = cfg->n_embd;
            float *mm_emb = NULL;
            uint32_t mm_toks = 0;
            double mm_sec = 0.0;
            int is_img = 0;
            if (image_path && mcpo_metal_has_vision(eng)) {
                uint8_t *rgb = NULL;
                uint32_t sw = 0, sh = 0;
                if (mcpo_load_image_ppm(image_path, &rgb, &sw, &sh) == 0) {
                    const float mean[3] = {0.5f, 0.5f, 0.5f};
                    const float stdv[3] = {0.5f, 0.5f, 0.5f};
                    float *chw = (float *)malloc((size_t)3u * 448u * 448u * sizeof(float));
                    mcpo_preprocess_image_rgb(rgb, sw, sh, 448u, 448u, mean, stdv, chw);
                    free(rgb);
                    mcpo_metal_vision_encode(eng, chw, 448u, 448u, &mm_emb, &mm_toks, &mm_sec);
                    free(chw);
                    is_img = 1;
                    fprintf(stderr, "Vision encoded %s -> %u tokens in %.2f ms\n", image_path, mm_toks, mm_sec * 1e3);
                }
            } else if (wav_path && mcpo_metal_has_audio(eng)) {
                mcpo_metal_audio_encode_wav(eng, wav_path, &mm_emb, &mm_toks, &mm_sec);
                fprintf(stderr, "Audio encoded %s -> %u tokens in %.2f ms\n", wav_path, mm_toks, mm_sec * 1e3);
            }
            if (mm_emb && mm_toks > 0) {
                char pre_txt[256], suf_txt[8192];
                if (!raw) {
                    const char *th = think ? "<think>\n" : "<think>\n\n</think>\n\n";
                    if (is_img) {
                        snprintf(pre_txt, sizeof(pre_txt), "<|im_start|>user\n(<image>");
                        snprintf(suf_txt, sizeof(suf_txt), "</image>)\n%s<|im_end|>\n<|im_start|>assistant\n%s", prompt, th);
                    } else {
                        snprintf(pre_txt, sizeof(pre_txt), "<|im_start|>user\n<|audio_start|>");
                        snprintf(suf_txt, sizeof(suf_txt), "<|audio_end|>\n%s<|im_end|>\n<|im_start|>assistant\n%s", prompt, th);
                    }
                } else {
                    pre_txt[0] = '\0';
                    snprintf(suf_txt, sizeof(suf_txt), "%s", prompt);
                }
                int32_t pre_ids[256], suf_ids[4096];
                size_t n_pre = (pre_txt[0] && tok->g) ? ai_tokenizer_encode(tok, pre_txt, pre_ids, 256) : 0;
                size_t n_suf = (suf_txt[0] && tok->g) ? ai_tokenizer_encode(tok, suf_txt, suf_ids, 4096) : 0;
                size_t total_t = n_pre + mm_toks + n_suf;
                float *all_emb = (float *)malloc(total_t * D * sizeof(float));
                if (n_pre > 0) mcpo_metal_embed_tokens(eng, pre_ids, n_pre, all_emb);
                memcpy(all_emb + n_pre * D, mm_emb, (size_t)mm_toks * D * sizeof(float));
                if (n_suf > 0) mcpo_metal_embed_tokens(eng, suf_ids, n_suf, all_emb + (n_pre + mm_toks) * D);
                free(mm_emb);
                mcpo_metal_reset(eng);
                int32_t next_tok = 0;
                double pf0 = mcpo_now_sec();
                mcpo_metal_prefill_embeds(eng, all_emb, total_t, &next_tok);
                double pf_s = mcpo_now_sec() - pf0;
                free(all_emb);
                char piece[512];
                double dec0 = mcpo_now_sec();
                int gen = 0;
                for (int s = 0; s < max_tokens; s++) {
                    if ((uint32_t)next_tok == cfg->eos_id || (uint32_t)next_tok == cfg->pad_id) break;
                    gen++;
                    size_t pl = ai_tokenizer_decode_piece(tok, next_tok, piece, sizeof(piece));
                    fwrite(piece, 1, pl, stdout);
                    fflush(stdout);
                    if (s + 1 >= max_tokens) break;
                    mcpo_metal_decode_step(eng, next_tok, &next_tok);
                }
                double dec_s = mcpo_now_sec() - dec0;
                printf("\n");
                fprintf(stderr, "Omni: total_prefill=%zu (%.1f ms) gen=%d (%.2f tok/s)\n",
                        total_t, pf_s * 1e3, gen, (gen > 1 && dec_s > 0) ? ((gen - 1) / dec_s) : 0.0);
                mcpo_metal_destroy(eng);
                return 0;
            }
        }

        mcpo_gen_params_t gp = { temp, 0.95f, 20, max_tokens, 42u, sam_k };
        int32_t *gen_ids = (int32_t *)malloc((size_t)(max_tokens + 1) * sizeof(int32_t));
        stream_ctx_t sc = { !dump_tokens, dump_tokens, gen_ids, max_tokens, 0 };
        mcpo_gen_stats_t st;
        if (mcpo_metal_generate(eng, ids, n_ids, &gp, on_token, &sc, &st) != 0) {
            fprintf(stderr, "minicpmo: generation failed\n");
            free(gen_ids);
            mcpo_metal_destroy(eng);
            return 1;
        }
        if (dump_logits) {
            float *lg = (float *)malloc((size_t)cfg->vocab_size * sizeof(float));
            if (lg && mcpo_metal_get_logits(eng, lg) == 0) {
                FILE *fp = fopen(dump_logits, "wb");
                if (fp) {
                    fwrite(lg, sizeof(float), cfg->vocab_size, fp);
                    fclose(fp);
                }
            }
            free(lg);
        }
        if (dump_tokens) {
            for (int i = 0; i < sc.count; i++) {
                printf("%d%s", gen_ids[i], (i + 1 < sc.count) ? "," : "\n");
            }
        } else {
            printf("\n");
        }
        if (sam_k > 0) {
            fprintf(stderr, "Stats: prompt=%zu prefill=%.1f tok/s (ttft=%.2f ms) gen=%d decode=%.2f tok/s sam_acc=%.2f phys=%.2f GB\n",
                    st.prompt_tokens, st.prefill_tps, st.ttft_sec * 1e3,
                    st.gen_tokens, st.decode_tps, st.sam_accept_mean, st.peak_phys_mb / 1024.0);
        } else {
            fprintf(stderr, "Stats: prompt=%zu prefill=%.1f tok/s (ttft=%.2f ms) gen=%d decode=%.2f tok/s phys=%.2f GB\n",
                    st.prompt_tokens, st.prefill_tps, st.ttft_sec * 1e3,
                    st.gen_tokens, st.decode_tps, st.peak_phys_mb / 1024.0);
        }
        free(gen_ids);
    }

    mcpo_metal_destroy(eng);
#endif
    return 0;
}
