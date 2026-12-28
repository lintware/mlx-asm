#define _POSIX_C_SOURCE 200809L
#include "pixrenderer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s <weights_dir> [options]\n"
        "  --mode <fp16|bf16|q8|q8-mlx>   Weight mode (default: fp16; auto-detects converted q8)\n"
        "  --kv <fp16|bf16|q8>            KV cache mode (default: matches weights)\n"
        "  --fast                         3-step fast mode (recent_frames=4)\n"
        "  --metal4 <auto|on|off>         Metal 4 matmul2d mode (default: auto)\n"
        "  --gemm <0|1>                   GEMM variant (0=64x64x32, 1=64x64x16)\n"
        "  --fa <0|1>                     FlashAttention variant (0=bc32, 1=bc16)\n"
        "  --no-residency                 Disable MTLResidencySet\n"
        "  --profile                      Print per-stage breakdown per block\n"
        "  --bench-kernels                Run GPU GEMM & FlashAttention microbenchmarks\n"
        "  --verify <ref_stream.npz>      Verify parity against PyTorch reference\n"
        "  --ref-stream <ref_stream.npz>  Use real structure/image from npz for --bench\n"
        "  --ref-text <ref_text.npz>      Text embeddings npz for --verify or --bench\n"
        "  --verify-blocks <n>            Max blocks for --verify (default: 2)\n"
        "  --bench <n_steady_blocks>      Benchmark streaming steady-state FPS\n"
        "  --seed <n>                     Random seed (default: 13)\n"
        "  --save-frames <path.bin>       Save rendered uint8 frames raw binary\n"
        "  --compare-frames <path.bin>    Compare rendered uint8 frames PSNR vs raw binary\n",
        prog);
}

#ifdef AI_HAS_METAL
static int run_stream_bench(pixr_engine_t *eng, const char *ref_stream_npz,
                            const char *ref_text_npz, int steady_blocks, int fast,
                            uint64_t seed, int profile, const char *save_path,
                            const char *compare_path)
{
    const pixr_config_t *cfg = pixr_engine_config(eng);
    uint32_t H = cfg->latent_h * 16u;
    uint32_t W = cfg->latent_w * 16u;
    size_t frame_bytes = (size_t)H * W * 3u;
    int warmup_blocks = 4;
    int total_blocks = 1 + warmup_blocks + steady_blocks;
    uint32_t total_frames = 9u + 12u * (uint32_t)(warmup_blocks + steady_blocks);

    pixr_array_t a_text, a_struct, a_img;
    memset(&a_text, 0, sizeof(a_text));
    memset(&a_struct, 0, sizeof(a_struct));
    memset(&a_img, 0, sizeof(a_img));

    float *text_buf = NULL;
    uint32_t text_len = 140u;
    if (ref_text_npz && pixr_npz_load(ref_text_npz, "text", &a_text) == 0) {
        text_buf = (float *)a_text.data;
        text_len = (uint32_t)a_text.shape[0];
    } else {
        text_buf = malloc((size_t)text_len * cfg->text_dim * sizeof(float));
        uint64_t rs = 1ULL;
        pixr_randn_fill(&rs, text_buf, (size_t)text_len * cfg->text_dim);
        for (size_t i = 0; i < (size_t)text_len * cfg->text_dim; i++) text_buf[i] *= 0.1f;
    }

    uint8_t *img_buf = NULL;
    uint8_t *struct_buf = malloc((size_t)total_frames * frame_bytes);
    if (ref_stream_npz && pixr_npz_load(ref_stream_npz, "structure", &a_struct) == 0 &&
        pixr_npz_load(ref_stream_npz, "image", &a_img) == 0) {
        img_buf = (uint8_t *)a_img.data;
        uint32_t src_frames = (uint32_t)a_struct.shape[0];
        for (uint32_t f = 0; f < total_frames; f++) {
            memcpy(struct_buf + (size_t)f * frame_bytes,
                   (const uint8_t *)a_struct.data + (size_t)(f % src_frames) * frame_bytes,
                   frame_bytes);
        }
    } else {
        img_buf = malloc(frame_bytes);
        uint64_t s = 123456789ULL;
        for (size_t i = 0; i < frame_bytes; i++) {
            s = s * 6364136223846793005ULL + 1ULL;
            img_buf[i] = (uint8_t)(s >> 56);
        }
        for (size_t i = 0; i < (size_t)total_frames * frame_bytes; i++) {
            s = s * 6364136223846793005ULL + 1ULL;
            struct_buf[i] = (uint8_t)(s >> 56);
        }
    }

    uint32_t total_latents = (total_frames + 2u) / 4u + 1u;
    size_t lat_elems = (size_t)total_latents * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
    float *noise = malloc(lat_elems * sizeof(float));
    uint64_t rseed = seed ? seed : 13ULL;
    pixr_randn_fill(&rseed, noise, lat_elems);

    double t_stream0 = now_sec();
    pixr_stream_opts_t sopt;
    memset(&sopt, 0, sizeof(sopt));
    sopt.text = text_buf;
    sopt.text_len = text_len;
    sopt.first_frame_rgb = img_buf;
    sopt.strength = 1.0f;
    sopt.seed = seed;
    sopt.num_frames = (int32_t)total_frames;
    sopt.fast = fast;
    sopt.noise = noise;
    sopt.noise_frames = total_latents;

    pixr_stream_t *st = pixr_stream_open(eng, &sopt);
    if (!st) {
        fprintf(stderr, "pixrenderer: failed to open stream\n");
        free(noise);
        free(struct_buf);
        if (a_text.data) pixr_array_free(&a_text); else free(text_buf);
        if (a_img.data) pixr_array_free(&a_img); else free(img_buf);
        if (a_struct.data) pixr_array_free(&a_struct);
        return 1;
    }

    uint8_t *all_out = (save_path || compare_path) ? malloc((size_t)total_frames * frame_bytes) : NULL;
    uint8_t *blk_u8 = malloc(12u * frame_bytes);
    double *times_ms = calloc((size_t)total_blocks, sizeof(double));
    double first_block_s = 0.0;
    uint32_t done = 0;

    for (int b = 0; b < total_blocks; b++) {
        uint32_t nf = pixr_stream_next_frames(st);
        pixr_block_stats_t bstats;
        memset(&bstats, 0, sizeof(bstats));
        double t0 = now_sec();
        int rc = pixr_stream_render_block(st, struct_buf + (size_t)done * frame_bytes, nf, NULL, blk_u8, &bstats);
        double dt = now_sec() - t0;
        if (rc != 0) {
            fprintf(stderr, "pixrenderer: block %d failed\n", b);
            break;
        }
        times_ms[b] = dt * 1e3;
        if (b == 0) first_block_s = now_sec() - t_stream0;
        if (all_out) memcpy(all_out + (size_t)done * frame_bytes, blk_u8, (size_t)nf * frame_bytes);
        done += nf;
        if (profile) {
            fprintf(stderr,
                "block %d (%2u f): total=%7.1f ms | save=%6.1f | enc=%5.1f | sdit=%6.1f | denoise=%7.1f | readout=%5.1f\n",
                b, nf, bstats.total_ms, bstats.save_ms, bstats.structure_enc_ms,
                bstats.structure_dit_ms, bstats.denoise_ms, bstats.readout_ms);
        }
    }

    int steady_start = (total_blocks > 5) ? 5 : 1;
    int n_steady = total_blocks - steady_start;
    double *sorted = malloc((size_t)n_steady * sizeof(double));
    memcpy(sorted, times_ms + steady_start, (size_t)n_steady * sizeof(double));
    qsort(sorted, (size_t)n_steady, sizeof(double), cmp_double);
    double med_ms = (n_steady % 2)
        ? sorted[n_steady / 2]
        : 0.5 * (sorted[n_steady / 2 - 1] + sorted[n_steady / 2]);
    double min_ms = sorted[0], max_ms = sorted[n_steady - 1];
    double fps = 12000.0 / med_ms;

    double psnr_cmp = -1.0;
    if (save_path && all_out) {
        FILE *fp = fopen(save_path, "wb");
        if (fp) {
            fwrite(all_out, 1, (size_t)total_frames * frame_bytes, fp);
            fclose(fp);
        }
    }
    if (compare_path && all_out) {
        FILE *fp = fopen(compare_path, "rb");
        if (fp) {
            uint8_t *ref_u8 = malloc((size_t)total_frames * frame_bytes);
            if (ref_u8 && fread(ref_u8, 1, (size_t)total_frames * frame_bytes, fp) == (size_t)total_frames * frame_bytes) {
                psnr_cmp = pixr_psnr_u8(all_out, ref_u8, (size_t)total_frames * frame_bytes);
            }
            free(ref_u8);
            fclose(fp);
        }
    }

    printf("{\"engine\": \"native_metal\", \"metal4\": %d, \"fast\": %d, "
           "\"load_s\": %.2f, \"first_block_s\": %.2f, "
           "\"block_ms_median\": %.1f, \"block_ms_range\": [%.1f, %.1f], "
           "\"fps\": %.3f, \"weights_gb\": %.2f, \"stream_memory_gb\": %.2f, \"peak_gb\": %.2f",
           pixr_engine_metal4_active(eng), fast,
           pixr_engine_load_sec(eng), first_block_s,
           med_ms, min_ms, max_ms, fps,
           pixr_engine_weights_gb(eng), pixr_stream_memory_gb(st), pixr_stream_peak_gb(st));
    if (psnr_cmp >= 0.0) printf(", \"psnr_vs_ref\": %.2f", psnr_cmp);
    printf("}\n");

    free(sorted);
    free(times_ms);
    free(blk_u8);
    free(all_out);
    pixr_stream_close(st);
    free(noise);
    free(struct_buf);
    if (a_text.data) pixr_array_free(&a_text); else free(text_buf);
    if (a_img.data) pixr_array_free(&a_img); else free(img_buf);
    if (a_struct.data) pixr_array_free(&a_struct);
    return 0;
}
#endif

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    const char *weights_dir = argv[1];
    pixr_engine_opts_t opt;
    pixr_engine_opts_defaults(&opt);
    int mode_set = 0, kv_set = 0, fast = 0;
    int bench_kernels = 0, bench_blocks = 0, verify_blocks = 2;
    uint64_t seed = 13ULL;
    const char *verify_path = NULL;
    const char *ref_stream = NULL;
    const char *ref_text = NULL;
    const char *save_frames = NULL;
    const char *compare_frames = NULL;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            mode_set = 1;
            if (strcmp(m, "fp16") == 0) opt.weight_mode = PIXR_W_FP16;
            else if (strcmp(m, "bf16") == 0) opt.weight_mode = PIXR_W_BF16;
            else if (strcmp(m, "q8") == 0) opt.weight_mode = PIXR_W_Q8_G32;
            else if (strcmp(m, "q8-mlx") == 0) opt.weight_mode = PIXR_W_Q8_MLX;
            else { fprintf(stderr, "unknown --mode %s\n", m); return 1; }
        } else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            kv_set = 1;
            if (strcmp(m, "fp16") == 0) opt.kv_mode = PIXR_KV_FP16;
            else if (strcmp(m, "bf16") == 0) opt.kv_mode = PIXR_KV_BF16;
            else if (strcmp(m, "q8") == 0) opt.kv_mode = PIXR_KV_Q8;
            else { fprintf(stderr, "unknown --kv %s\n", m); return 1; }
        } else if (strcmp(argv[i], "--fast") == 0) {
            fast = 1;
        } else if (strcmp(argv[i], "--metal4") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "auto") == 0) opt.metal4_mode = PIXR_M4_AUTO;
            else if (strcmp(m, "on") == 0) opt.metal4_mode = PIXR_M4_ON;
            else if (strcmp(m, "off") == 0) opt.metal4_mode = PIXR_M4_OFF;
            else { fprintf(stderr, "unknown --metal4 %s\n", m); return 1; }
        } else if (strcmp(argv[i], "--gemm") == 0 && i + 1 < argc) {
            opt.gemm_variant = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--fa") == 0 && i + 1 < argc) {
            opt.fa_variant = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-residency") == 0) {
            opt.use_residency = 0;
        } else if (strcmp(argv[i], "--profile") == 0) {
            opt.profile_passes = 1;
        } else if (strcmp(argv[i], "--bench-kernels") == 0) {
            bench_kernels = 1;
        } else if (strcmp(argv[i], "--verify") == 0 && i + 1 < argc) {
            verify_path = argv[++i];
        } else if (strcmp(argv[i], "--ref-stream") == 0 && i + 1 < argc) {
            ref_stream = argv[++i];
        } else if (strcmp(argv[i], "--ref-text") == 0 && i + 1 < argc) {
            ref_text = argv[++i];
        } else if (strcmp(argv[i], "--verify-blocks") == 0 && i + 1 < argc) {
            verify_blocks = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) {
            bench_blocks = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--save-frames") == 0 && i + 1 < argc) {
            save_frames = argv[++i];
        } else if (strcmp(argv[i], "--compare-frames") == 0 && i + 1 < argc) {
            compare_frames = argv[++i];
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (!kv_set) {
        if (opt.weight_mode == PIXR_W_BF16) opt.kv_mode = PIXR_KV_BF16;
        else if (opt.weight_mode == PIXR_W_Q8_G32 || opt.weight_mode == PIXR_W_Q8_MLX) opt.kv_mode = PIXR_KV_Q8;
        else opt.kv_mode = PIXR_KV_FP16;
    }
    (void)mode_set;

#ifdef AI_HAS_METAL
    pixr_engine_t *eng = pixr_engine_open(weights_dir, &opt);
    if (!eng) {
        fprintf(stderr, "pixrenderer: failed to load %s\n", weights_dir);
        return 1;
    }
    int rc = 0;
    if (bench_kernels) {
        rc |= pixr_engine_bench_kernels(eng);
    }
    if (verify_path) {
        if (!ref_text) {
            fprintf(stderr, "pixrenderer: --verify requires --ref-text\n");
            rc = 1;
        } else {
            rc |= pixr_engine_verify_ref(eng, verify_path, ref_text, verify_blocks);
        }
    }
    if (bench_blocks > 0) {
        rc |= run_stream_bench(eng, ref_stream ? ref_stream : verify_path, ref_text, bench_blocks, fast, seed,
                               opt.profile_passes, save_frames, compare_frames);
    }
    pixr_engine_close(eng);
    return rc;
#else
    (void)weights_dir; (void)fast; (void)bench_kernels; (void)bench_blocks;
    (void)verify_blocks; (void)seed; (void)verify_path; (void)ref_text;
    (void)save_frames; (void)compare_frames;
    fprintf(stderr, "pixrenderer-cli requires macOS Metal (AI_HAS_METAL=1)\n");
    return 1;
#endif
}
