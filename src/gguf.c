#define _POSIX_C_SOURCE 200809L
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int bad;                /* set once any read runs past the end */
} reader_t;

#define GGUF_MAX_VOCAB      (1u << 24)
#define GGUF_MAX_ALIGNMENT  (1u << 20)
#define GGUF_MAX_ARRAY_NEST 8

static int r_bytes(reader_t *r, void *out, size_t n)
{
    if ((size_t)(r->end - r->p) < n) { r->bad = 1; return -1; }
    if (out) memcpy(out, r->p, n);
    r->p += n;
    return 0;
}

static uint32_t r_u32(reader_t *r) { uint32_t v = 0; r_bytes(r, &v, 4); return v; }
static int32_t  r_i32(reader_t *r) { int32_t  v = 0; r_bytes(r, &v, 4); return v; }
static uint64_t r_u64(reader_t *r) { uint64_t v = 0; r_bytes(r, &v, 8); return v; }
static float    r_f32(reader_t *r) { float    v = 0; r_bytes(r, &v, 4); return v; }

static int r_str_view(reader_t *r, const char **ptr, uint32_t *len)
{
    uint64_t n = 0;
    if (r_bytes(r, &n, 8) != 0) return -1;
    if ((size_t)(r->end - r->p) < n || n > INT32_MAX) return -1;
    if (ptr) *ptr = (const char *)r->p;
    if (len) *len = (uint32_t)n;
    r->p += n;
    return 0;
}

static size_t r_left(const reader_t *r) { return (size_t)(r->end - r->p); }

static int skip_val(reader_t *r, uint32_t t, int depth)
{
    switch (t) {
        case 0: case 1: case 7: return r_bytes(r, NULL, 1);
        case 2: case 3:         return r_bytes(r, NULL, 2);
        case 4: case 5: case 6: return r_bytes(r, NULL, 4);
        case 10: case 11: case 12: return r_bytes(r, NULL, 8);
        case 8: return r_str_view(r, NULL, NULL);
        case 9: {
            uint32_t et = r_u32(r);
            uint64_t cnt = r_u64(r);
            if (r->bad || depth >= GGUF_MAX_ARRAY_NEST) return -1;
            for (uint64_t i = 0; i < cnt; i++) {
                if (skip_val(r, et, depth + 1) != 0) return -1;
            }
            return 0;
        }
        default: return -1;
    }
}

static int key_eq(const char *k, uint32_t klen, const char *lit)
{
    size_t n = strlen(lit);
    return klen == n && memcmp(k, lit, n) == 0;
}

static int key_ends_with(const char *k, uint32_t klen, const char *suffix)
{
    size_t n = strlen(suffix);
    return klen >= n && memcmp(k + (klen - n), suffix, n) == 0;
}

/* Bytes used by a tensor, or 0 if the size is unknown or overflows. */
static size_t tensor_bytes(const gguf_tensor_t *t)
{
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) {
        if (t->dims[d] == 0 || ne > (UINT64_MAX >> 3) / t->dims[d]) return 0;
        ne *= t->dims[d];
    }
    switch (t->ggml_type) {
        case GGUF_TYPE_Q8_0: return t->dims[0] % AI_QK8_0 ? 0 : (size_t)(ne / AI_QK8_0) * sizeof(ai_block_q8_0);
        case GGUF_TYPE_Q4_0: return t->dims[0] % AI_QK4_0 ? 0 : (size_t)(ne / AI_QK4_0) * sizeof(ai_block_q4_0);
        case GGUF_TYPE_Q4_K: return t->dims[0] % 256 ? 0 : (size_t)(ne / 256) * 144;
        case GGUF_TYPE_Q6_K: return t->dims[0] % 256 ? 0 : (size_t)(ne / 256) * 210;
        case GGUF_TYPE_F16:
        case GGUF_TYPE_BF16: return (size_t)ne * 2;
        case GGUF_TYPE_F32:  return (size_t)ne * 4;
        default:             return 0;
    }
}

static int is_sized_type(uint32_t t)
{
    return t == GGUF_TYPE_Q8_0 || t == GGUF_TYPE_Q4_0 || t == GGUF_TYPE_Q4_K ||
           t == GGUF_TYPE_Q6_K || t == GGUF_TYPE_F16 || t == GGUF_TYPE_BF16 ||
           t == GGUF_TYPE_F32;
}

int gguf_open(gguf_file_t *g, const char *path)
{
    memset(g, 0, sizeof(*g));
    g->rope_theta = 1000000.0f;
    g->rms_eps = 1e-6f;
    g->eos_id = 151645;
    g->bos_id = 151643;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("gguf_open");
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }
    size_t fsize = (size_t)st.st_size;
    void *base = mmap(NULL, fsize, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) {
        perror("mmap");
        return -1;
    }
    g->mmap_base = base;
    g->mmap_size = fsize;

    reader_t r = { (const uint8_t *)base, (const uint8_t *)base + fsize, 0 };
    char magic[4];
    if (r_bytes(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "gguf: bad magic\n");
        gguf_close(g);
        return -1;
    }
    uint32_t ver = r_u32(&r);
    uint64_t n_tensors = r_u64(&r);
    uint64_t n_kv = r_u64(&r);
    if (ver < 2 || ver > 3) {
        fprintf(stderr, "gguf: unsupported version %u\n", ver);
        gguf_close(g);
        return -1;
    }

    uint64_t alignment = 32;
    uint64_t n_types = 0;
    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint32_t klen = 0;
        if (r_str_view(&r, &k, &klen) != 0) goto fail;
        uint32_t vt = r_u32(&r);

        if (key_eq(k, klen, "general.architecture") && vt == 8) {
            const char *v = NULL; uint32_t vlen = 0;
            if (r_str_view(&r, &v, &vlen) != 0) goto fail;
            if (vlen >= sizeof(g->arch)) vlen = sizeof(g->arch) - 1;
            memcpy(g->arch, v, vlen);
            g->arch[vlen] = '\0';
        } else if (key_eq(k, klen, "general.alignment") && vt == 4) {
            alignment = r_u32(&r);
        } else if (key_ends_with(k, klen, ".block_count") && vt == 4) {
            g->n_layers = r_u32(&r);
        } else if (key_ends_with(k, klen, ".embedding_length") && vt == 4) {
            g->n_embd = r_u32(&r);
        } else if (key_ends_with(k, klen, ".feed_forward_length") && vt == 4) {
            g->n_ff = r_u32(&r);
        } else if (key_ends_with(k, klen, ".attention.head_count") && vt == 4) {
            g->n_heads = r_u32(&r);
        } else if (key_ends_with(k, klen, ".attention.head_count_kv") && vt == 4) {
            g->n_kv_heads = r_u32(&r);
        } else if (key_ends_with(k, klen, ".attention.key_length") && vt == 4) {
            g->head_dim = r_u32(&r);
        } else if (key_ends_with(k, klen, ".context_length") && vt == 4) {
            g->context_len = r_u32(&r);
        } else if (key_ends_with(k, klen, ".rope.freq_base") && vt == 6) {
            g->rope_theta = r_f32(&r);
        } else if (key_ends_with(k, klen, ".attention.layer_norm_rms_epsilon") && vt == 6) {
            g->rms_eps = r_f32(&r);
        } else if (key_eq(k, klen, "tokenizer.ggml.pre") && vt == 8) {
            const char *v = NULL; uint32_t vlen = 0;
            if (r_str_view(&r, &v, &vlen) != 0) goto fail;
            if (vlen >= sizeof(g->tok_pre)) vlen = sizeof(g->tok_pre) - 1;
            memcpy(g->tok_pre, v, vlen);
            g->tok_pre[vlen] = '\0';
        } else if (key_eq(k, klen, "tokenizer.ggml.eos_token_id") && vt == 4) {
            g->eos_id = r_u32(&r);
        } else if (key_eq(k, klen, "tokenizer.ggml.bos_token_id") && vt == 4) {
            g->bos_id = r_u32(&r);
        } else if (key_eq(k, klen, "tokenizer.ggml.tokens") && vt == 9) {
            uint32_t et = r_u32(&r);
            uint64_t cnt = r_u64(&r);
            if (r.bad || et != 8 || g->token_ptrs) goto fail;
            if (cnt == 0 || cnt > GGUF_MAX_VOCAB || cnt > r_left(&r) / 8) goto fail;
            g->vocab_size = (uint32_t)cnt;
            g->token_ptrs = malloc(cnt * sizeof(char *));
            g->token_lens = malloc(cnt * sizeof(uint32_t));
            if (!g->token_ptrs || !g->token_lens) goto fail;
            for (uint64_t j = 0; j < cnt; j++) {
                if (r_str_view(&r, &g->token_ptrs[j], &g->token_lens[j]) != 0) goto fail;
            }
        } else if (key_eq(k, klen, "tokenizer.ggml.token_type") && vt == 9) {
            uint32_t et = r_u32(&r);
            uint64_t cnt = r_u64(&r);
            if (r.bad || et != 5 || g->token_types) goto fail;
            if (cnt == 0 || cnt > GGUF_MAX_VOCAB || cnt > r_left(&r) / 4) goto fail;
            n_types = cnt;
            g->token_types = malloc(cnt * sizeof(int32_t));
            if (!g->token_types) goto fail;
            for (uint64_t j = 0; j < cnt; j++) g->token_types[j] = r_i32(&r);
        } else if (key_eq(k, klen, "tokenizer.ggml.merges") && vt == 9) {
            uint32_t et = r_u32(&r);
            uint64_t cnt = r_u64(&r);
            if (r.bad || et != 8 || g->merge_ptrs) goto fail;
            if (cnt > GGUF_MAX_VOCAB || cnt > r_left(&r) / 8) goto fail;
            g->n_merges = (uint32_t)cnt;
            g->merge_ptrs = malloc(cnt * sizeof(char *));
            g->merge_lens = malloc(cnt * sizeof(uint32_t));
            if (cnt && (!g->merge_ptrs || !g->merge_lens)) goto fail;
            for (uint64_t j = 0; j < cnt; j++) {
                if (r_str_view(&r, &g->merge_ptrs[j], &g->merge_lens[j]) != 0) goto fail;
            }
        } else {
            if (skip_val(&r, vt, 0) != 0) goto fail;
        }
        if (r.bad) goto fail;
    }

    if (alignment == 0 || alignment > GGUF_MAX_ALIGNMENT || (alignment & (alignment - 1))) goto fail;
    if (g->token_types && n_types != g->vocab_size) goto fail;

    if (g->head_dim == 0 && g->n_heads > 0) {
        g->head_dim = g->n_embd / g->n_heads;
    }

    /* Each tensor header takes at least 24 bytes, which bounds the allocation. */
    if (n_tensors > r_left(&r) / 24) goto fail;
    g->tensors = calloc(n_tensors ? n_tensors : 1, sizeof(gguf_tensor_t));   /* split files may start with an empty shard */
    if (!g->tensors) goto fail;
    g->n_tensors = n_tensors;
    for (uint64_t i = 0; i < n_tensors; i++) {
        const char *name = NULL;
        uint32_t nlen = 0;
        if (r_str_view(&r, &name, &nlen) != 0) goto fail;
        g->tensors[i].name = malloc(nlen + 1);
        if (!g->tensors[i].name) goto fail;
        memcpy(g->tensors[i].name, name, nlen);
        g->tensors[i].name[nlen] = '\0';

        uint32_t nd = r_u32(&r);
        if (nd > 4) goto fail;
        g->tensors[i].ndims = nd;
        for (uint32_t d = 0; d < nd; d++) {
            g->tensors[i].dims[d] = r_u64(&r);
        }
        g->tensors[i].ggml_type = r_u32(&r);
        g->tensors[i].offset = r_u64(&r);
        if (r.bad) goto fail;
    }

    size_t header_end = (size_t)(r.p - (const uint8_t *)base);
    g->data_offset = (header_end + alignment - 1) & ~(size_t)(alignment - 1);
    if (n_tensors > 0 && g->data_offset > fsize) goto fail;
    for (uint64_t i = 0; i < n_tensors; i++) {
        const gguf_tensor_t *t = &g->tensors[i];
        size_t avail = fsize - g->data_offset;
        size_t need = tensor_bytes(t);
        if (t->offset > avail || t->offset % alignment ||
            (is_sized_type(t->ggml_type) && (need == 0 || need > avail - (size_t)t->offset))) {
            fprintf(stderr, "gguf: tensor %s is outside the file or has an invalid shape\n", t->name);
            goto fail;
        }
    }
    return 0;

fail:
    fprintf(stderr, "gguf: parse failed\n");
    gguf_close(g);
    return -1;
}

void gguf_close(gguf_file_t *g)
{
    if (!g) return;
    if (g->tensors) {
        for (uint64_t i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
        free(g->tensors);
    }
    free(g->token_ptrs);
    free(g->token_lens);
    free(g->token_types);
    free(g->merge_ptrs);
    free(g->merge_lens);
    if (g->mmap_base && g->mmap_base != MAP_FAILED) {
        munmap(g->mmap_base, g->mmap_size);
    }
    memset(g, 0, sizeof(*g));
}

const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *g, const char *name)
{
    for (uint64_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) {
            return &g->tensors[i];
        }
    }
    return NULL;
}

const void *gguf_tensor_data(const gguf_file_t *g, const gguf_tensor_t *t)
{
    return (const uint8_t *)g->mmap_base + g->data_offset + t->offset;
}
