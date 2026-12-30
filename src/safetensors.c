#define _POSIX_C_SOURCE 200809L
#include "safetensors.h"
#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t fnv1a_str(const char *s)
{
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return h;
}

static st_dtype_t parse_dtype(const char *s, size_t len)
{
    if (len == 3 && memcmp(s, "F32", 3) == 0) return ST_F32;
    if (len == 3 && memcmp(s, "F16", 3) == 0) return ST_F16;
    if (len == 4 && memcmp(s, "BF16", 4) == 0) return ST_BF16;
    if (len == 2 && memcmp(s, "U8", 2) == 0) return ST_U8;
    if (len == 3 && memcmp(s, "I32", 3) == 0) return ST_I32;
    if (len == 7 && memcmp(s, "F8_E4M3", 7) == 0) return ST_F8_E4M3;
    if (len == 3 && memcmp(s, "U32", 3) == 0) return ST_U32;
    if (len == 2 && memcmp(s, "I8", 2) == 0) return ST_I8;
    if (len == 3 && memcmp(s, "I64", 3) == 0) return ST_I64;
    if (len == 3 && memcmp(s, "U16", 3) == 0) return ST_U16;
    if (len == 4 && memcmp(s, "BOOL", 4) == 0) return ST_BOOL;
    return ST_UNKNOWN;
}

static const char *skip_ws(const char *p, const char *end)
{
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_string(const char *p, const char *end, const char **out_s, size_t *out_len)
{
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    const char *start = p;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p += 2;
        else p++;
    }
    if (p >= end) return NULL;
    *out_s = start;
    *out_len = (size_t)(p - start);
    return p + 1;
}

static const char *skip_json_value(const char *p, const char *end)
{
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        const char *s;
        size_t l;
        return parse_json_string(p, end, &s, &l);
    }
    if (*p == '{' || *p == '[') {
        char close_ch = (*p == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p++;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) p += 2;
                    else p++;
                }
                if (p < end) p++;
            } else if (*p == '{' || *p == '[') {
                depth++;
                p++;
            } else if (*p == '}' || *p == ']') {
                depth--;
                p++;
            } else {
                p++;
            }
        }
        (void)close_ch;
        return depth == 0 ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static const char *parse_u64(const char *p, const char *end, uint64_t *out)
{
    p = skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return NULL;
        v = v * 10ULL + d;
        p++;
    }
    *out = v;
    return p;
}

static int push_tensor(st_model_t *m, const st_tensor_t *t)
{
    if (m->n_tensors >= m->cap_tensors) {
        uint32_t nc = m->cap_tensors ? m->cap_tensors * 2 : 16384;
        st_tensor_t *nt = realloc(m->tensors, (size_t)nc * sizeof(st_tensor_t));
        if (!nt) return -1;
        m->tensors = nt;
        m->cap_tensors = nc;
    }
    m->tensors[m->n_tensors++] = *t;
    return 0;
}

static int parse_shard_header(st_model_t *m, uint32_t shard_idx)
{
    st_shard_t *sh = &m->shards[shard_idx];
    if (sh->file_size < 8) return -1;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, sh->base, 8);
    if (hdr_len > (uint64_t)sh->file_size - 8ULL) return -1;
    sh->data_offset = 8ULL + hdr_len;

    const char *p = (const char *)sh->base + 8;
    const char *end = p + hdr_len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return -1;
        if (*p == '}') break;
        const char *k;
        size_t klen;
        p = parse_json_string(p, end, &k, &klen);
        if (!p) return -1;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return -1;
        p++;
        p = skip_ws(p, end);
        if (klen == 12 && memcmp(k, "__metadata__", 12) == 0) {
            p = skip_json_value(p, end);
            if (!p) return -1;
        } else {
            if (p >= end || *p != '{') return -1;
            p++;
            st_tensor_t t;
            memset(&t, 0, sizeof(t));
            t.shard = shard_idx;
            uint64_t off0 = 0, off1 = 0;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) return -1;
                if (*p == '}') { p++; break; }
                const char *fk;
                size_t fklen;
                p = parse_json_string(p, end, &fk, &fklen);
                if (!p) return -1;
                p = skip_ws(p, end);
                if (p >= end || *p != ':') return -1;
                p++;
                p = skip_ws(p, end);
                if (fklen == 5 && memcmp(fk, "dtype", 5) == 0) {
                    const char *dv;
                    size_t dvlen;
                    p = parse_json_string(p, end, &dv, &dvlen);
                    if (!p) return -1;
                    t.dtype = parse_dtype(dv, dvlen);
                } else if (fklen == 5 && memcmp(fk, "shape", 5) == 0) {
                    if (p >= end || *p != '[') return -1;
                    p++;
                    while (p < end) {
                        p = skip_ws(p, end);
                        if (p >= end) return -1;
                        if (*p == ']') { p++; break; }
                        uint64_t d = 0;
                        p = parse_u64(p, end, &d);
                        if (!p) return -1;
                        if (t.ndim < 6) t.shape[t.ndim] = d;
                        t.ndim++;
                        p = skip_ws(p, end);
                        if (p < end && *p == ',') p++;
                    }
                } else if (fklen == 12 && memcmp(fk, "data_offsets", 12) == 0) {
                    if (p >= end || *p != '[') return -1;
                    p++;
                    p = parse_u64(p, end, &off0);
                    if (!p) return -1;
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                    p = parse_u64(p, end, &off1);
                    if (!p) return -1;
                    p = skip_ws(p, end);
                    if (p >= end || *p != ']') return -1;
                    p++;
                } else {
                    p = skip_json_value(p, end);
                    if (!p) return -1;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (off1 < off0 || off1 > (uint64_t)sh->file_size - sh->data_offset) return -1;
            t.offset = sh->data_offset + off0;
            t.nbytes = off1 - off0;
            t.name = malloc(klen + 1);
            if (!t.name) return -1;
            memcpy(t.name, k, klen);
            t.name[klen] = '\0';
            if (push_tensor(m, &t) != 0) {
                free(t.name);
                return -1;
            }
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    return 0;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static int build_ht(st_model_t *m)
{
    uint32_t cap = 1024;
    while (cap < m->n_tensors * 2 + 16) cap <<= 1;
    m->ht_slots = malloc((size_t)cap * sizeof(int32_t));
    if (!m->ht_slots) return -1;
    for (uint32_t i = 0; i < cap; i++) m->ht_slots[i] = -1;
    m->ht_mask = cap - 1;
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        uint32_t slot = (uint32_t)(fnv1a_str(m->tensors[i].name) & m->ht_mask);
        while (m->ht_slots[slot] >= 0) slot = (slot + 1) & m->ht_mask;
        m->ht_slots[slot] = (int32_t)i;
    }
    return 0;
}

static int open_shard(st_model_t *m, const char *path)
{
    if (m->n_shards >= ST_MAX_SHARDS) return -1;
    st_shard_t *sh = &m->shards[m->n_shards];
    memset(sh, 0, sizeof(*sh));
    sh->fd = -1;
    if (snprintf(sh->path, sizeof(sh->path), "%s", path) >= (int)sizeof(sh->path)) return -1;
    sh->fd = open(path, O_RDONLY);
    if (sh->fd < 0) return -1;
    struct stat st;
    if (fstat(sh->fd, &st) != 0 || st.st_size < 8) {
        close(sh->fd);
        sh->fd = -1;
        return -1;
    }
    sh->file_size = (size_t)st.st_size;
    sh->base = mmap(NULL, sh->file_size, PROT_READ, MAP_SHARED, sh->fd, 0);
    if (sh->base == MAP_FAILED) {
        sh->base = NULL;
        close(sh->fd);
        sh->fd = -1;
        return -1;
    }
    uint32_t idx = m->n_shards++;
    return parse_shard_header(m, idx);
}

int st_model_open_prefix(st_model_t *m, const char *dir, const char *prefix)
{
    memset(m, 0, sizeof(*m));
    snprintf(m->dir, sizeof(m->dir), "%s", dir);
    DIR *d = opendir(m->dir);
    if (!d) return -1;
    char *files[ST_MAX_SHARDS];
    uint32_t nf = 0;
    size_t plen = prefix ? strlen(prefix) : 0;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        size_t nlen = strlen(ent->d_name);
        if (nlen > 12 && strcmp(ent->d_name + nlen - 12, ".safetensors") == 0) {
            if (plen > 0 && strncmp(ent->d_name, prefix, plen) != 0) continue;
            if (nf < ST_MAX_SHARDS) {
                char *full = malloc(strlen(m->dir) + nlen + 2);
                if (!full) { closedir(d); st_model_close(m); return -1; }
                sprintf(full, "%s/%s", m->dir, ent->d_name);
                files[nf++] = full;
            }
        }
    }
    closedir(d);
    if (nf == 0) return -1;
    qsort(files, nf, sizeof(char *), cmp_str);
    int rc = 0;
    for (uint32_t i = 0; i < nf; i++) {
        if (rc == 0) rc = open_shard(m, files[i]);
        free(files[i]);
    }
    if (rc != 0) { st_model_close(m); return -1; }
    if (build_ht(m) != 0) { st_model_close(m); return -1; }
    return 0;
}

static int collect_shards_from_index(const char *dir, const char *index_path,
                                     char *files[ST_MAX_SHARDS], uint32_t *out_nf)
{
    FILE *f = fopen(index_path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    long fsz = ftell(f);
    if (fsz <= 0 || fsz > 64L * 1024L * 1024L) { fclose(f); return -1; }
    rewind(f);
    char *buf = malloc((size_t)fsz + 1);
    if (!buf) { fclose(f); return -1; }
    if (fread(buf, 1, (size_t)fsz, f) != (size_t)fsz) { free(buf); fclose(f); return -1; }
    fclose(f);
    buf[fsz] = '\0';

    const char *p = buf;
    const char *end = buf + fsz;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') { free(buf); return -1; }
    p++;

    uint32_t nf = 0;
    int found_wm = 0;
    int err = 0;
    while (p < end && !err) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k;
        size_t klen;
        p = parse_json_string(p, end, &k, &klen);
        if (!p) { err = 1; break; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { err = 1; break; }
        p++;
        p = skip_ws(p, end);
        if (klen == 10 && memcmp(k, "weight_map", 10) == 0) {
            if (p >= end || *p != '{') { err = 1; break; }
            found_wm = 1;
            p++;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) { err = 1; break; }
                if (*p == '}') { p++; break; }
                const char *tk;
                size_t tklen;
                p = parse_json_string(p, end, &tk, &tklen);
                if (!p) { err = 1; break; }
                p = skip_ws(p, end);
                if (p >= end || *p != ':') { err = 1; break; }
                p++;
                const char *sv;
                size_t svlen;
                p = parse_json_string(p, end, &sv, &svlen);
                if (!p) { err = 1; break; }
                if (svlen == 0 || svlen >= 512 || memchr(sv, '/', svlen) != NULL ||
                    (svlen == 1 && sv[0] == '.') ||
                    (svlen == 2 && sv[0] == '.' && sv[1] == '.')) {
                    err = 1;
                    break;
                }
                size_t dlen = strlen(dir);
                char *full = malloc(dlen + svlen + 2);
                if (!full) { err = 1; break; }
                memcpy(full, dir, dlen);
                full[dlen] = '/';
                memcpy(full + dlen + 1, sv, svlen);
                full[dlen + 1 + svlen] = '\0';
                int dup = 0;
                for (uint32_t i = 0; i < nf; i++) {
                    if (strcmp(files[i], full) == 0) { dup = 1; break; }
                }
                if (!dup) {
                    if (nf < ST_MAX_SHARDS) {
                        files[nf++] = full;
                    } else {
                        free(full);
                        err = 1;
                        break;
                    }
                } else {
                    free(full);
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
        } else {
            p = skip_json_value(p, end);
            if (!p) { err = 1; break; }
        }
        if (err) break;
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    free(buf);
    if (err || !found_wm || nf == 0) {
        for (uint32_t i = 0; i < nf; i++) { free(files[i]); files[i] = NULL; }
        return -1;
    }
    *out_nf = nf;
    return 0;
}

int st_model_open(st_model_t *m, const char *dir_or_file)
{
    memset(m, 0, sizeof(*m));
    for (uint32_t i = 0; i < ST_MAX_SHARDS; i++) m->shards[i].fd = -1;
    struct stat st;
    if (stat(dir_or_file, &st) != 0) return -1;
    if (S_ISREG(st.st_mode)) {
        const char *slash = strrchr(dir_or_file, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - dir_or_file);
            if (dlen >= sizeof(m->dir)) dlen = sizeof(m->dir) - 1;
            memcpy(m->dir, dir_or_file, dlen);
            m->dir[dlen] = '\0';
        } else {
            snprintf(m->dir, sizeof(m->dir), ".");
        }
        size_t plen = strlen(dir_or_file);
        if (plen > 12 && strcmp(dir_or_file + plen - 12, ".safetensors") == 0) {
            if (open_shard(m, dir_or_file) != 0) { st_model_close(m); return -1; }
            if (build_ht(m) != 0) { st_model_close(m); return -1; }
            return 0;
        }
        dir_or_file = m->dir;
    } else {
        if (snprintf(m->dir, sizeof(m->dir), "%s", dir_or_file) >= (int)sizeof(m->dir)) return -1;
    }

    char *files[ST_MAX_SHARDS] = {0};
    uint32_t nf = 0;
    char idx_path[1200];
    if (snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", m->dir) < (int)sizeof(idx_path)) {
        struct stat ist;
        if (stat(idx_path, &ist) == 0 && S_ISREG(ist.st_mode)) {
            if (collect_shards_from_index(m->dir, idx_path, files, &nf) != 0) {
                return -1;
            }
        }
    }

    if (nf == 0) {
        DIR *d = opendir(m->dir);
        if (!d) return -1;
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            size_t nlen = strlen(ent->d_name);
            if (nlen > 12 && strcmp(ent->d_name + nlen - 12, ".safetensors") == 0) {
                if (nf >= ST_MAX_SHARDS) {
                    closedir(d);
                    for (uint32_t i = 0; i < nf; i++) free(files[i]);
                    st_model_close(m);
                    return -1;
                }
                char *full = malloc(strlen(m->dir) + nlen + 2);
                if (!full) {
                    closedir(d);
                    for (uint32_t i = 0; i < nf; i++) free(files[i]);
                    st_model_close(m);
                    return -1;
                }
                sprintf(full, "%s/%s", m->dir, ent->d_name);
                files[nf++] = full;
            }
        }
        closedir(d);
    }
    if (nf == 0) return -1;
    qsort(files, nf, sizeof(char *), cmp_str);
    int rc = 0;
    for (uint32_t i = 0; i < nf; i++) {
        if (rc == 0) rc = open_shard(m, files[i]);
        free(files[i]);
    }
    if (rc != 0) { st_model_close(m); return -1; }
    if (build_ht(m) != 0) { st_model_close(m); return -1; }
    return 0;
}

void st_model_close(st_model_t *m)
{
    for (uint32_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
    free(m->tensors);
    free(m->ht_slots);
    for (uint32_t i = 0; i < m->n_shards; i++) {
        if (m->shards[i].base) munmap(m->shards[i].base, m->shards[i].file_size);
        if (m->shards[i].fd >= 0) close(m->shards[i].fd);
    }
    memset(m, 0, sizeof(*m));
}

const st_tensor_t *st_find(const st_model_t *m, const char *name)
{
    if (!m->ht_slots) return NULL;
    uint32_t slot = (uint32_t)(fnv1a_str(name) & m->ht_mask);
    while (m->ht_slots[slot] >= 0) {
        const st_tensor_t *t = &m->tensors[m->ht_slots[slot]];
        if (strcmp(t->name, name) == 0) return t;
        slot = (slot + 1) & m->ht_mask;
    }
    return NULL;
}

const uint8_t *st_tensor_ptr(const st_model_t *m, const st_tensor_t *t)
{
    return (const uint8_t *)m->shards[t->shard].base + t->offset;
}
