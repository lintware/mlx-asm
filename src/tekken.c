#define _POSIX_C_SOURCE 200809L
#include "tekken.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_bytes(const uint8_t *b, uint32_t len)
{
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int b64_val(unsigned char c)
{
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static size_t b64_decode(const char *src, size_t slen, uint8_t *dst)
{
    size_t out = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '=') break;
        int v = b64_val(c);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[out++] = (uint8_t)((acc >> bits) & 0xFF);
        }
    }
    return out;
}

static const char *tk_skip_ws(const char *p, const char *end)
{
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *tk_parse_str(const char *p, const char *end, const char **out, size_t *out_len)
{
    p = tk_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    const char *s = p;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p += 2;
        else p++;
    }
    if (p >= end) return NULL;
    *out = s;
    *out_len = (size_t)(p - s);
    return p + 1;
}

static size_t tk_unescape(const char *src, size_t slen, uint8_t *dst)
{
    size_t out = 0;
    for (size_t i = 0; i < slen; i++) {
        if (src[i] == '\\' && i + 1 < slen) {
            i++;
            char c = src[i];
            if (c == 'n') dst[out++] = '\n';
            else if (c == 'r') dst[out++] = '\r';
            else if (c == 't') dst[out++] = '\t';
            else if (c == '"' || c == '\\' || c == '/') dst[out++] = (uint8_t)c;
            else if (c == 'u' && i + 4 < slen) {
                unsigned int cp = 0;
                for (int k = 1; k <= 4; k++) {
                    char h = src[i + k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned int)(h - 'A' + 10);
                }
                i += 4;
                if (cp < 0x80) {
                    dst[out++] = (uint8_t)cp;
                } else if (cp < 0x800) {
                    dst[out++] = (uint8_t)(0xC0 | (cp >> 6));
                    dst[out++] = (uint8_t)(0x80 | (cp & 0x3F));
                } else {
                    dst[out++] = (uint8_t)(0xE0 | (cp >> 12));
                    dst[out++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
                    dst[out++] = (uint8_t)(0x80 | (cp & 0x3F));
                }
            } else {
                dst[out++] = (uint8_t)c;
            }
        } else {
            dst[out++] = (uint8_t)src[i];
        }
    }
    return out;
}

static const char *tk_parse_u32(const char *p, const char *end, uint32_t *out)
{
    p = tk_skip_ws(p, end);
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint32_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        v = v * 10 + (uint32_t)(*p - '0');
        p++;
    }
    *out = v;
    return p;
}

static const char *tk_skip_val(const char *p, const char *end)
{
    p = tk_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        const char *s;
        size_t l;
        return tk_parse_str(p, end, &s, &l);
    }
    if (*p == '{' || *p == '[') {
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
        return depth == 0 ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

static int32_t tk_spec_lookup(const tekken_t *tk, const uint8_t *b, uint32_t len)
{
    if (!tk->spec_ht_slots) return -1;
    uint32_t slot = (uint32_t)(fnv1a_bytes(b, len) & tk->spec_ht_mask);
    while (tk->spec_ht_slots[slot] >= 0) {
        int32_t id = tk->spec_ht_slots[slot];
        const tekken_entry_t *e = &tk->entries[id];
        if (e->len == len && memcmp(e->bytes, b, len) == 0) return id;
        slot = (slot + 1) & tk->spec_ht_mask;
    }
    return -1;
}

static int32_t tk_lookup(const tekken_t *tk, const uint8_t *b, uint32_t len)
{
    uint32_t slot = (uint32_t)(fnv1a_bytes(b, len) & tk->ht_mask);
    while (tk->ht_slots[slot] >= 0) {
        int32_t id = tk->ht_slots[slot];
        const tekken_entry_t *e = &tk->entries[id];
        if (e->len == len && memcmp(e->bytes, b, len) == 0) return id;
        slot = (slot + 1) & tk->ht_mask;
    }
    return -1;
}

int tekken_load(tekken_t *tk, const char *path)
{
    memset(tk, 0, sizeof(*tk));
    tk->vocab_size = 262144;
    tk->n_special = 1000;
    tk->bos_id = 1;
    tk->eos_id = 2;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz <= 0) { fclose(f); return -1; }
    char *raw = malloc((size_t)fsz + 1);
    if (!raw) { fclose(f); return -1; }
    if (fread(raw, 1, (size_t)fsz, f) != (size_t)fsz) {
        free(raw);
        fclose(f);
        return -1;
    }
    raw[fsz] = '\0';
    fclose(f);

    const char *p = raw;
    const char *end = raw + fsz;
    const char *cfg_p = strstr(raw, "\"default_vocab_size\"");
    if (cfg_p) {
        cfg_p = strchr(cfg_p, ':');
        if (cfg_p) tk_parse_u32(cfg_p + 1, end, &tk->vocab_size);
    }
    const char *sp_p = strstr(raw, "\"default_num_special_tokens\"");
    if (sp_p) {
        sp_p = strchr(sp_p, ':');
        if (sp_p) tk_parse_u32(sp_p + 1, end, &tk->n_special);
    }

    tk->entries = calloc(tk->vocab_size, sizeof(tekken_entry_t));
    tk->blob = malloc((size_t)fsz);
    tk->special_ids = malloc(tk->n_special * sizeof(int32_t));
    if (!tk->entries || !tk->blob || !tk->special_ids) {
        free(raw);
        tekken_free(tk);
        return -1;
    }
    size_t blob_pos = 0;

    p = tk_skip_ws(p, end);
    if (p >= end || *p != '{') { free(raw); tekken_free(tk); return -1; }
    p++;

    while (p < end) {
        p = tk_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k;
        size_t klen;
        p = tk_parse_str(p, end, &k, &klen);
        if (!p) break;
        p = tk_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = tk_skip_ws(p, end);

        int is_vocab = (klen == 5 && memcmp(k, "vocab", 5) == 0);
        int is_spec = (klen == 14 && memcmp(k, "special_tokens", 14) == 0);
        if ((is_vocab || is_spec) && p < end && *p == '[') {
            p++;
            while (p < end) {
                p = tk_skip_ws(p, end);
                if (p >= end) break;
                if (*p == ']') { p++; break; }
                if (*p != '{') { p = tk_skip_val(p, end); if (!p) break; continue; }
                p++;
                uint32_t rank = 0;
                const char *tb = NULL;
                size_t tblen = 0;
                const char *ts = NULL;
                size_t tslen = 0;
                while (p < end) {
                    p = tk_skip_ws(p, end);
                    if (p >= end) break;
                    if (*p == '}') { p++; break; }
                    const char *fk;
                    size_t fklen;
                    p = tk_parse_str(p, end, &fk, &fklen);
                    if (!p) break;
                    p = tk_skip_ws(p, end);
                    if (p >= end || *p != ':') break;
                    p++;
                    p = tk_skip_ws(p, end);
                    if (fklen == 4 && memcmp(fk, "rank", 4) == 0) {
                        p = tk_parse_u32(p, end, &rank);
                    } else if (fklen == 11 && memcmp(fk, "token_bytes", 11) == 0) {
                        p = (p < end && *p == '"') ? tk_parse_str(p, end, &tb, &tblen) : tk_skip_val(p, end);
                    } else if (fklen == 9 && memcmp(fk, "token_str", 9) == 0) {
                        p = (p < end && *p == '"') ? tk_parse_str(p, end, &ts, &tslen) : tk_skip_val(p, end);
                    } else {
                        p = tk_skip_val(p, end);
                    }
                    if (!p) break;
                    p = tk_skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
                if (!p) break;
                if (is_spec && rank < tk->n_special && ts && tslen > 0) {
                    uint8_t *dst = tk->blob + blob_pos;
                    size_t n = tk_unescape(ts, tslen, dst);
                    tk->entries[rank].bytes = dst;
                    tk->entries[rank].len = (uint32_t)n;
                    tk->entries[rank].is_special = 1;
                    blob_pos += n;
                    if (tk->n_special_list < tk->n_special) {
                        tk->special_ids[tk->n_special_list++] = (int32_t)rank;
                    }
                    if (n == 3 && memcmp(dst, "<s>", 3) == 0) tk->bos_id = (int32_t)rank;
                    if (n == 4 && memcmp(dst, "</s>", 4) == 0) tk->eos_id = (int32_t)rank;
                } else if (is_vocab) {
                    uint32_t tid = tk->n_special + rank;
                    if (tid < tk->vocab_size && tb) {
                        uint8_t *dst = tk->blob + blob_pos;
                        size_t n = b64_decode(tb, tblen, dst);
                        tk->entries[tid].bytes = dst;
                        tk->entries[tid].len = (uint32_t)n;
                        tk->entries[tid].is_special = 0;
                        blob_pos += n;
                    }
                }
                p = tk_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (!p) break;
        } else {
            p = tk_skip_val(p, end);
            if (!p) break;
        }
        p = tk_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }

    tk->blob_size = blob_pos;
    free(raw);

    uint32_t ht_cap = 1024;
    while (ht_cap < tk->vocab_size * 2) ht_cap <<= 1;
    tk->ht_slots = malloc((size_t)ht_cap * sizeof(int32_t));
    if (!tk->ht_slots) { tekken_free(tk); return -1; }
    for (uint32_t i = 0; i < ht_cap; i++) tk->ht_slots[i] = -1;
    tk->ht_mask = ht_cap - 1;

    for (uint32_t id = tk->n_special; id < tk->vocab_size; id++) {
        if (!tk->entries[id].bytes || tk->entries[id].len == 0) continue;
        if (tk_lookup(tk, tk->entries[id].bytes, tk->entries[id].len) >= 0) continue;
        uint32_t slot = (uint32_t)(fnv1a_bytes(tk->entries[id].bytes, tk->entries[id].len) & tk->ht_mask);
        while (tk->ht_slots[slot] >= 0) slot = (slot + 1) & tk->ht_mask;
        tk->ht_slots[slot] = (int32_t)id;
    }

    for (int b = 0; b < 256; b++) {
        uint8_t ub = (uint8_t)b;
        tk->byte_id[b] = tk_lookup(tk, &ub, 1);
    }

    uint32_t sht_cap = 64;
    while (sht_cap < tk->n_special_list * 4) sht_cap <<= 1;
    tk->spec_ht_slots = malloc((size_t)sht_cap * sizeof(int32_t));
    if (!tk->spec_ht_slots) { tekken_free(tk); return -1; }
    for (uint32_t i = 0; i < sht_cap; i++) tk->spec_ht_slots[i] = -1;
    tk->spec_ht_mask = sht_cap - 1;
    tk->spec_max_len = 0;
    tk->spec_has_long = 0;
    memset(tk->spec_len_mask, 0, sizeof(tk->spec_len_mask));

    for (uint32_t i = 0; i < tk->n_special_list; i++) {
        int32_t sid = tk->special_ids[i];
        const tekken_entry_t *e = &tk->entries[sid];
        if (!e->bytes || e->len == 0) continue;
        if (e->bytes[0] != '<' && e->bytes[0] != '[') continue;
        if (tk_spec_lookup(tk, e->bytes, e->len) >= 0) continue;
        uint32_t slot = (uint32_t)(fnv1a_bytes(e->bytes, e->len) & tk->spec_ht_mask);
        while (tk->spec_ht_slots[slot] >= 0) slot = (slot + 1) & tk->spec_ht_mask;
        tk->spec_ht_slots[slot] = sid;
        if (e->len > tk->spec_max_len) tk->spec_max_len = e->len;
        if (e->len <= 64) {
            tk->spec_len_mask[e->bytes[0]] |= (1ULL << (e->len - 1));
        } else {
            tk->spec_has_long = 1;
        }
    }
    return 0;
}

void tekken_free(tekken_t *tk)
{
    free(tk->entries);
    free(tk->blob);
    free(tk->ht_slots);
    free(tk->special_ids);
    free(tk->spec_ht_slots);
    memset(tk, 0, sizeof(*tk));
}

typedef struct {
    int32_t id;
    uint32_t idx;
    uint32_t rlen;
} bpe_heap_item_t;

static inline int bpe_heap_less(bpe_heap_item_t a, bpe_heap_item_t b)
{
    return a.id < b.id || (a.id == b.id && a.idx < b.idx);
}

static void bpe_heap_push(bpe_heap_item_t *h, size_t *sz, bpe_heap_item_t v)
{
    size_t i = (*sz)++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!bpe_heap_less(v, h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = v;
}

static bpe_heap_item_t bpe_heap_pop(bpe_heap_item_t *h, size_t *sz)
{
    bpe_heap_item_t top = h[0];
    size_t n = --(*sz);
    if (n > 0) {
        bpe_heap_item_t v = h[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t c = (r < n && bpe_heap_less(h[r], h[l])) ? r : l;
            if (!bpe_heap_less(h[c], v)) break;
            h[i] = h[c];
            i = c;
        }
        h[i] = v;
    }
    return top;
}

static size_t bpe_encode_chunk(const tekken_t *tk, const uint8_t *chunk, size_t len,
                               int32_t *out, size_t max_out)
{
    if (len == 0 || max_out == 0) return 0;
    if (len == 1) {
        int32_t id = tk->byte_id[chunk[0]];
        if (id >= 0) {
            out[0] = id;
            return 1;
        }
        return 0;
    }
    int32_t whole = tk_lookup(tk, chunk, (uint32_t)len);
    if (whole >= 0) {
        out[0] = whole;
        return 1;
    }

    if (len <= 64) {
        uint32_t slen[64];
        int32_t prev[64];
        int32_t next[64];
        int32_t tok_id[64];
        int32_t pair_id[64];
        for (size_t i = 0; i < len; i++) {
            slen[i] = 1;
            prev[i] = (int32_t)i - 1;
            next[i] = (i + 1 < len) ? (int32_t)(i + 1) : -1;
            tok_id[i] = tk->byte_id[chunk[i]];
            if (i + 1 < len) {
                int32_t pid = tk_lookup(tk, chunk + i, 2);
                pair_id[i] = pid >= 0 ? pid : 0x7fffffff;
            } else {
                pair_id[i] = 0x7fffffff;
            }
        }
        for (;;) {
            int32_t best_id = 0x7fffffff;
            int32_t best_idx = -1;
            for (int32_t i = 0; i >= 0; i = next[i]) {
                int32_t pid = pair_id[i];
                if (pid < best_id) {
                    best_id = pid;
                    best_idx = i;
                }
            }
            if (best_idx < 0) break;
            int32_t nxt = next[best_idx];
            int32_t nn = next[nxt];
            int32_t p = prev[best_idx];
            slen[best_idx] += slen[nxt];
            tok_id[best_idx] = best_id;
            next[best_idx] = nn;
            if (nn >= 0) prev[nn] = best_idx;
            pair_id[nxt] = 0x7fffffff;
            if (nn >= 0) {
                int32_t pid = tk_lookup(tk, chunk + best_idx, slen[best_idx] + slen[nn]);
                pair_id[best_idx] = pid >= 0 ? pid : 0x7fffffff;
            } else {
                pair_id[best_idx] = 0x7fffffff;
            }
            if (p >= 0) {
                int32_t pid = tk_lookup(tk, chunk + p, slen[p] + slen[best_idx]);
                pair_id[p] = pid >= 0 ? pid : 0x7fffffff;
            }
        }
        size_t w = 0;
        for (int32_t i = 0; i >= 0 && w < max_out; i = next[i]) {
            if (tok_id[i] >= 0) out[w++] = tok_id[i];
        }
        return w;
    }

    uint32_t *slen = malloc(len * sizeof(uint32_t));
    int32_t *prev = malloc(len * sizeof(int32_t));
    int32_t *next = malloc(len * sizeof(int32_t));
    int32_t *tok_id = malloc(len * sizeof(int32_t));
    int32_t *pair_id = malloc(len * sizeof(int32_t));
    bpe_heap_item_t *heap = malloc((len * 3 + 4) * sizeof(bpe_heap_item_t));
    if (!slen || !prev || !next || !tok_id || !pair_id || !heap) {
        free(slen); free(prev); free(next); free(tok_id); free(pair_id); free(heap);
        return 0;
    }
    size_t hsz = 0;
    for (size_t i = 0; i < len; i++) {
        slen[i] = 1;
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < len) ? (int32_t)(i + 1) : -1;
        tok_id[i] = tk->byte_id[chunk[i]];
        if (i + 1 < len) {
            int32_t pid = tk_lookup(tk, chunk + i, 2);
            pair_id[i] = pid >= 0 ? pid : 0x7fffffff;
            if (pid >= 0) {
                bpe_heap_item_t it = { pid, (uint32_t)i, 2 };
                bpe_heap_push(heap, &hsz, it);
            }
        } else {
            pair_id[i] = 0x7fffffff;
        }
    }
    while (hsz > 0) {
        bpe_heap_item_t top = bpe_heap_pop(heap, &hsz);
        uint32_t idx = top.idx;
        if (slen[idx] == 0) continue;
        int32_t nxt = next[idx];
        if (nxt < 0 || slen[nxt] == 0) continue;
        if (pair_id[idx] != top.id || slen[idx] + slen[nxt] != top.rlen) continue;
        int32_t nn = next[nxt];
        int32_t p = prev[idx];
        slen[idx] += slen[nxt];
        tok_id[idx] = top.id;
        slen[nxt] = 0;
        pair_id[nxt] = 0x7fffffff;
        next[idx] = nn;
        if (nn >= 0) prev[nn] = (int32_t)idx;
        if (nn >= 0) {
            uint32_t clen = slen[idx] + slen[nn];
            int32_t pid = tk_lookup(tk, chunk + idx, clen);
            pair_id[idx] = pid >= 0 ? pid : 0x7fffffff;
            if (pid >= 0) {
                bpe_heap_item_t it = { pid, idx, clen };
                bpe_heap_push(heap, &hsz, it);
            }
        } else {
            pair_id[idx] = 0x7fffffff;
        }
        if (p >= 0) {
            uint32_t clen = slen[p] + slen[idx];
            int32_t pid = tk_lookup(tk, chunk + p, clen);
            pair_id[p] = pid >= 0 ? pid : 0x7fffffff;
            if (pid >= 0) {
                bpe_heap_item_t it = { pid, (uint32_t)p, clen };
                bpe_heap_push(heap, &hsz, it);
            }
        }
    }
    size_t w = 0;
    for (int32_t i = 0; i >= 0 && w < max_out; i = next[i]) {
        if (tok_id[i] >= 0) out[w++] = tok_id[i];
    }
    free(slen); free(prev); free(next); free(tok_id); free(pair_id); free(heap);
    return w;
}

static int is_ascii_upper(unsigned char c)
{
    return c >= 'A' && c <= 'Z';
}

static int is_ascii_lower_or_utf8(unsigned char c)
{
    return (c >= 'a' && c <= 'z') || c >= 0x80;
}

static int is_ascii_letter(unsigned char c)
{
    return is_ascii_upper(c) || is_ascii_lower_or_utf8(c);
}

static int is_ascii_digit(unsigned char c)
{
    return c >= '0' && c <= '9';
}

static int is_ascii_nl(unsigned char c)
{
    return c == '\r' || c == '\n';
}

static int is_ascii_ws(unsigned char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

static size_t encode_canonical_plain(const tekken_t *tk, const uint8_t *s, size_t len,
                                     int32_t *out, size_t max_out)
{
    size_t pos = 0;
    size_t n_out = 0;
    while (pos < len && n_out < max_out) {
        size_t start = pos;
        size_t end = pos;
        unsigned char c = s[pos];
        int has_prefix = (!is_ascii_nl(c) && !is_ascii_letter(c) && !is_ascii_digit(c));
        size_t p1 = has_prefix ? (pos + 1) : pos;

        if (p1 < len && is_ascii_letter(s[p1])) {
            size_t q = p1;
            while (q < len && is_ascii_upper(s[q])) q++;
            if (q < len && is_ascii_lower_or_utf8(s[q])) {
                while (q < len && is_ascii_lower_or_utf8(s[q])) q++;
                end = q;
            } else if (q > p1) {
                end = q;
            }
        }

        if (end == pos) {
            if (is_ascii_digit(c)) {
                size_t q = pos;
                while (q < len && is_ascii_digit(s[q])) q++;
                size_t rem = q - pos;
                size_t take = rem % 3;
                if (take == 0) take = 3;
                end = pos + take;
            } else if ((c == ' ' && pos + 1 < len && !is_ascii_ws(s[pos + 1]) &&
                        !is_ascii_letter(s[pos + 1]) && !is_ascii_digit(s[pos + 1])) ||
                       (!is_ascii_ws(c) && !is_ascii_letter(c) && !is_ascii_digit(c))) {
                size_t q = (c == ' ') ? (pos + 1) : pos;
                while (q < len && !is_ascii_ws(s[q]) && !is_ascii_letter(s[q]) && !is_ascii_digit(s[q])) q++;
                while (q < len && (s[q] == '\r' || s[q] == '\n' || s[q] == '/')) q++;
                end = q;
            } else if (is_ascii_ws(c)) {
                size_t q = pos;
                size_t last_nl_end = pos;
                while (q < len && is_ascii_ws(s[q])) {
                    if (is_ascii_nl(s[q])) last_nl_end = q + 1;
                    q++;
                }
                if (last_nl_end > pos) {
                    end = last_nl_end;
                } else if (q < len && q - pos > 1) {
                    end = q - 1;
                } else {
                    end = q;
                }
            } else {
                end = pos + 1;
            }
        }

        n_out += bpe_encode_chunk(tk, s + start, end - start, out + n_out, max_out - n_out);
        pos = end;
    }
    return n_out;
}

size_t tekken_encode_canonical(const tekken_t *tk, const char *text, size_t len,
                               int32_t *out_ids, size_t max_out)
{
    if (!tk || !text || len == 0 || !out_ids || max_out == 0) return 0;
    return encode_canonical_plain(tk, (const uint8_t *)text, len, out_ids, max_out);
}

size_t tekken_canonicalize_ids(const tekken_t *tk, const int32_t *in_ids, size_t n_in,
                               int32_t *out_ids, size_t max_out)
{
    if (!tk || !in_ids || n_in == 0 || !out_ids || max_out == 0) return 0;
    size_t max_bytes = 0;
    for (size_t i = 0; i < n_in; i++) {
        int32_t id = in_ids[i];
        if (id >= 0 && (uint32_t)id < tk->vocab_size && !tk->entries[id].is_special) {
            max_bytes += tk->entries[id].len;
        }
    }
    uint8_t *buf = max_bytes > 0 ? malloc(max_bytes) : NULL;
    if (max_bytes > 0 && !buf) return 0;
    size_t n_out = 0;
    size_t bpos = 0;
    for (size_t i = 0; i < n_in && n_out < max_out; i++) {
        int32_t id = in_ids[i];
        if (id >= 0 && (uint32_t)id < tk->vocab_size && !tk->entries[id].is_special) {
            const tekken_entry_t *e = &tk->entries[id];
            if (e->bytes && e->len > 0) {
                memcpy(buf + bpos, e->bytes, e->len);
                bpos += e->len;
            }
        } else {
            if (bpos > 0) {
                n_out += encode_canonical_plain(tk, buf, bpos, out_ids + n_out, max_out - n_out);
                bpos = 0;
            }
            if (n_out < max_out) out_ids[n_out++] = id;
        }
    }
    if (bpos > 0 && n_out < max_out) {
        n_out += encode_canonical_plain(tk, buf, bpos, out_ids + n_out, max_out - n_out);
    }
    free(buf);
    return n_out;
}

static size_t encode_plain(const tekken_t *tk, const uint8_t *s, size_t len,
                           int32_t *out, size_t max_out)
{
    size_t pos = 0;
    size_t n_out = 0;
    while (pos < len && n_out < max_out) {
        size_t start = pos;
        unsigned char c = s[pos];
        if (c == '\r' || c == '\n') {
            while (pos < len && (s[pos] == '\r' || s[pos] == '\n')) pos++;
        } else if (c == ' ' || c == '\t') {
            if (pos + 1 < len && is_ascii_letter(s[pos + 1])) {
                pos++;
                while (pos < len && is_ascii_letter(s[pos])) pos++;
            } else if (pos + 1 < len && !is_ascii_digit(s[pos + 1]) && s[pos + 1] != ' ' && s[pos + 1] != '\t' && s[pos + 1] != '\r' && s[pos + 1] != '\n') {
                pos++;
                while (pos < len && !is_ascii_letter(s[pos]) && !is_ascii_digit(s[pos]) && s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') pos++;
            } else {
                while (pos < len && (s[pos] == ' ' || s[pos] == '\t')) pos++;
            }
        } else if (is_ascii_letter(c)) {
            while (pos < len && is_ascii_letter(s[pos])) pos++;
        } else if (is_ascii_digit(c)) {
            size_t dstart = pos;
            while (pos < len && is_ascii_digit(s[pos]) && (pos - dstart) < 3) pos++;
        } else {
            while (pos < len && !is_ascii_letter(s[pos]) && !is_ascii_digit(s[pos]) && s[pos] != ' ' && s[pos] != '\t' && s[pos] != '\r' && s[pos] != '\n') pos++;
        }
        n_out += bpe_encode_chunk(tk, s + start, pos - start, out + n_out, max_out - n_out);
    }
    return n_out;
}

size_t tekken_encode(const tekken_t *tk, const char *text, size_t len,
                     int32_t *out_ids, size_t max_out, int allow_special)
{
    if (!allow_special) {
        return encode_plain(tk, (const uint8_t *)text, len, out_ids, max_out);
    }
    if (len > 0 && max_out > 0 && (text[0] == '<' || text[0] == '[') && len <= tk->spec_max_len) {
        int32_t exact = tk_spec_lookup(tk, (const uint8_t *)text, (uint32_t)len);
        if (exact >= 0) {
            out_ids[0] = exact;
            return 1;
        }
    }
    size_t pos = 0;
    size_t seg_start = 0;
    size_t n_out = 0;
    while (pos < len && n_out < max_out) {
        int32_t matched_id = -1;
        uint32_t matched_len = 0;
        unsigned char c0 = (unsigned char)text[pos];
        if (c0 == '<' || c0 == '[') {
            uint64_t mask = tk->spec_len_mask[c0];
            size_t rem = len - pos;
            if (rem < 64) {
                mask &= (rem == 0) ? 0ULL : ((1ULL << rem) - 1ULL);
            }
            while (mask) {
                uint32_t bit = 63u - (uint32_t)__builtin_clzll(mask);
                uint32_t cand_len = bit + 1u;
                int32_t sid = tk_spec_lookup(tk, (const uint8_t *)(text + pos), cand_len);
                if (sid >= 0) {
                    matched_id = sid;
                    matched_len = cand_len;
                    break;
                }
                mask &= ~(1ULL << bit);
            }
            if (tk->spec_has_long && rem > 64) {
                for (uint32_t i = 0; i < tk->n_special_list; i++) {
                    int32_t sid = tk->special_ids[i];
                    const tekken_entry_t *e = &tk->entries[sid];
                    if (e->len > 64 && e->len > matched_len && pos + e->len <= len &&
                        memcmp(text + pos, e->bytes, e->len) == 0) {
                        matched_id = sid;
                        matched_len = e->len;
                    }
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > seg_start) {
                n_out += encode_plain(tk, (const uint8_t *)(text + seg_start), pos - seg_start,
                                      out_ids + n_out, max_out - n_out);
            }
            if (n_out < max_out) out_ids[n_out++] = matched_id;
            pos += matched_len;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (len > seg_start && n_out < max_out) {
        n_out += encode_plain(tk, (const uint8_t *)(text + seg_start), len - seg_start,
                              out_ids + n_out, max_out - n_out);
    }
    return n_out;
}

size_t tekken_decode(const tekken_t *tk, int32_t id, char *buf, size_t cap)
{
    if (id < 0 || (uint32_t)id >= tk->vocab_size || cap == 0) return 0;
    const tekken_entry_t *e = &tk->entries[id];
    if (!e->bytes || e->len == 0) return 0;
    size_t n = e->len < cap ? e->len : cap;
    memcpy(buf, e->bytes, n);
    return n;
}
