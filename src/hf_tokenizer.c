#define _POSIX_C_SOURCE 200809L
#include "hf_tokenizer.h"
#include "unicode_tables.h"

#include <ctype.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static inline uint64_t fnv1a_bytes(const char *s, size_t len)
{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t hash_pair(uint32_t a, uint32_t b)
{
    uint64_t x = ((uint64_t)a << 32) | (uint64_t)b;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static uint32_t next_pow2_u32(uint32_t x)
{
    uint32_t p = 1;
    while (p < x) {
        if (p >= 0x80000000U) return p;
        p <<= 1;
    }
    return p;
}

static void init_gpt2_byte_maps(hf_tokenizer_t *tok)
{
    for (int i = 0; i < 512; i++) tok->cp_to_byte[i] = -1;
    for (int i = 0; i < 256; i++) tok->byte_tok_id[i] = -1;
    int extra = 256;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = b;
        } else {
            cp = extra++;
        }
        tok->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            tok->byte_to_utf8[b][0] = (char)cp;
            tok->byte_to_utf8_len[b] = 1;
        } else {
            tok->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            tok->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_utf8_len[b] = 2;
        }
    }
}

/* ============================================================================
 * Fast JSON Scanner & Unescaper
 * ============================================================================ */

static inline const char *skip_ws(const char *p, const char *end)
{
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *scan_json_str(const char *p, const char *end,
                                 const char **out_s, size_t *out_len, int *out_has_esc)
{
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    const char *start = p;
    int esc = 0;
    while (p < end && *p != '"') {
        if (*p == '\\') {
            esc = 1;
            if (p + 1 >= end) return NULL;
            p += 2;
        } else {
            p++;
        }
    }
    if (p >= end) return NULL;
    *out_s = start;
    *out_len = (size_t)(p - start);
    if (out_has_esc) *out_has_esc = esc;
    return p + 1;
}

static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static int parse_hex4(const char *p, uint32_t *out)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(p[i]);
        if (h < 0) return -1;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 0;
}

static size_t encode_utf8_cp(uint32_t cp, char *dst)
{
    if (cp < 0x80u) {
        dst[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800u) {
        dst[0] = (char)(0xC0u | (cp >> 6));
        dst[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp < 0x10000u) {
        dst[0] = (char)(0xE0u | (cp >> 12));
        dst[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        dst[0] = (char)(0xF0u | (cp >> 18));
        dst[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    return 0;
}

/* Unescape JSON string body [s, s + raw_len) into dst (capacity >= raw_len + 1).
   Returns decoded byte length. */
static size_t unescape_json_str(const char *s, size_t raw_len, int has_esc, char *dst)
{
    if (!has_esc) {
        memcpy(dst, s, raw_len);
        dst[raw_len] = '\0';
        return raw_len;
    }
    size_t o = 0;
    size_t i = 0;
    while (i < raw_len) {
        char c = s[i++];
        if (c != '\\' || i >= raw_len) {
            dst[o++] = c;
            continue;
        }
        char e = s[i++];
        switch (e) {
            case '"':  dst[o++] = '"'; break;
            case '\\': dst[o++] = '\\'; break;
            case '/':  dst[o++] = '/'; break;
            case 'b':  dst[o++] = '\b'; break;
            case 'f':  dst[o++] = '\f'; break;
            case 'n':  dst[o++] = '\n'; break;
            case 'r':  dst[o++] = '\r'; break;
            case 't':  dst[o++] = '\t'; break;
            case 'u': {
                if (i + 4 <= raw_len) {
                    uint32_t cp = 0;
                    if (parse_hex4(s + i, &cp) == 0) {
                        i += 4;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 6 <= raw_len &&
                            s[i] == '\\' && s[i + 1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4(s + i + 2, &lo) == 0 && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                i += 6;
                            }
                        }
                        o += encode_utf8_cp(cp, dst + o);
                        break;
                    }
                }
                dst[o++] = 'u';
                break;
            }
            default:
                dst[o++] = e;
                break;
        }
    }
    dst[o] = '\0';
    return o;
}

static const char *skip_json_val(const char *p, const char *end)
{
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        const char *s;
        size_t l;
        return scan_json_str(p, end, &s, &l, NULL);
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
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

static const char *parse_i64_val(const char *p, const char *end, int64_t *out)
{
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    int neg = 0;
    if (*p == '-') { neg = 1; p++; }
    if (p >= end || !isdigit((unsigned char)*p)) return NULL;
    uint64_t limit = neg ? ((uint64_t)INT64_MAX + 1ULL) : (uint64_t)INT64_MAX;
    uint64_t v = 0;
    while (p < end && isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (limit - d) / 10ULL) return NULL;
        v = v * 10ULL + d;
        p++;
    }
    if (neg) {
        *out = (v == (uint64_t)INT64_MAX + 1ULL) ? INT64_MIN : -(int64_t)v;
    } else {
        *out = (int64_t)v;
    }
    return p;
}

static int ensure_tok_capacity(hf_tokenizer_t *tok, uint32_t id)
{
    if (id < tok->vocab_size) return 0;
    if (id > 2000000U) return -1;
    uint32_t new_sz = id + 1;
    if (new_sz > tok->tok_cap) {
        uint32_t alloc_sz = (new_sz < 4096U) ? 4096U : new_sz;
        uint32_t next_pow = next_pow2_u32(alloc_sz);
        uint32_t old_cap = tok->tok_cap;
        uint32_t *no = realloc(tok->tok_off, (size_t)next_pow * sizeof(uint32_t));
        uint16_t *nl = realloc(tok->tok_len, (size_t)next_pow * sizeof(uint16_t));
        uint8_t  *nv = realloc(tok->tok_valid, (size_t)next_pow);
        uint8_t  *ns = realloc(tok->tok_special, (size_t)next_pow);
        if (!no || !nl || !nv || !ns) {
            if (no) tok->tok_off = no;
            if (nl) tok->tok_len = nl;
            if (nv) tok->tok_valid = nv;
            if (ns) tok->tok_special = ns;
            return -1;
        }
        tok->tok_off = no;
        tok->tok_len = nl;
        tok->tok_valid = nv;
        tok->tok_special = ns;
        memset(tok->tok_off + old_cap, 0, (size_t)(next_pow - old_cap) * sizeof(uint32_t));
        memset(tok->tok_len + old_cap, 0, (size_t)(next_pow - old_cap) * sizeof(uint16_t));
        memset(tok->tok_valid + old_cap, 0, (size_t)(next_pow - old_cap));
        memset(tok->tok_special + old_cap, 0, (size_t)(next_pow - old_cap));
        tok->tok_cap = next_pow;
    }
    tok->vocab_size = new_sz;
    return 0;
}

static int blob_append(hf_tokenizer_t *tok, const char *s, size_t len, uint32_t *out_off)
{
    if (len >= (size_t)UINT32_MAX || tok->blob_len > (size_t)UINT32_MAX - len - 1) return -1;
    if (tok->blob_len + len + 1 > tok->blob_cap) {
        size_t ncap = tok->blob_cap ? tok->blob_cap * 2 : (4ULL * 1024ULL * 1024ULL);
        while (ncap < tok->blob_len + len + 1) ncap *= 2;
        char *nb = realloc(tok->blob, ncap);
        if (!nb) return -1;
        tok->blob = nb;
        tok->blob_cap = ncap;
    }
    *out_off = (uint32_t)tok->blob_len;
    memcpy(tok->blob + tok->blob_len, s, len);
    tok->blob[tok->blob_len + len] = '\0';
    tok->blob_len += len + 1;
    return 0;
}

static int set_token_entry(hf_tokenizer_t *tok, uint32_t id, const char *s, size_t len, uint8_t is_special)
{
    if (len > 65535U) len = 65535U;
    if (ensure_tok_capacity(tok, id) != 0) return -1;
    if (tok->tok_valid[id] && tok->tok_len[id] == len &&
        memcmp(tok->blob + tok->tok_off[id], s, len) == 0) {
        if (is_special) tok->tok_special[id] = 1;
        return 0;
    }
    uint32_t off = 0;
    if (blob_append(tok, s, len, &off) != 0) return -1;
    tok->tok_off[id] = off;
    tok->tok_len[id] = (uint16_t)len;
    tok->tok_valid[id] = 1;
    if (is_special) tok->tok_special[id] = 1;
    return 0;
}

static int build_vocab_and_specials(hf_tokenizer_t *tok)
{
    uint32_t n_valid = 0;
    uint32_t n_spec = 0;
    for (uint32_t id = 0; id < tok->vocab_size; id++) {
        if (!tok->tok_valid[id]) continue;
        n_valid++;
        if (tok->tok_special[id] && tok->tok_len[id] > 0) n_spec++;
    }

    tok->vocab_cap = next_pow2_u32(n_valid * 2U + 32U);
    tok->vocab_tab = malloc((size_t)tok->vocab_cap * sizeof(int32_t));
    if (!tok->vocab_tab) return -1;
    for (uint32_t i = 0; i < tok->vocab_cap; i++) tok->vocab_tab[i] = -1;

    uint32_t vmask = tok->vocab_cap - 1U;
    for (uint32_t id = 0; id < tok->vocab_size; id++) {
        if (!tok->tok_valid[id]) continue;
        const char *s = tok->blob + tok->tok_off[id];
        uint32_t len = tok->tok_len[id];
        uint32_t slot = (uint32_t)fnv1a_bytes(s, len) & vmask;
        while (tok->vocab_tab[slot] >= 0) {
            int32_t eid = tok->vocab_tab[slot];
            if (tok->tok_len[eid] == len && memcmp(tok->blob + tok->tok_off[eid], s, len) == 0) {
                break;
            }
            slot = (slot + 1U) & vmask;
        }
        if (tok->vocab_tab[slot] < 0) tok->vocab_tab[slot] = (int32_t)id;
    }

    for (int b = 0; b < 256; b++) {
        const char *u = tok->byte_to_utf8[b];
        size_t ul = tok->byte_to_utf8_len[b];
        uint32_t slot = (uint32_t)fnv1a_bytes(u, ul) & vmask;
        int32_t found = -1;
        while (tok->vocab_tab[slot] >= 0) {
            int32_t id = tok->vocab_tab[slot];
            if (!tok->tok_special[id] && tok->tok_len[id] == ul &&
                memcmp(tok->blob + tok->tok_off[id], u, ul) == 0) {
                found = id;
                break;
            }
            slot = (slot + 1U) & vmask;
        }
        tok->byte_tok_id[b] = found;
    }

    if (n_spec > 0) {
        tok->specials = malloc((size_t)n_spec * sizeof(hf_special_tok_t));
        if (!tok->specials) return -1;
        uint32_t k = 0;
        for (uint32_t id = 0; id < tok->vocab_size; id++) {
            if (tok->tok_valid[id] && tok->tok_special[id] && tok->tok_len[id] > 0) {
                const char *s = tok->blob + tok->tok_off[id];
                uint32_t l = tok->tok_len[id];
                tok->specials[k].str = s;
                tok->specials[k].len = l;
                tok->specials[k].id = (int32_t)id;
                if (l > tok->spec_max_len) tok->spec_max_len = l;
                if (l <= 64U) {
                    tok->spec_len_mask[(uint8_t)s[0]] |= (1ULL << (l - 1U));
                } else {
                    tok->spec_has_long = 1;
                }
                k++;
            }
        }
        tok->n_specials = k;
        uint32_t scap = next_pow2_u32(k * 2U + 16U);
        tok->spec_ht_slots = malloc((size_t)scap * sizeof(int32_t));
        if (!tok->spec_ht_slots) return -1;
        for (uint32_t i = 0; i < scap; i++) tok->spec_ht_slots[i] = -1;
        tok->spec_ht_mask = scap - 1U;
        for (uint32_t i = 0; i < k; i++) {
            uint32_t slot = (uint32_t)fnv1a_bytes(tok->specials[i].str, tok->specials[i].len) & tok->spec_ht_mask;
            while (tok->spec_ht_slots[slot] >= 0) slot = (slot + 1U) & tok->spec_ht_mask;
            tok->spec_ht_slots[slot] = (int32_t)i;
        }
    }
    return 0;
}

static inline int32_t vocab_lookup_all(const hf_tokenizer_t *tok, const char *s, size_t len)
{
    if (!tok->vocab_tab) return -1;
    uint32_t mask = tok->vocab_cap - 1U;
    uint32_t slot = (uint32_t)fnv1a_bytes(s, len) & mask;
    for (;;) {
        int32_t id = tok->vocab_tab[slot];
        if (id < 0) return -1;
        if (tok->tok_len[id] == len && memcmp(tok->blob + tok->tok_off[id], s, len) == 0) {
            return id;
        }
        slot = (slot + 1U) & mask;
    }
}

static inline int32_t vocab_lookup_normal(const hf_tokenizer_t *tok, const char *s, size_t len)
{
    int32_t id = vocab_lookup_all(tok, s, len);
    if (id >= 0 && tok->tok_special[id]) return -1;
    return id;
}

/* ============================================================================
 * Parse tokenizer.json
 * ============================================================================ */

static int parse_added_tokens(hf_tokenizer_t *tok, const char *p, const char *end, const char **out_p)
{
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return -1;
    p++;
    char *tmp = malloc(4096);
    size_t tmp_cap = 4096;
    if (!tmp) return -1;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) { free(tmp); return -1; }
        if (*p == ']') { p++; break; }
        if (*p != '{') { free(tmp); return -1; }
        p++;

        int64_t tid = -1;
        const char *cs = NULL;
        size_t clen = 0;
        int cesc = 0;
        uint8_t is_spec = 1;
        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end) { free(tmp); return -1; }
            if (*p == '}') { p++; break; }
            const char *fk;
            size_t fklen;
            p = scan_json_str(p, end, &fk, &fklen, NULL);
            if (!p) { free(tmp); return -1; }
            p = skip_ws(p, end);
            if (p >= end || *p != ':') { free(tmp); return -1; }
            p++;
            p = skip_ws(p, end);
            if (fklen == 2 && memcmp(fk, "id", 2) == 0) {
                p = parse_i64_val(p, end, &tid);
                if (!p) { free(tmp); return -1; }
            } else if (fklen == 7 && memcmp(fk, "content", 7) == 0) {
                p = scan_json_str(p, end, &cs, &clen, &cesc);
                if (!p) { free(tmp); return -1; }
            } else if (fklen == 7 && memcmp(fk, "special", 7) == 0) {
                if (end - p >= 4 && memcmp(p, "true", 4) == 0) {
                    is_spec = 1;
                    p += 4;
                } else if (end - p >= 5 && memcmp(p, "false", 5) == 0) {
                    is_spec = 0;
                    p += 5;
                } else {
                    p = skip_json_val(p, end);
                    if (!p) { free(tmp); return -1; }
                }
            } else {
                p = skip_json_val(p, end);
                if (!p) { free(tmp); return -1; }
            }
            p = skip_ws(p, end);
            if (p < end && *p == ',') p++;
        }
        if (tid > 2000000LL) { free(tmp); return -1; }
        if (tid >= 0 && cs && clen > 0) {
            if (clen + 8 > tmp_cap) {
                tmp_cap = clen + 8;
                char *nt = realloc(tmp, tmp_cap);
                if (!nt) { free(tmp); return -1; }
                tmp = nt;
            }
            size_t dlen = unescape_json_str(cs, clen, cesc, tmp);
            if (set_token_entry(tok, (uint32_t)tid, tmp, dlen, is_spec) != 0) {
                free(tmp);
                return -1;
            }
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    free(tmp);
    *out_p = p;
    return 0;
}

static int parse_vocab_obj(hf_tokenizer_t *tok, const char *p, const char *end, const char **out_p)
{
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    size_t tmp_cap = 4096;
    char *tmp = malloc(tmp_cap);
    if (!tmp) return -1;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) { free(tmp); return -1; }
        if (*p == '}') { p++; break; }
        const char *ks;
        size_t klen;
        int kesc = 0;
        p = scan_json_str(p, end, &ks, &klen, &kesc);
        if (!p) { free(tmp); return -1; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { free(tmp); return -1; }
        p++;
        int64_t tid = -1;
        p = parse_i64_val(p, end, &tid);
        if (!p || tid < 0 || tid > 2000000LL) { free(tmp); return -1; }

        if (klen + 8 > tmp_cap) {
            tmp_cap = klen + 8;
            char *nt = realloc(tmp, tmp_cap);
            if (!nt) { free(tmp); return -1; }
            tmp = nt;
        }
        size_t dlen = unescape_json_str(ks, klen, kesc, tmp);
        if (set_token_entry(tok, (uint32_t)tid, tmp, dlen, 0) != 0) {
            free(tmp);
            return -1;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
    free(tmp);
    *out_p = p;
    return 0;
}

static size_t count_merges_est(const char *p, const char *end)
{
    size_t cnt = 1;
    int in_str = 0;
    while (p < end) {
        char c = *p++;
        if (c == '"') in_str = !in_str;
        else if (c == '\\' && in_str && p < end) p++;
        else if (!in_str && c == ',') cnt++;
    }
    return cnt;
}

static int hf_merge_insert(hf_tokenizer_t *tok, uint32_t *n_merges,
                           int32_t id_a, int32_t id_b, int32_t id_ab, int32_t rank)
{
    if ((*n_merges + 1U) * 2U >= tok->merge_cap) {
        if (tok->merge_cap > (1U << 25)) return -1;
        uint32_t new_cap = tok->merge_cap * 2U;
        uint64_t *nk = malloc((size_t)new_cap * sizeof(uint64_t));
        int32_t  *nr = malloc((size_t)new_cap * sizeof(int32_t));
        int32_t  *nm = malloc((size_t)new_cap * sizeof(int32_t));
        if (!nk || !nr || !nm) { free(nk); free(nr); free(nm); return -1; }
        for (uint32_t i = 0; i < new_cap; i++) nr[i] = -1;
        uint32_t nmask = new_cap - 1U;
        for (uint32_t i = 0; i < tok->merge_cap; i++) {
            if (tok->merge_rank[i] < 0) continue;
            uint64_t k = tok->merge_keys[i];
            uint32_t s = (uint32_t)hash_pair((uint32_t)(k >> 32), (uint32_t)k) & nmask;
            while (nr[s] >= 0) s = (s + 1U) & nmask;
            nk[s] = k;
            nr[s] = tok->merge_rank[i];
            nm[s] = tok->merge_merged[i];
        }
        free(tok->merge_keys);
        free(tok->merge_rank);
        free(tok->merge_merged);
        tok->merge_keys = nk;
        tok->merge_rank = nr;
        tok->merge_merged = nm;
        tok->merge_cap = new_cap;
    }
    uint32_t mmask = tok->merge_cap - 1U;
    uint64_t key = ((uint64_t)(uint32_t)id_a << 32) | (uint32_t)id_b;
    uint32_t slot = (uint32_t)hash_pair((uint32_t)id_a, (uint32_t)id_b) & mmask;
    while (tok->merge_rank[slot] >= 0 && tok->merge_keys[slot] != key) {
        slot = (slot + 1U) & mmask;
    }
    if (tok->merge_rank[slot] < 0) {
        tok->merge_keys[slot] = key;
        tok->merge_rank[slot] = rank;
        tok->merge_merged[slot] = id_ab;
        (*n_merges)++;
    }
    return 0;
}

static int parse_merges_arr(hf_tokenizer_t *tok, const char *p, const char *end)
{
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return -1;
    p++;

    size_t est = count_merges_est(p, end);
    if (est > (1U << 24)) est = (1U << 24);
    uint32_t mcap = next_pow2_u32((uint32_t)est * 2U + 32U);
    tok->merge_cap = mcap;
    tok->merge_keys = malloc((size_t)mcap * sizeof(uint64_t));
    tok->merge_rank = malloc((size_t)mcap * sizeof(int32_t));
    tok->merge_merged = malloc((size_t)mcap * sizeof(int32_t));
    if (!tok->merge_keys || !tok->merge_rank || !tok->merge_merged) return -1;
    for (uint32_t i = 0; i < mcap; i++) tok->merge_rank[i] = -1;

    size_t buf_cap = 4096;
    char *abuf = malloc(buf_cap);
    if (!abuf) return -1;

    int32_t rank = 0;
    uint32_t n_merges = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) { free(abuf); return -1; }
        if (*p == ']') break;

        const char *a_raw = NULL, *b_raw = NULL;
        size_t a_rlen = 0, b_rlen = 0;
        int a_esc = 0, b_esc = 0;

        if (*p == '[') {
            p++;
            p = scan_json_str(p, end, &a_raw, &a_rlen, &a_esc);
            if (!p) { free(abuf); return -1; }
            p = skip_ws(p, end);
            if (p >= end || *p != ',') { free(abuf); return -1; }
            p++;
            p = scan_json_str(p, end, &b_raw, &b_rlen, &b_esc);
            if (!p) { free(abuf); return -1; }
            p = skip_ws(p, end);
            if (p >= end || *p != ']') { free(abuf); return -1; }
            p++;
        } else if (*p == '"') {
            const char *full = NULL;
            size_t flen = 0;
            int fesc = 0;
            p = scan_json_str(p, end, &full, &flen, &fesc);
            if (!p) { free(abuf); return -1; }
            if (!fesc) {
                const char *sp = memchr(full, ' ', flen);
                if (sp) {
                    a_raw = full;
                    a_rlen = (size_t)(sp - full);
                    b_raw = sp + 1;
                    b_rlen = (size_t)(full + flen - (sp + 1));
                }
            } else {
                if (flen + 8 > buf_cap) {
                    buf_cap = flen + 8;
                    char *nb = realloc(abuf, buf_cap);
                    if (!nb) { free(abuf); return -1; }
                    abuf = nb;
                }
                size_t dlen = unescape_json_str(full, flen, 1, abuf);
                char *sp = memchr(abuf, ' ', dlen);
                if (sp) {
                    size_t al = (size_t)(sp - abuf);
                    size_t bl = dlen - al - 1;
                    int32_t id_a = vocab_lookup_normal(tok, abuf, al);
                    int32_t id_b = vocab_lookup_normal(tok, sp + 1, bl);
                    memmove(sp, sp + 1, bl);
                    int32_t id_ab = (id_a >= 0 && id_b >= 0) ? vocab_lookup_normal(tok, abuf, al + bl) : -1;
                    if (id_a >= 0 && id_b >= 0 && id_ab >= 0) {
                        if (hf_merge_insert(tok, &n_merges, id_a, id_b, id_ab, rank) != 0) {
                            free(abuf);
                            return -1;
                        }
                    }
                }
                rank++;
                p = skip_ws(p, end);
                if (p < end && *p == ',') { p++; continue; }
                if (p < end && *p == ']') break;
                free(abuf);
                return -1;
            }
        } else {
            p = skip_json_val(p, end);
            if (!p) { free(abuf); return -1; }
            rank++;
            p = skip_ws(p, end);
            if (p < end && *p == ',') { p++; continue; }
            if (p < end && *p == ']') break;
            free(abuf);
            return -1;
        }

        if (a_raw && b_raw) {
            size_t need = a_rlen + b_rlen + 16;
            if (need > buf_cap) {
                buf_cap = need;
                char *nb = realloc(abuf, buf_cap);
                if (!nb) { free(abuf); return -1; }
                abuf = nb;
            }
            size_t al = unescape_json_str(a_raw, a_rlen, a_esc, abuf);
            size_t bl = unescape_json_str(b_raw, b_rlen, b_esc, abuf + al);
            int32_t id_a = vocab_lookup_normal(tok, abuf, al);
            int32_t id_b = vocab_lookup_normal(tok, abuf + al, bl);
            int32_t id_ab = (id_a >= 0 && id_b >= 0) ? vocab_lookup_normal(tok, abuf, al + bl) : -1;
            if (id_a >= 0 && id_b >= 0 && id_ab >= 0) {
                if (hf_merge_insert(tok, &n_merges, id_a, id_b, id_ab, rank) != 0) {
                    free(abuf);
                    return -1;
                }
            }
        }

        rank++;
        p = skip_ws(p, end);
        if (p < end && *p == ',') { p++; continue; }
        if (p < end && *p == ']') break;
        free(abuf);
        return -1;
    }
    free(abuf);
    return 0;
}

static void parse_tok_config_json(hf_tokenizer_t *tok, const char *buf, size_t len)
{
    const char *p = buf;
    const char *end = buf + len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;
    char tmp[512];

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k;
        size_t klen;
        p = scan_json_str(p, end, &k, &klen, NULL);
        if (!p) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = skip_ws(p, end);
        if (p >= end) break;

        if (klen == 12 && memcmp(k, "bos_token_id", 12) == 0) {
            int64_t v = -1;
            const char *np = parse_i64_val(p, end, &v);
            if (np) {
                if (v >= 0 && v <= INT32_MAX) tok->bos_id = (int32_t)v;
                p = np;
            } else {
                p = skip_json_val(p, end);
                if (!p) break;
            }
        } else if (klen == 12 && memcmp(k, "pad_token_id", 12) == 0) {
            int64_t v = -1;
            const char *np = parse_i64_val(p, end, &v);
            if (np) {
                if (v >= 0 && v <= INT32_MAX) tok->pad_id = (int32_t)v;
                p = np;
            } else {
                p = skip_json_val(p, end);
                if (!p) break;
            }
        } else if (klen == 12 && memcmp(k, "eos_token_id", 12) == 0) {
            if (*p == '[') {
                p++;
                while (p < end) {
                    p = skip_ws(p, end);
                    if (p >= end || *p == ']') { if (p < end) p++; break; }
                    int64_t v = -1;
                    const char *np = parse_i64_val(p, end, &v);
                    if (np) {
                        if (v >= 0 && v <= INT32_MAX) hf_tokenizer_add_eos(tok, (int32_t)v);
                        p = np;
                    } else {
                        p = skip_json_val(p, end);
                        if (!p) break;
                    }
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
                if (!p) break;
            } else {
                int64_t v = -1;
                const char *np = parse_i64_val(p, end, &v);
                if (np) {
                    if (v >= 0 && v <= INT32_MAX) hf_tokenizer_add_eos(tok, (int32_t)v);
                    p = np;
                } else {
                    p = skip_json_val(p, end);
                    if (!p) break;
                }
            }
        } else if ((klen == 9 && (memcmp(k, "bos_token", 9) == 0 ||
                                  memcmp(k, "eos_token", 9) == 0 ||
                                  memcmp(k, "pad_token", 9) == 0)) && *p == '"') {
            const char *vs;
            size_t vlen;
            int vesc = 0;
            p = scan_json_str(p, end, &vs, &vlen, &vesc);
            if (!p) break;
            if (vlen > 0 && vlen < sizeof(tmp)) {
                size_t dl = unescape_json_str(vs, vlen, vesc, tmp);
                int32_t id = hf_tokenizer_find_token(tok, tmp, dl);
                if (id >= 0) {
                    if (memcmp(k, "bos_token", 9) == 0 && tok->bos_id < 0) tok->bos_id = id;
                    else if (memcmp(k, "eos_token", 9) == 0) hf_tokenizer_add_eos(tok, id);
                    else if (memcmp(k, "pad_token", 9) == 0 && tok->pad_id < 0) tok->pad_id = id;
                }
            }
        } else if (klen == 11 && memcmp(k, "text_config", 11) == 0 && *p == '{') {
            const char *sub_end = skip_json_val(p, end);
            if (!sub_end) break;
            parse_tok_config_json(tok, p, (size_t)(sub_end - p));
            p = sub_end;
        } else {
            p = skip_json_val(p, end);
            if (!p) break;
            if (!p) break;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
}

static void load_optional_json_config(hf_tokenizer_t *tok, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 16L * 1024L * 1024L) { fclose(f); return; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return; }
    if (fread(buf, 1, (size_t)sz, f) == (size_t)sz) {
        buf[sz] = '\0';
        parse_tok_config_json(tok, buf, (size_t)sz);
    }
    free(buf);
    fclose(f);
}

int hf_tokenizer_load(hf_tokenizer_t *tok, const char *dir_or_tok_json)
{
    if (!tok || !dir_or_tok_json) return -1;
    memset(tok, 0, sizeof(*tok));
    tok->bos_id = -1;
    tok->eos_id = -1;
    tok->pad_id = -1;
    init_gpt2_byte_maps(tok);

    char tok_path[1200];
    char dir_path[1024];
    struct stat st;
    if (stat(dir_or_tok_json, &st) != 0) return -1;
    if (S_ISDIR(st.st_mode)) {
        snprintf(dir_path, sizeof(dir_path), "%s", dir_or_tok_json);
        snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", dir_path);
    } else {
        snprintf(tok_path, sizeof(tok_path), "%s", dir_or_tok_json);
        const char *sl = strrchr(dir_or_tok_json, '/');
        if (sl) {
            size_t dl = (size_t)(sl - dir_or_tok_json);
            if (dl >= sizeof(dir_path)) dl = sizeof(dir_path) - 1;
            memcpy(dir_path, dir_or_tok_json, dl);
            dir_path[dl] = '\0';
        } else {
            snprintf(dir_path, sizeof(dir_path), ".");
        }
    }

    int fd = open(tok_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat fst;
    if (fstat(fd, &fst) != 0 || fst.st_size <= 0) { close(fd); return -1; }
    size_t fsize = (size_t)fst.st_size;
    const char *base = mmap(NULL, fsize, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return -1;

    const char *p = base;
    const char *end = base + fsize;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') { munmap((void *)base, fsize); return -1; }
    p++;

    const char *merges_start = NULL, *merges_end = NULL;
    int rc = 0;

    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k;
        size_t klen;
        p = scan_json_str(p, end, &k, &klen, NULL);
        if (!p) { rc = -1; break; }
        p = skip_ws(p, end);
        if (p >= end || *p != ':') { rc = -1; break; }
        p++;
        p = skip_ws(p, end);

        if (klen == 12 && memcmp(k, "added_tokens", 12) == 0) {
            if (parse_added_tokens(tok, p, end, &p) != 0) { rc = -1; break; }
        } else if (klen == 5 && memcmp(k, "model", 5) == 0) {
            if (p >= end || *p != '{') { rc = -1; break; }
            p++;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end) { rc = -1; break; }
                if (*p == '}') { p++; break; }
                const char *mk;
                size_t mklen;
                p = scan_json_str(p, end, &mk, &mklen, NULL);
                if (!p) { rc = -1; break; }
                p = skip_ws(p, end);
                if (p >= end || *p != ':') { rc = -1; break; }
                p++;
                p = skip_ws(p, end);
                if (mklen == 13 && memcmp(mk, "ignore_merges", 13) == 0) {
                    if (p + 4 <= end && memcmp(p, "true", 4) == 0) {
                        tok->ignore_merges = 1;
                        p += 4;
                    } else {
                        p = skip_json_val(p, end);
                    }
                } else if (mklen == 5 && memcmp(mk, "vocab", 5) == 0) {
                    if (parse_vocab_obj(tok, p, end, &p) != 0) { rc = -1; break; }
                } else if (mklen == 6 && memcmp(mk, "merges", 6) == 0) {
                    merges_start = p;
                    merges_end = skip_json_val(p, end);
                    if (!merges_end) { rc = -1; break; }
                    p = merges_end;
                } else {
                    p = skip_json_val(p, end);
                }
                if (!p) { rc = -1; break; }
                p = skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            if (rc != 0) break;
        } else {
            p = skip_json_val(p, end);
            if (!p) { rc = -1; break; }
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }

    if (rc == 0 && tok->vocab_size > 0) {
        rc = build_vocab_and_specials(tok);
    } else if (tok->vocab_size == 0) {
        rc = -1;
    }

    if (rc == 0 && merges_start && merges_end) {
        rc = parse_merges_arr(tok, merges_start, merges_end);
    }

    munmap((void *)base, fsize);
    if (rc != 0) {
        hf_tokenizer_free(tok);
        return -1;
    }

    char cfg_path[1200];
    snprintf(cfg_path, sizeof(cfg_path), "%s/tokenizer_config.json", dir_path);
    load_optional_json_config(tok, cfg_path);
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", dir_path);
    load_optional_json_config(tok, cfg_path);

    if (tok->eos_id < 0 && tok->n_eos > 0) tok->eos_id = tok->eos_ids[0];
    return 0;
}

void hf_tokenizer_free(hf_tokenizer_t *tok)
{
    if (!tok) return;
    free(tok->blob);
    free(tok->tok_off);
    free(tok->tok_len);
    free(tok->tok_valid);
    free(tok->tok_special);
    free(tok->vocab_tab);
    free(tok->merge_keys);
    free(tok->merge_rank);
    free(tok->merge_merged);
    free(tok->specials);
    free(tok->spec_ht_slots);
    memset(tok, 0, sizeof(*tok));
}

void hf_tokenizer_add_eos(hf_tokenizer_t *tok, int32_t id)
{
    if (!tok || id < 0) return;
    if (tok->eos_id < 0) tok->eos_id = id;
    for (uint32_t i = 0; i < tok->n_eos; i++) {
        if (tok->eos_ids[i] == id) return;
    }
    if (tok->n_eos < HF_TOK_MAX_EOS) {
        tok->eos_ids[tok->n_eos++] = id;
    }
}

int hf_tokenizer_is_eos(const hf_tokenizer_t *tok, int32_t id)
{
    if (!tok || id < 0) return 0;
    if (id == tok->eos_id) return 1;
    for (uint32_t i = 0; i < tok->n_eos; i++) {
        if (tok->eos_ids[i] == id) return 1;
    }
    return 0;
}

int32_t hf_tokenizer_find_token(const hf_tokenizer_t *tok, const char *s, size_t len)
{
    if (!tok || !s || len == 0) return -1;
    return vocab_lookup_all(tok, s, len);
}

/* ============================================================================
 * Fast BPE Encoder & Pretokenizer (Llama-3 / Muse-Glimmer Regex)
 * ============================================================================ */

typedef struct {
    int32_t id;
    int32_t prev;
    int32_t next;
    uint8_t alive;
} hf_sym_t;

typedef struct {
    int32_t rank;
    int32_t left;
    int32_t right;
    int32_t left_id;
    int32_t right_id;
    int32_t merged_id;
} hf_pair_t;

typedef struct {
    hf_pair_t *data;
    size_t     len;
    size_t     cap;
    int        is_heap;
} hf_pq_t;

static inline int hf_pair_less(const hf_pair_t *a, const hf_pair_t *b)
{
    if (a->rank != b->rank) return a->rank < b->rank;
    return a->left < b->left;
}

static void hf_pq_push(hf_pq_t *pq, hf_pair_t item)
{
    if (pq->len >= pq->cap) {
        size_t ncap = pq->cap * 2;
        hf_pair_t *nd = malloc(ncap * sizeof(hf_pair_t));
        if (!nd) return;
        memcpy(nd, pq->data, pq->len * sizeof(hf_pair_t));
        if (pq->is_heap) free(pq->data);
        pq->data = nd;
        pq->cap = ncap;
        pq->is_heap = 1;
    }
    size_t i = pq->len++;
    pq->data[i] = item;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!hf_pair_less(&pq->data[i], &pq->data[p])) break;
        hf_pair_t tmp = pq->data[p];
        pq->data[p] = pq->data[i];
        pq->data[i] = tmp;
        i = p;
    }
}

static hf_pair_t hf_pq_pop(hf_pq_t *pq)
{
    hf_pair_t top = pq->data[0];
    pq->len--;
    if (pq->len > 0) {
        pq->data[0] = pq->data[pq->len];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            size_t r = l + 1;
            size_t best = i;
            if (l < pq->len && hf_pair_less(&pq->data[l], &pq->data[best])) best = l;
            if (r < pq->len && hf_pair_less(&pq->data[r], &pq->data[best])) best = r;
            if (best == i) break;
            hf_pair_t tmp = pq->data[i];
            pq->data[i] = pq->data[best];
            pq->data[best] = tmp;
            i = best;
        }
    }
    return top;
}

static inline int32_t merge_lookup_ids(const hf_tokenizer_t *tok, int32_t a, int32_t b, int32_t *out_merged)
{
    if (!tok->merge_rank || a < 0 || b < 0) return -1;
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t mask = tok->merge_cap - 1U;
    uint32_t slot = (uint32_t)hash_pair((uint32_t)a, (uint32_t)b) & mask;
    for (;;) {
        int32_t r = tok->merge_rank[slot];
        if (r < 0) return -1;
        if (tok->merge_keys[slot] == key) {
            *out_merged = tok->merge_merged[slot];
            return r;
        }
        slot = (slot + 1U) & mask;
    }
}

static size_t encode_chunk(const hf_tokenizer_t *tok, const char *chunk, size_t clen,
                           int32_t *out, size_t max_out)
{
    if (clen == 0 || max_out == 0) return 0;

    if (clen == 1) {
        int32_t id = tok->byte_tok_id[(uint8_t)chunk[0]];
        if (id >= 0) { out[0] = id; return 1; }
        return 0;
    }

    if (tok->ignore_merges) {
        char stack_map[1024];
        char *mapped = (clen <= 512) ? stack_map : malloc(clen * 2);
        if (mapped) {
            size_t mlen = 0;
            for (size_t i = 0; i < clen; i++) {
                uint8_t b = (uint8_t)chunk[i];
                uint8_t ul = tok->byte_to_utf8_len[b];
                memcpy(mapped + mlen, tok->byte_to_utf8[b], ul);
                mlen += ul;
            }
            int32_t id = vocab_lookup_normal(tok, mapped, mlen);
            if (mapped != stack_map) free(mapped);
            if (id >= 0) {
                out[0] = id;
                return 1;
            }
        }
    }

    hf_sym_t stack_syms[512];
    hf_sym_t *syms = (clen <= 512) ? stack_syms : malloc(clen * sizeof(hf_sym_t));
    if (!syms) return 0;
    for (size_t i = 0; i < clen; i++) {
        syms[i].id = tok->byte_tok_id[(uint8_t)chunk[i]];
        syms[i].prev = (int32_t)i - 1;
        syms[i].next = (i + 1 < clen) ? (int32_t)(i + 1) : -1;
        syms[i].alive = 1;
    }

    if (clen <= 32) {
        for (;;) {
            int32_t best_rank = 0x7fffffff;
            int32_t best_l = -1;
            int32_t best_merged = -1;
            for (int32_t i = 0; i >= 0; i = syms[i].next) {
                int32_t r = syms[i].next;
                if (r < 0) break;
                int32_t mid = -1;
                int32_t rk = merge_lookup_ids(tok, syms[i].id, syms[r].id, &mid);
                if (rk >= 0 && rk < best_rank) {
                    best_rank = rk;
                    best_l = i;
                    best_merged = mid;
                }
            }
            if (best_l < 0) break;
            int32_t r = syms[best_l].next;
            int32_t nxt = syms[r].next;
            syms[best_l].id = best_merged;
            syms[best_l].next = nxt;
            if (nxt >= 0) syms[nxt].prev = best_l;
            syms[r].alive = 0;
        }
    } else {
        hf_pair_t stack_pq[256];
        hf_pq_t pq = { stack_pq, 0, 256, 0 };
        for (size_t i = 0; i + 1 < clen; i++) {
            int32_t mid = -1;
            int32_t rk = merge_lookup_ids(tok, syms[i].id, syms[i + 1].id, &mid);
            if (rk >= 0) {
                hf_pair_t item = { rk, (int32_t)i, (int32_t)(i + 1), syms[i].id, syms[i + 1].id, mid };
                hf_pq_push(&pq, item);
            }
        }
        while (pq.len > 0) {
            hf_pair_t top = hf_pq_pop(&pq);
            int32_t l = top.left, r = top.right;
            if (!syms[l].alive || !syms[r].alive || syms[l].next != r ||
                syms[l].id != top.left_id || syms[r].id != top.right_id) {
                continue;
            }
            int32_t nxt = syms[r].next;
            syms[l].id = top.merged_id;
            syms[l].next = nxt;
            if (nxt >= 0) syms[nxt].prev = l;
            syms[r].alive = 0;

            int32_t prv = syms[l].prev;
            if (prv >= 0) {
                int32_t mid = -1;
                int32_t rk = merge_lookup_ids(tok, syms[prv].id, syms[l].id, &mid);
                if (rk >= 0) {
                    hf_pair_t item = { rk, prv, l, syms[prv].id, syms[l].id, mid };
                    hf_pq_push(&pq, item);
                }
            }
            if (nxt >= 0) {
                int32_t mid = -1;
                int32_t rk = merge_lookup_ids(tok, syms[l].id, syms[nxt].id, &mid);
                if (rk >= 0) {
                    hf_pair_t item = { rk, l, nxt, syms[l].id, syms[nxt].id, mid };
                    hf_pq_push(&pq, item);
                }
            }
        }
        if (pq.is_heap) free(pq.data);
    }

    size_t written = 0;
    for (int32_t i = 0; i >= 0 && written < max_out; i = syms[i].next) {
        if (syms[i].id >= 0) out[written++] = syms[i].id;
    }
    if (syms != stack_syms) free(syms);
    return written;
}

static inline uint32_t utf8_dec(const char *s, size_t pos, size_t len, size_t *out_clen)
{
    unsigned char c = (unsigned char)s[pos];
    if (c < 0x80u) { *out_clen = 1; return (uint32_t)c; }
    if ((c & 0xE0u) == 0xC0u && pos + 1 < len && ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[pos + 1] & 0x3Fu);
        if (cp >= 0x80u) { *out_clen = 2; return cp; }
    } else if ((c & 0xF0u) == 0xE0u && pos + 2 < len &&
               ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u &&
               ((unsigned char)s[pos + 2] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) |
                      ((uint32_t)((unsigned char)s[pos + 1] & 0x3Fu) << 6) |
                      (uint32_t)((unsigned char)s[pos + 2] & 0x3Fu);
        if (cp >= 0x800u) { *out_clen = 3; return cp; }
    } else if ((c & 0xF8u) == 0xF0u && pos + 3 < len &&
               ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u &&
               ((unsigned char)s[pos + 2] & 0xC0u) == 0x80u &&
               ((unsigned char)s[pos + 3] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c & 0x07u) << 18) |
                      ((uint32_t)((unsigned char)s[pos + 1] & 0x3Fu) << 12) |
                      ((uint32_t)((unsigned char)s[pos + 2] & 0x3Fu) << 6) |
                      (uint32_t)((unsigned char)s[pos + 3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_clen = 4; return cp; }
    }
    *out_clen = 1;
    return 0xFFFDu;
}

static inline int is_ci(char a, char b)
{
    if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
    return a == b;
}

static size_t match_contraction_suffix(const char *s, size_t p, size_t len)
{
    if (p + 1 < len && s[p] == '\'') {
        char c1 = s[p + 1];
        if (is_ci(c1, 's') || is_ci(c1, 't') || is_ci(c1, 'm') || is_ci(c1, 'd')) {
            return p + 2;
        }
        if (p + 2 < len) {
            char c2 = s[p + 2];
            if ((is_ci(c1, 'r') && is_ci(c2, 'e')) ||
                (is_ci(c1, 'v') && is_ci(c2, 'e')) ||
                (is_ci(c1, 'l') && is_ci(c2, 'l'))) {
                return p + 3;
            }
        }
    }
    return p;
}

static inline int is_LM(uint32_t cp) { return ucp_is_L(cp) || ucp_is_M(cp); }
static inline int is_sym(uint32_t cp) { return !ucp_is_ws(cp) && !ucp_is_L(cp) && !ucp_is_N(cp); }

static size_t llama3_next_chunk(const char *s, size_t pos, size_t len)
{
    size_t clen0 = 0;
    uint32_t cp0 = utf8_dec(s, pos, len, &clen0);

    /* 1 & 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)? */
    if (is_LM(cp0)) {
        size_t p = pos + clen0;
        while (p < len) {
            size_t cl = 0;
            uint32_t cp = utf8_dec(s, p, len, &cl);
            if (!is_LM(cp)) break;
            p += cl;
        }
        return match_contraction_suffix(s, p, len);
    }
    if (cp0 != '\r' && cp0 != '\n' && !ucp_is_N(cp0) && pos + clen0 < len) {
        size_t clen1 = 0;
        uint32_t cp1 = utf8_dec(s, pos + clen0, len, &clen1);
        if (is_LM(cp1)) {
            size_t p = pos + clen0 + clen1;
            while (p < len) {
                size_t cl = 0;
                uint32_t cp = utf8_dec(s, p, len, &cl);
                if (!is_LM(cp)) break;
                p += cl;
            }
            return match_contraction_suffix(s, p, len);
        }
    }

    /* 3. \p{N}{1,3} */
    if (ucp_is_N(cp0)) {
        size_t p = pos + clen0;
        int cnt = 1;
        while (cnt < 3 && p < len) {
            size_t cl = 0;
            uint32_t cp = utf8_dec(s, p, len, &cl);
            if (!ucp_is_N(cp)) break;
            p += cl;
            cnt++;
        }
        return p;
    }

    /* 4.  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    if (cp0 == ' ' && pos + 1 < len) {
        size_t clen1 = 0;
        uint32_t cp1 = utf8_dec(s, pos + 1, len, &clen1);
        if (is_sym(cp1)) {
            size_t p = pos + 1 + clen1;
            while (p < len) {
                size_t cl = 0;
                uint32_t cp = utf8_dec(s, p, len, &cl);
                if (!is_sym(cp)) break;
                p += cl;
            }
            while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
            return p;
        }
    }
    if (is_sym(cp0)) {
        size_t p = pos + clen0;
        while (p < len) {
            size_t cl = 0;
            uint32_t cp = utf8_dec(s, p, len, &cl);
            if (!is_sym(cp)) break;
            p += cl;
        }
        while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
        return p;
    }

    /* 5. \s*[\r\n]+ | 6. \s+(?!\S) | 7. \s+ */
    size_t p = pos;
    size_t last_nl_end = 0;
    size_t last_ws_start = pos;
    while (p < len) {
        size_t cl = 0;
        uint32_t cp = utf8_dec(s, p, len, &cl);
        if (!ucp_is_ws(cp)) break;
        last_ws_start = p;
        p += cl;
        if (cp == '\r' || cp == '\n') last_nl_end = p;
    }
    if (last_nl_end > pos) return last_nl_end;
    if (p == len) return p;
    if (last_ws_start > pos) return last_ws_start;
    return (p > pos) ? p : (pos + clen0);
}

static size_t encode_plain_span(const hf_tokenizer_t *tok, const char *s, size_t len,
                                int32_t *out_ids, size_t max_out)
{
    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_out) {
        size_t end = llama3_next_chunk(s, pos, len);
        if (end <= pos) end = pos + 1;
        out_n += encode_chunk(tok, s + pos, end - pos, out_ids + out_n, max_out - out_n);
        pos = end;
    }
    return out_n;
}

static int32_t match_special_at(const hf_tokenizer_t *tok, const char *s, size_t pos, size_t len,
                                size_t *out_slen)
{
    if (!tok->spec_ht_slots) return -1;
    uint64_t mask = tok->spec_len_mask[(uint8_t)s[pos]];
    if (mask == 0 && !tok->spec_has_long) return -1;

    if (tok->spec_has_long) {
        for (uint32_t sl = tok->spec_max_len; sl > 64U; sl--) {
            if (pos + sl <= len) {
                uint32_t slot = (uint32_t)fnv1a_bytes(s + pos, sl) & tok->spec_ht_mask;
                while (tok->spec_ht_slots[slot] >= 0) {
                    const hf_special_tok_t *sp = &tok->specials[tok->spec_ht_slots[slot]];
                    if (sp->len == sl && memcmp(s + pos, sp->str, sl) == 0) {
                        *out_slen = sl;
                        return sp->id;
                    }
                    slot = (slot + 1U) & tok->spec_ht_mask;
                }
            }
        }
    }

    while (mask) {
        uint32_t bit = (uint32_t)(63 - __builtin_clzll(mask));
        uint32_t sl = bit + 1U;
        mask &= ~(1ULL << bit);
        if (pos + sl <= len) {
            uint32_t slot = (uint32_t)fnv1a_bytes(s + pos, sl) & tok->spec_ht_mask;
            while (tok->spec_ht_slots[slot] >= 0) {
                const hf_special_tok_t *sp = &tok->specials[tok->spec_ht_slots[slot]];
                if (sp->len == sl && memcmp(s + pos, sp->str, sl) == 0) {
                    *out_slen = sl;
                    return sp->id;
                }
                slot = (slot + 1U) & tok->spec_ht_mask;
            }
        }
    }
    return -1;
}

size_t hf_tokenizer_encode(const hf_tokenizer_t *tok, const char *text, size_t len,
                           int32_t *out_ids, size_t max_out, int allow_special)
{
    if (!tok || !text || !out_ids || len == 0 || max_out == 0) return 0;
    if (!allow_special || tok->n_specials == 0) {
        return encode_plain_span(tok, text, len, out_ids, max_out);
    }

    size_t out_n = 0;
    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < len && out_n < max_out) {
        size_t slen = 0;
        int32_t sp_id = match_special_at(tok, text, pos, len, &slen);
        if (sp_id >= 0) {
            if (pos > seg_start) {
                out_n += encode_plain_span(tok, text + seg_start, pos - seg_start,
                                           out_ids + out_n, max_out - out_n);
            }
            if (out_n < max_out) out_ids[out_n++] = sp_id;
            pos += slen;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (seg_start < len && out_n < max_out) {
        out_n += encode_plain_span(tok, text + seg_start, len - seg_start,
                                   out_ids + out_n, max_out - out_n);
    }
    return out_n;
}

size_t hf_tokenizer_decode_piece(const hf_tokenizer_t *tok, int32_t id,
                                 char *buf, size_t cap)
{
    if (!tok || !buf || cap == 0 || id < 0 || (uint32_t)id >= tok->vocab_size) return 0;
    if (!tok->tok_valid[id]) return 0;
    const char *s = tok->blob + tok->tok_off[id];
    uint32_t len = tok->tok_len[id];
    if (tok->tok_special[id]) {
        size_t n = (len < cap) ? len : cap;
        memcpy(buf, s, n);
        return n;
    }

    size_t out = 0;
    uint32_t i = 0;
    while (i < len && out < cap) {
        unsigned char c = (unsigned char)s[i];
        int cp = -1;
        uint32_t step = 1;
        if (c < 0x80u) {
            cp = c;
            step = 1;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < len) {
            cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu);
            step = 2;
        } else {
            buf[out++] = (char)c;
            i += 1;
            continue;
        }
        if (cp >= 0 && cp < 512 && tok->cp_to_byte[cp] >= 0) {
            buf[out++] = (char)tok->cp_to_byte[cp];
        } else if (cp < 0x80) {
            buf[out++] = (char)cp;
        } else {
            for (uint32_t k = 0; k < step && out < cap; k++) buf[out++] = s[i + k];
        }
        i += step;
    }
    return out;
}
