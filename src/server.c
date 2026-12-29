#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#ifdef AI_HAS_METAL

#include "glimmer.h"
#include "nemochonk.h"
#include "qwen4.h"
#include "web_ui.h"

/* ============================================================================
 * Dynamic String Builder & JSON Helpers (Zero external dependencies!)
 * ============================================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf_t;

static void sb_init(sbuf_t *b, size_t cap)
{
    b->cap = cap < 64 ? 64 : cap;
    b->data = malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static void sb_free(sbuf_t *b)
{
    free(b->data);
    b->data = NULL; b->len = b->cap = 0;
}

static void sb_reserve(sbuf_t *b, size_t extra)
{
    if (b->len + extra + 1 <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = realloc(b->data, ncap);
    if (!nd) return;
    b->data = nd; b->cap = ncap;
}

static void sb_append_n(sbuf_t *b, const char *s, size_t n)
{
    if (!s || n == 0) return;
    sb_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_append(sbuf_t *b, const char *s)
{
    if (s) sb_append_n(b, s, strlen(s));
}

static void sb_append_json_str(sbuf_t *b, const char *s, size_t n)
{
    sb_reserve(b, n + 2);
    if (!b->data || b->len + 2 > b->cap) return;
    b->data[b->len++] = '"';
    size_t i = 0;
    while (i < n) {
        size_t start = i;
        while (i < n) {
            unsigned char c = (unsigned char)s[i];
            if (c < 0x20 || c == '"' || c == '\\') break;
            i++;
        }
        if (i > start) {
            size_t run = i - start;
            sb_reserve(b, run + 1);
            if (!b->data || b->len + run + 1 > b->cap) return;
            memcpy(b->data + b->len, s + start, run);
            b->len += run;
        }
        if (i < n) {
            unsigned char c = (unsigned char)s[i++];
            sb_reserve(b, 8);
            if (!b->data || b->len + 8 > b->cap) return;
            switch (c) {
                case '\"': b->data[b->len++] = '\\'; b->data[b->len++] = '\"'; break;
                case '\\': b->data[b->len++] = '\\'; b->data[b->len++] = '\\'; break;
                case '\b': b->data[b->len++] = '\\'; b->data[b->len++] = 'b';  break;
                case '\f': b->data[b->len++] = '\\'; b->data[b->len++] = 'f';  break;
                case '\n': b->data[b->len++] = '\\'; b->data[b->len++] = 'n';  break;
                case '\r': b->data[b->len++] = '\\'; b->data[b->len++] = 'r';  break;
                case '\t': b->data[b->len++] = '\\'; b->data[b->len++] = 't';  break;
                default: {
                    static const char hx[] = "0123456789abcdef";
                    b->data[b->len++] = '\\';
                    b->data[b->len++] = 'u';
                    b->data[b->len++] = '0';
                    b->data[b->len++] = '0';
                    b->data[b->len++] = hx[c >> 4];
                    b->data[b->len++] = hx[c & 0x0f];
                    break;
                }
            }
        }
    }
    sb_reserve(b, 2);
    if (!b->data || b->len + 2 > b->cap) return;
    b->data[b->len++] = '"';
    b->data[b->len] = '\0';
}

/* ============================================================================
 * Minimal Recursive JSON Scanner (Zero dependencies, handles UTF-8 & escapes)
 * ============================================================================ */

static const char *js_skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void sb_append_utf8(sbuf_t *b, uint32_t cp)
{
    char u[4];
    if (cp < 0x80) { u[0] = (char)cp; sb_append_n(b, u, 1); }
    else if (cp < 0x800) { u[0] = (char)(0xC0 | (cp >> 6)); u[1] = (char)(0x80 | (cp & 0x3F)); sb_append_n(b, u, 2); }
    else if (cp < 0x10000) {
        u[0] = (char)(0xE0 | (cp >> 12)); u[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (char)(0x80 | (cp & 0x3F)); sb_append_n(b, u, 3);
    } else {
        u[0] = (char)(0xF0 | (cp >> 18)); u[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); u[3] = (char)(0x80 | (cp & 0x3F));
        sb_append_n(b, u, 4);
    }
}

static const char *js_parse_str(const char *p, sbuf_t *out)
{
    p = js_skip_ws(p);
    if (*p != '\"') return NULL;
    p++;
    while (*p && *p != '\"') {
        if (*p == '\\') {
            p++;
            if (!*p) return NULL;
            switch (*p) {
                case '\"': if (out) sb_append_n(out, "\"", 1); p++; break;
                case '\\': if (out) sb_append_n(out, "\\", 1); p++; break;
                case '/':  if (out) sb_append_n(out, "/", 1);  p++; break;
                case 'b':  if (out) sb_append_n(out, "\b", 1); p++; break;
                case 'f':  if (out) sb_append_n(out, "\f", 1); p++; break;
                case 'n':  if (out) sb_append_n(out, "\n", 1); p++; break;
                case 'r':  if (out) sb_append_n(out, "\r", 1); p++; break;
                case 't':  if (out) sb_append_n(out, "\t", 1); p++; break;
                case 'u': {
                    p++;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4 && *p; k++, p++) {
                        int hv = hex_val(*p);
                        if (hv < 0) return NULL;
                        cp = (cp << 4) | (uint32_t)hv;
                    }
                    /* UTF-16 surrogate pair */
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4 && *p; k++, p++) {
                            int hv = hex_val(*p);
                            if (hv < 0) return NULL;
                            lo = (lo << 4) | (uint32_t)hv;
                        }
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    if (out) sb_append_utf8(out, cp);
                    break;
                }
                default: if (out) sb_append_n(out, p, 1); p++; break;
            }
        } else {
            const char *start = p;
            while (*p && *p != '\"' && *p != '\\') p++;
            if (out) sb_append_n(out, start, (size_t)(p - start));
        }
    }
    if (*p != '\"') return NULL;
    return p + 1;
}

static const char *js_skip_val(const char *p);

static const char *js_skip_val(const char *p)
{
    p = js_skip_ws(p);
    if (*p == '\"') return js_parse_str(p, NULL);
    if (*p == '{') {
        p++;
        p = js_skip_ws(p);
        if (*p == '}') return p + 1;
        while (*p) {
            p = js_parse_str(p, NULL); if (!p) return NULL;
            p = js_skip_ws(p); if (*p != ':') return NULL; p++;
            p = js_skip_val(p); if (!p) return NULL;
            p = js_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') return p + 1;
            return NULL;
        }
        return NULL;
    }
    if (*p == '[') {
        p++;
        p = js_skip_ws(p);
        if (*p == ']') return p + 1;
        while (*p) {
            p = js_skip_val(p); if (!p) return NULL;
            p = js_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

/* ============================================================================
 * Chat Request Parser (Supports BOTH OpenAI & Anthropic JSON schemas + Tools!)
 * ============================================================================ */

typedef struct {
    char *id;
    char *name;
    char *arguments_json;
} chat_tool_call_t;

typedef struct {
    char *func_name;
    char *param_name;
    int   is_non_string; /* 1 if integer/number/boolean/array/object */
} tool_param_schema_t;

typedef struct {
    char             *role;
    char             *content;
    char             *reasoning;
    char             *tool_call_id;
    chat_tool_call_t *tool_calls;
    size_t            n_tool_calls;
    size_t            cap_tool_calls;
} chat_msg_t;

typedef struct {
    chat_msg_t          *msgs;
    size_t               n_msgs;
    size_t               cap_msgs;
    char               **tools_json;
    size_t               n_tools;
    size_t               cap_tools;
    tool_param_schema_t *param_schemas;
    size_t               n_param_schemas;
    size_t               cap_param_schemas;
    char                *top_system;
    int                  has_images;
    int                  stream;
    int                  enable_thinking; /* -1 = auto/default(1), 0 = off, 1 = on */
    char                 reasoning_effort[16]; /* "", "off", "low", "high", "xhigh" */
    int                  has_temp;
    float                temperature;
    int                  has_top_p;
    float                top_p;
    int                  has_top_k;
    int                  top_k;
    int                  has_pp;
    float                presence_penalty;
    int                  has_max_tokens;
    int                  max_tokens;
    uint64_t             seed;
    char                 model[128];
} chat_req_t;

static void chat_req_free(chat_req_t *r)
{
    for (size_t i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
        free(r->msgs[i].reasoning);
        free(r->msgs[i].tool_call_id);
        for (size_t j = 0; j < r->msgs[i].n_tool_calls; j++) {
            free(r->msgs[i].tool_calls[j].id);
            free(r->msgs[i].tool_calls[j].name);
            free(r->msgs[i].tool_calls[j].arguments_json);
        }
        free(r->msgs[i].tool_calls);
    }
    free(r->msgs);
    for (size_t i = 0; i < r->n_tools; i++) free(r->tools_json[i]);
    free(r->tools_json);
    for (size_t i = 0; i < r->n_param_schemas; i++) {
        free(r->param_schemas[i].func_name);
        free(r->param_schemas[i].param_name);
    }
    free(r->param_schemas);
    free(r->top_system);
}

static chat_msg_t *chat_req_push_msg(chat_req_t *r)
{
    if (r->n_msgs == r->cap_msgs) {
        size_t nc = r->cap_msgs ? r->cap_msgs * 2 : 16;
        r->msgs = realloc(r->msgs, nc * sizeof(chat_msg_t));
        r->cap_msgs = nc;
    }
    chat_msg_t *m = &r->msgs[r->n_msgs++];
    memset(m, 0, sizeof(*m));
    return m;
}

static void chat_msg_add_tool_call(chat_msg_t *m, const char *id, const char *name, const char *args_json)
{
    if (m->n_tool_calls == m->cap_tool_calls) {
        size_t nc = m->cap_tool_calls ? m->cap_tool_calls * 2 : 4;
        m->tool_calls = realloc(m->tool_calls, nc * sizeof(chat_tool_call_t));
        m->cap_tool_calls = nc;
    }
    chat_tool_call_t *tc = &m->tool_calls[m->n_tool_calls++];
    tc->id             = strdup(id ? id : "");
    tc->name           = strdup(name ? name : "");
    tc->arguments_json = strdup(args_json ? args_json : "{}");
}

static void chat_req_add_param_schema(chat_req_t *r, const char *fname, const char *pname, int is_non_string)
{
    if (!fname || !fname[0] || !pname || !pname[0]) return;
    if (r->n_param_schemas == r->cap_param_schemas) {
        size_t nc = r->cap_param_schemas ? r->cap_param_schemas * 2 : 32;
        r->param_schemas = realloc(r->param_schemas, nc * sizeof(tool_param_schema_t));
        r->cap_param_schemas = nc;
    }
    tool_param_schema_t *ps = &r->param_schemas[r->n_param_schemas++];
    ps->func_name     = strdup(fname);
    ps->param_name    = strdup(pname);
    ps->is_non_string = is_non_string;
}

static int chat_req_lookup_param_non_string(const chat_req_t *r, const char *fname, const char *pname)
{
    if (!r || !fname || !pname) return -1;
    for (size_t i = 0; i < r->n_param_schemas; i++) {
        if (strcmp(r->param_schemas[i].func_name, fname) == 0 &&
            strcmp(r->param_schemas[i].param_name, pname) == 0) {
            return r->param_schemas[i].is_non_string;
        }
    }
    return -1;
}

/* Parse a JSON schema "properties" object to record parameter types for a function */
static void parse_tool_properties_schema(chat_req_t *r, const char *fname, const char *p)
{
    p = js_skip_ws(p);
    if (*p != '{') return;
    p++;
    while (*p) {
        p = js_skip_ws(p);
        if (*p == '}') return;
        sbuf_t pname; sb_init(&pname, 32);
        p = js_parse_str(p, &pname);
        if (!p) { sb_free(&pname); return; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&pname); return; }
        p = js_skip_ws(p + 1);
        const char *vend = js_skip_val(p);
        if (!vend) { sb_free(&pname); return; }
        if (*p == '{') {
            int is_non_str = 0;
            const char *q = p + 1;
            while (q < vend) {
                q = js_skip_ws(q);
                if (q >= vend || *q == '}') break;
                sbuf_t pk; sb_init(&pk, 16);
                q = js_parse_str(q, &pk);
                if (!q) { sb_free(&pk); break; }
                q = js_skip_ws(q);
                if (*q != ':') { sb_free(&pk); break; }
                q = js_skip_ws(q + 1);
                if (strcmp(pk.data, "type") == 0 && *q == '\"') {
                    sbuf_t tv; sb_init(&tv, 16);
                    q = js_parse_str(q, &tv);
                    if (strcmp(tv.data, "integer") == 0 || strcmp(tv.data, "number") == 0 ||
                        strcmp(tv.data, "boolean") == 0 || strcmp(tv.data, "array") == 0 ||
                        strcmp(tv.data, "object") == 0 || strcmp(tv.data, "null") == 0) {
                        is_non_str = 1;
                    }
                    sb_free(&tv);
                } else {
                    q = js_skip_val(q);
                }
                sb_free(&pk);
                if (!q) break;
                q = js_skip_ws(q);
                if (*q == ',') q++;
            }
            chat_req_add_param_schema(r, fname, pname.data, is_non_str);
        }
        sb_free(&pname);
        p = js_skip_ws(vend);
        if (*p == ',') p++;
    }
}

/* Extract function name and parameter schemas from a tool object slice [start..end) */
static void index_tool_schema(chat_req_t *r, const char *start, const char *end)
{
    const char *p = js_skip_ws(start);
    if (p >= end || *p != '{') return;
    p++;
    sbuf_t fname; sb_init(&fname, 64);
    const char *params_ptr = NULL;
    const char *func_obj_start = NULL;
    const char *func_obj_end = NULL;
    while (p < end) {
        p = js_skip_ws(p);
        if (p >= end || *p == '}') break;
        sbuf_t k; sb_init(&k, 32);
        p = js_parse_str(p, &k);
        if (!p) { sb_free(&k); break; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&k); break; }
        p = js_skip_ws(p + 1);
        const char *ve = js_skip_val(p);
        if (!ve) { sb_free(&k); break; }
        if (strcmp(k.data, "function") == 0 && *p == '{') {
            func_obj_start = p; func_obj_end = ve;
        } else if (strcmp(k.data, "name") == 0 && *p == '\"') {
            fname.len = 0; js_parse_str(p, &fname);
        } else if ((strcmp(k.data, "parameters") == 0 || strcmp(k.data, "input_schema") == 0) && *p == '{') {
            params_ptr = p;
        }
        sb_free(&k);
        p = js_skip_ws(ve);
        if (*p == ',') p++;
    }
    if (func_obj_start && func_obj_end) {
        sb_free(&fname);
        index_tool_schema(r, func_obj_start, func_obj_end);
        return;
    }
    if (fname.len > 0 && params_ptr) {
        const char *q = params_ptr + 1;
        while (*q) {
            q = js_skip_ws(q);
            if (*q == '}') break;
            sbuf_t pk; sb_init(&pk, 32);
            q = js_parse_str(q, &pk);
            if (!q) { sb_free(&pk); break; }
            q = js_skip_ws(q);
            if (*q != ':') { sb_free(&pk); break; }
            q = js_skip_ws(q + 1);
            const char *ve = js_skip_val(q);
            if (!ve) { sb_free(&pk); break; }
            if (strcmp(pk.data, "properties") == 0 && *q == '{') {
                parse_tool_properties_schema(r, fname.data, q);
            }
            sb_free(&pk);
            q = js_skip_ws(ve);
            if (*q == ',') q++;
        }
    }
    sb_free(&fname);
}

static void chat_req_add_tool_raw(chat_req_t *r, const char *start, size_t len)
{
    if (r->n_tools == r->cap_tools) {
        size_t nc = r->cap_tools ? r->cap_tools * 2 : 16;
        r->tools_json = realloc(r->tools_json, nc * sizeof(char *));
        r->cap_tools = nc;
    }
    char *copy = malloc(len + 1);
    memcpy(copy, start, len);
    copy[len] = '\0';
    r->tools_json[r->n_tools++] = copy;
    index_tool_schema(r, copy, copy + len);
}

static const char *parse_content_field(const char *p, sbuf_t *out, int *has_images)
{
    p = js_skip_ws(p);
    if (*p == '\"') return js_parse_str(p, out);
    if (*p == '[') {
        /* Anthropic / OpenAI multi-part content array: concatenate text blocks */
        p++;
        p = js_skip_ws(p);
        if (*p == ']') return p + 1;
        while (*p) {
            p = js_skip_ws(p);
            if (*p == '{') {
                p++;
                p = js_skip_ws(p);
                while (*p && *p != '}') {
                    sbuf_t k; sb_init(&k, 32);
                    p = js_parse_str(p, &k); if (!p) { sb_free(&k); return NULL; }
                    p = js_skip_ws(p); if (*p != ':') { sb_free(&k); return NULL; } p++;
                    if (strcmp(k.data, "text") == 0 || strcmp(k.data, "content") == 0) {
                        p = parse_content_field(p, out, has_images);
                    } else if (strcmp(k.data, "type") == 0) {
                        sbuf_t tv; sb_init(&tv, 16);
                        p = js_parse_str(p, &tv);
                        if (strcmp(tv.data, "image_url") == 0 || strcmp(tv.data, "image") == 0) {
                            if (has_images) *has_images = 1;
                            if (out) sb_append(out, "[image omitted: mlx-asm text-only backend]");
                        }
                        sb_free(&tv);
                    } else {
                        p = js_skip_val(p);
                    }
                    sb_free(&k);
                    if (!p) return NULL;
                    p = js_skip_ws(p);
                    if (*p == ',') { p++; continue; }
                }
                if (*p == '}') p++;
            } else {
                p = js_skip_val(p);
            }
            if (!p) return NULL;
            p = js_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    return js_skip_val(p);
}

static const char *parse_msg_tool_calls(const char *p, chat_msg_t *m)
{
    p = js_skip_ws(p);
    if (*p != '[') return js_skip_val(p);
    p++;
    p = js_skip_ws(p);
    if (*p == ']') return p + 1;
    while (*p) {
        p = js_skip_ws(p);
        if (*p != '{') return NULL;
        p++;
        sbuf_t tcid, tcname, tcargs;
        sb_init(&tcid, 32); sb_init(&tcname, 64); sb_init(&tcargs, 256);
        while (*p) {
            p = js_skip_ws(p);
            if (*p == '}') { p++; break; }
            sbuf_t k; sb_init(&k, 32);
            p = js_parse_str(p, &k); if (!p) { sb_free(&k); goto tc_fail; }
            p = js_skip_ws(p); if (*p != ':') { sb_free(&k); goto tc_fail; }
            p = js_skip_ws(p + 1);
            if (strcmp(k.data, "id") == 0 && *p == '\"') {
                tcid.len = 0; p = js_parse_str(p, &tcid);
            } else if (strcmp(k.data, "name") == 0 && *p == '\"') {
                tcname.len = 0; p = js_parse_str(p, &tcname);
            } else if (strcmp(k.data, "arguments") == 0) {
                tcargs.len = 0;
                if (*p == '\"') { p = js_parse_str(p, &tcargs); }
                else {
                    const char *ve = js_skip_val(p);
                    if (!ve) { sb_free(&k); goto tc_fail; }
                    sb_append_n(&tcargs, p, (size_t)(ve - p));
                    p = ve;
                }
            } else if (strcmp(k.data, "function") == 0 && *p == '{') {
                p++;
                while (*p) {
                    p = js_skip_ws(p);
                    if (*p == '}') { p++; break; }
                    sbuf_t fk; sb_init(&fk, 32);
                    p = js_parse_str(p, &fk); if (!p) { sb_free(&fk); sb_free(&k); goto tc_fail; }
                    p = js_skip_ws(p); if (*p != ':') { sb_free(&fk); sb_free(&k); goto tc_fail; }
                    p = js_skip_ws(p + 1);
                    if (strcmp(fk.data, "name") == 0 && *p == '\"') {
                        tcname.len = 0; p = js_parse_str(p, &tcname);
                    } else if (strcmp(fk.data, "arguments") == 0) {
                        tcargs.len = 0;
                        if (*p == '\"') { p = js_parse_str(p, &tcargs); }
                        else {
                            const char *ve = js_skip_val(p);
                            if (!ve) { sb_free(&fk); sb_free(&k); goto tc_fail; }
                            sb_append_n(&tcargs, p, (size_t)(ve - p));
                            p = ve;
                        }
                    } else {
                        p = js_skip_val(p);
                    }
                    sb_free(&fk);
                    if (!p) { sb_free(&k); goto tc_fail; }
                    p = js_skip_ws(p);
                    if (*p == ',') p++;
                }
            } else {
                p = js_skip_val(p);
            }
            sb_free(&k);
            if (!p) goto tc_fail;
            p = js_skip_ws(p);
            if (*p == ',') p++;
        }
        chat_msg_add_tool_call(m, tcid.data, tcname.data, tcargs.len ? tcargs.data : "{}");
        sb_free(&tcid); sb_free(&tcname); sb_free(&tcargs);
        p = js_skip_ws(p);
        if (*p == ',') { p++; continue; }
        if (*p == ']') return p + 1;
        return NULL;
    tc_fail:
        sb_free(&tcid); sb_free(&tcname); sb_free(&tcargs);
        return NULL;
    }
    return NULL;
}

/* Anthropic /v1/messages content array: text -> content, thinking -> reasoning, tool_use -> tool call,
   tool_result -> collected for separate "tool" messages. Without this, history loses every tool call
   and the model learns from its own past turns that it announces a step and then ends the turn. */
typedef struct { sbuf_t *bufs; char **ids; size_t n, cap; } tool_results_t;

static const char *parse_anthropic_blocks(const char *p, sbuf_t *content, sbuf_t *reasoning,
                                          chat_msg_t *m, tool_results_t *res, int *has_images)
{
    p = js_skip_ws(p);
    if (*p != '[') return js_skip_val(p);
    p = js_skip_ws(p + 1);
    if (*p == ']') return p + 1;
    while (*p) {
        p = js_skip_ws(p);
        if (*p != '{') return NULL;
        p++;
        sbuf_t type, text, think, id, name, input, result;
        sb_init(&type, 16); sb_init(&text, 64); sb_init(&think, 64); sb_init(&id, 32);
        sb_init(&name, 32); sb_init(&input, 64); sb_init(&result, 64);
        while (p && *p) {
            p = js_skip_ws(p);
            if (*p == '}') { p++; break; }
            sbuf_t k; sb_init(&k, 32);
            p = js_parse_str(p, &k);
            if (p) { p = js_skip_ws(p); p = (*p == ':') ? js_skip_ws(p + 1) : NULL; }
            if (!p) { sb_free(&k); break; }
            if (strcmp(k.data, "type") == 0 && *p == '\"')                 p = js_parse_str(p, &type);
            else if (strcmp(k.data, "text") == 0 && *p == '\"')            p = js_parse_str(p, &text);
            else if (strcmp(k.data, "thinking") == 0 && *p == '\"')        p = js_parse_str(p, &think);
            else if ((strcmp(k.data, "id") == 0 || strcmp(k.data, "tool_use_id") == 0) && *p == '\"') p = js_parse_str(p, &id);
            else if (strcmp(k.data, "name") == 0 && *p == '\"')            p = js_parse_str(p, &name);
            else if (strcmp(k.data, "content") == 0)                       p = parse_content_field(p, &result, has_images);
            else if (strcmp(k.data, "input") == 0) {
                const char *ve = js_skip_val(p);
                if (ve) sb_append_n(&input, p, (size_t)(ve - p));
                p = ve;
            } else p = js_skip_val(p);
            sb_free(&k);
            if (p) { p = js_skip_ws(p); if (*p == ',') p++; }
        }
        if (p) {
            const char *t = type.len ? type.data : "text";
            if (strcmp(t, "text") == 0) sb_append_n(content, text.data, text.len);
            else if (strcmp(t, "thinking") == 0) sb_append_n(reasoning, think.data, think.len);
            else if (strcmp(t, "tool_use") == 0) chat_msg_add_tool_call(m, id.data, name.data, input.len ? input.data : "{}");
            else if (strcmp(t, "tool_result") == 0) {
                if (res->n == res->cap) {
                    res->cap = res->cap ? res->cap * 2 : 4;
                    res->bufs = realloc(res->bufs, res->cap * sizeof(sbuf_t));
                    res->ids  = realloc(res->ids,  res->cap * sizeof(char *));
                }
                res->bufs[res->n] = result; sb_init(&result, 16); /* hand over ownership */
                res->ids[res->n++] = strdup(id.data);
            } else if (strcmp(t, "image") == 0 || strcmp(t, "image_url") == 0) {
                if (has_images) *has_images = 1;
                sb_append(content, "[image omitted: mlx-asm text-only backend]");
            } else {
                sb_append_n(content, text.data, text.len); /* e.g. input_text */
            }
        }
        sb_free(&type); sb_free(&text); sb_free(&think); sb_free(&id);
        sb_free(&name); sb_free(&input); sb_free(&result);
        if (!p) return NULL;
        p = js_skip_ws(p);
        if (*p == ',') { p++; continue; }
        if (*p == ']') return p + 1;
        return NULL;
    }
    return NULL;
}

static int parse_chat_req(const char *json, chat_req_t *r)
{
    memset(r, 0, sizeof(*r));
    r->enable_thinking = -1;
    r->max_tokens = 8192;
    snprintf(r->model, sizeof(r->model), "qwen4-35b-a3b");

    const char *p = js_skip_ws(json);
    if (*p != '{') return -1;
    p++;
    while (*p) {
        p = js_skip_ws(p);
        if (*p == '}') return 0;
        sbuf_t key; sb_init(&key, 64);
        p = js_parse_str(p, &key);
        if (!p) { sb_free(&key); return -1; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&key); return -1; }
        p = js_skip_ws(p + 1);

        if (strcmp(key.data, "messages") == 0 && *p == '[') {
            p++;
            p = js_skip_ws(p);
            if (*p == ']') { p++; }
            else {
                while (*p) {
                    p = js_skip_ws(p);
                    if (*p != '{') { sb_free(&key); return -1; }
                    p++;
                    chat_msg_t *m = chat_req_push_msg(r);
                    sbuf_t role, content, reasoning, tcid;
                    sb_init(&role, 16); sb_init(&content, 256);
                    sb_init(&reasoning, 64); sb_init(&tcid, 32);
                    tool_results_t res = {0};
                    while (*p) {
                        p = js_skip_ws(p);
                        if (*p == '}') { p++; break; }
                        sbuf_t mk; sb_init(&mk, 32);
                        p = js_parse_str(p, &mk);
                        if (!p) { sb_free(&mk); goto msg_fail; }
                        p = js_skip_ws(p);
                        if (*p != ':') { sb_free(&mk); goto msg_fail; }
                        p = js_skip_ws(p + 1);
                        if (strcmp(mk.data, "role") == 0) {
                            role.len = 0; p = js_parse_str(p, &role);
                        } else if (strcmp(mk.data, "content") == 0) {
                            if (*p == '[') p = parse_anthropic_blocks(p, &content, &reasoning, m, &res, &r->has_images);
                            else p = parse_content_field(p, &content, &r->has_images);
                        } else if (strcmp(mk.data, "reasoning_content") == 0 || strcmp(mk.data, "reasoning") == 0) {
                            p = parse_content_field(p, &reasoning, NULL);
                        } else if (strcmp(mk.data, "tool_call_id") == 0 && *p == '\"') {
                            tcid.len = 0; p = js_parse_str(p, &tcid);
                        } else if (strcmp(mk.data, "tool_calls") == 0) {
                            p = parse_msg_tool_calls(p, m);
                        } else {
                            p = js_skip_val(p);
                        }
                        sb_free(&mk);
                        if (!p) goto msg_fail;
                        p = js_skip_ws(p);
                        if (*p == ',') p++;
                    }
                    m->role         = strdup(role.len ? role.data : "user");
                    m->content      = strdup(content.data);
                    m->reasoning    = reasoning.len ? strdup(reasoning.data) : NULL;
                    m->tool_call_id = tcid.len ? strdup(tcid.data) : NULL;
                    if (res.n > 0) {
                        /* Anthropic tool_result blocks: one "tool" message each, then any remaining text as user */
                        char *text = m->content;
                        free(m->role);
                        m->role = strdup("tool"); m->content = strdup(res.bufs[0].data);
                        free(m->tool_call_id); m->tool_call_id = res.ids[0];
                        for (size_t ri = 1; ri < res.n; ri++) {
                            chat_msg_t *tm = chat_req_push_msg(r); /* may realloc: m is stale from here */
                            tm->role = strdup("tool"); tm->content = strdup(res.bufs[ri].data);
                            tm->tool_call_id = res.ids[ri];
                        }
                        if (text && text[0]) {
                            chat_msg_t *um = chat_req_push_msg(r);
                            um->role = strdup("user"); um->content = text;
                        } else free(text);
                        for (size_t ri = 0; ri < res.n; ri++) sb_free(&res.bufs[ri]);
                    }
                    free(res.bufs); free(res.ids);
                    sb_free(&role); sb_free(&content); sb_free(&reasoning); sb_free(&tcid);
                    p = js_skip_ws(p);
                    if (*p == ',') { p++; continue; }
                    if (*p == ']') { p++; break; }
                    sb_free(&key); return -1;
                msg_fail:
                    for (size_t ri = 0; ri < res.n; ri++) { sb_free(&res.bufs[ri]); free(res.ids[ri]); }
                    free(res.bufs); free(res.ids);
                    sb_free(&role); sb_free(&content); sb_free(&reasoning); sb_free(&tcid);
                    sb_free(&key); return -1;
                }
            }
        } else if (strcmp(key.data, "tools") == 0 && *p == '[') {
            p++;
            p = js_skip_ws(p);
            if (*p == ']') { p++; }
            else {
                while (*p) {
                    p = js_skip_ws(p);
                    const char *tstart = p;
                    const char *tend = js_skip_val(p);
                    if (!tend) { sb_free(&key); return -1; }
                    if (*tstart == '{') {
                        chat_req_add_tool_raw(r, tstart, (size_t)(tend - tstart));
                    }
                    p = js_skip_ws(tend);
                    if (*p == ',') { p++; continue; }
                    if (*p == ']') { p++; break; }
                    sb_free(&key); return -1;
                }
            }
        } else if (strcmp(key.data, "system") == 0) {
            sbuf_t sys; sb_init(&sys, 256);
            p = parse_content_field(p, &sys, &r->has_images);
            if (!p) { sb_free(&sys); sb_free(&key); return -1; }
            free(r->top_system);
            r->top_system = strdup(sys.data);
            sb_free(&sys);
        } else if (strcmp(key.data, "stream") == 0) {
            r->stream = (strncmp(p, "true", 4) == 0);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "enable_thinking") == 0) {
            r->enable_thinking = (strncmp(p, "true", 4) == 0) ? 1 : 0;
            p = js_skip_val(p);
        } else if (strcmp(key.data, "reasoning_effort") == 0 && *p == '\"') {
            sbuf_t ef; sb_init(&ef, 16);
            p = js_parse_str(p, &ef);
            if (ef.len > 0) {
                snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "%s", ef.data);
                if (strcmp(ef.data, "off") == 0 || strcmp(ef.data, "none") == 0) {
                    r->enable_thinking = 0;
                } else if (r->enable_thinking < 0) {
                    r->enable_thinking = 1;
                }
            }
            sb_free(&ef);
        } else if (strcmp(key.data, "chat_template_kwargs") == 0 && *p == '{') {
            const char *end = js_skip_val(p);
            if (!end) { sb_free(&key); return -1; }
            const char *et = strstr(p, "\"enable_thinking\"");
            if (et && et < end) {
                const char *c = strchr(et + 17, ':');
                if (c && c < end) {
                    c = js_skip_ws(c + 1);
                    if (strncmp(c, "true", 4) == 0) r->enable_thinking = 1;
                    else if (strncmp(c, "false", 5) == 0) r->enable_thinking = 0;
                }
            }
            const char *re = strstr(p, "\"reasoning_effort\"");
            if (re && re < end) {
                const char *c = strchr(re + 18, ':');
                if (c && c < end) {
                    c = js_skip_ws(c + 1);
                    if (*c == '\"') {
                        sbuf_t ef; sb_init(&ef, 16);
                        js_parse_str(c, &ef);
                        if (ef.len > 0) snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "%s", ef.data);
                        sb_free(&ef);
                    }
                }
            }
            p = end;
        } else if (strcmp(key.data, "thinking") == 0 && *p == '{') {
            /* Anthropic thinking: {"type":"enabled"|"disabled"} */
            const char *end = js_skip_val(p);
            if (!end) { sb_free(&key); return -1; }
            if (strstr(p, "disabled") && strstr(p, "disabled") < end) r->enable_thinking = 0;
            else if (strstr(p, "enabled") && strstr(p, "enabled") < end) r->enable_thinking = 1;
            p = end;
        } else if (strcmp(key.data, "temperature") == 0) {
            r->has_temp = 1; r->temperature = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "top_p") == 0) {
            r->has_top_p = 1; r->top_p = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "top_k") == 0) {
            r->has_top_k = 1; r->top_k = atoi(p);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "presence_penalty") == 0) {
            r->has_pp = 1; r->presence_penalty = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "max_tokens") == 0 || strcmp(key.data, "max_completion_tokens") == 0) {
            int mt = atoi(p);
            if (mt > 0) { r->max_tokens = mt; r->has_max_tokens = 1; }
            p = js_skip_val(p);
        } else if (strcmp(key.data, "seed") == 0) {
            r->seed = (uint64_t)strtoull(p, NULL, 10);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "model") == 0 && *p == '\"') {
            sbuf_t ms; sb_init(&ms, 64);
            p = js_parse_str(p, &ms);
            if (ms.len > 0) snprintf(r->model, sizeof(r->model), "%s", ms.data);
            sb_free(&ms);
        } else {
            p = js_skip_val(p);
        }
        sb_free(&key);
        if (!p) return -1;
        p = js_skip_ws(p);
        if (*p == ',') p++;
    }
    return 0;
}

static void sb_append_trimmed_n(sbuf_t *out, const char *s, size_t len)
{
    if (!s || len == 0) return;
    while (len > 0 && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) len--;
    if (len > 0) sb_append_n(out, s, len);
}

static void sb_append_trimmed(sbuf_t *out, const char *s)
{
    if (s) sb_append_trimmed_n(out, s, strlen(s));
}

typedef struct {
    const q4_engine_t *eng;
    int32_t           *ids;
    size_t             len;
    size_t             cap;
} tok_buf_t;

static void tb_flush_plain(tok_buf_t *tb, sbuf_t *plain)
{
    if (plain->len == 0) return;
    if (tb->len < tb->cap) {
        tb->len += q4_engine_tokenize_ex(tb->eng, plain->data, plain->len,
                                         tb->ids + tb->len, tb->cap - tb->len, 0);
    }
    plain->len = 0;
    if (plain->data) plain->data[0] = '\0';
}

static void tb_special(tok_buf_t *tb, sbuf_t *plain, const char *tag)
{
    tb_flush_plain(tb, plain);
    if (tb->len < tb->cap) {
        tb->len += q4_engine_tokenize_ex(tb->eng, tag, strlen(tag),
                                         tb->ids + tb->len, tb->cap - tb->len, 1);
    }
}

/* Render one assistant tool_call in canonical Qwen4 XML format with special <tool_call> tokens */
static void tokenize_tool_call_xml(tok_buf_t *tb, sbuf_t *plain, const chat_tool_call_t *tc)
{
    tb_special(tb, plain, "<tool_call>");
    sb_append(plain, "\n<function=");
    sb_append(plain, tc->name ? tc->name : "");
    sb_append(plain, ">\n");
    const char *p = tc->arguments_json ? js_skip_ws(tc->arguments_json) : "";
    if (*p == '{') {
        p++;
        while (*p) {
            p = js_skip_ws(p);
            if (*p == '}') break;
            sbuf_t ak; sb_init(&ak, 32);
            p = js_parse_str(p, &ak);
            if (!p) { sb_free(&ak); break; }
            p = js_skip_ws(p);
            if (*p != ':') { sb_free(&ak); break; }
            p = js_skip_ws(p + 1);
            sb_append(plain, "<parameter=");
            sb_append_n(plain, ak.data, ak.len);
            sb_append(plain, ">\n");
            if (*p == '\"') {
                sbuf_t av; sb_init(&av, 128);
                p = js_parse_str(p, &av);
                sb_append_n(plain, av.data, av.len);
                sb_free(&av);
            } else {
                const char *ve = js_skip_val(p);
                if (!ve) { sb_free(&ak); break; }
                sb_append_n(plain, p, (size_t)(ve - p));
                p = ve;
            }
            sb_append(plain, "\n</parameter>\n");
            sb_free(&ak);
            if (!p) break;
            p = js_skip_ws(p);
            if (*p == ',') p++;
        }
    }
    sb_append(plain, "</function>\n");
    tb_special(tb, plain, "</tool_call>");
}

/* Tokenize messages into canonical Qwen4 ChatML token IDs with anti-injection:
   template control tokens (<|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>)
   are encoded with allow_special=1 while all message/tool payloads use allow_special=0! */
static size_t tokenize_qwen4_prompt(const q4_engine_t *eng, const chat_req_t *r,
                                    int enable_thinking, int32_t *out_ids, size_t max_out)
{
    tok_buf_t tb = { eng, out_ids, 0, max_out };
    sbuf_t plain; sb_init(&plain, 4096);

    const char *effort = "off";
    if (enable_thinking) {
        if (strcmp(r->reasoning_effort, "low") == 0 ||
            strcmp(r->reasoning_effort, "high") == 0 ||
            strcmp(r->reasoning_effort, "xhigh") == 0) {
            effort = r->reasoning_effort;
        } else if (strcmp(r->reasoning_effort, "max") == 0) {
            effort = "xhigh";
        } else {
            effort = "high";
        }
    }
    tb_special(&tb, &plain, "<|im_start|>");
    sb_append(&plain, "system\nReasoning effort is set to ");
    sb_append(&plain, effort);
    sb_append(&plain, ".");
    if (r->n_tools > 0) {
        sb_append(&plain,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (size_t i = 0; i < r->n_tools; i++) {
            sb_append(&plain, r->tools_json[i]);
            sb_append(&plain, "\n");
        }
        sb_append(&plain, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        tb_special(&tb, &plain, "<tool_call>");
        sb_append(&plain, "\n<function={function-name}>\n<parameter={parameter-name}>\n"
                          "{parameter-value}\n</parameter>\n</function>\n");
        tb_special(&tb, &plain, "</tool_call>");
    }
    tb_special(&tb, &plain, "<|im_end|>");
    sb_append(&plain, "\n");

    int has_sys = 0;
    for (size_t i = 0; i < r->n_msgs; i++) {
        if (strcmp(r->msgs[i].role, "system") == 0 || strcmp(r->msgs[i].role, "developer") == 0) {
            has_sys = 1; break;
        }
    }
    if (!has_sys && r->top_system && r->top_system[0]) {
        tb_special(&tb, &plain, "<|im_start|>");
        sb_append(&plain, "system\n");
        sb_append(&plain, r->top_system);
        tb_special(&tb, &plain, "<|im_end|>");
        sb_append(&plain, "\n");
    }

    /* Reorder consecutive tool-result runs to match preceding assistant's tool_calls[].id */
    size_t *order = malloc((r->n_msgs + 1) * sizeof(size_t));
    for (size_t i = 0; i < r->n_msgs; i++) order[i] = i;
    const chat_msg_t *last_asst = NULL;
    for (size_t i = 0; i < r->n_msgs; ) {
        if (strcmp(r->msgs[i].role, "assistant") == 0) {
            last_asst = &r->msgs[i];
            i++;
        } else if (strcmp(r->msgs[i].role, "tool") == 0) {
            size_t j = i;
            while (j < r->n_msgs && strcmp(r->msgs[j].role, "tool") == 0) j++;
            size_t run_len = j - i;
            if (run_len > 1 && last_asst && last_asst->n_tool_calls > 0) {
                int all_ok = 1;
                size_t *pos_arr = malloc(run_len * sizeof(size_t));
                for (size_t k = 0; k < run_len; k++) {
                    const char *cid = r->msgs[i + k].tool_call_id;
                    size_t found = (size_t)-1;
                    if (cid && cid[0]) {
                        for (size_t c = 0; c < last_asst->n_tool_calls; c++) {
                            if (last_asst->tool_calls[c].id && strcmp(last_asst->tool_calls[c].id, cid) == 0) {
                                found = c; break;
                            }
                        }
                    }
                    if (found == (size_t)-1) { all_ok = 0; break; }
                    pos_arr[k] = found;
                }
                if (all_ok) {
                    /* Stable insertion sort by tool_call_id position */
                    for (size_t a = 1; a < run_len; a++) {
                        size_t key_pos = pos_arr[a], key_idx = order[i + a];
                        size_t b = a;
                        while (b > 0 && pos_arr[b - 1] > key_pos) {
                            pos_arr[b] = pos_arr[b - 1];
                            order[i + b] = order[i + b - 1];
                            b--;
                        }
                        pos_arr[b] = key_pos;
                        order[i + b] = key_idx;
                    }
                }
                free(pos_arr);
            }
            i = j;
        } else {
            i++;
        }
    }

    for (size_t oi = 0; oi < r->n_msgs; oi++) {
        const chat_msg_t *m = &r->msgs[order[oi]];
        const char *role = m->role;
        if (strcmp(role, "developer") == 0) role = "system";
        if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            tb_special(&tb, &plain, "<|im_start|>");
            sb_append(&plain, role);
            sb_append(&plain, "\n");
            sb_append(&plain, m->content);
            tb_special(&tb, &plain, "<|im_end|>");
            sb_append(&plain, "\n");
        } else if (strcmp(role, "assistant") == 0) {
            tb_special(&tb, &plain, "<|im_start|>");
            sb_append(&plain, "assistant\n");
            tb_special(&tb, &plain, "<think>");
            if (m->reasoning && m->reasoning[0]) {
                sb_append_trimmed(&plain, m->reasoning);
                tb_special(&tb, &plain, "</think>");
                sb_append_trimmed(&plain, m->content);
            } else if (m->content && strncmp(m->content, "<think>", 7) == 0) {
                /* Caller embedded <think>...</think> directly in content */
                const char *after = m->content + 7;
                const char *end_th = strstr(after, "</think>");
                if (end_th) {
                    sb_append_trimmed_n(&plain, after, (size_t)(end_th - after));
                    tb_special(&tb, &plain, "</think>");
                    sb_append_trimmed(&plain, end_th + 8);
                } else {
                    sb_append_trimmed(&plain, after);
                }
            } else {
                tb_special(&tb, &plain, "</think>");
                sb_append_trimmed(&plain, m->content);
            }
            for (size_t t = 0; t < m->n_tool_calls; t++) {
                tokenize_tool_call_xml(&tb, &plain, &m->tool_calls[t]);
            }
            tb_special(&tb, &plain, "<|im_end|>");
            sb_append(&plain, "\n");
        } else if (strcmp(role, "tool") == 0) {
            tb_special(&tb, &plain, "<|im_start|>");
            sb_append(&plain, "tool\n");
            sb_append(&plain, m->content);
            sb_append(&plain, "\n");
            tb_special(&tb, &plain, "<|im_end|>");
            sb_append(&plain, "\n");
        }
    }
    free(order);

    tb_special(&tb, &plain, "<|im_start|>");
    sb_append(&plain, "assistant\n");
    tb_special(&tb, &plain, "<think>");
    if (!enable_thinking) {
        tb_special(&tb, &plain, "</think>");
    }
    tb_flush_plain(&tb, &plain);
    sb_free(&plain);
    return tb.len;
}

/* ============================================================================
 * Network I/O & Server Metrics
 * ============================================================================ */

static int send_all(int fd, const char *buf, size_t len)
{
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int socket_peer_closed(int fd)
{
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    if (poll(&pfd, 1, 0) <= 0) return 0;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
    if (pfd.revents & POLLIN) {
        char b;
        int flags = MSG_PEEK;
#ifdef MSG_DONTWAIT
        flags |= MSG_DONTWAIT;
#endif
        ssize_t n = recv(fd, &b, 1, flags);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
    }
    return 0;
}

static void send_http_resp(int fd, int status, const char *status_txt,
                           const char *ctype, const char *body, size_t body_len)
{
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
        "Connection: close\r\n\r\n",
        status, status_txt, ctype, body_len);
    if (send_all(fd, hdr, (size_t)hl) == 0 && body_len > 0) {
        send_all(fd, body, body_len);
    }
}

typedef struct {
    q4_engine_t    *eng;
    pthread_mutex_t stats_mu;
    uint64_t        req_count;
    uint64_t        total_prompt_toks;
    uint64_t        total_cached_toks;
    uint64_t        total_gen_toks;
    double          last_prefill_tps;
    double          last_decode_tps;
} srv_ctx_t;

/* Streaming state for both OpenAI SSE and Anthropic SSE + <think> + <tool_call> splitting */
typedef struct {
    int               fd;
    int               is_anthropic;
    int               stream;
    const chat_req_t *req;
    int               in_think;
    int               strip_post_think_nl;
    int               in_tool_call;
    int               anth_block_idx;
    int               anth_block_open;
    int               anth_block_is_think;
    char              req_id[48];
    char              model[128];
    long              created;
    char              tag_buf[16];
    size_t            tag_len;
    char              tc_tag_buf[16];
    size_t            tc_tag_len;
    sbuf_t            tc_body;
    int               n_tool_calls;
    sbuf_t            acc_tool_calls_json;
    sbuf_t            acc_think;
    sbuf_t            acc_content;
    int               write_err;
    /* Exact server-side token counter & ~1.5s rolling decode TPS window */
    int               cur_n_gen;
    double            cur_elapsed;
    int               win_n[16];
    double            win_t[16];
    int               win_head;
    int               win_count;
    double            last_live_t;
    double            last_ka_t;
} stream_state_t;

/* Strict validator for raw JSON values (true/false/null/number/object/array) */
static int is_valid_json_value(const char *s, size_t len)
{
    if (!s || len == 0) return 0;
    char *tmp = malloc(len + 1);
    if (!tmp) return 0;
    memcpy(tmp, s, len);
    tmp[len] = '\0';
    const char *p = js_skip_ws(tmp);
    int ok = 0;
    if (*p == '{' || *p == '[') {
        const char *e = js_skip_val(p);
        if (e && *js_skip_ws(e) == '\0') ok = 1;
    } else if (strcmp(p, "true") == 0 || strcmp(p, "false") == 0 || strcmp(p, "null") == 0) {
        ok = 1;
    } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
        const char *q = p;
        if (*q == '-') q++;
        if (*q == '0') { q++; }
        else if (*q >= '1' && *q <= '9') { while (*q >= '0' && *q <= '9') q++; }
        else { q = NULL; }
        if (q) {
            if (*q == '.') {
                q++;
                if (*q < '0' || *q > '9') q = NULL;
                else while (*q >= '0' && *q <= '9') q++;
            }
            if (q && (*q == 'e' || *q == 'E')) {
                q++;
                if (*q == '+' || *q == '-') q++;
                if (*q < '0' || *q > '9') q = NULL;
                else while (*q >= '0' && *q <= '9') q++;
            }
            if (q && *js_skip_ws(q) == '\0') ok = 1;
        }
    }
    free(tmp);
    return ok;
}

static int emit_chunk(stream_state_t *st, int is_think, const char *txt, size_t len)
{
    if (len == 0) return 0;
    if (st->strip_post_think_nl && !is_think) {
        while (len > 0 && (*txt == '\n' || *txt == '\r')) { txt++; len--; }
        if (len > 0) st->strip_post_think_nl = 0;
        if (len == 0) return 0;
    }
    if (is_think) sb_append_n(&st->acc_think, txt, len);
    else          sb_append_n(&st->acc_content, txt, len);

    if (!st->stream) return 0;

    sbuf_t ev; sb_init(&ev, len + 320);
    if (!st->is_anthropic) {
        char head[256];
        snprintf(head, sizeof(head),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"%s\":",
            st->req_id, st->created, st->model,
            is_think ? "reasoning_content" : "content");
        sb_append(&ev, head);
        sb_append_json_str(&ev, txt, len);
        if (st->cur_n_gen > 0 && (st->win_count == 0 || st->cur_elapsed - st->last_live_t >= 0.15)) {
            int slot = st->win_head;
            st->win_n[slot] = st->cur_n_gen;
            st->win_t[slot] = st->cur_elapsed;
            st->win_head = (st->win_head + 1) & 15;
            if (st->win_count < 16) st->win_count++;
            st->last_live_t = st->cur_elapsed;

            double avg_tps = (st->cur_n_gen > 1 && st->cur_elapsed > 0.001)
                ? ((double)(st->cur_n_gen - 1) / st->cur_elapsed) : 0.0;
            /* Pick sample ~1.0-1.5s ago from ring buffer for smooth instantaneous speed */
            double roll_tps = avg_tps;
            int oldest = (st->win_count == 16) ? st->win_head : 0;
            int best_idx = oldest;
            for (int k = 0; k < st->win_count; k++) {
                int idx = (oldest + k) & 15;
                double dt = st->cur_elapsed - st->win_t[idx];
                if (dt >= 0.45 && dt <= 1.8) { best_idx = idx; break; }
            }
            double rdt = st->cur_elapsed - st->win_t[best_idx];
            int rdn = st->cur_n_gen - st->win_n[best_idx];
            if (rdt >= 0.15 && rdn > 0) roll_tps = (double)rdn / rdt;

            char live[160];
            snprintf(live, sizeof(live),
                "},\"finish_reason\":null}],\"mlx_asm_live\":{\"n_gen\":%d,\"tps\":%.1f,\"avg_tps\":%.1f}}\n\n",
                st->cur_n_gen, roll_tps, avg_tps);
            sb_append(&ev, live);
        } else {
            sb_append(&ev, "},\"finish_reason\":null}]}\n\n");
        }
    } else {
        if (st->anth_block_open && st->anth_block_is_think != is_think) {
            char stop_ev[128];
            snprintf(stop_ev, sizeof(stop_ev),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                st->anth_block_idx);
            sb_append(&ev, stop_ev);
            st->anth_block_idx++;
            st->anth_block_open = 0;
        }
        if (!st->anth_block_open) {
            char start_ev[192];
            if (is_think) {
                snprintf(start_ev, sizeof(start_ev),
                    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                    "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
                    st->anth_block_idx);
            } else {
                snprintf(start_ev, sizeof(start_ev),
                    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                    "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                    st->anth_block_idx);
            }
            sb_append(&ev, start_ev);
            st->anth_block_open = 1;
            st->anth_block_is_think = is_think;
        }
        char dhead[160];
        snprintf(dhead, sizeof(dhead),
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,"
            "\"delta\":{\"type\":\"%s\",\"%s\":",
            st->anth_block_idx,
            is_think ? "thinking_delta" : "text_delta",
            is_think ? "thinking" : "text");
        sb_append(&ev, dhead);
        sb_append_json_str(&ev, txt, len);
        sb_append(&ev, "}}\n\n");
    }
    int rc = send_all(st->fd, ev.data, ev.len);
    sb_free(&ev);
    if (rc != 0) { st->write_err = 1; return 1; }
    return 0;
}

/* Parse Qwen4 XML (<function=NAME><parameter=K>\nV\n</parameter></function>) or JSON fallback
   inside <tool_call>...</tool_call>, and emit OpenAI/Anthropic tool call events. */
static int emit_parsed_tool_call(stream_state_t *st, const char *body, size_t body_len)
{
    sbuf_t fname; sb_init(&fname, 64);
    sbuf_t args;  sb_init(&args, 256);
    int parsed = 0;

    /* 1. Try canonical Qwen4 XML format: <function=NAME> ... <parameter=KEY>\nVAL\n</parameter> ... </function> */
    const char *fn_tag = strstr(body, "<function=");
    if (fn_tag) {
        const char *fn_start = fn_tag + 10;
        const char *fn_end = strchr(fn_start, '>');
        if (fn_end && fn_end > fn_start) {
            const char *ns = fn_start, *ne = fn_end;
            while (ns < ne && isspace((unsigned char)*ns)) ns++;
            while (ne > ns && isspace((unsigned char)ne[-1])) ne--;
            sb_append_n(&fname, ns, (size_t)(ne - ns));
            sb_append(&args, "{");
            int n_params = 0;
            const char *cur = fn_end + 1;
            const char *fn_close = strstr(cur, "</function>");
            const char *limit = fn_close ? fn_close : (body + body_len);
            while (cur < limit) {
                const char *ptag = strstr(cur, "<parameter=");
                if (!ptag || ptag >= limit) break;
                const char *pk_start = ptag + 11;
                const char *pk_end = strchr(pk_start, '>');
                if (!pk_end || pk_end >= limit) break;
                const char *ks = pk_start, *ke = pk_end;
                while (ks < ke && isspace((unsigned char)*ks)) ks++;
                while (ke > ks && isspace((unsigned char)ke[-1])) ke--;
                sbuf_t pk; sb_init(&pk, 32);
                sb_append_n(&pk, ks, (size_t)(ke - ks));

                const char *vs = pk_end + 1;
                const char *pend = strstr(vs, "</parameter>");
                const char *next_cur = limit;
                if (pend && pend < limit) {
                    next_cur = pend + 12;
                } else {
                    pend = limit;
                }
                /* Guard against missing </parameter> before a sibling <parameter=KEY> */
                const char *scan = vs;
                while (scan < pend) {
                    const char *np = strstr(scan, "<parameter=");
                    if (!np || np >= pend) break;
                    if (np == vs || np[-1] == '\n') {
                        const char *nks = np + 11;
                        const char *nke = nks;
                        while (nke < pend && (isalnum((unsigned char)*nke) || *nke == '_' || *nke == '-')) nke++;
                        if (nke > nks && nke < pend && *nke == '>') {
                            pend = np;
                            next_cur = np;
                            break;
                        }
                    }
                    scan = np + 11;
                }
                const char *ve = pend;
                /* Qwen4 wraps parameter values with one leading \n and one trailing \n */
                if (vs < ve && *vs == '\r') vs++;
                if (vs < ve && *vs == '\n') vs++;
                if (ve > vs && ve[-1] == '\n') ve--;
                if (ve > vs && ve[-1] == '\r') ve--;

                if (n_params > 0) sb_append(&args, ",");
                sb_append_json_str(&args, pk.data, pk.len);
                sb_append(&args, ":");

                /* Check parameter schema type so numbers/booleans/objects/arrays stay typed JSON */
                const char *ts = vs, *te = ve;
                while (ts < te && isspace((unsigned char)*ts)) ts++;
                while (te > ts && isspace((unsigned char)te[-1])) te--;
                int schema_ns = chat_req_lookup_param_non_string(st->req, fname.data, pk.data);
                size_t tlen = (size_t)(te - ts);
                int emit_raw = 0;
                const char *raw_override = NULL;
                if (schema_ns == 1) {
                    if (tlen == 4 && strncasecmp(ts, "true", 4) == 0) raw_override = "true";
                    else if (tlen == 5 && strncasecmp(ts, "false", 5) == 0) raw_override = "false";
                    else if (is_valid_json_value(ts, tlen)) emit_raw = 1;
                } else if (schema_ns < 0 && te > ts &&
                           (*ts == '{' || *ts == '[' ||
                            (tlen == 4 && memcmp(ts, "true", 4) == 0) ||
                            (tlen == 5 && memcmp(ts, "false", 5) == 0) ||
                            (tlen == 4 && memcmp(ts, "null", 4) == 0)) &&
                           is_valid_json_value(ts, tlen)) {
                    emit_raw = 1;
                }
                if (raw_override) sb_append(&args, raw_override);
                else if (emit_raw) sb_append_n(&args, ts, tlen);
                else               sb_append_json_str(&args, vs, (size_t)(ve - vs));

                sb_free(&pk);
                n_params++;
                cur = next_cur;
            }
            sb_append(&args, "}");
            if (fname.len > 0) parsed = 1;
        }
    }

    /* 2. Fallback: JSON inside <tool_call>{"name":"...","arguments":{...}}</tool_call> */
    if (!parsed) {
        const char *p = js_skip_ws(body);
        if (*p == '{') {
            p++;
            while (*p) {
                p = js_skip_ws(p);
                if (*p == '}') break;
                sbuf_t k; sb_init(&k, 32);
                p = js_parse_str(p, &k);
                if (!p) { sb_free(&k); break; }
                p = js_skip_ws(p);
                if (*p != ':') { sb_free(&k); break; }
                p = js_skip_ws(p + 1);
                if (strcmp(k.data, "name") == 0 && *p == '\"') {
                    fname.len = 0; p = js_parse_str(p, &fname);
                } else if (strcmp(k.data, "arguments") == 0) {
                    args.len = 0;
                    if (*p == '\"') { p = js_parse_str(p, &args); }
                    else {
                        const char *ve = js_skip_val(p);
                        if (!ve) { sb_free(&k); break; }
                        sb_append_n(&args, p, (size_t)(ve - p));
                        p = ve;
                    }
                } else {
                    p = js_skip_val(p);
                }
                sb_free(&k);
                if (!p) break;
                p = js_skip_ws(p);
                if (*p == ',') p++;
            }
            if (fname.len > 0) {
                if (args.len == 0) sb_append(&args, "{}");
                parsed = 1;
            }
        }
    }

    if (!parsed) {
        /* Malformed tag: emit raw text back as content so nothing is silently lost */
        sb_free(&fname); sb_free(&args);
        sbuf_t raw; sb_init(&raw, body_len + 32);
        sb_append(&raw, "<tool_call>");
        sb_append_n(&raw, body, body_len);
        sb_append(&raw, "</tool_call>");
        int rc = emit_chunk(st, 0, raw.data, raw.len);
        sb_free(&raw);
        return rc;
    }

    int idx = st->n_tool_calls++;
    char call_id[64];
    snprintf(call_id, sizeof(call_id), "call_%lx_%d",
             (unsigned long)st->created ^ (unsigned long)(uintptr_t)st, idx);

    /* Accumulate for non-streaming response */
    if (st->acc_tool_calls_json.len > 0) sb_append(&st->acc_tool_calls_json, ",");
    if (!st->is_anthropic) {
        sb_append(&st->acc_tool_calls_json, "{\"id\":");
        sb_append_json_str(&st->acc_tool_calls_json, call_id, strlen(call_id));
        sb_append(&st->acc_tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
        sb_append_json_str(&st->acc_tool_calls_json, fname.data, fname.len);
        sb_append(&st->acc_tool_calls_json, ",\"arguments\":");
        sb_append_json_str(&st->acc_tool_calls_json, args.data, args.len);
        sb_append(&st->acc_tool_calls_json, "}}");
    } else {
        sb_append(&st->acc_tool_calls_json, "{\"type\":\"tool_use\",\"id\":");
        sb_append_json_str(&st->acc_tool_calls_json, call_id, strlen(call_id));
        sb_append(&st->acc_tool_calls_json, ",\"name\":");
        sb_append_json_str(&st->acc_tool_calls_json, fname.data, fname.len);
        sb_append(&st->acc_tool_calls_json, ",\"input\":");
        sb_append_n(&st->acc_tool_calls_json, args.data, args.len);
        sb_append(&st->acc_tool_calls_json, "}");
    }

    int rc = 0;
    if (st->stream) {
        sbuf_t ev; sb_init(&ev, fname.len + args.len + 320);
        if (!st->is_anthropic) {
            char head[256];
            snprintf(head, sizeof(head),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\","
                "\"type\":\"function\",\"function\":{\"name\":",
                st->req_id, st->created, st->model, idx, call_id);
            sb_append(&ev, head);
            sb_append_json_str(&ev, fname.data, fname.len);
            sb_append(&ev, ",\"arguments\":");
            sb_append_json_str(&ev, args.data, args.len);
            sb_append(&ev, "}}]},\"finish_reason\":null}]}\n\n");
        } else {
            if (st->anth_block_open) {
                char stop_ev[128];
                snprintf(stop_ev, sizeof(stop_ev),
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    st->anth_block_idx);
                sb_append(&ev, stop_ev);
                st->anth_block_idx++;
                st->anth_block_open = 0;
            }
            char s_ev[256];
            snprintf(s_ev, sizeof(s_ev),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                "\"content_block\":{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":",
                st->anth_block_idx, call_id);
            sb_append(&ev, s_ev);
            sb_append_json_str(&ev, fname.data, fname.len);
            sb_append(&ev, ",\"input\":{}}}\n\n");
            char d_ev[160];
            snprintf(d_ev, sizeof(d_ev),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,"
                "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                st->anth_block_idx);
            sb_append(&ev, d_ev);
            sb_append_json_str(&ev, args.data, args.len);
            sb_append(&ev, "}}\n\n");
            char e_ev[128];
            snprintf(e_ev, sizeof(e_ev),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                st->anth_block_idx);
            sb_append(&ev, e_ev);
            st->anth_block_idx++;
        }
        if (send_all(st->fd, ev.data, ev.len) != 0) { st->write_err = 1; rc = 1; }
        sb_free(&ev);
    }

    sb_free(&fname);
    sb_free(&args);
    return rc;
}

/* Process post-thinking content bytes, intercepting <tool_call>...</tool_call> when tools are active */
static int process_content_bytes(stream_state_t *st, const char *piece, size_t piece_len)
{
    if (piece_len == 0) return 0;
    if (!st->req || st->req->n_tools == 0) {
        return emit_chunk(st, 0, piece, piece_len);
    }
    /* Fast path: not in tool_call, no partial tag, no '<' in piece */
    if (!st->in_tool_call && st->tc_tag_len == 0 && memchr(piece, '<', piece_len) == NULL) {
        return emit_chunk(st, 0, piece, piece_len);
    }
    static const char OPEN_TAG[]  = "<tool_call>";
    static const char CLOSE_TAG[] = "</tool_call>";
    sbuf_t out_batch; sb_init(&out_batch, piece_len + 16);
    int rc = 0;
    size_t i = 0;
    while (i < piece_len) {
        if (!st->in_tool_call) {
            if (st->tc_tag_len == 0) {
                const char *lt = memchr(piece + i, '<', piece_len - i);
                size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
                if (run > 0) {
                    sb_append_n(&out_batch, piece + i, run);
                    i += run;
                    continue;
                }
            }
            char c = piece[i++];
            st->tc_tag_buf[st->tc_tag_len++] = c;
            if (st->tc_tag_len == 11 && memcmp(st->tc_tag_buf, OPEN_TAG, 11) == 0) {
                if (out_batch.len > 0) {
                    rc = emit_chunk(st, 0, out_batch.data, out_batch.len);
                    out_batch.len = 0;
                    if (rc != 0) break;
                }
                st->tc_tag_len = 0;
                st->in_tool_call = 1;
                st->last_ka_t = st->cur_elapsed;
                st->tc_body.len = 0;
                if (st->tc_body.data) st->tc_body.data[0] = '\0';
            } else if (memcmp(st->tc_tag_buf, OPEN_TAG, st->tc_tag_len) != 0) {
                if (st->tc_tag_len > 1 && c == '<') {
                    sb_append_n(&out_batch, st->tc_tag_buf, st->tc_tag_len - 1);
                    st->tc_tag_buf[0] = '<';
                    st->tc_tag_len = 1;
                } else {
                    sb_append_n(&out_batch, st->tc_tag_buf, st->tc_tag_len);
                    st->tc_tag_len = 0;
                }
            }
        } else {
            if (st->tc_tag_len == 0) {
                const char *lt = memchr(piece + i, '<', piece_len - i);
                size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
                if (run > 0) {
                    sb_append_n(&st->tc_body, piece + i, run);
                    i += run;
                    continue;
                }
            }
            char c = piece[i++];
            st->tc_tag_buf[st->tc_tag_len++] = c;
            if (st->tc_tag_len == 12 && memcmp(st->tc_tag_buf, CLOSE_TAG, 12) == 0) {
                st->tc_tag_len = 0;
                st->in_tool_call = 0;
                rc = emit_parsed_tool_call(st, st->tc_body.data, st->tc_body.len);
                st->tc_body.len = 0;
                st->strip_post_think_nl = 1;
                if (rc != 0) break;
            } else if (st->tc_tag_len == 11 && memcmp(st->tc_tag_buf, OPEN_TAG, 11) == 0) {
                /* Recovery: model opened a new <tool_call> without closing the previous one */
                st->tc_tag_len = 0;
                if (st->tc_body.len > 0) {
                    rc = emit_parsed_tool_call(st, st->tc_body.data, st->tc_body.len);
                    st->tc_body.len = 0;
                    if (st->tc_body.data) st->tc_body.data[0] = '\0';
                    if (rc != 0) break;
                }
                st->last_ka_t = st->cur_elapsed;
            } else {
                int match_close = (st->tc_tag_len <= 12 && memcmp(st->tc_tag_buf, CLOSE_TAG, st->tc_tag_len) == 0);
                int match_open  = (st->tc_tag_len <= 11 && memcmp(st->tc_tag_buf, OPEN_TAG, st->tc_tag_len) == 0);
                if (!match_close && !match_open) {
                    if (st->tc_tag_len > 1 && c == '<') {
                        sb_append_n(&st->tc_body, st->tc_tag_buf, st->tc_tag_len - 1);
                        st->tc_tag_buf[0] = '<';
                        st->tc_tag_len = 1;
                    } else {
                        sb_append_n(&st->tc_body, st->tc_tag_buf, st->tc_tag_len);
                        st->tc_tag_len = 0;
                    }
                }
            }
        }
    }
    if (rc == 0 && out_batch.len > 0) {
        rc = emit_chunk(st, 0, out_batch.data, out_batch.len);
    }
    sb_free(&out_batch);
    return rc;
}

static int stream_token_cb(int32_t token_id, const char *piece, size_t piece_len,
                           int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)token_id;
    stream_state_t *st = (stream_state_t *)user_ctx;
    st->cur_n_gen = n_gen;
    st->cur_elapsed = elapsed_sec;

    /* Immediately abort GPU generation if client closed the socket (e.g. Stop button / timeout) */
    if ((n_gen & 15) == 0 && socket_peer_closed(st->fd)) {
        st->write_err = 1;
        return 1;
    }

    /* Send periodic SSE keepalive while buffering large <tool_call> payloads so HTTP idle
       timeouts never fire and dead peers are detected promptly */
    if (st->in_tool_call && st->stream && elapsed_sec - st->last_ka_t >= 1.0) {
        if (send_all(st->fd, ": keepalive\n\n", 13) != 0) {
            st->write_err = 1;
            return 1;
        }
        st->last_ka_t = elapsed_sec;
    }

    if (!st->in_think) {
        return process_content_bytes(st, piece, piece_len);
    }

    /* Fast path: while inside <think> with no partial "</think>" match buffered and no '<'
       in this token piece, emit the entire token as ONE SSE chunk (1 SSE event == 1 token!). */
    if (st->tag_len == 0 && memchr(piece, '<', piece_len) == NULL) {
        return emit_chunk(st, 1, piece, piece_len);
    }

    /* Slow path: detect "</think>" cleanly even if split across token pieces, batching all
       think bytes produced by this token into ONE single SSE chunk (never splitting on '<'). */
    static const char END_TAG[] = "</think>";
    sbuf_t th_batch; sb_init(&th_batch, piece_len + 16);
    int rc = 0;
    size_t i = 0;
    while (i < piece_len) {
        if (!st->in_think) {
            if (th_batch.len > 0) {
                rc = emit_chunk(st, 1, th_batch.data, th_batch.len);
                th_batch.len = 0;
                if (rc != 0) break;
            }
            rc = process_content_bytes(st, piece + i, piece_len - i);
            break;
        }
        if (st->tag_len == 0) {
            const char *lt = memchr(piece + i, '<', piece_len - i);
            size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
            if (run > 0) {
                sb_append_n(&th_batch, piece + i, run);
                i += run;
                continue;
            }
        }
        char c = piece[i++];
        st->tag_buf[st->tag_len++] = c;
        if (st->tag_len == 8 && memcmp(st->tag_buf, END_TAG, 8) == 0) {
            st->tag_len = 0;
            st->in_think = 0;
            st->strip_post_think_nl = 1;
        } else if (memcmp(st->tag_buf, END_TAG, st->tag_len) != 0) {
            /* Flush non-matching prefix into batch, preserving a trailing '<' that may begin "</think>"! */
            if (st->tag_len > 1 && c == '<') {
                sb_append_n(&th_batch, st->tag_buf, st->tag_len - 1);
                st->tag_buf[0] = '<';
                st->tag_len = 1;
            } else {
                sb_append_n(&th_batch, st->tag_buf, st->tag_len);
                st->tag_len = 0;
            }
        }
    }
    if (rc == 0 && th_batch.len > 0) {
        rc = emit_chunk(st, 1, th_batch.data, th_batch.len);
    }
    sb_free(&th_batch);
    return rc;
}

static void handle_generation(srv_ctx_t *srv, int fd, const char *body, int is_anthropic)
{
    chat_req_t req;
    if (parse_chat_req(body, &req) != 0) {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON request body\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }

    int enable_think = (req.enable_thinking < 0) ? 1 : req.enable_thinking;
    q4_gen_params_t gp = {0};
    gp.temperature      = req.has_temp  ? req.temperature      : (enable_think ? 1.0f  : 0.7f);
    gp.top_p            = req.has_top_p ? req.top_p            : (enable_think ? 0.95f : 0.80f);
    gp.top_k            = req.has_top_k ? req.top_k            : 20;
    gp.presence_penalty = req.has_pp         ? req.presence_penalty : 0.0f;
    gp.max_tokens       = req.has_max_tokens ? req.max_tokens       : (enable_think ? 16384 : 8192);
    gp.seed             = req.seed;

    uint32_t max_ctx = q4_engine_max_ctx(srv->eng);
    int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
    size_t n_prompt = tokenize_qwen4_prompt(srv->eng, &req, enable_think, prompt_ids, max_ctx);
    if (n_prompt == 0 || n_prompt + 4 >= max_ctx) {
        free(prompt_ids);
        const char *err = "{\"error\":{\"message\":\"Prompt exceeds context window or is empty\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }

    stream_state_t st;
    memset(&st, 0, sizeof(st));
    st.fd = fd;
    st.is_anthropic = is_anthropic;
    st.stream = req.stream;
    st.req = &req;
    st.in_think = enable_think;
    st.created = (long)time(NULL);
    snprintf(st.req_id, sizeof(st.req_id), "chatcmpl-%lx", (unsigned long)st.created ^ (unsigned long)(uintptr_t)&st);
    snprintf(st.model, sizeof(st.model), "%s", req.model);
    sb_init(&st.acc_think, 512);
    sb_init(&st.acc_content, 2048);
    sb_init(&st.tc_body, 256);
    sb_init(&st.acc_tool_calls_json, 256);

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, sse_hdr, strlen(sse_hdr));
        if (is_anthropic) {
            char ms[320];
            snprintf(ms, sizeof(ms),
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"%s\","
                "\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"%s\","
                "\"usage\":{\"input_tokens\":%zu,\"output_tokens\":0}}}\n\n",
                st.req_id, st.model, n_prompt);
            send_all(fd, ms, strlen(ms));
        }
    }

    q4_gen_stats_t gs = {0};
    int rc = q4_engine_generate(srv->eng, prompt_ids, n_prompt, &gp, stream_token_cb, &st, &gs);
    free(prompt_ids);

    /* Flush any partial buffered bytes inside tag_buf / tc_tag_buf / incomplete tc_body */
    if (st.tag_len > 0 && !st.write_err) {
        emit_chunk(&st, st.in_think, st.tag_buf, st.tag_len);
        st.tag_len = 0;
    }
    if (!st.write_err) {
        if (st.in_tool_call) {
            if (st.tc_tag_len > 0) sb_append_n(&st.tc_body, st.tc_tag_buf, st.tc_tag_len);
            if (st.tc_body.len > 0) emit_parsed_tool_call(&st, st.tc_body.data, st.tc_body.len);
            st.in_tool_call = 0; st.tc_tag_len = 0; st.tc_body.len = 0;
        } else if (st.tc_tag_len > 0) {
            emit_chunk(&st, 0, st.tc_tag_buf, st.tc_tag_len);
            st.tc_tag_len = 0;
        }
    }

    pthread_mutex_lock(&srv->stats_mu);
    srv->req_count++;
    srv->total_prompt_toks += gs.prompt_tokens;
    srv->total_cached_toks += gs.cached_tokens;
    srv->total_gen_toks    += (uint64_t)gs.gen_tokens;
    srv->last_prefill_tps   = gs.prefill_tps;
    srv->last_decode_tps    = gs.decode_tps;
    pthread_mutex_unlock(&srv->stats_mu);

    const char *fin;
    if (st.n_tool_calls > 0 && gs.stop_reason == 1) {
        fin = is_anthropic ? "tool_use" : "tool_calls";
    } else if (gs.stop_reason == 1) {
        fin = is_anthropic ? "end_turn" : "stop";
    } else {
        fin = is_anthropic ? "max_tokens" : "length";
    }

    if (rc != 0 && !req.stream) {
        const char *err = "{\"error\":{\"message\":\"Inference engine error\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
    } else if (req.stream && !st.write_err) {
        if (!is_anthropic) {
            char tail[640];
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}\n\n"
                "data: [DONE]\n\n",
                st.req_id, st.created, st.model, fin,
                gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.cached_tokens,
                gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            send_all(fd, tail, strlen(tail));
        } else {
            char tail[512];
            sbuf_t at; sb_init(&at, 512);
            if (st.anth_block_open) {
                snprintf(tail, sizeof(tail),
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    st.anth_block_idx);
                sb_append(&at, tail);
            }
            snprintf(tail, sizeof(tail),
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\"},"
                "\"usage\":{\"output_tokens\":%d}}\n\n"
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                fin, gs.gen_tokens);
            sb_append(&at, tail);
            send_all(fd, at.data, at.len);
            sb_free(&at);
        }
    } else if (!req.stream) {
        sbuf_t resp; sb_init(&resp, st.acc_content.len + st.acc_think.len + st.acc_tool_calls_json.len + 640);
        if (!is_anthropic) {
            char h[256];
            snprintf(h, sizeof(h),
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
                st.req_id, st.created, st.model);
            sb_append(&resp, h);
            if (st.acc_content.len > 0 || st.n_tool_calls == 0) {
                sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
            } else {
                sb_append(&resp, "null");
            }
            if (st.acc_think.len > 0) {
                sb_append(&resp, ",\"reasoning_content\":");
                sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
            }
            if (st.n_tool_calls > 0) {
                sb_append(&resp, ",\"tool_calls\":[");
                sb_append_n(&resp, st.acc_tool_calls_json.data, st.acc_tool_calls_json.len);
                sb_append(&resp, "]");
            }
            char t[448];
            snprintf(t, sizeof(t),
                "},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}",
                fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.cached_tokens,
                gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            sb_append(&resp, t);
        } else {
            char h[256];
            snprintf(h, sizeof(h),
                "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\",\"content\":[",
                st.req_id, st.model);
            sb_append(&resp, h);
            int need_comma = 0;
            if (st.acc_think.len > 0) {
                sb_append(&resp, "{\"type\":\"thinking\",\"thinking\":");
                sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
                sb_append(&resp, "}");
                need_comma = 1;
            }
            if (st.acc_content.len > 0 || st.n_tool_calls == 0) {
                if (need_comma) sb_append(&resp, ",");
                sb_append(&resp, "{\"type\":\"text\",\"text\":");
                sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
                sb_append(&resp, "}");
                need_comma = 1;
            }
            if (st.n_tool_calls > 0) {
                if (need_comma) sb_append(&resp, ",");
                sb_append_n(&resp, st.acc_tool_calls_json.data, st.acc_tool_calls_json.len);
            }
            char t[256];
            snprintf(t, sizeof(t),
                "],\"stop_reason\":\"%s\",\"usage\":{\"input_tokens\":%zu,\"output_tokens\":%d}}",
                fin, gs.prompt_tokens, gs.gen_tokens);
            sb_append(&resp, t);
        }
        send_http_resp(fd, 200, "OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
    }

    sb_free(&st.acc_think);
    sb_free(&st.acc_content);
    sb_free(&st.tc_body);
    sb_free(&st.acc_tool_calls_json);
    chat_req_free(&req);
}

typedef struct {
    srv_ctx_t *srv;
    int        fd;
} conn_arg_t;

static void *conn_thread(void *arg)
{
    conn_arg_t *ca = (conn_arg_t *)arg;
    srv_ctx_t *srv = ca->srv;
    int fd = ca->fd;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    /* Read HTTP headers + Content-Length body (up to 16 MB for 500K-context prompts!) */
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close(fd); return NULL; }

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 4096 >= cap) {
            if (cap >= 1024 * 1024) break;
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) break;
            buf = nb;
        }
        ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
        if (n <= 0) break;
        len += (size_t)n;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }
    if (!hdr_end) { free(buf); close(fd); return NULL; }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4;
    size_t content_len = 0;
    const char *cl = buf;
    while (cl < hdr_end) {
        if (strncasecmp(cl, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(cl + 15, NULL, 10);
            break;
        }
        const char *nl = strchr(cl, '\n');
        if (!nl) break;
        cl = nl + 1;
    }
    if (content_len > 16 * 1024 * 1024) {
        const char *e = "{\"error\":\"Payload too large\"}";
        send_http_resp(fd, 413, "Payload Too Large", "application/json", e, strlen(e));
        free(buf); close(fd); return NULL;
    }

    /* Honor Expect: 100-continue */
    if (strstr(buf, "100-continue") && strstr(buf, "100-continue") < hdr_end) {
        const char *c100 = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(fd, c100, strlen(c100));
    }

    size_t total_need = hdr_len + content_len;
    if (total_need + 1 > cap) {
        char *nb = realloc(buf, total_need + 1);
        if (!nb) { free(buf); close(fd); return NULL; }
        buf = nb; cap = total_need + 1;
    }
    while (len < total_need) {
        ssize_t n = recv(fd, buf + len, total_need - len, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';

    char method[16] = {0}, path[256] = {0};
    sscanf(buf, "%15s %255s", method, path);
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_resp(fd, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        sbuf_t html; sb_init(&html, 20000);
        for (size_t i = 0; i < MLXASM_WEB_UI_NUM_PARTS; i++) sb_append(&html, MLXASM_WEB_UI_PARTS[i]);
        send_http_resp(fd, 200, "OK", "text/html; charset=utf-8", html.data, html.len);
        sb_free(&html);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char out[512];
        snprintf(out, sizeof(out),
            "{\"status\":\"ok\",\"engine\":\"mlx-asm\",\"model\":\"qwen4-35b-a3b\","
            "\"quant\":\"%s\",\"bits\":%d,\"draft\":\"DFlash2-Q8_0\",\"tools\":true,\"vision\":false,"
            "\"max_ctx\":%u,\"device\":\"%s\"}",
            q4_engine_quant_name(srv->eng), q4_engine_quant_bits(srv->eng),
            q4_engine_max_ctx(srv->eng), q4_engine_device_name(srv->eng));
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char out[512];
        snprintf(out, sizeof(out),
            "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\","
            "\"owned_by\":\"mlx-asm\",\"meta\":{\"n_ctx\":%u,\"ftype\":\"%s\",\"bits\":%d}}]}",
            q4_engine_max_ctx(srv->eng), q4_engine_quant_name(srv->eng), q4_engine_quant_bits(srv->eng));
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        char out[512];
        pthread_mutex_lock(&srv->stats_mu);
        snprintf(out, sizeof(out),
            "mlxasm_requests_total %llu\n"
            "mlxasm_prompt_tokens_total %llu\n"
            "mlxasm_cached_tokens_total %llu\n"
            "mlxasm_generated_tokens_total %llu\n"
            "mlxasm_last_prefill_tps %.2f\n"
            "mlxasm_last_decode_tps %.2f\n",
            (unsigned long long)srv->req_count,
            (unsigned long long)srv->total_prompt_toks,
            (unsigned long long)srv->total_cached_toks,
            (unsigned long long)srv->total_gen_toks,
            srv->last_prefill_tps, srv->last_decode_tps);
        pthread_mutex_unlock(&srv->stats_mu);
        send_http_resp(fd, 200, "OK", "text/plain; charset=utf-8", out, strlen(out));
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        handle_generation(srv, fd, buf + hdr_len, 0);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/messages") == 0) {
        handle_generation(srv, fd, buf + hdr_len, 1);
    } else {
        const char *nf = "{\"error\":\"Not Found\"}";
        send_http_resp(fd, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    free(buf);
    close(fd);
    return NULL;
}

int mlxasm_serve_qwen4(const char *shard0_path, const char *spec_shader_path,
                       const char *draft_path, const char *host, int port,
                       uint32_t max_ctx, int n_draft)
{
    signal(SIGPIPE, SIG_IGN);
    q4_engine_t *eng = q4_engine_create(shard0_path, spec_shader_path, draft_path, max_ctx, n_draft);
    if (!eng) {
        fprintf(stderr, "mlx-asm serve: failed to initialize Qwen4 engine\n");
        return -1;
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); q4_engine_destroy(eng); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (!host || !host[0] || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host, &addr.sin_addr);
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd); q4_engine_destroy(eng); return -1;
    }
    if (listen(sfd, 128) != 0) {
        perror("listen");
        close(sfd); q4_engine_destroy(eng); return -1;
    }

    srv_ctx_t srv;
    memset(&srv, 0, sizeof(srv));
    srv.eng = eng;
    pthread_mutex_init(&srv.stats_mu, NULL);

    fprintf(stderr,
            "========================================================================\n"
            "  mlx-asm Production Server READY (ZERO Python, Pure C11 + ASM + Metal)\n"
            "  Web Studio & Chat UI : http://%s:%d/\n"
            "  OpenAI API           : http://%s:%d/v1/chat/completions\n"
            "  Anthropic API        : http://%s:%d/v1/messages\n"
            "  Context Window       : %u tokens (Native QSA Sparse Attention)\n"
            "  GPU Device           : %s\n"
            "========================================================================\n",
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            q4_engine_max_ctx(eng), q4_engine_device_name(eng));

    while (1) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        conn_arg_t *ca = malloc(sizeof(conn_arg_t));
        ca->srv = &srv;
        ca->fd  = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, conn_thread, ca) == 0) {
            pthread_detach(th);
        } else {
            free(ca);
            close(cfd);
        }
    }

    close(sfd);
    pthread_mutex_destroy(&srv.stats_mu);
    q4_engine_destroy(eng);
    return 0;
}

typedef struct {
    const nc_engine_t *eng;
    int32_t           *ids;
    size_t             len;
    size_t             cap;
} nc_tok_buf_t;

static void nc_tb_append(nc_tok_buf_t *tb, const char *s, size_t n, int allow_special)
{
    if (!s || n == 0 || tb->len >= tb->cap) return;
    tb->len += nc_engine_tokenize(tb->eng, s, n, tb->ids + tb->len, tb->cap - tb->len, allow_special);
}

static void nc_tb_special(nc_tok_buf_t *tb, const char *tag)
{
    nc_tb_append(tb, tag, strlen(tag), 1);
}

static void nc_tb_append_trimmed(nc_tok_buf_t *tb, const char *s)
{
    if (!s) return;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[0])) { s++; len--; }
    while (len > 0 && isspace((unsigned char)s[len - 1])) len--;
    if (len > 0) nc_tb_append(tb, s, len, 0);
}

static size_t tokenize_nemochonk_prompt(const nc_engine_t *eng, const chat_req_t *r,
                                        int32_t *out_ids, size_t max_out)
{
    nc_tok_buf_t tb = { eng, out_ids, 0, max_out };
    nc_tb_special(&tb, "<s>");

    sbuf_t sys;
    sb_init(&sys, 256);
    if (r->top_system && r->top_system[0]) {
        sb_append(&sys, r->top_system);
    }
    for (size_t i = 0; i < r->n_msgs; i++) {
        const char *role = r->msgs[i].role;
        if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
            if (r->msgs[i].content && r->msgs[i].content[0]) {
                if (sys.len > 0) sb_append(&sys, "\n\n");
                sb_append(&sys, r->msgs[i].content);
            }
        }
    }
    if (sys.len > 0) {
        nc_tb_special(&tb, "[SYSTEM_PROMPT]");
        nc_tb_append(&tb, sys.data, sys.len, 0);
        nc_tb_special(&tb, "[/SYSTEM_PROMPT]");
    }
    sb_free(&sys);

    size_t *order = malloc((r->n_msgs + 1) * sizeof(size_t));
    if (!order) return tb.len;
    for (size_t i = 0; i < r->n_msgs; i++) order[i] = i;
    const chat_msg_t *last_asst = NULL;
    for (size_t i = 0; i < r->n_msgs; ) {
        if (strcmp(r->msgs[i].role, "assistant") == 0) {
            last_asst = &r->msgs[i];
            i++;
        } else if (strcmp(r->msgs[i].role, "tool") == 0) {
            size_t j = i;
            while (j < r->n_msgs && strcmp(r->msgs[j].role, "tool") == 0) j++;
            size_t run_len = j - i;
            if (run_len > 1 && last_asst && last_asst->n_tool_calls > 0) {
                int all_ok = 1;
                size_t *pos_arr = malloc(run_len * sizeof(size_t));
                if (pos_arr) {
                    for (size_t k = 0; k < run_len; k++) {
                        const char *cid = r->msgs[i + k].tool_call_id;
                        size_t found = (size_t)-1;
                        if (cid && cid[0]) {
                            for (size_t c = 0; c < last_asst->n_tool_calls; c++) {
                                if (last_asst->tool_calls[c].id &&
                                    strcmp(last_asst->tool_calls[c].id, cid) == 0) {
                                    found = c;
                                    break;
                                }
                            }
                        }
                        if (found == (size_t)-1) { all_ok = 0; break; }
                        pos_arr[k] = found;
                    }
                    if (all_ok) {
                        for (size_t a = 1; a < run_len; a++) {
                            size_t key_pos = pos_arr[a], key_idx = order[i + a];
                            size_t b = a;
                            while (b > 0 && pos_arr[b - 1] > key_pos) {
                                pos_arr[b] = pos_arr[b - 1];
                                order[i + b] = order[i + b - 1];
                                b--;
                            }
                            pos_arr[b] = key_pos;
                            order[i + b] = key_idx;
                        }
                    }
                    free(pos_arr);
                }
            }
            i = j;
        } else {
            i++;
        }
    }

    int has_user = 0;
    for (size_t oi = 0; oi < r->n_msgs; oi++) {
        if (strcmp(r->msgs[order[oi]].role, "user") == 0) {
            has_user = 1;
            break;
        }
    }

    const char *effort = "high";
    if (strcmp(r->reasoning_effort, "low") == 0) {
        effort = "low";
    } else if (strcmp(r->reasoning_effort, "high") == 0) {
        effort = "high";
    } else if (strcmp(r->reasoning_effort, "max") == 0 || strcmp(r->reasoning_effort, "xhigh") == 0) {
        effort = "max";
    } else if (strcmp(r->reasoning_effort, "off") == 0 || strcmp(r->reasoning_effort, "none") == 0 ||
               r->enable_thinking == 0) {
        effort = "low";
    }
    char settings_json[64];
    int settings_len = snprintf(settings_json, sizeof(settings_json),
                                "{\"reasoning_effort\": \"%s\"}", effort);

    int emitted_tools_settings = 0;
    if (!has_user) {
        if (r->n_tools > 0) {
            nc_tb_special(&tb, "[AVAILABLE_TOOLS]");
            nc_tb_append(&tb, "[", 1, 0);
            for (size_t i = 0; i < r->n_tools; i++) {
                if (i > 0) nc_tb_append(&tb, ", ", 2, 0);
                nc_tb_append(&tb, r->tools_json[i], strlen(r->tools_json[i]), 0);
            }
            nc_tb_append(&tb, "]", 1, 0);
            nc_tb_special(&tb, "[/AVAILABLE_TOOLS]");
        }
        nc_tb_special(&tb, "[MODEL_SETTINGS]");
        nc_tb_append(&tb, settings_json, (size_t)settings_len, 0);
        nc_tb_special(&tb, "[/MODEL_SETTINGS]");
        emitted_tools_settings = 1;
    }

    for (size_t oi = 0; oi < r->n_msgs; oi++) {
        const chat_msg_t *m = &r->msgs[order[oi]];
        const char *role = m->role;
        if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
            continue;
        } else if (strcmp(role, "user") == 0) {
            if (!emitted_tools_settings) {
                if (r->n_tools > 0) {
                    nc_tb_special(&tb, "[AVAILABLE_TOOLS]");
                    nc_tb_append(&tb, "[", 1, 0);
                    for (size_t i = 0; i < r->n_tools; i++) {
                        if (i > 0) nc_tb_append(&tb, ", ", 2, 0);
                        nc_tb_append(&tb, r->tools_json[i], strlen(r->tools_json[i]), 0);
                    }
                    nc_tb_append(&tb, "]", 1, 0);
                    nc_tb_special(&tb, "[/AVAILABLE_TOOLS]");
                }
                nc_tb_special(&tb, "[MODEL_SETTINGS]");
                nc_tb_append(&tb, settings_json, (size_t)settings_len, 0);
                nc_tb_special(&tb, "[/MODEL_SETTINGS]");
                emitted_tools_settings = 1;
            }
            nc_tb_special(&tb, "[INST]");
            if (m->content && m->content[0]) {
                nc_tb_append(&tb, m->content, strlen(m->content), 0);
            }
            nc_tb_special(&tb, "[/INST]");
        } else if (strcmp(role, "assistant") == 0) {
            if (m->reasoning && m->reasoning[0]) {
                nc_tb_special(&tb, "[THINK]");
                nc_tb_append(&tb, m->reasoning, strlen(m->reasoning), 0);
                nc_tb_special(&tb, "[/THINK]");
            }
            if (m->content && m->content[0]) {
                nc_tb_append(&tb, m->content, strlen(m->content), 0);
            }
            for (size_t j = 0; j < m->n_tool_calls; j++) {
                const chat_tool_call_t *tc = &m->tool_calls[j];
                nc_tb_special(&tb, "[TOOL_CALLS]");
                nc_tb_append_trimmed(&tb, tc->name);
                nc_tb_special(&tb, "[ARGS]");
                if (tc->arguments_json && tc->arguments_json[0]) {
                    const char *as = tc->arguments_json;
                    size_t al = strlen(as);
                    while (al > 0 && isspace((unsigned char)as[0])) { as++; al--; }
                    while (al > 0 && isspace((unsigned char)as[al - 1])) al--;
                    if (al > 0) nc_tb_append(&tb, as, al, 0);
                    else nc_tb_append(&tb, "{}", 2, 0);
                } else {
                    nc_tb_append(&tb, "{}", 2, 0);
                }
            }
            nc_tb_special(&tb, "</s>");
        } else if (strcmp(role, "tool") == 0) {
            nc_tb_special(&tb, "[TOOL_RESULTS]");
            if (m->content && m->content[0]) {
                nc_tb_append(&tb, m->content, strlen(m->content), 0);
            }
            nc_tb_special(&tb, "[/TOOL_RESULTS]");
        }
    }

    free(order);
    return tb.len;
}

typedef struct {
    nc_engine_t    *eng;
    pthread_mutex_t stats_mu;
    uint64_t        req_count;
    uint64_t        total_prompt_toks;
    uint64_t        total_cached_toks;
    uint64_t        total_gen_toks;
    double          last_prefill_tps;
    double          last_decode_tps;
} nc_srv_ctx_t;

enum {
    NC_TC_NONE    = 0,
    NC_TC_NAME    = 1,
    NC_TC_CALL_ID = 2,
    NC_TC_ARGS    = 3,
    NC_TC_JSON    = 4
};

#define NC_RING_CAP  16384u
#define NC_RING_MASK (NC_RING_CAP - 1u)
#define SB_APPEND_LIT(b, lit) sb_append_n((b), (lit), sizeof(lit) - 1)

typedef struct {
    int32_t token_id;
    int32_t n_gen;
    double  elapsed_sec;
} nc_tok_item_t;

typedef struct {
    const nc_engine_t  *eng;
    int                 fd;
    int                 stream;
    int                 chunked;
    int                 has_tools;
    int                 sent_role;
    int                 in_think;
    int                 strip_nl;
    int                 tc_state;
    int                 tc_streamed_hdr;
    int                 tc_cur_idx;
    int                 tc_args_started;
    int                 tc_args_done;
    int                 tc_json_tracking;
    int                 tc_json_depth;
    int                 tc_json_in_str;
    int                 tc_json_esc;
    char                tag_buf[16];
    size_t              tag_len;
    uint8_t             text_utf8_buf[4];
    size_t              text_utf8_len;
    uint8_t             tc_utf8_buf[4];
    size_t              tc_utf8_len;
    char                req_id[48];
    char                model[128];
    long                created;
    char                sse_prefix[256];
    size_t              sse_prefix_len;
    double              last_ka_t;
    double              last_ka_wall;
    double              cur_elapsed;
    sbuf_t              out_buf;
    sbuf_t              batch_buf;
    sbuf_t              acc_think;
    sbuf_t              acc_content;
    sbuf_t              tc_name;
    sbuf_t              tc_id;
    sbuf_t              tc_args;
    sbuf_t              acc_tool_calls_json;
    int                 n_tool_calls;
    int                 write_err;
    nc_tok_item_t      *ring;
    _Atomic uint64_t    head;
    _Atomic uint64_t    tail;
    _Atomic int         done;
    _Atomic int         aborted;
    _Atomic int         writer_asleep;
    _Atomic int         producer_waiting;
    pthread_mutex_t     mu;
    pthread_cond_t      cv_not_empty;
    pthread_cond_t      cv_not_full;
    pthread_t           writer_th;
    int                 writer_started;
} nc_stream_state_t;

static double nc_mono_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static size_t nc_clamp_snprintf(int n, size_t cap)
{
    if (n <= 0) return 0;
    return (size_t)n < cap ? (size_t)n : (cap - 1);
}

static int writev_all(int fd, struct iovec *iov, int iovcnt)
{
    int idx = 0;
    while (idx < iovcnt) {
        ssize_t n = writev(fd, iov + idx, iovcnt - idx);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        size_t rem = (size_t)n;
        while (idx < iovcnt && rem >= iov[idx].iov_len) {
            rem -= iov[idx].iov_len;
            idx++;
        }
        if (idx < iovcnt && rem > 0) {
            iov[idx].iov_base = (char *)iov[idx].iov_base + rem;
            iov[idx].iov_len -= rem;
        }
    }
    return 0;
}

static int nc_send_http_resp(int fd, int keep_alive, int status, const char *status_txt,
                             const char *ctype, const char *body, size_t body_len)
{
    char hdr[512];
    size_t hl = nc_clamp_snprintf(snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
        "Connection: %s\r\n\r\n",
        status, status_txt, ctype, body_len,
        keep_alive ? "keep-alive" : "close"), sizeof(hdr));
    if (body_len == 0) {
        return send_all(fd, hdr, hl);
    }
    struct iovec iov[2];
    iov[0].iov_base = hdr;
    iov[0].iov_len = hl;
    iov[1].iov_base = (void *)body;
    iov[1].iov_len = body_len;
    return writev_all(fd, iov, 2);
}

static int nc_send_sse_bytes(int fd, int chunked, const char *data, size_t len)
{
    if (len == 0) return 0;
    if (!chunked) return send_all(fd, data, len);
    char chdr[32];
    size_t hl = nc_clamp_snprintf(snprintf(chdr, sizeof(chdr), "%zx\r\n", len), sizeof(chdr));
    struct iovec iov[3];
    iov[0].iov_base = chdr;
    iov[0].iov_len = hl;
    iov[1].iov_base = (void *)data;
    iov[1].iov_len = len;
    iov[2].iov_base = (void *)"\r\n";
    iov[2].iov_len = 2;
    return writev_all(fd, iov, 3);
}

static int nc_flush_out(nc_stream_state_t *st)
{
    if (st->out_buf.len == 0) return 0;
    int rc = nc_send_sse_bytes(st->fd, st->chunked, st->out_buf.data, st->out_buf.len);
    st->out_buf.len = 0;
    if (st->out_buf.data) st->out_buf.data[0] = '\0';
    if (rc != 0) {
        st->write_err = 1;
        return 1;
    }
    st->last_ka_wall = nc_mono_sec();
    return 0;
}

static size_t nc_utf8_complete_len(const uint8_t *s, size_t len)
{
    if (len == 0) return 0;
    size_t back = 0;
    while (back < len && back < 4 && (s[len - 1 - back] & 0xC0) == 0x80) back++;
    if (back == len) return len;
    uint8_t lead = s[len - 1 - back];
    size_t need = 1;
    if ((lead & 0x80) == 0) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    else return len;
    size_t have = back + 1;
    return (have < need) ? (len - have) : len;
}

static _Atomic uint64_t nc_uid_seq = 1;

static size_t nc_gen_tool_id(const nc_stream_state_t *st, int idx, char out[16])
{
    static const char ALNUM[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    uint64_t seq = atomic_fetch_add_explicit(&nc_uid_seq, 1, memory_order_relaxed);
    uint64_t x = ((uint64_t)(unsigned long)st->created << 20) ^
                 ((uint64_t)(uintptr_t)st * 0x9e3779b97f4a7c15ULL) ^
                 (seq * 0x94d049bb133111ebULL) ^
                 ((uint64_t)(unsigned int)idx * 0xbf58476d1ce4e5b9ULL);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    for (int i = 0; i < 9; i++) {
        out[i] = ALNUM[x % 62ULL];
        x /= 62ULL;
        if (x == 0) x = (seq + (uint64_t)(idx + i + 1)) * 0x9e3779b97f4a7c15ULL;
    }
    out[9] = '\0';
    return 9;
}

static int nc_is_valid_tool_name(const char *s, size_t len)
{
    if (!s || len == 0 || len > 128) return 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '_' || c == '-' || c == '.' || c == '/' || c == ':')) {
            return 0;
        }
    }
    return 1;
}

static void nc_trim_sbuf(sbuf_t *b)
{
    if (!b || !b->data || b->len == 0) return;
    size_t start = 0;
    while (start < b->len && isspace((unsigned char)b->data[start])) start++;
    size_t end = b->len;
    while (end > start && isspace((unsigned char)b->data[end - 1])) end--;
    size_t nlen = end - start;
    if (start > 0 && nlen > 0) memmove(b->data, b->data + start, nlen);
    b->len = nlen;
    b->data[nlen] = '\0';
}

static int nc_emit_delta_raw(nc_stream_state_t *st, int is_think, const char *data, size_t len)
{
    if (!data || len == 0) return 0;
    if (!is_think && st->strip_nl) {
        while (len > 0 && (*data == '\n' || *data == '\r')) {
            data++;
            len--;
        }
        if (len == 0) return 0;
        st->strip_nl = 0;
    }
    if (!st->stream) {
        sb_append_n(is_think ? &st->acc_think : &st->acc_content, data, len);
        return 0;
    }
    sb_append_n(&st->out_buf, st->sse_prefix, st->sse_prefix_len);
    if (!st->sent_role) {
        SB_APPEND_LIT(&st->out_buf, "\"role\":\"assistant\",");
        st->sent_role = 1;
    }
    if (is_think) {
        SB_APPEND_LIT(&st->out_buf, "\"reasoning_content\":");
    } else {
        SB_APPEND_LIT(&st->out_buf, "\"content\":");
    }
    sb_append_json_str(&st->out_buf, data, len);
    SB_APPEND_LIT(&st->out_buf, "},\"finish_reason\":null}]}\n\n");
    if (!st->writer_started) {
        return nc_flush_out(st);
    }
    return 0;
}

static int nc_emit_delta(nc_stream_state_t *st, int is_think, const char *data, size_t len)
{
    if (!data || len == 0) return 0;
    if (!st->stream) return nc_emit_delta_raw(st, is_think, data, len);
    if (st->text_utf8_len == 0) {
        size_t clen = nc_utf8_complete_len((const uint8_t *)data, len);
        int rc = 0;
        if (clen > 0) rc = nc_emit_delta_raw(st, is_think, data, clen);
        if (rc == 0 && clen < len) {
            size_t rem = len - clen;
            if (rem > sizeof(st->text_utf8_buf)) rem = sizeof(st->text_utf8_buf);
            memcpy(st->text_utf8_buf, data + clen, rem);
            st->text_utf8_len = rem;
        }
        return rc;
    }
    size_t tot = st->text_utf8_len + len;
    char stack_tmp[300];
    char *buf = tot <= sizeof(stack_tmp) ? stack_tmp : malloc(tot);
    if (!buf) return 1;
    memcpy(buf, st->text_utf8_buf, st->text_utf8_len);
    memcpy(buf + st->text_utf8_len, data, len);
    st->text_utf8_len = 0;
    size_t clen = nc_utf8_complete_len((const uint8_t *)buf, tot);
    int rc = 0;
    if (clen > 0) rc = nc_emit_delta_raw(st, is_think, buf, clen);
    if (rc == 0 && clen < tot) {
        size_t rem = tot - clen;
        if (rem > sizeof(st->text_utf8_buf)) rem = sizeof(st->text_utf8_buf);
        memcpy(st->text_utf8_buf, buf + clen, rem);
        st->text_utf8_len = rem;
    }
    if (buf != stack_tmp) free(buf);
    return rc;
}

static int nc_flush_text_pending(nc_stream_state_t *st)
{
    int rc = 0;
    if (st->tag_len > 0) {
        rc = nc_emit_delta(st, st->in_think, st->tag_buf, st->tag_len);
        st->tag_len = 0;
        if (rc != 0) return rc;
    }
    if (st->text_utf8_len > 0) {
        rc = nc_emit_delta_raw(st, st->in_think, (const char *)st->text_utf8_buf, st->text_utf8_len);
        st->text_utf8_len = 0;
    }
    return rc;
}

static int nc_emit_tc_hdr(nc_stream_state_t *st)
{
    if (st->tc_streamed_hdr) return 0;
    nc_trim_sbuf(&st->tc_name);
    nc_trim_sbuf(&st->tc_id);
    if (st->tc_name.len == 0) return 0;
    int idx = st->n_tool_calls++;
    st->tc_cur_idx = idx;
    if (st->tc_id.len == 0) {
        char gen_id[16];
        size_t n = nc_gen_tool_id(st, idx, gen_id);
        sb_append_n(&st->tc_id, gen_id, n);
    }
    st->tc_streamed_hdr = 1;
    if (!st->stream) return 0;

    sb_append_n(&st->out_buf, st->sse_prefix, st->sse_prefix_len);
    if (!st->sent_role) {
        SB_APPEND_LIT(&st->out_buf, "\"role\":\"assistant\",");
        st->sent_role = 1;
    }
    char thdr[64];
    size_t thl = nc_clamp_snprintf(snprintf(thdr, sizeof(thdr),
        "\"tool_calls\":[{\"index\":%d,\"id\":", idx), sizeof(thdr));
    sb_append_n(&st->out_buf, thdr, thl);
    sb_append_json_str(&st->out_buf, st->tc_id.data, st->tc_id.len);
    SB_APPEND_LIT(&st->out_buf, ",\"type\":\"function\",\"function\":{\"name\":");
    sb_append_json_str(&st->out_buf, st->tc_name.data, st->tc_name.len);
    SB_APPEND_LIT(&st->out_buf, ",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
    st->last_ka_t = st->cur_elapsed;
    if (!st->writer_started) {
        return nc_flush_out(st);
    }
    return 0;
}

static int nc_emit_tc_arg_delta_raw(nc_stream_state_t *st, const char *data, size_t len)
{
    if (!data || len == 0) return 0;
    if (!st->stream) {
        sb_append_n(&st->tc_args, data, len);
        return 0;
    }
    sb_append_n(&st->out_buf, st->sse_prefix, st->sse_prefix_len);
    char ahdr[64];
    size_t ahl = nc_clamp_snprintf(snprintf(ahdr, sizeof(ahdr),
        "\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", st->tc_cur_idx), sizeof(ahdr));
    sb_append_n(&st->out_buf, ahdr, ahl);
    sb_append_json_str(&st->out_buf, data, len);
    SB_APPEND_LIT(&st->out_buf, "}}]},\"finish_reason\":null}]}\n\n");
    st->last_ka_t = st->cur_elapsed;
    if (!st->writer_started) {
        return nc_flush_out(st);
    }
    return 0;
}

static int nc_emit_tc_arg_delta(nc_stream_state_t *st, const char *data, size_t len)
{
    if (!data || len == 0) return 0;
    if (!st->stream) return nc_emit_tc_arg_delta_raw(st, data, len);
    if (st->tc_utf8_len == 0) {
        size_t clen = nc_utf8_complete_len((const uint8_t *)data, len);
        int rc = 0;
        if (clen > 0) rc = nc_emit_tc_arg_delta_raw(st, data, clen);
        if (rc == 0 && clen < len) {
            size_t rem = len - clen;
            if (rem > sizeof(st->tc_utf8_buf)) rem = sizeof(st->tc_utf8_buf);
            memcpy(st->tc_utf8_buf, data + clen, rem);
            st->tc_utf8_len = rem;
        }
        return rc;
    }
    size_t tot = st->tc_utf8_len + len;
    char stack_tmp[300];
    char *buf = tot <= sizeof(stack_tmp) ? stack_tmp : malloc(tot);
    if (!buf) return 1;
    memcpy(buf, st->tc_utf8_buf, st->tc_utf8_len);
    memcpy(buf + st->tc_utf8_len, data, len);
    st->tc_utf8_len = 0;
    size_t clen = nc_utf8_complete_len((const uint8_t *)buf, tot);
    int rc = 0;
    if (clen > 0) rc = nc_emit_tc_arg_delta_raw(st, buf, clen);
    if (rc == 0 && clen < tot) {
        size_t rem = tot - clen;
        if (rem > sizeof(st->tc_utf8_buf)) rem = sizeof(st->tc_utf8_buf);
        memcpy(st->tc_utf8_buf, buf + clen, rem);
        st->tc_utf8_len = rem;
    }
    if (buf != stack_tmp) free(buf);
    return rc;
}

static int nc_emit_one_tool_call(nc_stream_state_t *st, const char *id, size_t id_len,
                                 const char *name, size_t name_len,
                                 const char *args, size_t args_len)
{
    while (name_len > 0 && isspace((unsigned char)name[0])) { name++; name_len--; }
    while (name_len > 0 && isspace((unsigned char)name[name_len - 1])) name_len--;
    if (name_len == 0) return 0;
    while (id_len > 0 && isspace((unsigned char)id[0])) { id++; id_len--; }
    while (id_len > 0 && isspace((unsigned char)id[id_len - 1])) id_len--;
    while (args_len > 0 && isspace((unsigned char)args[0])) { args++; args_len--; }
    while (args_len > 0 && isspace((unsigned char)args[args_len - 1])) args_len--;
    if (args_len == 0) {
        args = "{}";
        args_len = 2;
    }

    int idx = st->n_tool_calls++;
    char gen_id[16];
    if (!id || id_len == 0) {
        id_len = nc_gen_tool_id(st, idx, gen_id);
        id = gen_id;
    }

    if (!st->stream) {
        if (st->acc_tool_calls_json.len > 0) sb_append_n(&st->acc_tool_calls_json, ",", 1);
        SB_APPEND_LIT(&st->acc_tool_calls_json, "{\"id\":");
        sb_append_json_str(&st->acc_tool_calls_json, id, id_len);
        SB_APPEND_LIT(&st->acc_tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
        sb_append_json_str(&st->acc_tool_calls_json, name, name_len);
        SB_APPEND_LIT(&st->acc_tool_calls_json, ",\"arguments\":");
        sb_append_json_str(&st->acc_tool_calls_json, args, args_len);
        SB_APPEND_LIT(&st->acc_tool_calls_json, "}}");
        return 0;
    }

    sb_append_n(&st->out_buf, st->sse_prefix, st->sse_prefix_len);
    if (!st->sent_role) {
        SB_APPEND_LIT(&st->out_buf, "\"role\":\"assistant\",");
        st->sent_role = 1;
    }
    char thdr[64];
    size_t thl = nc_clamp_snprintf(snprintf(thdr, sizeof(thdr),
        "\"tool_calls\":[{\"index\":%d,\"id\":", idx), sizeof(thdr));
    sb_append_n(&st->out_buf, thdr, thl);
    sb_append_json_str(&st->out_buf, id, id_len);
    SB_APPEND_LIT(&st->out_buf, ",\"type\":\"function\",\"function\":{\"name\":");
    sb_append_json_str(&st->out_buf, name, name_len);
    SB_APPEND_LIT(&st->out_buf, ",\"arguments\":");
    sb_append_json_str(&st->out_buf, args, args_len);
    SB_APPEND_LIT(&st->out_buf, "}}]},\"finish_reason\":null}]}\n\n");
    st->last_ka_t = st->cur_elapsed;
    if (!st->writer_started) {
        return nc_flush_out(st);
    }
    return 0;
}

static int nc_parse_json_tool_obj(nc_stream_state_t *st, const char *p, const char **out_end)
{
    p = js_skip_ws(p);
    if (*p != '{') return -1;
    p++;
    sbuf_t id, name, args;
    sb_init(&id, 32);
    sb_init(&name, 64);
    sb_init(&args, 256);
    while (*p) {
        p = js_skip_ws(p);
        if (*p == '}') { p++; break; }
        sbuf_t k; sb_init(&k, 32);
        p = js_parse_str(p, &k);
        if (!p) { sb_free(&k); goto fail; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&k); goto fail; }
        p = js_skip_ws(p + 1);
        if (strcmp(k.data, "id") == 0 && *p == '\"') {
            id.len = 0; p = js_parse_str(p, &id);
        } else if (strcmp(k.data, "name") == 0 && *p == '\"') {
            name.len = 0; p = js_parse_str(p, &name);
        } else if (strcmp(k.data, "arguments") == 0) {
            args.len = 0;
            if (*p == '\"') {
                p = js_parse_str(p, &args);
            } else {
                const char *ve = js_skip_val(p);
                if (!ve) { sb_free(&k); goto fail; }
                sb_append_n(&args, p, (size_t)(ve - p));
                p = ve;
            }
        } else if (strcmp(k.data, "function") == 0 && *p == '{') {
            p++;
            while (*p) {
                p = js_skip_ws(p);
                if (*p == '}') { p++; break; }
                sbuf_t fk; sb_init(&fk, 32);
                p = js_parse_str(p, &fk);
                if (!p) { sb_free(&fk); sb_free(&k); goto fail; }
                p = js_skip_ws(p);
                if (*p != ':') { sb_free(&fk); sb_free(&k); goto fail; }
                p = js_skip_ws(p + 1);
                if (strcmp(fk.data, "name") == 0 && *p == '\"') {
                    name.len = 0; p = js_parse_str(p, &name);
                } else if (strcmp(fk.data, "arguments") == 0) {
                    args.len = 0;
                    if (*p == '\"') {
                        p = js_parse_str(p, &args);
                    } else {
                        const char *ve = js_skip_val(p);
                        if (!ve) { sb_free(&fk); sb_free(&k); goto fail; }
                        sb_append_n(&args, p, (size_t)(ve - p));
                        p = ve;
                    }
                } else {
                    p = js_skip_val(p);
                }
                sb_free(&fk);
                if (!p) { sb_free(&k); goto fail; }
                p = js_skip_ws(p);
                if (*p == ',') p++;
            }
        } else {
            p = js_skip_val(p);
        }
        sb_free(&k);
        if (!p) goto fail;
        p = js_skip_ws(p);
        if (*p == ',') p++;
    }
    int rc = nc_emit_one_tool_call(st, id.data, id.len, name.data, name.len, args.data, args.len);
    sb_free(&id); sb_free(&name); sb_free(&args);
    if (out_end) *out_end = p;
    return rc;
fail:
    sb_free(&id); sb_free(&name); sb_free(&args);
    return -1;
}

static void nc_reset_tc_state(nc_stream_state_t *st)
{
    st->tc_state = NC_TC_NONE;
    st->tc_streamed_hdr = 0;
    st->tc_cur_idx = 0;
    st->tc_args_started = 0;
    st->tc_args_done = 0;
    st->tc_json_tracking = 0;
    st->tc_json_depth = 0;
    st->tc_json_in_str = 0;
    st->tc_json_esc = 0;
    st->tc_utf8_len = 0;
    st->tc_name.len = 0;
    if (st->tc_name.data) st->tc_name.data[0] = '\0';
    st->tc_id.len = 0;
    if (st->tc_id.data) st->tc_id.data[0] = '\0';
    st->tc_args.len = 0;
    if (st->tc_args.data) st->tc_args.data[0] = '\0';
}

static void nc_begin_tool_call(nc_stream_state_t *st, double elapsed_sec)
{
    nc_reset_tc_state(st);
    st->tc_state = NC_TC_NAME;
    st->last_ka_t = elapsed_sec;
}

static void nc_split_call_id_from_name(nc_stream_state_t *st)
{
    if (st->tc_name.len == 0) return;
    const char *cid = strstr(st->tc_name.data, "[CALL_ID]");
    if (!cid) return;
    size_t nlen = (size_t)(cid - st->tc_name.data);
    const char *ids = cid + 9;
    size_t idl = st->tc_name.len - nlen - 9;
    if (idl > 0 && st->tc_id.len == 0) {
        sb_append_n(&st->tc_id, ids, idl);
    }
    st->tc_name.len = nlen;
    st->tc_name.data[nlen] = '\0';
}

static int nc_feed_tc_args(nc_stream_state_t *st, const char *data, size_t len)
{
    if (!data || len == 0 || st->tc_args_done) return 0;
    if (!st->tc_args_started) {
        while (len > 0 && isspace((unsigned char)data[0])) { data++; len--; }
        if (len == 0) return 0;
        if (!st->tc_streamed_hdr) {
            int rc = nc_emit_tc_hdr(st);
            if (rc != 0) return rc;
            if (!st->tc_streamed_hdr) return 0;
        }
        st->tc_args_started = 1;
        if (data[0] == '{' || data[0] == '[') {
            st->tc_json_tracking = 1;
            st->tc_json_depth = 0;
            st->tc_json_in_str = 0;
            st->tc_json_esc = 0;
        }
    }
    if (!st->tc_json_tracking) {
        return nc_emit_tc_arg_delta(st, data, len);
    }
    size_t emit_len = 0;
    for (size_t i = 0; i < len; i++) {
        char c = data[i];
        emit_len = i + 1;
        if (st->tc_json_in_str) {
            if (st->tc_json_esc) {
                st->tc_json_esc = 0;
            } else if (c == '\\') {
                st->tc_json_esc = 1;
            } else if (c == '\"') {
                st->tc_json_in_str = 0;
            }
        } else {
            if (c == '\"') {
                st->tc_json_in_str = 1;
            } else if (c == '{' || c == '[') {
                st->tc_json_depth++;
            } else if (c == '}' || c == ']') {
                if (st->tc_json_depth > 0) st->tc_json_depth--;
                if (st->tc_json_depth == 0) {
                    st->tc_args_done = 1;
                    break;
                }
            }
        }
    }
    int rc = nc_emit_tc_arg_delta(st, data, emit_len);
    if (rc == 0 && st->tc_args_done && st->tc_utf8_len > 0) {
        rc = nc_emit_tc_arg_delta_raw(st, (const char *)st->tc_utf8_buf, st->tc_utf8_len);
        st->tc_utf8_len = 0;
    }
    return rc;
}

static int nc_feed_tc_call_id(nc_stream_state_t *st, const char *data, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        char c = data[i];
        if (c == '{') {
            st->tc_state = NC_TC_ARGS;
            int rc = nc_emit_tc_hdr(st);
            if (rc != 0) return rc;
            return nc_feed_tc_args(st, data + i, len - i);
        }
        sb_append_n(&st->tc_id, &c, 1);
        if (st->tc_id.len >= 6 &&
            memcmp(st->tc_id.data + st->tc_id.len - 6, "[ARGS]", 6) == 0) {
            st->tc_id.len -= 6;
            st->tc_id.data[st->tc_id.len] = '\0';
            st->tc_state = NC_TC_ARGS;
            int rc = nc_emit_tc_hdr(st);
            if (rc != 0) return rc;
            return nc_feed_tc_args(st, data + i + 1, len - (i + 1));
        }
    }
    return 0;
}

static int nc_feed_tc_name(nc_stream_state_t *st, const char *data, size_t len)
{
    for (size_t i = 0; i < len; i++) {
        char c = data[i];
        if (st->tc_name.len == 0) {
            if (isspace((unsigned char)c)) continue;
            if (c == '[' || c == '{') {
                st->tc_state = NC_TC_JSON;
                sb_append_n(&st->tc_args, data + i, len - i);
                return 0;
            }
        }
        if (c == '{') {
            nc_split_call_id_from_name(st);
            st->tc_state = NC_TC_ARGS;
            int rc = nc_emit_tc_hdr(st);
            if (rc != 0) return rc;
            return nc_feed_tc_args(st, data + i, len - i);
        }
        sb_append_n(&st->tc_name, &c, 1);
        if (st->tc_name.len >= 6 &&
            memcmp(st->tc_name.data + st->tc_name.len - 6, "[ARGS]", 6) == 0) {
            st->tc_name.len -= 6;
            st->tc_name.data[st->tc_name.len] = '\0';
            nc_split_call_id_from_name(st);
            st->tc_state = NC_TC_ARGS;
            int rc = nc_emit_tc_hdr(st);
            if (rc != 0) return rc;
            return nc_feed_tc_args(st, data + i + 1, len - (i + 1));
        }
        if (st->tc_name.len >= 9 &&
            memcmp(st->tc_name.data + st->tc_name.len - 9, "[CALL_ID]", 9) == 0) {
            st->tc_name.len -= 9;
            st->tc_name.data[st->tc_name.len] = '\0';
            st->tc_state = NC_TC_CALL_ID;
            return nc_feed_tc_call_id(st, data + i + 1, len - (i + 1));
        }
    }
    return 0;
}

static int nc_feed_tc_bytes(nc_stream_state_t *st, const char *data, size_t len)
{
    if (!data || len == 0) return 0;
    if (st->tc_state == NC_TC_NAME) return nc_feed_tc_name(st, data, len);
    if (st->tc_state == NC_TC_CALL_ID) return nc_feed_tc_call_id(st, data, len);
    if (st->tc_state == NC_TC_ARGS) return nc_feed_tc_args(st, data, len);
    if (st->tc_state == NC_TC_JSON) {
        sb_append_n(&st->tc_args, data, len);
        return 0;
    }
    return 0;
}

static int nc_finish_tool_call(nc_stream_state_t *st)
{
    int rc = 0;
    if (st->tc_state == NC_TC_NONE) return 0;

    if (st->tc_state == NC_TC_JSON) {
        nc_trim_sbuf(&st->tc_args);
        if (st->tc_args.len > 0) {
            const char *p = st->tc_args.data;
            if (*p == '[') {
                p = js_skip_ws(p + 1);
                while (*p && *p != ']') {
                    const char *next = NULL;
                    rc = nc_parse_json_tool_obj(st, p, &next);
                    if (rc != 0 || !next) break;
                    p = js_skip_ws(next);
                    if (*p == ',') p++;
                }
            } else if (*p == '{') {
                rc = nc_parse_json_tool_obj(st, p, NULL);
            }
        }
        nc_reset_tc_state(st);
        return rc;
    }

    if (st->tc_state == NC_TC_ARGS) {
        if (st->tc_utf8_len > 0 && st->tc_streamed_hdr) {
            rc = nc_emit_tc_arg_delta_raw(st, (const char *)st->tc_utf8_buf, st->tc_utf8_len);
            st->tc_utf8_len = 0;
            if (rc != 0) { nc_reset_tc_state(st); return rc; }
        }
        if (!st->tc_streamed_hdr) {
            rc = nc_emit_tc_hdr(st);
            if (rc != 0) { nc_reset_tc_state(st); return rc; }
        }
        if (st->tc_streamed_hdr) {
            if (!st->tc_args_started) {
                rc = nc_emit_tc_arg_delta_raw(st, "{}", 2);
                if (rc != 0) { nc_reset_tc_state(st); return rc; }
            }
            if (!st->stream) {
                nc_trim_sbuf(&st->tc_args);
                const char *as = st->tc_args.len > 0 ? st->tc_args.data : "{}";
                size_t al = st->tc_args.len > 0 ? st->tc_args.len : 2;
                if (st->acc_tool_calls_json.len > 0) sb_append_n(&st->acc_tool_calls_json, ",", 1);
                sb_append(&st->acc_tool_calls_json, "{\"id\":");
                sb_append_json_str(&st->acc_tool_calls_json, st->tc_id.data, st->tc_id.len);
                sb_append(&st->acc_tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
                sb_append_json_str(&st->acc_tool_calls_json, st->tc_name.data, st->tc_name.len);
                sb_append(&st->acc_tool_calls_json, ",\"arguments\":");
                sb_append_json_str(&st->acc_tool_calls_json, as, al);
                sb_append(&st->acc_tool_calls_json, "}}");
            }
        }
        nc_reset_tc_state(st);
        return 0;
    }

    nc_split_call_id_from_name(st);
    nc_trim_sbuf(&st->tc_name);
    nc_trim_sbuf(&st->tc_id);
    if (st->tc_name.len > 0) {
        if (nc_is_valid_tool_name(st->tc_name.data, st->tc_name.len)) {
            rc = nc_emit_one_tool_call(st, st->tc_id.data, st->tc_id.len,
                                       st->tc_name.data, st->tc_name.len, "{}", 2);
        } else {
            rc = nc_emit_delta(st, 0, st->tc_name.data, st->tc_name.len);
        }
    }
    nc_reset_tc_state(st);
    return rc;
}

static int nc_process_token(nc_stream_state_t *st, int32_t token_id,
                            const char *piece, size_t piece_len, double elapsed_sec)
{
    st->cur_elapsed = elapsed_sec;

    if (token_id == 9) {
        int rc = nc_flush_text_pending(st);
        if (rc != 0) return rc;
        if (st->tc_state != NC_TC_NONE) {
            rc = nc_finish_tool_call(st);
            if (rc != 0) return rc;
        }
        st->in_think = 0;
        nc_begin_tool_call(st, elapsed_sec);
        st->last_ka_wall = nc_mono_sec();
        return 0;
    }
    if (token_id == 33) {
        if (st->tc_state == NC_TC_NAME) {
            st->tc_state = NC_TC_CALL_ID;
        }
        return 0;
    }
    if (token_id == 32) {
        if (st->tc_state == NC_TC_NAME || st->tc_state == NC_TC_CALL_ID) {
            nc_split_call_id_from_name(st);
            st->tc_state = NC_TC_ARGS;
            return nc_emit_tc_hdr(st);
        }
        return 0;
    }
    if (token_id == 34) {
        if (st->tc_state == NC_TC_ARGS && !st->tc_args_done) {
            return nc_feed_tc_args(st, "[THINK]", 7);
        }
        if (st->tc_state == NC_TC_JSON) {
            sb_append_n(&st->tc_args, "[THINK]", 7);
            return 0;
        }
        if (st->tc_state != NC_TC_NONE) {
            int rc = nc_finish_tool_call(st);
            if (rc != 0) return rc;
        }
        int rc = nc_flush_text_pending(st);
        if (rc != 0) return rc;
        st->in_think = 1;
        return 0;
    }
    if (token_id == 35) {
        if (st->tc_state == NC_TC_ARGS && !st->tc_args_done) {
            return nc_feed_tc_args(st, "[/THINK]", 8);
        }
        if (st->tc_state == NC_TC_JSON) {
            sb_append_n(&st->tc_args, "[/THINK]", 8);
            return 0;
        }
        if (st->tc_state != NC_TC_NONE) {
            return 0;
        }
        int rc = nc_flush_text_pending(st);
        if (rc != 0) return rc;
        st->in_think = 0;
        st->strip_nl = 1;
        return 0;
    }
    if (token_id >= 0 && token_id < 1000) {
        return 0;
    }

    if (piece_len == 0) return 0;

    if (st->tc_state != NC_TC_NONE) {
        return nc_feed_tc_bytes(st, piece, piece_len);
    }

    if (st->tag_len == 0 && memchr(piece, '[', piece_len) == NULL) {
        return nc_emit_delta(st, st->in_think, piece, piece_len);
    }

    static const char T_OPEN[]  = "[THINK]";
    static const char T_CLOSE[] = "[/THINK]";
    static const char T_TC[]    = "[TOOL_CALLS]";

    st->batch_buf.len = 0;
    if (st->batch_buf.data) st->batch_buf.data[0] = '\0';
    int rc = 0;
    size_t i = 0;
    while (i < piece_len) {
        if (st->tc_state != NC_TC_NONE) {
            rc = nc_feed_tc_bytes(st, piece + i, piece_len - i);
            break;
        }
        if (st->tag_len == 0) {
            const char *lb = memchr(piece + i, '[', piece_len - i);
            size_t run = lb ? (size_t)(lb - (piece + i)) : (piece_len - i);
            if (run > 0) {
                sb_append_n(&st->batch_buf, piece + i, run);
                i += run;
                continue;
            }
        }
        char c = piece[i++];
        st->tag_buf[st->tag_len++] = c;
        if (st->tag_len == 7 && memcmp(st->tag_buf, T_OPEN, 7) == 0) {
            if (st->batch_buf.len > 0) {
                rc = nc_emit_delta(st, st->in_think, st->batch_buf.data, st->batch_buf.len);
                st->batch_buf.len = 0;
                if (rc != 0) break;
            }
            st->tag_len = 0;
            rc = nc_flush_text_pending(st);
            if (rc != 0) break;
            st->in_think = 1;
        } else if (st->tag_len == 8 && memcmp(st->tag_buf, T_CLOSE, 8) == 0) {
            if (st->batch_buf.len > 0) {
                rc = nc_emit_delta(st, st->in_think, st->batch_buf.data, st->batch_buf.len);
                st->batch_buf.len = 0;
                if (rc != 0) break;
            }
            st->tag_len = 0;
            rc = nc_flush_text_pending(st);
            if (rc != 0) break;
            st->in_think = 0;
            st->strip_nl = 1;
        } else if (!st->in_think && st->has_tools && st->tag_len == 12 &&
                   memcmp(st->tag_buf, T_TC, 12) == 0) {
            if (st->batch_buf.len > 0) {
                rc = nc_emit_delta(st, st->in_think, st->batch_buf.data, st->batch_buf.len);
                st->batch_buf.len = 0;
                if (rc != 0) break;
            }
            st->tag_len = 0;
            rc = nc_flush_text_pending(st);
            if (rc != 0) break;
            st->in_think = 0;
            nc_begin_tool_call(st, elapsed_sec);
            st->last_ka_wall = nc_mono_sec();
        } else {
            int m1 = (st->tag_len <= 7  && memcmp(st->tag_buf, T_OPEN,  st->tag_len) == 0);
            int m2 = (st->tag_len <= 8  && memcmp(st->tag_buf, T_CLOSE, st->tag_len) == 0);
            int m3 = (!st->in_think && st->has_tools && st->tag_len <= 12 &&
                      memcmp(st->tag_buf, T_TC, st->tag_len) == 0);
            if (!m1 && !m2 && !m3) {
                if (st->tag_len > 1 && c == '[') {
                    sb_append_n(&st->batch_buf, st->tag_buf, st->tag_len - 1);
                    st->tag_buf[0] = '[';
                    st->tag_len = 1;
                } else {
                    sb_append_n(&st->batch_buf, st->tag_buf, st->tag_len);
                    st->tag_len = 0;
                }
            }
        }
    }
    if (rc == 0 && st->batch_buf.len > 0) {
        rc = nc_emit_delta(st, st->in_think, st->batch_buf.data, st->batch_buf.len);
    }
    return rc;
}

static void nc_writer_signal_abort(nc_stream_state_t *st)
{
    st->write_err = 1;
    pthread_mutex_lock(&st->mu);
    atomic_store_explicit(&st->aborted, 1, memory_order_release);
    pthread_cond_signal(&st->cv_not_full);
    pthread_mutex_unlock(&st->mu);
}

static void *nc_writer_thread(void *arg)
{
    nc_stream_state_t *st = (nc_stream_state_t *)arg;
    char piece[256];
    uint64_t t = 0;
    double last_poll_wall = nc_mono_sec();

    for (;;) {
        uint64_t h = atomic_load_explicit(&st->head, memory_order_acquire);
        if (h > t) {
            while (t < h) {
                nc_tok_item_t item = st->ring[t & NC_RING_MASK];
                t++;
                size_t bl = nc_engine_detokenize(st->eng, item.token_id, piece, sizeof(piece));
                if (nc_process_token(st, item.token_id, piece, bl, item.elapsed_sec) != 0) {
                    nc_writer_signal_abort(st);
                    return NULL;
                }
                if (st->out_buf.len >= 32768) {
                    if (nc_flush_out(st) != 0) {
                        nc_writer_signal_abort(st);
                        return NULL;
                    }
                }
            }
            atomic_store_explicit(&st->tail, t, memory_order_release);
            atomic_thread_fence(memory_order_seq_cst);
            if (atomic_load_explicit(&st->producer_waiting, memory_order_relaxed)) {
                pthread_mutex_lock(&st->mu);
                pthread_cond_signal(&st->cv_not_full);
                pthread_mutex_unlock(&st->mu);
            }
            if (st->out_buf.len > 0) {
                if (nc_flush_out(st) != 0) {
                    nc_writer_signal_abort(st);
                    return NULL;
                }
            }
            if (st->tc_state != NC_TC_NONE) {
                double now_w = nc_mono_sec();
                if (now_w - st->last_ka_wall >= 1.0) {
                    if (nc_send_sse_bytes(st->fd, st->chunked, ": keepalive\n\n", 13) != 0) {
                        nc_writer_signal_abort(st);
                        return NULL;
                    }
                    st->last_ka_wall = now_w;
                }
            }
            continue;
        }

        if (atomic_load_explicit(&st->done, memory_order_acquire)) {
            break;
        }

        double now_w = nc_mono_sec();
        if (now_w - last_poll_wall >= 0.05) {
            last_poll_wall = now_w;
            if (socket_peer_closed(st->fd)) {
                nc_writer_signal_abort(st);
                return NULL;
            }
        }
        if (st->tc_state != NC_TC_NONE && now_w - st->last_ka_wall >= 1.0) {
            if (nc_send_sse_bytes(st->fd, st->chunked, ": keepalive\n\n", 13) != 0) {
                nc_writer_signal_abort(st);
                return NULL;
            }
            st->last_ka_wall = now_w;
        }

        pthread_mutex_lock(&st->mu);
        atomic_store_explicit(&st->writer_asleep, 1, memory_order_relaxed);
        atomic_thread_fence(memory_order_seq_cst);
        if (atomic_load_explicit(&st->head, memory_order_acquire) == t &&
            !atomic_load_explicit(&st->done, memory_order_acquire)) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 150000000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            pthread_cond_timedwait(&st->cv_not_empty, &st->mu, &ts);
        }
        atomic_store_explicit(&st->writer_asleep, 0, memory_order_relaxed);
        pthread_mutex_unlock(&st->mu);
    }

    if (!st->write_err) {
        if (st->tc_state != NC_TC_NONE) {
            nc_finish_tool_call(st);
        }
        nc_flush_text_pending(st);
        if (st->out_buf.len > 0) {
            nc_flush_out(st);
        }
    }
    return NULL;
}

static int nc_stream_token_cb(int32_t token_id, const char *piece, size_t piece_len,
                              int n_gen, double elapsed_sec, void *user_ctx)
{
    nc_stream_state_t *st = (nc_stream_state_t *)user_ctx;

    if (!st->writer_started) {
        if ((n_gen & 63) == 0 && socket_peer_closed(st->fd)) {
            st->write_err = 1;
            return 1;
        }
        if (st->tc_state != NC_TC_NONE && st->stream) {
            double now_w = nc_mono_sec();
            if (now_w - st->last_ka_wall >= 1.0) {
                if (nc_send_sse_bytes(st->fd, st->chunked, ": keepalive\n\n", 13) != 0) {
                    st->write_err = 1;
                    return 1;
                }
                st->last_ka_wall = now_w;
            }
        }
        return nc_process_token(st, token_id, piece, piece_len, elapsed_sec);
    }

    if (atomic_load_explicit(&st->aborted, memory_order_relaxed)) {
        return 1;
    }

    uint64_t h = atomic_load_explicit(&st->head, memory_order_relaxed);
    uint64_t t = atomic_load_explicit(&st->tail, memory_order_acquire);
    if (h - t >= NC_RING_CAP) {
        pthread_mutex_lock(&st->mu);
        atomic_store_explicit(&st->producer_waiting, 1, memory_order_relaxed);
        atomic_thread_fence(memory_order_seq_cst);
        while ((h - atomic_load_explicit(&st->tail, memory_order_acquire)) >= NC_RING_CAP &&
               !atomic_load_explicit(&st->aborted, memory_order_acquire)) {
            pthread_cond_wait(&st->cv_not_full, &st->mu);
        }
        atomic_store_explicit(&st->producer_waiting, 0, memory_order_relaxed);
        pthread_mutex_unlock(&st->mu);
        if (atomic_load_explicit(&st->aborted, memory_order_acquire)) {
            return 1;
        }
    }

    nc_tok_item_t *slot = &st->ring[h & NC_RING_MASK];
    slot->token_id = token_id;
    slot->n_gen = n_gen;
    slot->elapsed_sec = elapsed_sec;
    atomic_store_explicit(&st->head, h + 1, memory_order_release);
    atomic_thread_fence(memory_order_seq_cst);
    if (atomic_load_explicit(&st->writer_asleep, memory_order_relaxed)) {
        pthread_mutex_lock(&st->mu);
        pthread_cond_signal(&st->cv_not_empty);
        pthread_mutex_unlock(&st->mu);
    }
    return 0;
}

static int nc_handle_generation(nc_srv_ctx_t *srv, int fd, const char *body, int keep_alive)
{
    chat_req_t req;
    if (parse_chat_req(body, &req) != 0) {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON request body\"}}";
        int wr = nc_send_http_resp(fd, keep_alive, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return wr;
    }

    nc_gen_params_t gp = {0};
    gp.temperature = req.has_temp       ? req.temperature : 0.0f;
    gp.top_p       = req.has_top_p      ? req.top_p       : 1.0f;
    gp.max_tokens  = req.has_max_tokens ? req.max_tokens  : 8192;
    gp.seed        = req.seed;

    uint32_t max_ctx = nc_engine_max_ctx(srv->eng);
    int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
    if (!prompt_ids) {
        const char *err = "{\"error\":{\"message\":\"Out of memory\"}}";
        int wr = nc_send_http_resp(fd, keep_alive, 500, "Internal Server Error", "application/json", err, strlen(err));
        chat_req_free(&req);
        return wr;
    }
    size_t n_prompt = tokenize_nemochonk_prompt(srv->eng, &req, prompt_ids, max_ctx);
    if (n_prompt == 0 || n_prompt + 4 >= max_ctx) {
        free(prompt_ids);
        const char *err = "{\"error\":{\"message\":\"Prompt exceeds context window or is empty\"}}";
        int wr = nc_send_http_resp(fd, keep_alive, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return wr;
    }

    nc_stream_state_t st;
    memset(&st, 0, sizeof(st));
    st.eng = srv->eng;
    st.fd = fd;
    st.stream = req.stream;
    st.chunked = (req.stream && keep_alive) ? 1 : 0;
    st.has_tools = (req.n_tools > 0);
    st.created = (long)time(NULL);
    st.last_ka_wall = nc_mono_sec();
    uint64_t rseq = atomic_fetch_add_explicit(&nc_uid_seq, 1, memory_order_relaxed);
    snprintf(st.req_id, sizeof(st.req_id), "chatcmpl-%lx-%llx",
             (unsigned long)st.created ^ (unsigned long)(uintptr_t)&st,
             (unsigned long long)rseq);
    snprintf(st.model, sizeof(st.model), "%s", "nemochonk-nano");
    st.sse_prefix_len = nc_clamp_snprintf(snprintf(st.sse_prefix, sizeof(st.sse_prefix),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{",
        st.req_id, st.created, st.model), sizeof(st.sse_prefix));
    sb_init(&st.batch_buf, 256);
    sb_init(&st.tc_name, 64);
    sb_init(&st.tc_id, 32);
    sb_init(&st.tc_args, 256);
    if (req.stream) {
        sb_init(&st.out_buf, 8192);
    } else {
        sb_init(&st.acc_think, 512);
        sb_init(&st.acc_content, 2048);
        sb_init(&st.acc_tool_calls_json, 256);
    }

    if (req.stream) {
        const char *sse_hdr = st.chunked
            ? "HTTP/1.1 200 OK\r\n"
              "Content-Type: text/event-stream; charset=utf-8\r\n"
              "Cache-Control: no-cache\r\n"
              "X-Accel-Buffering: no\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Transfer-Encoding: chunked\r\n"
              "Connection: keep-alive\r\n\r\n"
            : "HTTP/1.1 200 OK\r\n"
              "Content-Type: text/event-stream; charset=utf-8\r\n"
              "Cache-Control: no-cache\r\n"
              "X-Accel-Buffering: no\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Connection: close\r\n\r\n";
        if (send_all(fd, sse_hdr, strlen(sse_hdr)) != 0) {
            st.write_err = 1;
        }
        if (!st.write_err) {
            st.ring = malloc(NC_RING_CAP * sizeof(nc_tok_item_t));
            if (st.ring) {
                atomic_init(&st.head, 0);
                atomic_init(&st.tail, 0);
                atomic_init(&st.done, 0);
                atomic_init(&st.aborted, 0);
                atomic_init(&st.writer_asleep, 0);
                atomic_init(&st.producer_waiting, 0);
                pthread_mutex_init(&st.mu, NULL);
                pthread_cond_init(&st.cv_not_empty, NULL);
                pthread_cond_init(&st.cv_not_full, NULL);
                if (pthread_create(&st.writer_th, NULL, nc_writer_thread, &st) == 0) {
                    st.writer_started = 1;
                } else {
                    pthread_cond_destroy(&st.cv_not_full);
                    pthread_cond_destroy(&st.cv_not_empty);
                    pthread_mutex_destroy(&st.mu);
                    free(st.ring);
                    st.ring = NULL;
                }
            }
        }
    }

    nc_gen_stats_t gs = {0};
    int rc = 0;
    if (!st.write_err) {
        rc = nc_engine_generate(srv->eng, prompt_ids, n_prompt, &gp, nc_stream_token_cb, &st, &gs);
    }
    free(prompt_ids);

    if (st.writer_started) {
        pthread_mutex_lock(&st.mu);
        atomic_store_explicit(&st.done, 1, memory_order_release);
        pthread_cond_signal(&st.cv_not_empty);
        pthread_mutex_unlock(&st.mu);
        pthread_join(st.writer_th, NULL);
        pthread_cond_destroy(&st.cv_not_full);
        pthread_cond_destroy(&st.cv_not_empty);
        pthread_mutex_destroy(&st.mu);
        free(st.ring);
        st.ring = NULL;
    } else if (!st.write_err) {
        if (st.tc_state != NC_TC_NONE) {
            nc_finish_tool_call(&st);
        }
        nc_flush_text_pending(&st);
        if (st.stream && !st.write_err) {
            nc_flush_out(&st);
        }
    }

    pthread_mutex_lock(&srv->stats_mu);
    srv->req_count++;
    srv->total_prompt_toks += gs.prompt_tokens;
    srv->total_cached_toks += gs.cached_tokens;
    srv->total_gen_toks    += (uint64_t)gs.gen_tokens;
    srv->last_prefill_tps   = gs.prefill_tps;
    srv->last_decode_tps    = gs.decode_tps;
    pthread_mutex_unlock(&srv->stats_mu);

    const char *fin;
    if (st.n_tool_calls > 0 && gs.stop_reason == 1) {
        fin = "tool_calls";
    } else if (gs.stop_reason == 1) {
        fin = "stop";
    } else {
        fin = "length";
    }

    if (rc != 0 && !req.stream) {
        const char *err = "{\"error\":{\"message\":\"Inference engine error\"}}";
        if (nc_send_http_resp(fd, keep_alive, 500, "Internal Server Error", "application/json", err, strlen(err)) != 0) {
            st.write_err = 1;
        }
    } else if (req.stream && !st.write_err) {
        char tail[768];
        size_t tlen = nc_clamp_snprintf(snprintf(tail, sizeof(tail),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
            "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
            "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}\n\n"
            "data: [DONE]\n\n",
            st.req_id, st.created, st.model, fin,
            gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
            gs.cached_tokens,
            gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
            gs.prefill_tps, gs.decode_tps, gs.accept_rate), sizeof(tail));
        if (st.chunked) {
            char chdr[32];
            size_t hl = nc_clamp_snprintf(snprintf(chdr, sizeof(chdr), "%zx\r\n", tlen), sizeof(chdr));
            struct iovec iov[3];
            iov[0].iov_base = chdr;
            iov[0].iov_len = hl;
            iov[1].iov_base = tail;
            iov[1].iov_len = tlen;
            iov[2].iov_base = (void *)"\r\n0\r\n\r\n";
            iov[2].iov_len = 7;
            if (writev_all(fd, iov, 3) != 0) st.write_err = 1;
        } else {
            if (send_all(fd, tail, tlen) != 0) st.write_err = 1;
        }
    } else if (!req.stream) {
        sbuf_t resp;
        sb_init(&resp, st.acc_content.len + st.acc_think.len + st.acc_tool_calls_json.len + 1024);
        char h[512];
        snprintf(h, sizeof(h),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
            st.req_id, st.created, st.model);
        sb_append(&resp, h);
        if (st.acc_content.len > 0 || st.n_tool_calls == 0) {
            sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
        } else {
            sb_append(&resp, "null");
        }
        if (st.acc_think.len > 0) {
            sb_append(&resp, ",\"reasoning_content\":");
            sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
        }
        if (st.n_tool_calls > 0) {
            sb_append(&resp, ",\"tool_calls\":[");
            sb_append_n(&resp, st.acc_tool_calls_json.data, st.acc_tool_calls_json.len);
            sb_append(&resp, "]");
        }
        char t[512];
        snprintf(t, sizeof(t),
            "},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
            "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
            "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}",
            fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
            gs.cached_tokens,
            gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
            gs.prefill_tps, gs.decode_tps, gs.accept_rate);
        sb_append(&resp, t);
        if (nc_send_http_resp(fd, keep_alive, 200, "OK", "application/json", resp.data, resp.len) != 0) {
            st.write_err = 1;
        }
        sb_free(&resp);
    }

    int ret = st.write_err ? -1 : 0;
    sb_free(&st.out_buf);
    sb_free(&st.batch_buf);
    sb_free(&st.acc_think);
    sb_free(&st.acc_content);
    sb_free(&st.tc_name);
    sb_free(&st.tc_id);
    sb_free(&st.tc_args);
    sb_free(&st.acc_tool_calls_json);
    chat_req_free(&req);
    return ret;
}

typedef struct {
    nc_srv_ctx_t *srv;
    int           fd;
} nc_conn_arg_t;

static int nc_hdr_contains_ci(const char *start, const char *end, const char *needle)
{
    size_t nlen = strlen(needle);
    if (nlen == 0 || (size_t)(end - start) < nlen) return 0;
    for (const char *p = start; p + nlen <= end; p++) {
        if (strncasecmp(p, needle, nlen) == 0) return 1;
    }
    return 0;
}

static void *nc_conn_thread(void *arg)
{
    nc_conn_arg_t *ca = (nc_conn_arg_t *)arg;
    nc_srv_ctx_t *srv = ca->srv;
    int fd = ca->fd;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close(fd); return NULL; }
    buf[0] = '\0';

    for (;;) {
        char *hdr_end = len > 0 ? strstr(buf, "\r\n\r\n") : NULL;
        while (!hdr_end) {
            if (len == 0) {
                struct pollfd pfd;
                pfd.fd = fd;
                pfd.events = POLLIN;
                pfd.revents = 0;
                int pr;
                do {
                    pr = poll(&pfd, 1, 60000);
                } while (pr < 0 && errno == EINTR);
                if (pr <= 0) goto conn_done;
            }
            if (len + 4096 >= cap) {
                if (cap >= 1024 * 1024) goto conn_done;
                cap *= 2;
                char *nb = realloc(buf, cap);
                if (!nb) goto conn_done;
                buf = nb;
            }
            ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                goto conn_done;
            }
            if (n == 0) goto conn_done;
            len += (size_t)n;
            buf[len] = '\0';
            hdr_end = strstr(buf, "\r\n\r\n");
        }

        size_t hdr_len = (size_t)(hdr_end - buf) + 4;
        size_t content_len = 0;
        int has_conn_close = 0;
        int has_conn_ka = 0;
        int expect_100 = 0;
        const char *cl = buf;
        while (cl < hdr_end) {
            const char *nl = memchr(cl, '\n', (size_t)(hdr_end - cl));
            const char *line_end = nl ? nl : hdr_end;
            if (strncasecmp(cl, "Content-Length:", 15) == 0) {
                content_len = (size_t)strtoull(cl + 15, NULL, 10);
            } else if (strncasecmp(cl, "Connection:", 11) == 0) {
                if (nc_hdr_contains_ci(cl + 11, line_end, "close")) has_conn_close = 1;
                if (nc_hdr_contains_ci(cl + 11, line_end, "keep-alive")) has_conn_ka = 1;
            } else if (strncasecmp(cl, "Expect:", 7) == 0) {
                if (nc_hdr_contains_ci(cl + 7, line_end, "100-continue")) expect_100 = 1;
            }
            if (!nl) break;
            cl = nl + 1;
        }
        if (content_len > 16 * 1024 * 1024) {
            const char *e = "{\"error\":\"Payload too large\"}";
            nc_send_http_resp(fd, 0, 413, "Payload Too Large", "application/json", e, strlen(e));
            goto conn_done;
        }

        if (expect_100) {
            const char *c100 = "HTTP/1.1 100 Continue\r\n\r\n";
            if (send_all(fd, c100, strlen(c100)) != 0) goto conn_done;
        }

        size_t total_need = hdr_len + content_len;
        if (total_need + 1 > cap) {
            char *nb = realloc(buf, total_need + 1);
            if (!nb) goto conn_done;
            buf = nb; cap = total_need + 1;
        }
        while (len < total_need) {
            ssize_t n = recv(fd, buf + len, total_need - len, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                goto conn_done;
            }
            if (n == 0) goto conn_done;
            len += (size_t)n;
        }
        char saved_ch = buf[total_need];
        buf[total_need] = '\0';

        char method[16] = {0}, path[256] = {0}, proto[16] = {0};
        sscanf(buf, "%15s %255s %15s", method, path, proto);
        char *qmark = strchr(path, '?');
        if (qmark) *qmark = '\0';
        int is_http11 = (strcmp(proto, "HTTP/1.1") == 0);
        int keep_alive = is_http11 ? !has_conn_close : has_conn_ka;

        int io_rc = 0;
        if (strcmp(method, "OPTIONS") == 0) {
            io_rc = nc_send_http_resp(fd, keep_alive, 204, "No Content", "text/plain", "", 0);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
            char out[512];
            size_t ol = nc_clamp_snprintf(snprintf(out, sizeof(out),
                "{\"status\":\"ok\",\"engine\":\"mlx-asm\",\"model\":\"nemochonk-nano\","
                "\"quant\":\"%s\",\"mtp\":%s,\"n_draft\":%d,"
                "\"max_ctx\":%u,\"device\":\"%s\"}",
                nc_engine_quant_name(srv->eng),
                nc_engine_use_mtp(srv->eng) ? "true" : "false",
                nc_engine_n_draft(srv->eng),
                nc_engine_max_ctx(srv->eng),
                nc_engine_device_name(srv->eng)), sizeof(out));
            io_rc = nc_send_http_resp(fd, keep_alive, 200, "OK", "application/json", out, ol);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
            char out[512];
            size_t ol = nc_clamp_snprintf(snprintf(out, sizeof(out),
                "{\"object\":\"list\",\"data\":[{\"id\":\"nemochonk-nano\",\"object\":\"model\","
                "\"owned_by\":\"mlx-asm\",\"meta\":{\"n_ctx\":%u,\"quant\":\"%s\",\"mtp_draft\":%d}}]}",
                nc_engine_max_ctx(srv->eng),
                nc_engine_quant_name(srv->eng),
                nc_engine_n_draft(srv->eng)), sizeof(out));
            io_rc = nc_send_http_resp(fd, keep_alive, 200, "OK", "application/json", out, ol);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
            char out[512];
            pthread_mutex_lock(&srv->stats_mu);
            size_t ol = nc_clamp_snprintf(snprintf(out, sizeof(out),
                "mlxasm_requests_total %llu\n"
                "mlxasm_prompt_tokens_total %llu\n"
                "mlxasm_cached_tokens_total %llu\n"
                "mlxasm_generated_tokens_total %llu\n"
                "mlxasm_last_prefill_tps %.2f\n"
                "mlxasm_last_decode_tps %.2f\n",
                (unsigned long long)srv->req_count,
                (unsigned long long)srv->total_prompt_toks,
                (unsigned long long)srv->total_cached_toks,
                (unsigned long long)srv->total_gen_toks,
                srv->last_prefill_tps, srv->last_decode_tps), sizeof(out));
            pthread_mutex_unlock(&srv->stats_mu);
            io_rc = nc_send_http_resp(fd, keep_alive, 200, "OK", "text/plain; charset=utf-8", out, ol);
        } else if (strcmp(method, "POST") == 0 &&
                   (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
            io_rc = nc_handle_generation(srv, fd, buf + hdr_len, keep_alive);
        } else {
            const char *nf = "{\"error\":\"Not Found\"}";
            io_rc = nc_send_http_resp(fd, keep_alive, 404, "Not Found", "application/json", nf, strlen(nf));
        }

        buf[total_need] = saved_ch;
        if (!keep_alive || io_rc != 0) break;
        if (len > total_need) {
            memmove(buf, buf + total_need, len - total_need);
            len -= total_need;
            buf[len] = '\0';
        } else {
            len = 0;
            buf[0] = '\0';
        }
    }

conn_done:
    free(buf);
    close(fd);
    return NULL;
}

int mlxasm_serve_nemochonk(const char *model_dir, const char *shader_path,
                           const char *host, int port,
                           uint32_t max_ctx, int n_draft)
{
    signal(SIGPIPE, SIG_IGN);
    nc_engine_t *eng = nc_engine_create(model_dir, shader_path, max_ctx, n_draft);
    if (!eng) {
        fprintf(stderr, "mlx-asm serve: failed to initialize NemoChonk engine\n");
        return -1;
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); nc_engine_destroy(eng); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (!host || !host[0] || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host, &addr.sin_addr);
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd); nc_engine_destroy(eng); return -1;
    }
    if (listen(sfd, 128) != 0) {
        perror("listen");
        close(sfd); nc_engine_destroy(eng); return -1;
    }

    nc_srv_ctx_t srv;
    memset(&srv, 0, sizeof(srv));
    srv.eng = eng;
    pthread_mutex_init(&srv.stats_mu, NULL);

    fprintf(stderr,
            "========================================================================\n"
            "  mlx-asm NemoChonk-Nano-95B Server READY (Pure C11 + Metal%s)\n"
            "  OpenAI API           : http://%s:%d/v1/chat/completions\n"
            "  Models Endpoint      : http://%s:%d/v1/models\n"
            "  Context Window       : %u tokens\n"
            "  GPU Device           : %s\n"
            "========================================================================\n",
            nc_engine_use_mtp(eng) ? " + MTP3" : "",
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            nc_engine_max_ctx(eng), nc_engine_device_name(eng));

    while (1) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        nc_conn_arg_t *ca = malloc(sizeof(nc_conn_arg_t));
        ca->srv = &srv;
        ca->fd  = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, nc_conn_thread, ca) == 0) {
            pthread_detach(th);
        } else {
            free(ca);
            close(cfd);
        }
    }

    close(sfd);
    pthread_mutex_destroy(&srv.stats_mu);
    nc_engine_destroy(eng);
    return 0;
}

/* ============================================================================
 * Muse-Glimmer-1.5 HTTP/SSE Server (OpenAI + Anthropic + Studio UI)
 * ============================================================================ */

typedef struct {
    glimmer_engine_t *eng;
    int32_t           tok_start;
    int32_t           tok_msg;
    int32_t           tok_eom;
    int32_t           tok_eot;
    pthread_mutex_t   stats_mu;
    uint64_t          req_count;
    uint64_t          total_prompt_toks;
    uint64_t          total_cached_toks;
    uint64_t          total_gen_toks;
    double            last_prefill_tps;
    double            last_decode_tps;
} gl_srv_ctx_t;

typedef struct {
    const glimmer_engine_t *eng;
    int32_t                *ids;
    size_t                  len;
    size_t                  cap;
} gl_tok_buf_t;

static void gl_tb_append(gl_tok_buf_t *tb, const char *s, size_t n, int allow_special)
{
    if (!s || n == 0 || tb->len >= tb->cap) return;
    tb->len += glimmer_engine_tokenize(tb->eng, s, n, tb->ids + tb->len, tb->cap - tb->len, allow_special);
}

static void gl_tb_special(gl_tok_buf_t *tb, const char *tag)
{
    gl_tb_append(tb, tag, strlen(tag), 1);
}

static void gl_sbuf_reset(sbuf_t *b)
{
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static size_t gl_atem_tail_prefix_len(const char *s, size_t len)
{
    static const char tag[] = "<atem:";
    size_t max_k = (len < 5) ? len : 5;
    for (size_t k = max_k; k > 0; k--) {
        if (memcmp(s + len - k, tag, k) == 0) return k;
    }
    return 0;
}

static size_t tokenize_glimmer_prompt(const glimmer_engine_t *eng, const chat_req_t *r,
                                      int enable_think, int32_t *out_ids, size_t max_out)
{
    gl_tok_buf_t tb = { eng, out_ids, 0, max_out };
    gl_tb_special(&tb, "<|begin_of_text|>");
    gl_tb_special(&tb, "<|start|>");
    gl_tb_append(&tb, "system", 6, 0);
    gl_tb_special(&tb, "<|message|>");

    int effort_num = 256;
    if (!enable_think || strcmp(r->reasoning_effort, "off") == 0 || strcmp(r->reasoning_effort, "none") == 0) {
        effort_num = 8;
    } else if (strcmp(r->reasoning_effort, "low") == 0) {
        effort_num = 8;
    } else if (strcmp(r->reasoning_effort, "medium") == 0) {
        effort_num = 32;
    } else if (strcmp(r->reasoning_effort, "high") == 0) {
        effort_num = 256;
    } else if (strcmp(r->reasoning_effort, "xhigh") == 0 || strcmp(r->reasoning_effort, "max") == 0) {
        effort_num = 512;
    }

    sbuf_t sys; sb_init(&sys, 1024);
    if (r->top_system && r->top_system[0]) {
        sb_append(&sys, r->top_system);
    }
    for (size_t i = 0; i < r->n_msgs; i++) {
        if (strcmp(r->msgs[i].role, "system") == 0 || strcmp(r->msgs[i].role, "developer") == 0) {
            if (r->msgs[i].content && r->msgs[i].content[0]) {
                if (sys.len > 0) sb_append(&sys, "\n\n");
                sb_append(&sys, r->msgs[i].content);
            }
        }
    }
    if (r->n_tools > 0) {
        if (sys.len > 0) sb_append(&sys, "\n\n");
        sb_append(&sys,
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
            "</atem:invoke>\n</atem:function_calls>\n\n"
            "Here are the functions available in JSONSchema format:\n");
        for (size_t i = 0; i < r->n_tools; i++) {
            sb_append(&sys, r->tools_json[i]);
            sb_append(&sys, "\n");
        }
    }
    char eff_line[384];
    snprintf(eff_line, sizeof(eff_line), "%sReasoning strength: %d.\n\n"
             "Use the appropriate recipient for each message:\n"
             "- \"self\": private reasoning and tool planning.\n"
             "- \"commentary\": user-visible intermediate updates.\n"
             "- \"user\": messages that end the assistant turn.",
             sys.len > 0 ? "\n\n" : "", effort_num);
    sb_append(&sys, eff_line);
    gl_tb_append(&tb, sys.data, sys.len, 0);
    sb_free(&sys);
    gl_tb_special(&tb, "<|eot|>");

    for (size_t i = 0; i < r->n_msgs; i++) {
        const chat_msg_t *m = &r->msgs[i];
        if (strcmp(m->role, "system") == 0 || strcmp(m->role, "developer") == 0) continue;
        if (strcmp(m->role, "user") == 0) {
            gl_tb_special(&tb, "<|start|>");
            gl_tb_append(&tb, "user", 4, 0);
            gl_tb_special(&tb, "<|message|>");
            if (m->content && m->content[0]) {
                gl_tb_append(&tb, m->content, strlen(m->content), 0);
            }
            gl_tb_special(&tb, "<|eot|>");
        } else if (strcmp(m->role, "tool") == 0) {
            const char *tname = (m->tool_call_id && m->tool_call_id[0]) ? m->tool_call_id : "tool";
            for (size_t j = i; j > 0; j--) {
                const chat_msg_t *pm = &r->msgs[j - 1];
                if (strcmp(pm->role, "assistant") == 0 && pm->n_tool_calls > 0 && m->tool_call_id) {
                    for (size_t c = 0; c < pm->n_tool_calls; c++) {
                        if (pm->tool_calls[c].id && strcmp(pm->tool_calls[c].id, m->tool_call_id) == 0 &&
                            pm->tool_calls[c].name) {
                            tname = pm->tool_calls[c].name;
                            break;
                        }
                    }
                    break;
                }
            }
            gl_tb_special(&tb, "<|start|>");
            sbuf_t hdr; sb_init(&hdr, 128);
            sb_append(&hdr, "tool ");
            sb_append(&hdr, tname);
            gl_tb_append(&tb, hdr.data, hdr.len, 0);
            sb_free(&hdr);
            gl_tb_special(&tb, "<|message|>");
            sbuf_t tbdy; sb_init(&tbdy, 256);
            sb_append(&tbdy, "<tool_output name=\"");
            sb_append(&tbdy, tname);
            sb_append(&tbdy, "\">\n");
            if (m->content) sb_append(&tbdy, m->content);
            sb_append(&tbdy, "\n</tool_output>");
            gl_tb_append(&tb, tbdy.data, tbdy.len, 0);
            sb_free(&tbdy);
            gl_tb_special(&tb, "<|eot|>");
        } else if (strcmp(m->role, "assistant") == 0) {
            if (m->reasoning && m->reasoning[0]) {
                gl_tb_special(&tb, "<|start|>");
                gl_tb_append(&tb, "assistant to=self", 17, 0);
                gl_tb_special(&tb, "<|message|>");
                gl_tb_append(&tb, m->reasoning, strlen(m->reasoning), 0);
                gl_tb_special(&tb, "<|eom|>");
            }
            if (m->n_tool_calls > 0) {
                if (m->content && m->content[0]) {
                    gl_tb_special(&tb, "<|start|>");
                    gl_tb_append(&tb, "assistant to=commentary", 23, 0);
                    gl_tb_special(&tb, "<|message|>");
                    gl_tb_append(&tb, m->content, strlen(m->content), 0);
                    gl_tb_special(&tb, "<|eom|>");
                }
                for (size_t c = 0; c < m->n_tool_calls; c++) {
                    const chat_tool_call_t *tc = &m->tool_calls[c];
                    const char *fn = tc->name ? tc->name : "tool";
                    gl_tb_special(&tb, "<|start|>");
                    sbuf_t hdr; sb_init(&hdr, 128);
                    sb_append(&hdr, "assistant to=");
                    sb_append(&hdr, fn);
                    gl_tb_append(&tb, hdr.data, hdr.len, 0);
                    sb_free(&hdr);
                    gl_tb_special(&tb, "<|message|>");
                    sbuf_t atem; sb_init(&atem, 256);
                    sb_append(&atem, "<atem:function_calls>\n<atem:invoke name=\"");
                    sb_append(&atem, fn);
                    sb_append(&atem, "\">\n");
                    if (tc->arguments_json && tc->arguments_json[0]) {
                        const char *p = js_skip_ws(tc->arguments_json);
                        if (p && *p == '{') {
                            p++;
                            while (*p) {
                                p = js_skip_ws(p);
                                if (*p == '}' || !*p) break;
                                sbuf_t ak; sb_init(&ak, 32);
                                p = js_parse_str(p, &ak);
                                if (!p) { sb_free(&ak); break; }
                                p = js_skip_ws(p);
                                if (*p == ':') p++;
                                p = js_skip_ws(p);
                                sb_append(&atem, "<atem:parameter name=\"");
                                sb_append(&atem, ak.data);
                                sb_append(&atem, "\">");
                                if (*p == '"') {
                                    sbuf_t av; sb_init(&av, 64);
                                    p = js_parse_str(p, &av);
                                    if (p) sb_append(&atem, av.data);
                                    sb_free(&av);
                                } else {
                                    const char *ve = js_skip_val(p);
                                    if (!ve) { sb_free(&ak); break; }
                                    sb_append_n(&atem, p, (size_t)(ve - p));
                                    p = ve;
                                }
                                sb_append(&atem, "</atem:parameter>\n");
                                sb_free(&ak);
                                if (!p) break;
                                p = js_skip_ws(p);
                                if (*p == ',') p++;
                            }
                        }
                    }
                    sb_append(&atem, "</atem:invoke>\n</atem:function_calls>");
                    gl_tb_append(&tb, atem.data, atem.len, 0);
                    sb_free(&atem);
                    gl_tb_special(&tb, (c + 1 == m->n_tool_calls) ? "<|eot|>" : "<|eom|>");
                }
            } else if (m->content && m->content[0]) {
                gl_tb_special(&tb, "<|start|>");
                gl_tb_append(&tb, "assistant to=user", 17, 0);
                gl_tb_special(&tb, "<|message|>");
                gl_tb_append(&tb, m->content, strlen(m->content), 0);
                gl_tb_special(&tb, "<|eot|>");
            }
        }
    }

    gl_tb_special(&tb, "<|start|>");
    gl_tb_append(&tb, "assistant", 9, 0);
    return tb.len;
}

typedef enum {
    GL_CH_WAIT_MSG = 0,
    GL_CH_THINK = 1,
    GL_CH_TEXT = 2,
    GL_CH_TOOL = 3
} gl_chan_t;

typedef struct {
    stream_state_t      st;
    const gl_srv_ctx_t *srv;
    gl_chan_t           ch;
    sbuf_t              hdr;
    sbuf_t              atem_buf;
    int                 in_atem;
} gl_stream_t;

static int gl_is_atem_wrapper_only(const char *body, size_t len)
{
    size_t i = 0;
    while (i < len) {
        while (i < len && (body[i] == ' ' || body[i] == '\t' || body[i] == '\r' || body[i] == '\n')) i++;
        if (i >= len) return 1;
        if (len - i >= 21 && memcmp(body + i, "<atem:function_calls>", 21) == 0) { i += 21; continue; }
        if (len - i >= 22 && memcmp(body + i, "</atem:function_calls>", 22) == 0) { i += 22; continue; }
        return 0;
    }
    return 1;
}

static void gl_emit_one_atem_invoke(gl_stream_t *gs, const char *inv, const char *inv_end)
{
    const char *np = strstr(inv, "name=\"");
    const char *gt = strchr(inv, '>');
    if (!np || !gt || np > gt || gt >= inv_end) return;
    np += 6;
    const char *ne = strchr(np, '"');
    if (!ne || ne > gt) return;
    sbuf_t fname; sb_init(&fname, 64);
    sb_append_n(&fname, np, (size_t)(ne - np));
    sbuf_t args; sb_init(&args, 256);
    sb_append(&args, "{");

    int n_params = 0;
    const char *cur = gt + 1;
    while (cur < inv_end) {
        const char *pt = strstr(cur, "<atem:parameter");
        if (!pt || pt >= inv_end) break;
        const char *pk = strstr(pt, "name=\"");
        const char *pgt = strchr(pt, '>');
        if (!pk || !pgt || pk > pgt || pgt >= inv_end) break;
        pk += 6;
        const char *pke = strchr(pk, '"');
        if (!pke || pke > pgt) break;
        sbuf_t pkey; sb_init(&pkey, 32);
        sb_append_n(&pkey, pk, (size_t)(pke - pk));

        const char *vs = pgt + 1;
        const char *ve = strstr(vs, "</atem:parameter>");
        if (!ve || ve > inv_end) ve = inv_end;
        if (n_params > 0) sb_append(&args, ",");
        sb_append_json_str(&args, pkey.data, pkey.len);
        sb_append(&args, ":");
        size_t vlen = (size_t)(ve - vs);
        int schema_ns = chat_req_lookup_param_non_string(gs->st.req, fname.data, pkey.data);
        if ((schema_ns == 1 || (schema_ns < 0 && vlen > 0 &&
             (vs[0] == '{' || vs[0] == '[' || (vlen == 4 && memcmp(vs, "true", 4) == 0) ||
              (vlen == 5 && memcmp(vs, "false", 5) == 0) || (vlen == 4 && memcmp(vs, "null", 4) == 0)))) &&
            is_valid_json_value(vs, vlen)) {
            sb_append_n(&args, vs, vlen);
        } else {
            sb_append_json_str(&args, vs, vlen);
        }
        sb_free(&pkey);
        n_params++;
        cur = (ve < inv_end) ? (ve + 17) : inv_end;
    }
    sb_append(&args, "}");

    int idx = gs->st.n_tool_calls++;
    char call_id[64];
    snprintf(call_id, sizeof(call_id), "call_%lx_%d",
             (unsigned long)gs->st.created ^ (unsigned long)(uintptr_t)&gs->st, idx);
    if (gs->st.acc_tool_calls_json.len > 0) sb_append(&gs->st.acc_tool_calls_json, ",");
    if (!gs->st.is_anthropic) {
        sb_append(&gs->st.acc_tool_calls_json, "{\"id\":");
        sb_append_json_str(&gs->st.acc_tool_calls_json, call_id, strlen(call_id));
        sb_append(&gs->st.acc_tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
        sb_append_json_str(&gs->st.acc_tool_calls_json, fname.data, fname.len);
        sb_append(&gs->st.acc_tool_calls_json, ",\"arguments\":");
        sb_append_json_str(&gs->st.acc_tool_calls_json, args.data, args.len);
        sb_append(&gs->st.acc_tool_calls_json, "}}");
    } else {
        sb_append(&gs->st.acc_tool_calls_json, "{\"type\":\"tool_use\",\"id\":");
        sb_append_json_str(&gs->st.acc_tool_calls_json, call_id, strlen(call_id));
        sb_append(&gs->st.acc_tool_calls_json, ",\"name\":");
        sb_append_json_str(&gs->st.acc_tool_calls_json, fname.data, fname.len);
        sb_append(&gs->st.acc_tool_calls_json, ",\"input\":");
        sb_append_n(&gs->st.acc_tool_calls_json, args.data, args.len);
        sb_append(&gs->st.acc_tool_calls_json, "}");
    }
    if (gs->st.stream) {
        sbuf_t ev; sb_init(&ev, fname.len + args.len + 384);
        if (!gs->st.is_anthropic) {
            char pfx[160];
            snprintf(pfx, sizeof(pfx),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                gs->st.req_id, gs->st.created);
            sb_append(&ev, pfx);
            sb_append_json_str(&ev, gs->st.model, strlen(gs->st.model));
            char mid[160];
            snprintf(mid, sizeof(mid),
                ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\","
                "\"type\":\"function\",\"function\":{\"name\":",
                idx, call_id);
            sb_append(&ev, mid);
            sb_append_json_str(&ev, fname.data, fname.len);
            sb_append(&ev, ",\"arguments\":");
            sb_append_json_str(&ev, args.data, args.len);
            sb_append(&ev, "}}]},\"finish_reason\":null}]}\n\n");
        } else {
            if (gs->st.anth_block_open) {
                char sev[128];
                snprintf(sev, sizeof(sev),
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    gs->st.anth_block_idx);
                sb_append(&ev, sev);
                gs->st.anth_block_idx++;
                gs->st.anth_block_open = 0;
            }
            char sev[256];
            snprintf(sev, sizeof(sev),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                "\"content_block\":{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":",
                gs->st.anth_block_idx, call_id);
            sb_append(&ev, sev);
            sb_append_json_str(&ev, fname.data, fname.len);
            sb_append(&ev, ",\"input\":{}}}\n\n");
            char dev[160];
            snprintf(dev, sizeof(dev),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,"
                "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                gs->st.anth_block_idx);
            sb_append(&ev, dev);
            sb_append_json_str(&ev, args.data, args.len);
            sb_append(&ev, "}}\n\n");
            char eev[128];
            snprintf(eev, sizeof(eev),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                gs->st.anth_block_idx);
            sb_append(&ev, eev);
            gs->st.anth_block_idx++;
        }
        if (send_all(gs->st.fd, ev.data, ev.len) != 0) gs->st.write_err = 1;
        sb_free(&ev);
    }
    sb_free(&fname);
    sb_free(&args);
}

static void gl_emit_atem_block(gl_stream_t *gs, const char *body, size_t len)
{
    if (gl_is_atem_wrapper_only(body, len)) return;
    const char *end = body + len;
    const char *cur = body;
    int emitted = 0;
    while (cur < end) {
        const char *inv = strstr(cur, "<atem:invoke");
        if (!inv || inv >= end) break;
        const char *inv_close = strstr(inv, "</atem:invoke>");
        const char *inv_end = (inv_close && inv_close < end) ? inv_close : end;
        gl_emit_one_atem_invoke(gs, inv, inv_end);
        emitted++;
        cur = (inv_close && inv_close < end) ? (inv_close + 14) : end;
    }
    if (emitted == 0) {
        emit_chunk(&gs->st, 0, body, len);
    }
}

static int gl_stream_token_cb(int32_t token_id, const char *piece, size_t piece_len,
                              int n_gen, double elapsed_sec, void *user_ctx)
{
    gl_stream_t *gs = (gl_stream_t *)user_ctx;
    gs->st.cur_n_gen = n_gen;
    gs->st.cur_elapsed = elapsed_sec;

    if ((n_gen & 15) == 0 && socket_peer_closed(gs->st.fd)) {
        gs->st.write_err = 1;
        return 1;
    }

    if (token_id == gs->srv->tok_start || token_id == gs->srv->tok_eom || token_id == gs->srv->tok_eot) {
        if (gs->atem_buf.len > 0) {
            if (gs->in_atem || gs->ch == GL_CH_TOOL) {
                gl_emit_atem_block(gs, gs->atem_buf.data, gs->atem_buf.len);
            } else {
                emit_chunk(&gs->st, 0, gs->atem_buf.data, gs->atem_buf.len);
            }
            gl_sbuf_reset(&gs->atem_buf);
            gs->in_atem = 0;
        }
        gl_sbuf_reset(&gs->hdr);
        gs->ch = GL_CH_WAIT_MSG;
        return gs->st.write_err ? 1 : 0;
    }

    if (token_id == gs->srv->tok_msg) {
        if (gs->hdr.len > 0 && strstr(gs->hdr.data, "to=self") != NULL) {
            gs->ch = GL_CH_THINK;
        } else if (gs->hdr.len == 0 ||
                   strstr(gs->hdr.data, "to=") == NULL ||
                   strstr(gs->hdr.data, "to=user") != NULL ||
                   strstr(gs->hdr.data, "to=commentary") != NULL) {
            gs->ch = GL_CH_TEXT;
        } else {
            gs->ch = GL_CH_TOOL;
        }
        gl_sbuf_reset(&gs->hdr);
        return 0;
    }

    if (gs->ch == GL_CH_WAIT_MSG) {
        sb_append_n(&gs->hdr, piece, piece_len);
        if (gs->hdr.len > 64 && strstr(gs->hdr.data, "to=") == NULL) {
            emit_chunk(&gs->st, 0, gs->hdr.data, gs->hdr.len);
            gl_sbuf_reset(&gs->hdr);
            gs->ch = GL_CH_TEXT;
        }
        return gs->st.write_err ? 1 : 0;
    }

    if (gs->ch == GL_CH_THINK) {
        return emit_chunk(&gs->st, 1, piece, piece_len);
    }

    if (gs->ch == GL_CH_TOOL || gs->in_atem) {
        if (piece_len > 0) sb_append_n(&gs->atem_buf, piece, piece_len);
        gs->in_atem = 1;
        if (gs->atem_buf.len > 0 && gs->atem_buf.data) {
            const char *close_fc = strstr(gs->atem_buf.data, "</atem:function_calls>");
            if (close_fc != NULL) {
                size_t blk_len = (size_t)(close_fc + 22 - gs->atem_buf.data);
                size_t rem_len = gs->atem_buf.len - blk_len;
                gl_emit_atem_block(gs, gs->atem_buf.data, blk_len);
                if (rem_len > 0) {
                    memmove(gs->atem_buf.data, gs->atem_buf.data + blk_len, rem_len);
                    gs->atem_buf.len = rem_len;
                    gs->atem_buf.data[rem_len] = '\0';
                    if (gs->ch != GL_CH_TOOL && strstr(gs->atem_buf.data, "<atem:") == NULL) {
                        size_t keep = gl_atem_tail_prefix_len(gs->atem_buf.data, gs->atem_buf.len);
                        if (gs->atem_buf.len > keep) {
                            emit_chunk(&gs->st, 0, gs->atem_buf.data, gs->atem_buf.len - keep);
                        }
                        if (keep > 0) {
                            memmove(gs->atem_buf.data, gs->atem_buf.data + gs->atem_buf.len - keep, keep);
                            gs->atem_buf.len = keep;
                            gs->atem_buf.data[keep] = '\0';
                        } else {
                            gl_sbuf_reset(&gs->atem_buf);
                        }
                        gs->in_atem = 0;
                    }
                } else {
                    gl_sbuf_reset(&gs->atem_buf);
                    if (gs->ch != GL_CH_TOOL) gs->in_atem = 0;
                }
            } else {
                const char *close_inv = strstr(gs->atem_buf.data, "</atem:invoke>");
                if (close_inv != NULL && strstr(gs->atem_buf.data, "<atem:function_calls>") == NULL) {
                    size_t blk_len = (size_t)(close_inv + 14 - gs->atem_buf.data);
                    size_t rem_len = gs->atem_buf.len - blk_len;
                    gl_emit_atem_block(gs, gs->atem_buf.data, blk_len);
                    if (rem_len > 0) {
                        memmove(gs->atem_buf.data, gs->atem_buf.data + blk_len, rem_len);
                        gs->atem_buf.len = rem_len;
                        gs->atem_buf.data[rem_len] = '\0';
                    } else {
                        gl_sbuf_reset(&gs->atem_buf);
                    }
                    if (gs->ch != GL_CH_TOOL) gs->in_atem = 0;
                }
            }
        }
        return gs->st.write_err ? 1 : 0;
    }

    if (gs->atem_buf.len > 0 || memchr(piece, '<', piece_len) != NULL) {
        if (piece_len > 0) sb_append_n(&gs->atem_buf, piece, piece_len);
        const char *hit = gs->atem_buf.data ? strstr(gs->atem_buf.data, "<atem:") : NULL;
        if (hit != NULL) {
            size_t pre = (size_t)(hit - gs->atem_buf.data);
            if (pre > 0) emit_chunk(&gs->st, 0, gs->atem_buf.data, pre);
            size_t rem = gs->atem_buf.len - pre;
            memmove(gs->atem_buf.data, hit, rem);
            gs->atem_buf.len = rem;
            gs->atem_buf.data[rem] = '\0';
            gs->in_atem = 1;
            const char *close_fc = strstr(gs->atem_buf.data, "</atem:function_calls>");
            if (close_fc != NULL) {
                size_t blk_len = (size_t)(close_fc + 22 - gs->atem_buf.data);
                size_t tail_len = gs->atem_buf.len - blk_len;
                gl_emit_atem_block(gs, gs->atem_buf.data, blk_len);
                if (tail_len > 0) emit_chunk(&gs->st, 0, gs->atem_buf.data + blk_len, tail_len);
                gl_sbuf_reset(&gs->atem_buf);
                gs->in_atem = 0;
            }
            return gs->st.write_err ? 1 : 0;
        }
        size_t keep = gl_atem_tail_prefix_len(gs->atem_buf.data, gs->atem_buf.len);
        int rc = 0;
        if (gs->atem_buf.len > keep) {
            rc = emit_chunk(&gs->st, 0, gs->atem_buf.data, gs->atem_buf.len - keep);
        }
        if (keep > 0) {
            memmove(gs->atem_buf.data, gs->atem_buf.data + gs->atem_buf.len - keep, keep);
            gs->atem_buf.len = keep;
            gs->atem_buf.data[keep] = '\0';
        } else {
            gl_sbuf_reset(&gs->atem_buf);
        }
        return rc;
    }
    return emit_chunk(&gs->st, 0, piece, piece_len);
}

static void gl_handle_generation(gl_srv_ctx_t *srv, int fd, const char *body, int is_anthropic)
{
    chat_req_t req;
    if (parse_chat_req(body, &req) != 0) {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON request body\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }
    if (!req.model[0] || strcmp(req.model, "qwen4-35b-a3b") == 0) {
        snprintf(req.model, sizeof(req.model), "muse-glimmer-1.5");
    }

    int enable_think = (req.enable_thinking < 0) ? 1 : req.enable_thinking;
    glimmer_gen_params_t gp = {0};
    gp.temperature = req.has_temp ? req.temperature : 0.0f;
    gp.top_p       = req.has_top_p ? req.top_p : 0.95f;
    gp.top_k       = req.has_top_k ? req.top_k : 40;
    gp.max_tokens  = req.has_max_tokens ? req.max_tokens : 4096;
    gp.seed        = req.seed;

    uint32_t max_ctx = glimmer_engine_max_ctx(srv->eng);
    int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
    if (!prompt_ids) {
        const char *err = "{\"error\":{\"message\":\"Out of memory\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }
    size_t n_prompt = tokenize_glimmer_prompt(srv->eng, &req, enable_think, prompt_ids, max_ctx);
    if (n_prompt == 0 || n_prompt + 4 >= max_ctx) {
        free(prompt_ids);
        const char *err = "{\"error\":{\"message\":\"Prompt exceeds context window or is empty\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }

    gl_stream_t gs_ctx;
    memset(&gs_ctx, 0, sizeof(gs_ctx));
    gs_ctx.srv = srv;
    gs_ctx.ch = GL_CH_WAIT_MSG;
    sb_init(&gs_ctx.hdr, 128);
    sb_init(&gs_ctx.atem_buf, 512);

    stream_state_t *st = &gs_ctx.st;
    st->fd = fd;
    st->is_anthropic = is_anthropic;
    st->stream = req.stream;
    st->req = &req;
    st->created = (long)time(NULL);
    snprintf(st->req_id, sizeof(st->req_id), "chatcmpl-%lx",
             (unsigned long)st->created ^ (unsigned long)(uintptr_t)st);
    snprintf(st->model, sizeof(st->model), "%s", req.model);
    sb_init(&st->acc_think, 512);
    sb_init(&st->acc_content, 2048);
    sb_init(&st->tc_body, 128);
    sb_init(&st->acc_tool_calls_json, 256);

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (send_all(fd, sse_hdr, strlen(sse_hdr)) != 0) st->write_err = 1;
        if (!st->write_err && is_anthropic) {
            sbuf_t ms; sb_init(&ms, 384);
            char pfx[192];
            snprintf(pfx, sizeof(pfx),
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"%s\","
                "\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":",
                st->req_id);
            sb_append(&ms, pfx);
            sb_append_json_str(&ms, st->model, strlen(st->model));
            char sfx[96];
            snprintf(sfx, sizeof(sfx),
                ",\"usage\":{\"input_tokens\":%zu,\"output_tokens\":0}}}\n\n", n_prompt);
            sb_append(&ms, sfx);
            if (send_all(fd, ms.data, ms.len) != 0) st->write_err = 1;
            sb_free(&ms);
        }
    }

    glimmer_gen_stats_t gs = {0};
    int rc = st->write_err
        ? -1
        : glimmer_engine_generate(srv->eng, prompt_ids, n_prompt, &gp, gl_stream_token_cb, &gs_ctx, &gs);
    free(prompt_ids);

    if (rc == 0 && !st->write_err) {
        if (gs_ctx.hdr.len > 0) emit_chunk(st, 0, gs_ctx.hdr.data, gs_ctx.hdr.len);
        if (gs_ctx.atem_buf.len > 0) {
            if (gs_ctx.in_atem || gs_ctx.ch == GL_CH_TOOL) {
                gl_emit_atem_block(&gs_ctx, gs_ctx.atem_buf.data, gs_ctx.atem_buf.len);
            } else {
                emit_chunk(st, 0, gs_ctx.atem_buf.data, gs_ctx.atem_buf.len);
            }
        }
    }

    if (rc == 0) {
        pthread_mutex_lock(&srv->stats_mu);
        srv->req_count++;
        srv->total_prompt_toks += gs.prompt_tokens;
        srv->total_cached_toks += gs.cached_tokens;
        srv->total_gen_toks += (uint64_t)gs.gen_tokens;
        srv->last_prefill_tps = gs.prefill_tps;
        srv->last_decode_tps = gs.decode_tps;
        pthread_mutex_unlock(&srv->stats_mu);
    }

    const char *fin = (st->n_tool_calls > 0 && gs.stop_reason == 1)
        ? (is_anthropic ? "tool_use" : "tool_calls")
        : (gs.stop_reason == 1 ? (is_anthropic ? "end_turn" : "stop")
                               : (is_anthropic ? "max_tokens" : "length"));

    if (rc != 0 && !req.stream) {
        const char *err = "{\"error\":{\"message\":\"Inference engine error\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
    } else if (rc != 0 && req.stream && !st->write_err) {
        const char *ev = is_anthropic
            ? "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"Inference engine error\"}}\n\n"
            : "data: {\"error\":{\"message\":\"Inference engine error\"}}\n\ndata: [DONE]\n\n";
        send_all(fd, ev, strlen(ev));
    } else if (req.stream && !st->write_err) {
        if (!is_anthropic) {
            sbuf_t tl; sb_init(&tl, 768);
            char pfx[160];
            snprintf(pfx, sizeof(pfx),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                st->req_id, st->created);
            sb_append(&tl, pfx);
            sb_append_json_str(&tl, st->model, strlen(st->model));
            char sfx[512];
            snprintf(sfx, sizeof(sfx),
                ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}\n\n"
                "data: [DONE]\n\n",
                fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.cached_tokens, gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            sb_append(&tl, sfx);
            send_all(fd, tl.data, tl.len);
            sb_free(&tl);
        } else {
            char tail[512];
            sbuf_t at; sb_init(&at, 512);
            if (st->anth_block_open) {
                snprintf(tail, sizeof(tail),
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    st->anth_block_idx);
                sb_append(&at, tail);
            }
            snprintf(tail, sizeof(tail),
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\"},"
                "\"usage\":{\"output_tokens\":%d}}\n\n"
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                fin, gs.gen_tokens);
            sb_append(&at, tail);
            send_all(fd, at.data, at.len);
            sb_free(&at);
        }
    } else if (!req.stream) {
        sbuf_t resp; sb_init(&resp, st->acc_content.len + st->acc_think.len + st->acc_tool_calls_json.len + 768);
        if (!is_anthropic) {
            char pfx[160];
            snprintf(pfx, sizeof(pfx),
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":",
                st->req_id, st->created);
            sb_append(&resp, pfx);
            sb_append_json_str(&resp, st->model, strlen(st->model));
            sb_append(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            if (st->acc_content.len > 0 || st->n_tool_calls == 0) {
                sb_append_json_str(&resp, st->acc_content.data, st->acc_content.len);
            } else {
                sb_append(&resp, "null");
            }
            if (st->acc_think.len > 0) {
                sb_append(&resp, ",\"reasoning_content\":");
                sb_append_json_str(&resp, st->acc_think.data, st->acc_think.len);
            }
            if (st->n_tool_calls > 0) {
                sb_append(&resp, ",\"tool_calls\":[");
                sb_append_n(&resp, st->acc_tool_calls_json.data, st->acc_tool_calls_json.len);
                sb_append(&resp, "]");
            }
            char t[448];
            snprintf(t, sizeof(t),
                "},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}",
                fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.cached_tokens, gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            sb_append(&resp, t);
        } else {
            char pfx[160];
            snprintf(pfx, sizeof(pfx),
                "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
                st->req_id);
            sb_append(&resp, pfx);
            sb_append_json_str(&resp, st->model, strlen(st->model));
            sb_append(&resp, ",\"content\":[");
            int need_comma = 0;
            if (st->acc_think.len > 0) {
                sb_append(&resp, "{\"type\":\"thinking\",\"thinking\":");
                sb_append_json_str(&resp, st->acc_think.data, st->acc_think.len);
                sb_append(&resp, "}");
                need_comma = 1;
            }
            if (st->acc_content.len > 0 || st->n_tool_calls == 0) {
                if (need_comma) sb_append(&resp, ",");
                sb_append(&resp, "{\"type\":\"text\",\"text\":");
                sb_append_json_str(&resp, st->acc_content.data, st->acc_content.len);
                sb_append(&resp, "}");
                need_comma = 1;
            }
            if (st->n_tool_calls > 0) {
                if (need_comma) sb_append(&resp, ",");
                sb_append_n(&resp, st->acc_tool_calls_json.data, st->acc_tool_calls_json.len);
            }
            char t[256];
            snprintf(t, sizeof(t),
                "],\"stop_reason\":\"%s\",\"usage\":{\"input_tokens\":%zu,\"output_tokens\":%d}}",
                fin, gs.prompt_tokens, gs.gen_tokens);
            sb_append(&resp, t);
        }
        send_http_resp(fd, 200, "OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
    }

    sb_free(&gs_ctx.hdr);
    sb_free(&gs_ctx.atem_buf);
    sb_free(&st->acc_think);
    sb_free(&st->acc_content);
    sb_free(&st->tc_body);
    sb_free(&st->acc_tool_calls_json);
    chat_req_free(&req);
}

typedef struct {
    int    fd;
    int    stream;
    int    write_err;
    char   req_id[64];
    char   model[64];
    long   created;
    sbuf_t acc;
} gl_comp_state_t;

static int gl_comp_token_cb(int32_t token_id, const char *piece, size_t piece_len,
                            int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)token_id;
    (void)elapsed_sec;
    gl_comp_state_t *cs = (gl_comp_state_t *)user_ctx;
    if (cs->write_err) return 1;
    if ((n_gen & 15) == 0 && socket_peer_closed(cs->fd)) {
        cs->write_err = 1;
        return 1;
    }
    if (!cs->stream) {
        if (piece_len > 0) sb_append_n(&cs->acc, piece, piece_len);
        return 0;
    }
    sbuf_t ev;
    sb_init(&ev, piece_len + 192);
    char pfx[160];
    snprintf(pfx, sizeof(pfx),
        "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
        cs->req_id, cs->created);
    sb_append(&ev, pfx);
    sb_append_json_str(&ev, cs->model, strlen(cs->model));
    sb_append(&ev, ",\"choices\":[{\"text\":");
    sb_append_json_str(&ev, piece, piece_len);
    sb_append(&ev, ",\"index\":0,\"finish_reason\":null}]}\n\n");
    if (send_all(cs->fd, ev.data, ev.len) != 0) cs->write_err = 1;
    sb_free(&ev);
    return cs->write_err ? 1 : 0;
}

static void gl_handle_completion(gl_srv_ctx_t *srv, int fd, const char *body)
{
    const char *p = js_skip_ws(body);
    if (!p || *p != '{') {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON request body\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        return;
    }
    p++;
    sbuf_t prompt_sb;
    sb_init(&prompt_sb, 512);
    char model[64] = "muse-glimmer-1.5";
    glimmer_gen_params_t gp = {0};
    gp.temperature = 0.0f;
    gp.top_p = 1.0f;
    gp.top_k = 0;
    gp.max_tokens = 256;
    gp.seed = 0;
    int stream = 0;
    int has_prompt = 0;

    while (*p) {
        p = js_skip_ws(p);
        if (*p == '}') break;
        if (*p != '\"') { sb_free(&prompt_sb); goto bad_req; }
        sbuf_t key;
        sb_init(&key, 32);
        p = js_parse_str(p, &key);
        if (!p) { sb_free(&key); sb_free(&prompt_sb); goto bad_req; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&key); sb_free(&prompt_sb); goto bad_req; }
        p = js_skip_ws(p + 1);
        if (strcmp(key.data, "prompt") == 0 && *p == '\"') {
            p = js_parse_str(p, &prompt_sb);
            has_prompt = 1;
        } else if (strcmp(key.data, "model") == 0 && *p == '\"') {
            sbuf_t ms; sb_init(&ms, 64);
            p = js_parse_str(p, &ms);
            if (ms.len > 0) snprintf(model, sizeof(model), "%s", ms.data);
            sb_free(&ms);
        } else if (strcmp(key.data, "max_tokens") == 0) {
            int mt = atoi(p);
            if (mt > 0) gp.max_tokens = mt;
            p = js_skip_val(p);
        } else if (strcmp(key.data, "temperature") == 0) {
            gp.temperature = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "top_p") == 0) {
            gp.top_p = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "top_k") == 0) {
            gp.top_k = atoi(p);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "seed") == 0) {
            gp.seed = (uint64_t)strtoull(p, NULL, 10);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "stream") == 0) {
            stream = (strncmp(p, "true", 4) == 0);
            p = js_skip_val(p);
        } else {
            p = js_skip_val(p);
        }
        sb_free(&key);
        if (!p) { sb_free(&prompt_sb); goto bad_req; }
        p = js_skip_ws(p);
        if (*p == ',') p++;
    }

    if (!has_prompt || prompt_sb.len == 0) {
        sb_free(&prompt_sb);
        goto bad_req;
    }

    uint32_t max_ctx = glimmer_engine_max_ctx(srv->eng);
    int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
    if (!prompt_ids) {
        sb_free(&prompt_sb);
        const char *err = "{\"error\":{\"message\":\"Out of memory\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
        return;
    }
    size_t n_prompt = glimmer_engine_tokenize(srv->eng, prompt_sb.data, prompt_sb.len, prompt_ids, max_ctx, 1);
    sb_free(&prompt_sb);
    if (n_prompt == 0 || n_prompt + 4 >= max_ctx) {
        free(prompt_ids);
        const char *err = "{\"error\":{\"message\":\"Prompt exceeds context window or is empty\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        return;
    }

    gl_comp_state_t cs;
    memset(&cs, 0, sizeof(cs));
    cs.fd = fd;
    cs.stream = stream;
    cs.created = (long)time(NULL);
    snprintf(cs.req_id, sizeof(cs.req_id), "cmpl-%lx",
             (unsigned long)cs.created ^ (unsigned long)(uintptr_t)&cs);
    snprintf(cs.model, sizeof(cs.model), "%s", model);
    sb_init(&cs.acc, 1024);

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (send_all(fd, sse_hdr, strlen(sse_hdr)) != 0) cs.write_err = 1;
    }

    glimmer_gen_stats_t gs = {0};
    int rc = cs.write_err
        ? -1
        : glimmer_engine_generate(srv->eng, prompt_ids, n_prompt, &gp, gl_comp_token_cb, &cs, &gs);
    free(prompt_ids);

    if (rc == 0) {
        pthread_mutex_lock(&srv->stats_mu);
        srv->req_count++;
        srv->total_prompt_toks += gs.prompt_tokens;
        srv->total_cached_toks += gs.cached_tokens;
        srv->total_gen_toks += (uint64_t)gs.gen_tokens;
        srv->last_prefill_tps = gs.prefill_tps;
        srv->last_decode_tps = gs.decode_tps;
        pthread_mutex_unlock(&srv->stats_mu);
    }

    const char *fin = (gs.stop_reason == 1) ? "stop" : "length";
    if (rc != 0 && !stream) {
        const char *err = "{\"error\":{\"message\":\"Inference engine error\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
    } else if (rc != 0 && stream && !cs.write_err) {
        const char *ev = "data: {\"error\":{\"message\":\"Inference engine error\"}}\n\ndata: [DONE]\n\n";
        send_all(fd, ev, strlen(ev));
    } else if (stream && !cs.write_err) {
        sbuf_t tl; sb_init(&tl, 512);
        char pfx[160];
        snprintf(pfx, sizeof(pfx),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
            cs.req_id, cs.created);
        sb_append(&tl, pfx);
        sb_append_json_str(&tl, cs.model, strlen(cs.model));
        char sfx[384];
        snprintf(sfx, sizeof(sfx),
            ",\"choices\":[{\"text\":\"\",\"index\":0,\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu},"
            "\"mlx_asm_stats\":{\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}\n\n"
            "data: [DONE]\n\n",
            fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
            gs.prefill_tps, gs.decode_tps, gs.accept_rate);
        sb_append(&tl, sfx);
        send_all(fd, tl.data, tl.len);
        sb_free(&tl);
    } else if (!stream) {
        sbuf_t resp; sb_init(&resp, cs.acc.len + 512);
        char pfx[160];
        snprintf(pfx, sizeof(pfx),
            "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
            cs.req_id, cs.created);
        sb_append(&resp, pfx);
        sb_append_json_str(&resp, cs.model, strlen(cs.model));
        sb_append(&resp, ",\"choices\":[{\"text\":");
        sb_append_json_str(&resp, cs.acc.data, cs.acc.len);
        char sfx[384];
        snprintf(sfx, sizeof(sfx),
            ",\"index\":0,\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu},"
            "\"mlx_asm_stats\":{\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}",
            fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
            gs.prefill_tps, gs.decode_tps, gs.accept_rate);
        sb_append(&resp, sfx);
        send_http_resp(fd, 200, "OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
    }
    sb_free(&cs.acc);
    return;

bad_req:
    {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON request body\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
    }
}

typedef struct {
    gl_srv_ctx_t *srv;
    int           fd;
} gl_conn_arg_t;

static void *gl_conn_thread(void *arg)
{
    gl_conn_arg_t *ca = (gl_conn_arg_t *)arg;
    gl_srv_ctx_t *srv = ca->srv;
    int fd = ca->fd;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval rtv = { 30, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close(fd); return NULL; }

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 4096 >= cap) {
            if (cap >= 1024 * 1024) break;
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) break;
            buf = nb;
        }
        ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        len += (size_t)n;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }
    if (!hdr_end) { free(buf); close(fd); return NULL; }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4;
    size_t content_len = 0;
    const char *cl = buf;
    while (cl < hdr_end) {
        if (strncasecmp(cl, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(cl + 15, NULL, 10);
            break;
        }
        const char *nl = strchr(cl, '\n');
        if (!nl) break;
        cl = nl + 1;
    }
    if (content_len > 16 * 1024 * 1024) {
        const char *e = "{\"error\":\"Payload too large\"}";
        send_http_resp(fd, 413, "Payload Too Large", "application/json", e, strlen(e));
        free(buf); close(fd); return NULL;
    }
    if (strstr(buf, "100-continue") && strstr(buf, "100-continue") < hdr_end) {
        const char *c100 = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(fd, c100, strlen(c100));
    }
    size_t total_need = hdr_len + content_len;
    if (total_need + 1 > cap) {
        char *nb = realloc(buf, total_need + 1);
        if (!nb) { free(buf); close(fd); return NULL; }
        buf = nb; cap = total_need + 1;
    }
    while (len < total_need) {
        ssize_t n = recv(fd, buf + len, total_need - len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        len += (size_t)n;
    }
    if (len < total_need) {
        const char *e = "{\"error\":\"Truncated request body\"}";
        send_http_resp(fd, 400, "Bad Request", "application/json", e, strlen(e));
        free(buf); close(fd); return NULL;
    }
    buf[total_need] = '\0';

    char method[16] = {0}, path[256] = {0};
    sscanf(buf, "%15s %255s", method, path);
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_resp(fd, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        sbuf_t html; sb_init(&html, 20000);
        for (size_t i = 0; i < MLXASM_WEB_UI_NUM_PARTS; i++) sb_append(&html, MLXASM_WEB_UI_PARTS[i]);
        send_http_resp(fd, 200, "OK", "text/html; charset=utf-8", html.data, html.len);
        sb_free(&html);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char out[512];
        snprintf(out, sizeof(out),
            "{\"status\":\"ok\",\"engine\":\"mlx-asm\",\"model\":\"muse-glimmer-1.5\","
            "\"quant\":\"%s\",\"draft\":\"%s\",\"n_draft\":%d,\"tools\":true,"
            "\"max_ctx\":%u,\"device\":\"%s\"}",
            glimmer_engine_quant_name(srv->eng),
            glimmer_engine_has_draft(srv->eng) ? "DFlash2-fractional_q4" : "ngram-sam",
            glimmer_engine_n_draft(srv->eng),
            glimmer_engine_max_ctx(srv->eng),
            glimmer_engine_device_name(srv->eng));
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char out[512];
        snprintf(out, sizeof(out),
            "{\"object\":\"list\",\"data\":[{\"id\":\"muse-glimmer-1.5\",\"object\":\"model\","
            "\"owned_by\":\"mlx-asm\",\"meta\":{\"n_ctx\":%u,\"quant\":\"%s\",\"draft\":\"%s\"}}]}",
            glimmer_engine_max_ctx(srv->eng),
            glimmer_engine_quant_name(srv->eng),
            glimmer_engine_has_draft(srv->eng) ? "DFlash2" : "ngram-sam");
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        char out[512];
        pthread_mutex_lock(&srv->stats_mu);
        snprintf(out, sizeof(out),
            "mlxasm_requests_total %llu\n"
            "mlxasm_prompt_tokens_total %llu\n"
            "mlxasm_cached_tokens_total %llu\n"
            "mlxasm_generated_tokens_total %llu\n"
            "mlxasm_last_prefill_tps %.2f\n"
            "mlxasm_last_decode_tps %.2f\n",
            (unsigned long long)srv->req_count,
            (unsigned long long)srv->total_prompt_toks,
            (unsigned long long)srv->total_cached_toks,
            (unsigned long long)srv->total_gen_toks,
            srv->last_prefill_tps, srv->last_decode_tps);
        pthread_mutex_unlock(&srv->stats_mu);
        send_http_resp(fd, 200, "OK", "text/plain; charset=utf-8", out, strlen(out));
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        gl_handle_generation(srv, fd, buf + hdr_len, 0);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/completions") == 0 || strcmp(path, "/completions") == 0)) {
        gl_handle_completion(srv, fd, buf + hdr_len);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/messages") == 0) {
        gl_handle_generation(srv, fd, buf + hdr_len, 1);
    } else {
        const char *nf = "{\"error\":\"Not Found\"}";
        send_http_resp(fd, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    free(buf);
    close(fd);
    return NULL;
}

int mlxasm_serve_glimmer(const char *model_dir, const char *shader_path, const char *draft_dir,
                         const char *host, int port, uint32_t max_ctx, int n_draft)
{
    signal(SIGPIPE, SIG_IGN);
    glimmer_engine_t *eng = glimmer_engine_create(model_dir, shader_path, draft_dir, max_ctx, n_draft);
    if (!eng) {
        fprintf(stderr, "mlx-asm serve: failed to initialize Muse-Glimmer engine\n");
        return -1;
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); glimmer_engine_destroy(eng); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (!host || !host[0] || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host, &addr.sin_addr);
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd); glimmer_engine_destroy(eng); return -1;
    }
    if (listen(sfd, 128) != 0) {
        perror("listen");
        close(sfd); glimmer_engine_destroy(eng); return -1;
    }

    gl_srv_ctx_t srv;
    memset(&srv, 0, sizeof(srv));
    srv.eng = eng;
    srv.tok_start = glimmer_engine_find_token(eng, "<|start|>", 9);
    srv.tok_msg   = glimmer_engine_find_token(eng, "<|message|>", 11);
    srv.tok_eom   = glimmer_engine_find_token(eng, "<|eom|>", 7);
    srv.tok_eot   = glimmer_engine_find_token(eng, "<|eot|>", 7);
    pthread_mutex_init(&srv.stats_mu, NULL);

    fprintf(stderr,
            "========================================================================\n"
            "  mlx-asm Muse-Glimmer-1.5 Server READY (Pure C11 + Metal%s)\n"
            "  Web Studio & Chat UI : http://%s:%d/\n"
            "  OpenAI API           : http://%s:%d/v1/chat/completions\n"
            "  Anthropic API        : http://%s:%d/v1/messages\n"
            "  Context Window       : %u tokens\n"
            "  GPU Device           : %s\n"
            "========================================================================\n",
            glimmer_engine_has_draft(eng) ? " + DFlash2" : "",
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            glimmer_engine_max_ctx(eng), glimmer_engine_device_name(eng));

    while (1) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        gl_conn_arg_t *ca = malloc(sizeof(gl_conn_arg_t));
        if (!ca) { close(cfd); continue; }
        ca->srv = &srv;
        ca->fd = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, gl_conn_thread, ca) == 0) {
            pthread_detach(th);
        } else {
            free(ca);
            close(cfd);
        }
    }

    close(sfd);
    pthread_mutex_destroy(&srv.stats_mu);
    glimmer_engine_destroy(eng);
    return 0;
}

#endif /* AI_HAS_METAL */
