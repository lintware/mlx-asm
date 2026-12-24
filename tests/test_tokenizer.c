#include <stdio.h>
#include <string.h>
#include "../src/tokenizer.h"

/* GGUF token types: 1 = normal, 3 = control, 4 = user-defined.
   Qwen3 GGUFs mark <think> and </think> as user-defined, not control. */
static const char *TOKENS[] = {
    "<", "t", "h", "i", "n", "k", ">", "/", "a",
    "<|end|>", "<think>", "</think>", "\xC3\xA9"
};
static int32_t TYPES[] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 4, 4, 4 };
enum { N_TOKENS = sizeof(TOKENS) / sizeof(TOKENS[0]) };

static int check_ids(const char *label, const int32_t *got, size_t n_got,
                     const int32_t *want, size_t n_want)
{
    int ok = n_got == n_want && memcmp(got, want, n_want * sizeof(*want)) == 0;
    printf("%-28s %s\n", label, ok ? "ok" : "FAIL");
    return !ok;
}

int main(void)
{
    uint32_t lens[N_TOKENS];
    for (size_t i = 0; i < N_TOKENS; i++) lens[i] = (uint32_t)strlen(TOKENS[i]);

    gguf_file_t g = {0};
    g.vocab_size = N_TOKENS;
    g.token_ptrs = TOKENS;
    g.token_lens = lens;
    g.token_types = TYPES;

    ai_tokenizer_t tok;
    if (ai_tokenizer_init(&tok, &g) != 0) return 1;

    int failures = 0;
    int32_t ids[32];
    const char *text = "<think>a</think><|end|>";
    size_t n = ai_tokenizer_encode(&tok, text, ids, 32);
    const int32_t want_special[] = { 10, 8, 11, 9 };
    failures += check_ids("user-defined tokens", ids, n, want_special, 4);

    n = ai_tokenizer_encode_ex(&tok, "<think>", 7, ids, 32, 0);
    const int32_t want_plain[] = { 0, 1, 2, 3, 4, 5, 6 };
    failures += check_ids("specials disabled", ids, n, want_plain, 7);

    /* User-defined tokens are stored as raw UTF-8, not GPT-2 byte symbols. */
    char buf[16];
    n = ai_tokenizer_decode_piece(&tok, 12, buf, sizeof(buf));
    int ok = n == 2 && memcmp(buf, "\xC3\xA9", 2) == 0;
    printf("%-28s %s\n", "raw user-defined decode", ok ? "ok" : "FAIL");
    failures += !ok;

    ai_tokenizer_free(&tok);
    printf("%s (%d failures)\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures != 0;
}
