#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include "qwen4_prefix.h"

enum { TURN = 248045, SYSTEM = 100, CAP = 512 };

static size_t system_then_user(int32_t *out, size_t user_len, int32_t first_user_token, int32_t rest)
{
    size_t n = 0;
    out[n++] = TURN;
    for (int i = 0; i < SYSTEM; i++) out[n++] = 1000 + i;
    out[n++] = TURN;
    out[n++] = 7;
    out[n++] = first_user_token;
    for (size_t i = 1; i < user_len; i++) out[n++] = rest + (int32_t)i;
    out[n++] = TURN;
    out[n++] = 8;
    return n;
}

int main(void)
{
    int32_t a[CAP], b[CAP], c[CAP];
    const size_t na = system_then_user(a, 20, 50, 2000), nb = system_then_user(b, 30, 50, 3000), nc = system_then_user(c, 9, 51, 4000);
    const size_t boundary = SYSTEM + 1;

    const size_t shared = q4_shared_prefix(a, na, b, nb);
    assert(shared == boundary + 3);
    assert(q4_prefix_split(b, nb, shared, 0, TURN) == boundary);
    assert(q4_shared_prefix(b, nb, c, nc) == boundary + 2);
    assert(q4_shared_prefix(c, nc, b, boundary) == boundary);

    assert(q4_prefix_split(b, nb, shared, boundary, TURN) == 0);
    assert(q4_prefix_split(b, nb, shared, boundary - Q4_PREFIX_SPLIT_MIN_GAIN, TURN) == boundary);
    assert(q4_prefix_split(b, nb, shared, boundary - Q4_PREFIX_SPLIT_MIN_GAIN + 1, TURN) == 0);
    assert(q4_prefix_split(b, nb, 0, 0, TURN) == 0);
    assert(q4_prefix_split(b, nb, 40, 0, TURN) == 0);
    assert(q4_prefix_split(b, nb, boundary, 0, TURN) == boundary);

    assert(q4_shared_prefix(a, na, a, na) == na);
    const size_t repeat = q4_prefix_split(a, na, na, 0, TURN);
    assert(repeat == na - 2 && a[repeat] == TURN);
    assert(q4_shared_prefix(a, 0, a, na) == 0);

    printf("test_qwen4_prefix: PASS\n");
    return 0;
}
