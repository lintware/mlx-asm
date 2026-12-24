#include "../src/server.c"

/* Anthropic /v1/messages history must keep thinking, tool_use and tool_result (issue #9). */
static int failures = 0;
#define CHECK(c) do { if (!(c)) { failures++; printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main(void)
{
    const char *body =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hi\"}]},"
        "{\"role\":\"assistant\",\"content\":["
            "{\"type\":\"thinking\",\"thinking\":\"plan\",\"signature\":\"\"},"
            "{\"type\":\"text\",\"text\":\"reading\"},"
            "{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"Read\",\"input\":{\"path\":\"a\"}},"
            "{\"type\":\"tool_use\",\"id\":\"t2\",\"name\":\"Read\",\"input\":{\"path\":\"b\"}}]},"
        "{\"role\":\"user\",\"content\":["
            "{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":\"A\"},"
            "{\"type\":\"tool_result\",\"tool_use_id\":\"t2\",\"content\":[{\"type\":\"text\",\"text\":\"B\"}]},"
            "{\"type\":\"text\",\"text\":\"next\"}]}]}";
    chat_req_t r;
    CHECK(parse_chat_req(body, &r) == 0);
    CHECK(r.n_msgs == 5);
    if (r.n_msgs == 5) {
        CHECK(strcmp(r.msgs[0].content, "hi") == 0);
        CHECK(r.msgs[1].reasoning && strcmp(r.msgs[1].reasoning, "plan") == 0);
        CHECK(strcmp(r.msgs[1].content, "reading") == 0);
        CHECK(r.msgs[1].n_tool_calls == 2);
        CHECK(strcmp(r.msgs[2].role, "tool") == 0 && strcmp(r.msgs[2].content, "A") == 0);
        CHECK(strcmp(r.msgs[2].tool_call_id, "t1") == 0);
        CHECK(strcmp(r.msgs[3].role, "tool") == 0 && strcmp(r.msgs[3].content, "B") == 0);
        CHECK(strcmp(r.msgs[4].role, "user") == 0 && strcmp(r.msgs[4].content, "next") == 0);
    }
    chat_req_free(&r);
    printf("test_server_parse: %s (%d failures)\n", failures ? "FAILED" : "ALL PASSED", failures);
    return failures != 0;
}
