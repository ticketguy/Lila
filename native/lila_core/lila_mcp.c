/*
 * lila_mcp.c — Pure-C11 Blue Knight MCP JSON-RPC 2.0 Server
 */

#include "lila_mcp.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static const char *skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
        ++p;
    }
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

/* Locate `"key":` value pointer inside `json` (simple key scan). */
static const char *json_find_value(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char pat[128];
    int pn = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (pn <= 0 || (size_t)pn >= sizeof(pat)) return NULL;

    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        const char *after = skip_ws(p + pn);
        if (*after == ':') {
            return skip_ws(after + 1);
        }
        p += pn;
    }
    return NULL;
}

static int json_get_string(const char *json, const char *key, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return 0;
    out[0] = '\0';
    const char *p = json_find_value(json, key);
    if (!p || *p != '"') return 0;
    ++p;

    size_t i = 0;
    while (*p && *p != '"' && i + 1 < out_cap) {
        if (*p == '\\' && p[1]) {
            ++p;
            switch (*p) {
                case 'n':  out[i++] = '\n'; break;
                case 'r':  out[i++] = '\r'; break;
                case 't':  out[i++] = '\t'; break;
                case 'b':  out[i++] = '\b'; break;
                case 'f':  out[i++] = '\f'; break;
                case 'u': {
                    int h0 = hex_val(p[1]);
                    int h1 = p[1] ? hex_val(p[2]) : -1;
                    int h2 = (p[1] && p[2]) ? hex_val(p[3]) : -1;
                    int h3 = (p[1] && p[2] && p[3]) ? hex_val(p[4]) : -1;
                    if (h0 >= 0 && h1 >= 0 && h2 >= 0 && h3 >= 0) {
                        unsigned cp = (unsigned)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        p += 4;
                        if (cp < 0x80u) {
                            out[i++] = (char)cp;
                        } else if (cp < 0x800u && i + 2 < out_cap) {
                            out[i++] = (char)(0xC0u | (cp >> 6));
                            out[i++] = (char)(0x80u | (cp & 0x3Fu));
                        } else if (i + 3 < out_cap) {
                            out[i++] = (char)(0xE0u | (cp >> 12));
                            out[i++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                            out[i++] = (char)(0x80u | (cp & 0x3Fu));
                        }
                    } else {
                        out[i++] = 'u';
                    }
                    break;
                }
                default: out[i++] = *p; break;
            }
            ++p;
        } else {
            out[i++] = *p++;
        }
    }
    out[i] = '\0';
    return (*p == '"') ? 1 : 0;
}

/* Extract raw JSON token for `"id"` (string, number, or null). Returns 1 if found, 0 otherwise. */
static int json_get_raw_id(const char *json, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return 0;
    const char *p = json_find_value(json, "id");
    if (!p) {
        snprintf(out, out_cap, "null");
        return 0;
    }

    if (*p == '"') {
        size_t i = 0;
        out[i++] = *p++;
        while (*p && i + 2 < out_cap) {
            if (*p == '\\' && p[1]) {
                out[i++] = *p++;
                out[i++] = *p++;
            } else if (*p == '"') {
                out[i++] = *p++;
                out[i] = '\0';
                return 1;
            } else {
                out[i++] = *p++;
            }
        }
        snprintf(out, out_cap, "null");
        return 0;
    }

    if (strncmp(p, "null", 4) == 0 && (p[4] == '\0' || p[4] == ',' || p[4] == '}' || isspace((unsigned char)p[4]))) {
        snprintf(out, out_cap, "null");
        return 1;
    }

    size_t i = 0;
    while (*p && (isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' || *p == 'e' || *p == 'E') && i + 1 < out_cap) {
        out[i++] = *p++;
    }
    if (i > 0) {
        out[i] = '\0';
        return 1;
    }

    snprintf(out, out_cap, "null");
    return 0;
}

/* Extract raw JSON object `{...}` for a key (e.g. "arguments"). Returns 1 if found. */
static int json_get_object_raw(const char *json, const char *key, char *out, size_t out_cap) {
    if (!out || out_cap == 0) return 0;
    out[0] = '\0';
    const char *p = json_find_value(json, key);
    if (!p || *p != '{') return 0;

    int depth = 0;
    int in_str = 0;
    size_t i = 0;
    while (*p && i + 1 < out_cap) {
        char c = *p;
        out[i++] = c;
        if (in_str) {
            if (c == '\\' && p[1]) {
                if (i + 1 < out_cap) out[i++] = p[1];
                p += 2;
                continue;
            }
            if (c == '"') in_str = 0;
        } else {
            if (c == '"') in_str = 1;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) {
                    out[i] = '\0';
                    return 1;
                }
            }
        }
        ++p;
    }
    out[0] = '\0';
    return 0;
}

static size_t json_escape(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0) return 0;
    if (!src) {
        dst[0] = '\0';
        return 0;
    }
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 7 < dst_cap; ++p) {
        unsigned char c = *p;
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20u) {
            int n = snprintf(dst + o, dst_cap - o, "\\u%04x", (unsigned)c);
            if (n > 0) o += (size_t)n;
        } else {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
    return o;
}

static int write_json_error(const char *id_tok, int code, const char *msg, char *out, size_t out_cap) {
    char esc_msg[512];
    json_escape(msg ? msg : "error", esc_msg, sizeof(esc_msg));
    int n = snprintf(out, out_cap,
        "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":%d,\"message\":\"%s\"}}",
        id_tok ? id_tok : "null", code, esc_msg);
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

static int handle_tools_list(const char *id_tok, char *out, size_t out_cap) {
    static const char k_tools_json[] =
        "["
        "{\"name\":\"ui_tree\",\"description\":\"Inspect desktop or window UI accessibility tree\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Window or element target\"},\"content\":{\"type\":\"string\",\"description\":\"Optional query filter\"}}}},"
        "{\"name\":\"screen_observe\",\"description\":\"Observe current screen frame or window state\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Display or window target\"},\"content\":{\"type\":\"string\",\"description\":\"Observation options\"}}}},"
        "{\"name\":\"device_act\",\"description\":\"Execute a safe device action (click, type, key, scroll)\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Device or UI target\"},\"content\":{\"type\":\"string\",\"description\":\"Action payload\"}}}},"
        "{\"name\":\"host_control\",\"description\":\"Control host system, window focus, or runtime settings\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Control subsystem target\"},\"content\":{\"type\":\"string\",\"description\":\"Control command\"}}}},"
        "{\"name\":\"subagent_spawn\",\"description\":\"Spawn a background subagent task\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Subagent role or ID\"},\"content\":{\"type\":\"string\",\"description\":\"Task prompt\"}}}},"
        "{\"name\":\"subagent_list\",\"description\":\"List active subagents and their statuses\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Optional filter\"},\"content\":{\"type\":\"string\",\"description\":\"Optional options\"}}}},"
        "{\"name\":\"harness_clocks\",\"description\":\"Query harness clocks and timing state\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"target\":{\"type\":\"string\",\"description\":\"Clock target\"},\"content\":{\"type\":\"string\",\"description\":\"Optional query\"}}}}"
        "]";

    int n = snprintf(out, out_cap,
        "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"tools\":%s}}",
        id_tok, k_tools_json);
    return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
}

int lila_mcp_handle_json(
    const char *req_json,
    LilaMcpToolExecFn exec_fn,
    void *ctx,
    char *out_json,
    size_t out_cap
) {
    if (!req_json || !out_json || out_cap == 0) return -1;
    out_json[0] = '\0';

    const char *trimmed = skip_ws(req_json);
    if (*trimmed != '{') {
        return write_json_error("null", -32700, "Parse error", out_json, out_cap);
    }

    char id_tok[128];
    int has_id = json_get_raw_id(req_json, id_tok, sizeof(id_tok));

    char method[128];
    if (!json_get_string(req_json, "method", method, sizeof(method)) || !method[0]) {
        return write_json_error(id_tok, -32600, "Invalid Request: missing method", out_json, out_cap);
    }

    /* JSON-RPC notifications (no id) do not require a response */
    if (!has_id && strncmp(method, "notifications/", 12) == 0) {
        out_json[0] = '\0';
        return 0;
    }

    if (strcmp(method, "initialize") == 0) {
        int n = snprintf(out_json, out_cap,
            "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{"
            "\"protocolVersion\":\"2024-11-05\","
            "\"serverInfo\":{\"name\":\"lila-blue-knight\",\"version\":\"2.10.0\"},"
            "\"capabilities\":{\"tools\":{}}"
            "}}",
            id_tok);
        return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
    }

    if (strcmp(method, "tools/list") == 0) {
        return handle_tools_list(id_tok, out_json, out_cap);
    }

    if (strcmp(method, "tools/call") == 0) {
        if (!exec_fn) {
            return write_json_error(id_tok, -32603, "Tool executor not configured", out_json, out_cap);
        }

        char params_raw[4096];
        const char *params_scope = json_get_object_raw(req_json, "params", params_raw, sizeof(params_raw))
                                     ? params_raw
                                     : req_json;

        char tool[128];
        if (!json_get_string(params_scope, "name", tool, sizeof(tool)) || !tool[0]) {
            return write_json_error(id_tok, -32602, "Invalid params: missing tool name", out_json, out_cap);
        }

        char args_raw[4096];
        const char *args_scope = json_get_object_raw(params_scope, "arguments", args_raw, sizeof(args_raw))
                                   ? args_raw
                                   : params_scope;

        char target[512];
        char content[4096];
        if (!json_get_string(args_scope, "target", target, sizeof(target))) {
            target[0] = '\0';
        }
        if (!json_get_string(args_scope, "content", content, sizeof(content))) {
            if (args_scope == args_raw && args_raw[0]) {
                snprintf(content, sizeof(content), "%s", args_raw);
            } else {
                content[0] = '\0';
            }
        }

        char tool_out[8192];
        tool_out[0] = '\0';
        int rc = exec_fn(tool, target, content, tool_out, sizeof(tool_out), ctx);

        char esc_out[16384];
        if (rc < 0 && !tool_out[0]) {
            snprintf(tool_out, sizeof(tool_out), "Tool execution failed (%d)", rc);
        }
        json_escape(tool_out, esc_out, sizeof(esc_out));

        int n;
        if (rc < 0) {
            n = snprintf(out_json, out_cap,
                "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"%s\"}],\"isError\":true}}",
                id_tok, esc_out);
        } else {
            n = snprintf(out_json, out_cap,
                "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"%s\"}]}}",
                id_tok, esc_out);
        }
        return (n > 0 && (size_t)n < out_cap) ? 0 : -1;
    }

    return write_json_error(id_tok, -32601, "Method not found", out_json, out_cap);
}
