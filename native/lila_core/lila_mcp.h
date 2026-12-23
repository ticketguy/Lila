/*
 * lila_mcp.h — Pure-C11 Blue Knight MCP (Model Context Protocol) JSON-RPC 2.0 Server
 *
 * Implements MCP 2024-11-05 over JSON-RPC 2.0 without external dependencies.
 */

#ifndef LILA_MCP_H
#define LILA_MCP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*LilaMcpToolExecFn)(
    const char *tool,
    const char *target,
    const char *content,
    char *out_buf,
    size_t out_cap,
    void *ctx
);

/*
 * Handle one JSON-RPC 2.0 MCP request and write the JSON-RPC response into `out_json`.
 * For JSON-RPC notifications (no "id"), writes an empty string to `out_json` and returns 0.
 * Returns 0 on success, -1 on invalid arguments or output buffer truncation.
 */
int lila_mcp_handle_json(
    const char *req_json,
    LilaMcpToolExecFn exec_fn,
    void *ctx,
    char *out_json,
    size_t out_cap
);

/* Same handler, but tools/list is rendered from `reg` (e.g. the daemon's live
 * registry including dynamically saved skill tools). NULL falls back to the
 * static catalog. */
struct LilaToolRegistry;
int lila_mcp_handle_json_reg(
    const char *req_json,
    LilaMcpToolExecFn exec_fn,
    void *ctx,
    const struct LilaToolRegistry *reg,
    char *out_json,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif /* LILA_MCP_H */
