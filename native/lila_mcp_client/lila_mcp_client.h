/*
 * lila_mcp_client.h — Pure-C11 MCP JSON-RPC 2.0 client (HTTP, HTTPS, stdio)
 *
 * Lets the Lila harness consume external Model Context Protocol servers
 * (tools/list, tools/call) without any external dependency.
 *
 * Supported URL schemes:
 *   http://host[:port]/path      plain HTTP/1.1 (POSIX sockets)
 *   https://host[:port]/path     TLS via the runtime's dynamic OpenSSL transport
 *   stdio:<command> [args...]    spawn a fixed-argv child process and speak
 *                                newline-delimited JSON-RPC over stdin/stdout
 */
#ifndef LILA_MCP_CLIENT_H
#define LILA_MCP_CLIENT_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* POST one JSON-RPC 2.0 request body to an http(s):// URL or a stdio: command
 * and return the raw response JSON body. Returns 0 on success.
 *   -2 = unsupported/malformed URL
 *   -6/-9/-10 = transport I/O failure, -11 = malformed response */
int lila_mcp_client_post(const char *url, const char *jsonrpc_body, char *out, size_t out_cap);

/* Convenience: JSON-RPC "tools/list" and "tools/call" against an MCP server. */
int lila_mcp_client_list_tools(const char *url, char *out, size_t out_cap);
int lila_mcp_client_call_tool(const char *url, const char *tool, const char *arguments_json,
                              char *out, size_t out_cap);

/* Returns the scheme label ("http", "https", "stdio") or NULL. */
const char *lila_mcp_client_scheme(const char *url);

#ifdef __cplusplus
}
#endif

#endif /* LILA_MCP_CLIENT_H */
