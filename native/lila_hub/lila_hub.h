/*
 * lila_hub.h — Pure C11 TicketLabs Connector Board & Standalone Plugin ABI
 *
 * Replaces `src/lila_hub/connector.py` with a deterministic, zero-Python C11 hub
 * that runs on Desktop, Mobile, Edge SBCs, and Bare-Metal MCUs (-DLILA_HUB_BAREMETAL).
 *
 * Connects:
 *   1. Built-in / static or dynamic (.so / .dll) TicketLabs standalone modules
 *      via `LilaPluginDescriptorV1` (`lila-asi`, `lila-vtalks`, `lila-oia`,
 *      `lila-sandbox`, `lila-sentinel`, `lila-sensa`, future `lila-memory`).
 *   2. Zero-install drop-in `plugins/<name>/lila_plugin.json` manifests.
 *   3. Remote Edge / Microcontroller nodes (ESP32 / Pico W / Raspberry Pi) over
 *      HTTP/JSON `/cmd` (`lila_hub_register_edge_node`, `lila_hub_edge_send_cmd`).
 */

#ifndef LILA_HUB_H
#define LILA_HUB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LILA_HUB_ABI_VERSION    1u
#define LILA_HUB_MAX_MODULES    32
#define LILA_HUB_MAX_EDGE_NODES 16

typedef enum {
    LILA_MOD_ASI        = 1,
    LILA_MOD_VTALKS     = 2,
    LILA_MOD_OIA        = 3,
    LILA_MOD_SANDBOX    = 4,
    LILA_MOD_SENTINEL   = 5,
    LILA_MOD_PERCEPTION = 6,
    LILA_MOD_SENSA      = 7,
    LILA_MOD_MEMORY       = 8,
    LILA_MOD_PLUGIN       = 9,
    LILA_MOD_CAPABILITIES = 10,
    LILA_MOD_HARNESS      = 11
} LilaModuleKind;

/* Universal C11 Standalone Plugin Descriptor (exported by .so/.dll or static MCU table) */
typedef struct LilaPluginDescriptorV1 {
    uint32_t       abi_version;
    LilaModuleKind kind;
    const char    *module_id;
    const char    *version;
    const char    *description;
    int          (*init_fn)(void *hub_ctx);
    void         (*shutdown_fn)(void *hub_ctx);
    int          (*invoke_fn)(const char *action, const char *json_args, char *out_json, size_t out_cap);
} LilaPluginDescriptorV1;

typedef struct LilaHubModule {
    int            active;
    LilaModuleKind kind;
    char           module_id[64];
    char           version[32];
    char           origin[256];      /* "builtin", .so path, or plugin manifest path */
    void          *dl_handle;
    LilaPluginDescriptorV1 desc;
} LilaHubModule;

typedef struct LilaEdgeNode {
    int      active;
    char     node_id[64];
    char     host[128];
    uint16_t port;
    char     auth_token[128];
    char     capabilities[128];      /* e.g. "gpio_write,gpio_read,sensor_read,command" */
} LilaEdgeNode;

typedef struct LilaHub {
    LilaHubModule modules[LILA_HUB_MAX_MODULES];
    int           module_count;
    LilaEdgeNode  edges[LILA_HUB_MAX_EDGE_NODES];
    int           edge_count;
} LilaHub;

void lila_hub_init(LilaHub *hub);
void lila_hub_shutdown(LilaHub *hub);

/* Register a static/built-in or MCU module descriptor (zero malloc) */
int  lila_hub_register_static(LilaHub *hub, const LilaPluginDescriptorV1 *desc, const char *origin);

/* Dynamically load a standalone .so/.dll exporting `lila_plugin_descriptor_v1()` (no-op on bare-metal) */
int  lila_hub_load_shared(LilaHub *hub, const char *shared_lib_path);

/* Scan drop-in `plugins/<name>/lila_plugin.json` manifests (no-op on bare-metal) */
int  lila_hub_scan_plugins_dir(LilaHub *hub, const char *plugins_dir);

/* Lookup & invoke a module action */
const LilaHubModule *lila_hub_find_module(const LilaHub *hub, const char *module_id);
int  lila_hub_invoke(LilaHub *hub, const char *module_id, const char *action,
                     const char *json_args, char *out_json, size_t out_cap);

/* Edge / MCU Node registry + HTTP/JSON `/cmd` dispatch */
int  lila_hub_register_edge(LilaHub *hub, const char *node_id, const char *host, uint16_t port,
                            const char *auth_token, const char *capabilities);
const LilaEdgeNode *lila_hub_find_edge(const LilaHub *hub, const char *node_id);
int  lila_hub_edge_send_cmd(const LilaHub *hub, const char *node_id, const char *action,
                            const char *params_json, char *out_resp, size_t out_cap);

/* Serialize full hub topology as JSON for GET /hub/status */
int  lila_hub_status_json(const LilaHub *hub, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_HUB_H */
