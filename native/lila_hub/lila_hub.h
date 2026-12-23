/*
 * lila_hub.h — Pure C11 TicketLabs Connector Board, Standalone ABI & Device Coordinator
 *
 * Connects:
 *   1. Built-in / static or dynamic (.so / .dll) TicketLabs standalone modules
 *      via `LilaPluginDescriptorV1` (`lila-asi`, `lila-vtalks`, `lila-oia`,
 *      `lila-sandbox`, `lila-sentinel`, `lila-sensa`, `lila-capabilities`, `lila-harness`).
 *   2. Zero-install drop-in `plugins/<name>/lila_plugin.json` manifests.
 *   3. Coordinated Devices (Phones, Microcontrollers, Smart Devices, Edge SBCs) with
 *      dual Close (No-Internet LAN) + Far (Own Relay Server) auto-routing.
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
#define LILA_HUB_MAX_EDGE_NODES 24

typedef enum {
    LILA_MOD_ASI          = 1,
    LILA_MOD_VTALKS       = 2,
    LILA_MOD_OIA          = 3,
    LILA_MOD_SANDBOX      = 4,
    LILA_MOD_SENTINEL     = 5,
    LILA_MOD_PERCEPTION   = 6,
    LILA_MOD_SENSA        = 7,
    LILA_MOD_MEMORY       = 8,
    LILA_MOD_PLUGIN       = 9,
    LILA_MOD_CAPABILITIES = 10,
    LILA_MOD_HARNESS      = 11,
    LILA_MOD_EVOLVE       = 12,
    LILA_MOD_RELEASE      = 13,
    LILA_MOD_REPLAY       = 14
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
    char     device_type[24];        /* "phone", "mcu", "smart_device", "edge_sbc" */
    char     host[128];              /* Close LAN host (no internet required) */
    uint16_t port;                   /* Close LAN port */
    char     relay_host[128];        /* Far remote relay host (when away from LAN) */
    uint16_t relay_port;             /* Far remote relay port */
    char     relay_url[256];         /* Optional Far Relay base URL (e.g. "http://vps:8770") */
    char     transport_mode[16];     /* "auto", "local_only", "relay_only", "local_offline", "far_relay" */
    char     active_route[20];       /* "local_offline", "far_relay", "relay_online", "offline" */
    int      last_rtt_ms;
    char     auth_token[128];
    char     capabilities[128];      /* e.g. "gpio_write,gpio_read,sensor_read,command" */
    char     device_name[64];        /* Human-friendly model/name (e.g. "Pixel 8", "ESP32-S3") */
    char     device_details[128];    /* OS/hardware/battery/radio details */
    char     link_medium[32];        /* "hotspot", "wifi", "bluetooth", "usb_tether", "lora", etc. */
    char     link_freq[32];          /* "2.4 GHz", "5 GHz", "2.4 GHz BT", "433 MHz", etc. */
} LilaEdgeNode;

typedef struct LilaHub {
    LilaHubModule modules[LILA_HUB_MAX_MODULES];
    int           module_count;
    LilaEdgeNode  edges[LILA_HUB_MAX_EDGE_NODES];
    int           edge_count;
    char          devices_file[512];
} LilaHub;

void lila_hub_init(LilaHub *hub);
void lila_hub_shutdown(LilaHub *hub);

/* Register a static/built-in or MCU module descriptor (zero malloc) */
int  lila_hub_register_static(LilaHub *hub, const LilaPluginDescriptorV1 *desc, const char *origin);

/* Dynamically load a standalone .so/.dll exporting `lila_plugin_descriptor_v1()` (no-op on bare-metal) */
int  lila_hub_load_shared(LilaHub *hub, const char *shared_lib_path);

/* Scan drop-in `plugins/<name>/lila_plugin.json` manifests in one directory.
 * Portable: uses opendir on POSIX and FindFirstFileA on Windows; no-op only
 * on bare-metal (LILA_HUB_BAREMETAL). Returns number of plugins registered. */
int  lila_hub_scan_plugins_dir(LilaHub *hub, const char *plugins_dir);

/* Scan a list of directories separated by ':' (POSIX) or ';' (Windows), or
 * by ',' on any platform. Returns total plugins registered. */
int  lila_hub_scan_plugins_paths(LilaHub *hub, const char *path_list);

/* Discover plugins from the standard search path plus an optional extra
 * directory: $LILA_PLUGINS_DIR, $HOME/.local/share/lila/plugins,
 * $HOME/.lila/plugins, ./plugins, /home/ticket/workspaces/lila/plugins (when
 * present), and `extra_dir` when non-NULL. Returns total plugins registered. */
int  lila_hub_discover_plugins(LilaHub *hub, const char *extra_dir);

/* Lookup & invoke a module action */
const LilaHubModule *lila_hub_find_module(const LilaHub *hub, const char *module_id);
int  lila_hub_invoke(LilaHub *hub, const char *module_id, const char *action,
                     const char *json_args, char *out_json, size_t out_cap);

/* Coordinated Device Registry (Close No-Internet LAN + Far Own Relay) */
int  lila_hub_register_edge(LilaHub *hub, const char *node_id, const char *host, uint16_t port,
                            const char *auth_token, const char *capabilities);
int  lila_hub_register_device(LilaHub *hub, const char *node_id, const char *device_type,
                              const char *local_host, uint16_t local_port,
                              const char *relay_host, uint16_t relay_port,
                              const char *transport_mode, const char *auth_token,
                              const char *capabilities);
int  lila_hub_remove_device(LilaHub *hub, const char *node_id);
int  lila_hub_set_device_relay_url(LilaHub *hub, const char *node_id, const char *relay_url);
int  lila_hub_set_device_meta(LilaHub *hub, const char *node_id,
                              const char *device_name, const char *device_details,
                              const char *link_medium, const char *link_freq);

/* Normalize link-medium aliases to canonical codes: wifi, hotspot, bluetooth,
 * usb_tether, ethernet, cellular, lora, rf. Returns out. */
const char *lila_hub_normalize_medium(const char *raw, char *out, size_t cap);

/* Mark an existing paired device as reachable on `route` (e.g. a live
 * companion heartbeat). Returns 0 if found, -1 otherwise. */
int  lila_hub_touch_device(LilaHub *hub, const char *node_id, const char *route);
const LilaEdgeNode *lila_hub_find_edge(const LilaHub *hub, const char *node_id);

/* Probe all devices (400ms LAN check first, fallback to Relay if auto) */
int  lila_hub_probe_devices(LilaHub *hub);

/* Persist & load paired devices cleanly */
int  lila_hub_set_devices_file(LilaHub *hub, const char *path);
int  lila_hub_save_devices(const LilaHub *hub);
int  lila_hub_load_devices(LilaHub *hub);

/* Dispatch command automatically over Close LAN (no internet) or Far Relay */
int  lila_hub_edge_send_cmd(LilaHub *hub, const char *node_id, const char *action,
                            const char *params_json, char *out_resp, size_t out_cap);

/* Serialize full hub topology & coordinated devices as JSON */
int  lila_hub_status_json(const LilaHub *hub, char *out_buf, size_t out_cap);
int  lila_hub_devices_json(const LilaHub *hub, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* LILA_HUB_H */
