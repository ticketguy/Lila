/*
 * lila_hub.c — Pure C11 TicketLabs Connector Board & Standalone Plugin ABI
 */

#include "lila_hub.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef LILA_HUB_BAREMETAL
#  ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    include <windows.h>
#  else
#    include <arpa/inet.h>
#    include <dirent.h>
#    include <dlfcn.h>
#    include <errno.h>
#    include <fcntl.h>
#    include <netdb.h>
#    include <sys/select.h>
#    include <sys/socket.h>
#    include <sys/stat.h>
#    include <sys/time.h>
#    include <unistd.h>
#  endif
#endif

void lila_hub_init(LilaHub *hub) {
    if (!hub) return;
    memset(hub, 0, sizeof(*hub));
}

void lila_hub_shutdown(LilaHub *hub) {
    if (!hub) return;
    for (int i = 0; i < hub->module_count; ++i) {
        LilaHubModule *m = &hub->modules[i];
        if (m->active && m->desc.shutdown_fn) {
            m->desc.shutdown_fn(hub);
        }
#if !defined(LILA_HUB_BAREMETAL) && !defined(_WIN32)
        if (m->dl_handle) dlclose(m->dl_handle);
#elif !defined(LILA_HUB_BAREMETAL) && defined(_WIN32)
        if (m->dl_handle) FreeLibrary((HMODULE)m->dl_handle);
#endif
        m->active = 0;
        m->dl_handle = NULL;
    }
    hub->module_count = 0;
    hub->edge_count = 0;
}

const LilaHubModule *lila_hub_find_module(const LilaHub *hub, const char *module_id) {
    if (!hub || !module_id || !module_id[0]) return NULL;
    for (int i = 0; i < hub->module_count; ++i) {
        if (hub->modules[i].active && strcmp(hub->modules[i].module_id, module_id) == 0) {
            return &hub->modules[i];
        }
    }
    return NULL;
}

int lila_hub_register_static(LilaHub *hub, const LilaPluginDescriptorV1 *desc, const char *origin) {
    if (!hub || !desc || !desc->module_id || !desc->module_id[0]) return -1;
    if (desc->abi_version != LILA_HUB_ABI_VERSION) return -2;
    if (lila_hub_find_module(hub, desc->module_id) != NULL) return 0; /* idempotent */
    if (hub->module_count >= LILA_HUB_MAX_MODULES) return -3;

    LilaHubModule *m = &hub->modules[hub->module_count];
    memset(m, 0, sizeof(*m));
    m->active = 1;
    m->kind   = desc->kind;
    m->desc   = *desc;
    snprintf(m->module_id, sizeof(m->module_id), "%s", desc->module_id);
    snprintf(m->version,   sizeof(m->version),   "%s", desc->version ? desc->version : "1.0.0");
    snprintf(m->origin,    sizeof(m->origin),    "%s", origin ? origin : "builtin");

    if (m->desc.init_fn && m->desc.init_fn(hub) != 0) {
        memset(m, 0, sizeof(*m));
        return -4;
    }
    hub->module_count++;
    return 0;
}

typedef const LilaPluginDescriptorV1 *(*lila_plugin_entry_fn)(void);

int lila_hub_load_shared(LilaHub *hub, const char *shared_lib_path) {
#ifdef LILA_HUB_BAREMETAL
    (void)hub; (void)shared_lib_path;
    return -1;
#else
    if (!hub || !shared_lib_path || !shared_lib_path[0]) return -1;
    if (hub->module_count >= LILA_HUB_MAX_MODULES) return -3;

#ifdef _WIN32
    HMODULE h = LoadLibraryA(shared_lib_path);
    if (!h) return -1;
    FARPROC fp = GetProcAddress(h, "lila_plugin_descriptor_v1");
    if (!fp) { FreeLibrary(h); return -2; }
    lila_plugin_entry_fn entry = NULL;
    memcpy(&entry, &fp, sizeof(fp));
#else
    void *h = dlopen(shared_lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return -1;
    void *fp = dlsym(h, "lila_plugin_descriptor_v1");
    if (!fp) { dlclose(h); return -2; }
    lila_plugin_entry_fn entry = NULL;
    memcpy(&entry, &fp, sizeof(fp));
#endif
    const LilaPluginDescriptorV1 *desc = entry ? entry() : NULL;
    if (!desc || desc->abi_version != LILA_HUB_ABI_VERSION) {
#ifdef _WIN32
        FreeLibrary(h);
#else
        dlclose(h);
#endif
        return -2;
    }
    int idx = hub->module_count;
    int rc = lila_hub_register_static(hub, desc, shared_lib_path);
    if (rc != 0) {
#ifdef _WIN32
        FreeLibrary(h);
#else
        dlclose(h);
#endif
        return rc;
    }
    hub->modules[idx].dl_handle = (void *)h;
    return 0;
#endif
}

#if !defined(LILA_HUB_BAREMETAL)
static int tiny_json_str(const char *json, const char *key, char *out, size_t cap) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') p++;
    if (*p != '"') return 0;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 1 < cap) out[o++] = *p++;
    out[o] = '\0';
    return (*p == '"') ? 1 : 0;
}
#endif

/* Register one drop-in plugin directory entry (manifest-only or native lib). */
static int hub_scan_one_plugin(LilaHub *hub, const char *plugins_dir, const char *name) {
    char mpath[640];
#ifdef _WIN32
    snprintf(mpath, sizeof(mpath), "%s/%s/lila_plugin.json", plugins_dir, name);
#else
    snprintf(mpath, sizeof(mpath), "%s/%s/lila_plugin.json", plugins_dir, name);
#endif
    FILE *f = fopen(mpath, "rb");
    if (!f) return 0;
    char buf[4096] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    if (n == 0) return 0;

    char pid[64] = {0}, ver[32] = {0}, nat[256] = {0};
    if (!tiny_json_str(buf, "provider_id", pid, sizeof(pid))) {
        snprintf(pid, sizeof(pid), "%.63s", name);
    }
    if (!tiny_json_str(buf, "version", ver, sizeof(ver))) {
        snprintf(ver, sizeof(ver), "1.0.0");
    }
    if (tiny_json_str(buf, "native_lib", nat, sizeof(nat)) && nat[0]) {
        char libpath[1024];
        snprintf(libpath, sizeof(libpath), "%s/%s/%s", plugins_dir, name, nat);
        if (lila_hub_load_shared(hub, libpath) == 0) return 1;
    }
    /* Register manifest-only drop-in plugin entry */
    LilaPluginDescriptorV1 d;
    memset(&d, 0, sizeof(d));
    d.abi_version = LILA_HUB_ABI_VERSION;
    d.kind        = LILA_MOD_PLUGIN;
    d.module_id   = pid;
    d.version     = ver;
    return (lila_hub_register_static(hub, &d, mpath) == 0) ? 1 : 0;
}

int lila_hub_scan_plugins_dir(LilaHub *hub, const char *plugins_dir) {
#if defined(LILA_HUB_BAREMETAL)
    (void)hub; (void)plugins_dir;
    return 0;
#else
    if (!hub || !plugins_dir || !plugins_dir[0]) return 0;
    int found = 0;
#ifdef _WIN32
    char pattern[640];
    snprintf(pattern, sizeof(pattern), "%s/*", plugins_dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (strcmp(fd.cFileName, ".") == 0 || strcmp(fd.cFileName, "..") == 0) continue;
            found += hub_scan_one_plugin(hub, plugins_dir, fd.cFileName);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *dir = opendir(plugins_dir);
    if (!dir) return 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        found += hub_scan_one_plugin(hub, plugins_dir, ent->d_name);
    }
    closedir(dir);
#endif
    return found;
#endif
}

int lila_hub_scan_plugins_paths(LilaHub *hub, const char *path_list) {
    if (!hub || !path_list || !path_list[0]) return 0;
    int total = 0;
    const char *p = path_list;
    while (*p) {
        const char *sep = p;
        while (*sep && *sep != ':' && *sep != ';' && *sep != ',') sep++;
        size_t len = (size_t)(sep - p);
        if (len > 0 && len < 512) {
            char dir[512];
            memcpy(dir, p, len);
            dir[len] = '\0';
            total += lila_hub_scan_plugins_dir(hub, dir);
        }
        p = (*sep) ? sep + 1 : sep;
    }
    return total;
}

int lila_hub_discover_plugins(LilaHub *hub, const char *extra_dir) {
    if (!hub) return 0;
    int total = 0;
    const char *env = getenv("LILA_PLUGINS_DIR");
    if (env && env[0]) total += lila_hub_scan_plugins_paths(hub, env);
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = getenv("USERPROFILE");
    if (home && home[0]) {
        char d[512];
        snprintf(d, sizeof(d), "%.460s/.local/share/lila/plugins", home);
        total += lila_hub_scan_plugins_dir(hub, d);
        snprintf(d, sizeof(d), "%.460s/.lila/plugins", home);
        total += lila_hub_scan_plugins_dir(hub, d);
    }
    total += lila_hub_scan_plugins_dir(hub, "plugins");
    total += lila_hub_scan_plugins_dir(hub, "./plugins");
    /* Legacy workspace location: only scanned when it exists. */
    total += lila_hub_scan_plugins_dir(hub, "/home/ticket/workspaces/lila/plugins");
    if (extra_dir && extra_dir[0]) total += lila_hub_scan_plugins_paths(hub, extra_dir);
    return total;
}

int lila_hub_invoke(LilaHub *hub, const char *module_id, const char *action,
                    const char *json_args, char *out_json, size_t out_cap) {
    const LilaHubModule *m = lila_hub_find_module(hub, module_id);
    if (!m || !m->desc.invoke_fn) return -1;
    return m->desc.invoke_fn(action, json_args ? json_args : "{}", out_json, out_cap);
}

static int parse_relay_url(const char *url, char *out_host, size_t host_cap,
                           uint16_t *out_port, char *out_base, size_t base_cap) {
    if (!url || !url[0] || !out_host || host_cap == 0 || !out_port || !out_base || base_cap == 0) return -1;
    const char *p = url;
    uint16_t def_port = 8770;
    if (strncmp(p, "http://", 7) == 0)       { p += 7; def_port = 80; }
    else if (strncmp(p, "https://", 8) == 0) { p += 8; def_port = 443; }
    if (!p[0]) return -1;

    const char *slash = strchr(p, '/');
    const char *colon = strchr(p, ':');
    if (colon && (!slash || colon < slash)) {
        size_t hlen = (size_t)(colon - p);
        if (hlen == 0 || hlen >= host_cap) return -1;
        memcpy(out_host, p, hlen);
        out_host[hlen] = '\0';
        int pv = atoi(colon + 1);
        *out_port = (pv > 0 && pv <= 65535) ? (uint16_t)pv : def_port;
    } else {
        size_t hlen = slash ? (size_t)(slash - p) : strlen(p);
        if (hlen == 0 || hlen >= host_cap) return -1;
        memcpy(out_host, p, hlen);
        out_host[hlen] = '\0';
        *out_port = def_port;
    }

    if (slash && slash[1]) {
        snprintf(out_base, base_cap, "%s", slash);
        size_t bl = strlen(out_base);
        while (bl > 0 && out_base[bl - 1] == '/') out_base[--bl] = '\0';
    } else {
        out_base[0] = '\0';
    }
    return 0;
}

int lila_hub_register_device(LilaHub *hub, const char *node_id, const char *device_type,
                             const char *local_host, uint16_t local_port,
                             const char *relay_host, uint16_t relay_port,
                             const char *transport_mode, const char *auth_token,
                             const char *capabilities) {
    if (!hub || !node_id || !node_id[0]) return -1;
    if ((!local_host || !local_host[0] || local_port == 0) &&
        (!relay_host || !relay_host[0])) {
        return -1;
    }
    LilaEdgeNode *e = NULL;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) {
            e = &hub->edges[i];
            break;
        }
    }
    if (!e) {
        for (int i = 0; i < hub->edge_count; ++i) {
            if (!hub->edges[i].active) { e = &hub->edges[i]; break; }
        }
    }
    if (!e) {
        if (hub->edge_count >= LILA_HUB_MAX_EDGE_NODES) return -2;
        e = &hub->edges[hub->edge_count++];
    }
    memset(e, 0, sizeof(*e));
    e->active = 1;
    snprintf(e->node_id,        sizeof(e->node_id),        "%s", node_id);
    snprintf(e->device_type,    sizeof(e->device_type),    "%s", (device_type && device_type[0]) ? device_type : "smart_device");
    snprintf(e->host,           sizeof(e->host),           "%s", local_host ? local_host : "");
    e->port       = local_port;
    if (relay_host && (strncmp(relay_host, "http://", 7) == 0 || strncmp(relay_host, "https://", 8) == 0)) {
        char parsed_host[128] = {0}, parsed_base[128] = {0};
        uint16_t parsed_port = 0;
        snprintf(e->relay_url, sizeof(e->relay_url), "%s", relay_host);
        if (parse_relay_url(relay_host, parsed_host, sizeof(parsed_host), &parsed_port, parsed_base, sizeof(parsed_base)) == 0) {
            snprintf(e->relay_host, sizeof(e->relay_host), "%s", parsed_host);
            e->relay_port = (relay_port > 0) ? relay_port : parsed_port;
        }
    } else {
        snprintf(e->relay_host, sizeof(e->relay_host), "%s", relay_host ? relay_host : "");
        e->relay_port = relay_port;
        if (relay_host && relay_host[0] && relay_port > 0) {
            snprintf(e->relay_url, sizeof(e->relay_url), "http://%s:%u", relay_host, (unsigned)relay_port);
        }
    }
    snprintf(e->transport_mode, sizeof(e->transport_mode), "%s", (transport_mode && transport_mode[0]) ? transport_mode : "auto");
    snprintf(e->active_route,   sizeof(e->active_route),   "offline");
    e->last_rtt_ms = -1;
    if (auth_token) snprintf(e->auth_token, sizeof(e->auth_token), "%s", auth_token);
    snprintf(e->capabilities, sizeof(e->capabilities), "%s",
             (capabilities && capabilities[0]) ? capabilities : "gpio_write,gpio_read,sensor_read,command");
    (void)lila_hub_save_devices(hub);
    return 0;
}

int lila_hub_register_edge(LilaHub *hub, const char *node_id, const char *host, uint16_t port,
                           const char *auth_token, const char *capabilities) {
    return lila_hub_register_device(hub, node_id, "mcu", host, port, NULL, 0, "local_only", auth_token, capabilities);
}

int lila_hub_remove_device(LilaHub *hub, const char *node_id) {
    if (!hub || !node_id || !node_id[0]) return -1;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) {
            memset(&hub->edges[i], 0, sizeof(hub->edges[i]));
            (void)lila_hub_save_devices(hub);
            return 0;
        }
    }
    return -1;
}

int lila_hub_set_device_relay_url(LilaHub *hub, const char *node_id, const char *relay_url) {
    if (!hub || !node_id || !node_id[0]) return -1;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) {
            LilaEdgeNode *e = &hub->edges[i];
            snprintf(e->relay_url, sizeof(e->relay_url), "%s", relay_url ? relay_url : "");
            if (e->relay_url[0]) {
                char h[128] = {0}, base[128] = {0};
                uint16_t p = 0;
                if (parse_relay_url(e->relay_url, h, sizeof(h), &p, base, sizeof(base)) == 0) {
                    snprintf(e->relay_host, sizeof(e->relay_host), "%s", h);
                    e->relay_port = p;
                }
            }
            (void)lila_hub_save_devices(hub);
            return 0;
        }
    }
    return -1;
}

static void sanitize_tsv_field(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    size_t j = 0;
    for (size_t i = 0; src && src[i] && j + 1 < cap; ++i) {
        char c = src[i];
        if (c == '\t' || c == '\r' || c == '\n') c = ' ';
        dst[j++] = c;
    }
    dst[j] = '\0';
}

const char *lila_hub_normalize_medium(const char *raw, char *out, size_t cap) {
    if (!out || cap == 0) return out;
    out[0] = '\0';
    if (!raw || !raw[0]) return out;
    char low[48];
    size_t j = 0;
    for (size_t i = 0; raw[i] && j + 1 < sizeof(low); ++i) {
        unsigned char c = (unsigned char)raw[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        low[j++] = (char)((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
    }
    low[j] = '\0';
    const char *canon = NULL;
    if (strstr(low, "hotspot") || strstr(low, "direct") || strcmp(low, "ap") == 0 ||
        strcmp(low, "softap") == 0 || strcmp(low, "wifi-ap") == 0 || strcmp(low, "wifi_ap") == 0) {
        canon = "hotspot";
    } else if (strstr(low, "bluetooth") || strcmp(low, "bt") == 0 || strcmp(low, "ble") == 0) {
        canon = "bluetooth";
    } else if (strstr(low, "usb") || strstr(low, "rndis")) {
        canon = "usb_tether";
    } else if (strstr(low, "cellular") || strcmp(low, "lte") == 0 || strcmp(low, "4g") == 0 ||
               strcmp(low, "5g") == 0 || strcmp(low, "mobile") == 0) {
        canon = "cellular";
    } else if (strstr(low, "wifi") || strstr(low, "wi-fi") || strstr(low, "wlan") ||
               strstr(low, "wireless") || strstr(low, "802.11")) {
        canon = "wifi";
    } else if (strstr(low, "ethernet") || strcmp(low, "eth") == 0 || strcmp(low, "lan") == 0) {
        canon = "ethernet";
    } else if (strstr(low, "lora")) {
        canon = "lora";
    } else if (strcmp(low, "rf") == 0) {
        canon = "rf";
    }
    snprintf(out, cap, "%s", canon ? canon : low);
    return out;
}

int lila_hub_touch_device(LilaHub *hub, const char *node_id, const char *route) {
    if (!hub || !node_id || !node_id[0]) return -1;
    for (int i = 0; i < hub->edge_count; ++i) {
        LilaEdgeNode *e = &hub->edges[i];
        if (e->active && strcmp(e->node_id, node_id) == 0) {
            snprintf(e->active_route, sizeof(e->active_route), "%s",
                     (route && route[0]) ? route : "local_offline");
            if (e->last_rtt_ms < 0) e->last_rtt_ms = 0;
            return 0;
        }
    }
    return -1;
}

int lila_hub_set_device_meta(LilaHub *hub, const char *node_id,
                             const char *device_name, const char *device_details,
                             const char *link_medium, const char *link_freq) {
    if (!hub || !node_id || !node_id[0]) return -1;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) {
            LilaEdgeNode *e = &hub->edges[i];
            if (device_name && device_name[0])       sanitize_tsv_field(device_name, e->device_name, sizeof(e->device_name));
            if (device_details && device_details[0]) sanitize_tsv_field(device_details, e->device_details, sizeof(e->device_details));
            if (link_medium && link_medium[0]) {
                char nm[32];
                lila_hub_normalize_medium(link_medium, nm, sizeof(nm));
                sanitize_tsv_field(nm, e->link_medium, sizeof(e->link_medium));
            }
            if (link_freq && link_freq[0])           sanitize_tsv_field(link_freq, e->link_freq, sizeof(e->link_freq));
            (void)lila_hub_save_devices(hub);
            return 0;
        }
    }
    return -1;
}

const LilaEdgeNode *lila_hub_find_edge(const LilaHub *hub, const char *node_id) {
    if (!hub || !node_id) return NULL;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) return &hub->edges[i];
    }
    return NULL;
}

#if !defined(LILA_HUB_BAREMETAL) && !defined(_WIN32)
static int tcp_probe_ms(const char *host, uint16_t port, int timeout_ms, int *out_rtt_ms) {
    if (!host || !host[0] || port == 0) return -1;
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char pstr[16];
    snprintf(pstr, sizeof(pstr), "%u", (unsigned)port);
    if (getaddrinfo(host, pstr, &hints, &res) != 0 || !res) return -1;

    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { freeaddrinfo(res); return -1; }
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);

    struct timeval t0, t1;
    gettimeofday(&t0, NULL);
    int rc = connect(fd, res->ai_addr, res->ai_addrlen);
    int ok = 0;
    if (rc == 0) {
        ok = 1;
    } else if (errno == EINPROGRESS) {
        fd_set wfds;
        FD_ZERO(&wfds);
        FD_SET(fd, &wfds);
        struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
        if (select(fd + 1, NULL, &wfds, NULL, &tv) > 0) {
            int err = 0;
            socklen_t elen = sizeof(err);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) ok = 1;
        }
    }
    gettimeofday(&t1, NULL);
    close(fd);
    freeaddrinfo(res);
    if (!ok) return -1;
    if (out_rtt_ms) {
        int ms = (int)((t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_usec - t0.tv_usec) / 1000);
        *out_rtt_ms = (ms < 1) ? 1 : ms;
    }
    return 0;
}
#endif

int lila_hub_probe_devices(LilaHub *hub) {
    if (!hub) return -1;
#if defined(LILA_HUB_BAREMETAL) || defined(_WIN32)
    return 0;
#else
    int online = 0;
    for (int i = 0; i < hub->edge_count; ++i) {
        LilaEdgeNode *e = &hub->edges[i];
        if (!e->active) continue;
        int rtt = -1;
        int allow_local = (strcmp(e->transport_mode, "relay_only") != 0);
        int allow_relay = (strcmp(e->transport_mode, "local_only") != 0);
        if (allow_local && e->host[0] && e->port > 0 && tcp_probe_ms(e->host, e->port, 350, &rtt) == 0) {
            snprintf(e->active_route, sizeof(e->active_route), "local_offline");
            e->last_rtt_ms = rtt;
            online++;
        } else if (allow_relay && e->relay_host[0] && e->relay_port > 0 && tcp_probe_ms(e->relay_host, e->relay_port, 600, &rtt) == 0) {
            snprintf(e->active_route, sizeof(e->active_route), "relay_online");
            e->last_rtt_ms = rtt;
            online++;
        } else {
            snprintf(e->active_route, sizeof(e->active_route), "offline");
            e->last_rtt_ms = -1;
        }
    }
    return online;
#endif
}

int lila_hub_set_devices_file(LilaHub *hub, const char *path) {
    if (!hub || !path || !path[0]) return -1;
    snprintf(hub->devices_file, sizeof(hub->devices_file), "%s", path);
    return 0;
}

int lila_hub_save_devices(const LilaHub *hub) {
#if defined(LILA_HUB_BAREMETAL) || defined(_WIN32)
    (void)hub;
    return 0;
#else
    if (!hub || !hub->devices_file[0]) return 0;
    FILE *f = fopen(hub->devices_file, "wb");
    if (!f) return -1;
    chmod(hub->devices_file, 0600);
    for (int i = 0; i < hub->edge_count; ++i) {
        const LilaEdgeNode *e = &hub->edges[i];
        if (!e->active) continue;
        fprintf(f, "%s\t%s\t%s\t%u\t%s\t%u\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
                e->node_id, e->device_type, e->host, (unsigned)e->port,
                e->relay_host, (unsigned)e->relay_port, e->transport_mode,
                e->auth_token, e->capabilities, e->relay_url,
                e->device_name, e->device_details, e->link_medium, e->link_freq);
    }
    fclose(f);
    return 0;
#endif
}

int lila_hub_load_devices(LilaHub *hub) {
#if defined(LILA_HUB_BAREMETAL) || defined(_WIN32)
    (void)hub;
    return 0;
#else
    if (!hub || !hub->devices_file[0]) return 0;
    FILE *f = fopen(hub->devices_file, "rb");
    if (!f) return 0;
    char line[4096];
    int loaded = 0;
    while (fgets(line, sizeof(line), f) && hub->edge_count < LILA_HUB_MAX_EDGE_NODES) {
        line[strcspn(line, "\r\n")] = '\0';
        if (!line[0]) continue;
        char *cols[14] = {0};
        int nc = 0;
        char *p = line;
        cols[nc++] = p;
        while (*p && nc < 14) {
            if (*p == '\t') { *p = '\0'; cols[nc++] = p + 1; }
            p++;
        }
        if (nc >= 4 && cols[0][0]) {
            int dup = 0;
            for (int i = 0; i < hub->edge_count; ++i) {
                if (hub->edges[i].active && strcmp(hub->edges[i].node_id, cols[0]) == 0) { dup = 1; break; }
            }
            if (dup) continue;
            LilaEdgeNode *e = &hub->edges[hub->edge_count++];
            memset(e, 0, sizeof(*e));
            e->active = 1;
            snprintf(e->node_id,        sizeof(e->node_id),        "%.63s", cols[0]);
            snprintf(e->device_type,    sizeof(e->device_type),    "%.23s", cols[1][0] ? cols[1] : "smart_device");
            snprintf(e->host,           sizeof(e->host),           "%.127s", cols[2]);
            e->port       = (uint16_t)atoi(cols[3]);
            snprintf(e->relay_host,     sizeof(e->relay_host),     "%.127s", (nc > 4) ? cols[4] : "");
            e->relay_port = (nc > 5) ? (uint16_t)atoi(cols[5]) : 0;
            snprintf(e->transport_mode, sizeof(e->transport_mode), "%.15s", (nc > 6 && cols[6][0]) ? cols[6] : "auto");
            snprintf(e->active_route,   sizeof(e->active_route),   "offline");
            e->last_rtt_ms = -1;
            if (nc > 7) snprintf(e->auth_token, sizeof(e->auth_token), "%s", cols[7]);
            snprintf(e->capabilities, sizeof(e->capabilities), "%s", (nc > 8 && cols[8][0]) ? cols[8] : "command");
            if (nc > 9 && cols[9][0]) {
                snprintf(e->relay_url, sizeof(e->relay_url), "%s", cols[9]);
            } else if (nc > 4 && cols[4][0] && e->relay_port > 0) {
                snprintf(e->relay_url, sizeof(e->relay_url), "http://%s:%u", cols[4], (unsigned)e->relay_port);
            }
            if (nc > 10 && cols[10][0]) snprintf(e->device_name,    sizeof(e->device_name),    "%s", cols[10]);
            if (nc > 11 && cols[11][0]) snprintf(e->device_details, sizeof(e->device_details), "%s", cols[11]);
            if (nc > 12 && cols[12][0]) lila_hub_normalize_medium(cols[12], e->link_medium, sizeof(e->link_medium));
            if (nc > 13 && cols[13][0]) snprintf(e->link_freq,      sizeof(e->link_freq),      "%s", cols[13]);
            loaded++;
        }
    }
    fclose(f);
    return loaded;
#endif
}

#if !defined(LILA_HUB_BAREMETAL) && !defined(_WIN32)
static int http_post_json(const char *host, uint16_t port, const char *path,
                          const char *auth_token, const char *body, int blen,
                          char *out_resp, size_t out_cap) {
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    char pstr[16];
    snprintf(pstr, sizeof(pstr), "%u", (unsigned)port);
    if (getaddrinfo(host, pstr, &hints, &res) != 0 || !res) return -2;

    int fd = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) { freeaddrinfo(res); return -1; }
    struct timeval tv = { 8, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    if (connect(fd, res->ai_addr, res->ai_addrlen) != 0) {
        close(fd);
        freeaddrinfo(res);
        return -3;
    }
    freeaddrinfo(res);

    char req[1536];
    int rlen;
    if (auth_token && auth_token[0]) {
        rlen = snprintf(req, sizeof(req),
            "POST %s HTTP/1.1\r\nHost: %s:%u\r\nAuthorization: Bearer %s\r\n"
            "Content-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
            path, host, (unsigned)port, auth_token, blen, body);
    } else {
        rlen = snprintf(req, sizeof(req),
            "POST %s HTTP/1.1\r\nHost: %s:%u\r\nContent-Type: application/json\r\n"
            "Content-Length: %d\r\nConnection: close\r\n\r\n%s",
            path, host, (unsigned)port, blen, body);
    }
    if (rlen <= 0 || send(fd, req, (size_t)rlen, 0) <= 0) { close(fd); return -4; }

    char raw[4096];
    size_t tot = 0;
    while (tot + 1 < sizeof(raw)) {
        ssize_t n = recv(fd, raw + tot, sizeof(raw) - 1 - tot, 0);
        if (n <= 0) break;
        tot += (size_t)n;
    }
    raw[tot] = '\0';
    close(fd);

    const char *sep = strstr(raw, "\r\n\r\n");
    snprintf(out_resp, out_cap, "%s", sep ? (sep + 4) : raw);
    return 0;
}
#endif

int lila_hub_edge_send_cmd(LilaHub *hub, const char *node_id, const char *action,
                           const char *params_json, char *out_resp, size_t out_cap) {
#if defined(LILA_HUB_BAREMETAL) || defined(_WIN32)
    (void)hub; (void)node_id; (void)action; (void)params_json; (void)out_resp; (void)out_cap;
    return -1;
#else
    LilaEdgeNode *e = NULL;
    if (hub && node_id) {
        for (int i = 0; i < hub->edge_count; ++i) {
            if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) { e = &hub->edges[i]; break; }
        }
    }
    if (!e || !action || !out_resp || out_cap < 16) return -1;

    char body[1024];
    int blen = snprintf(body, sizeof(body), "{\"node_id\":\"%s\",\"action\":\"%s\",\"params\":%s}",
                        e->node_id, action, (params_json && params_json[0]) ? params_json : "{}");
    if (blen <= 0 || (size_t)blen >= sizeof(body)) return -1;

    int allow_local = (strcmp(e->transport_mode, "relay_only") != 0);
    int allow_relay = (strcmp(e->transport_mode, "local_only") != 0);
    int rtt = -1;

    /* 1. Try Close (No-Internet LAN) local_host:local_port first */
    if (allow_local && e->host[0] && e->port > 0 && tcp_probe_ms(e->host, e->port, 350, &rtt) == 0) {
        if (http_post_json(e->host, e->port, "/cmd", e->auth_token, body, blen, out_resp, out_cap) == 0) {
            snprintf(e->transport_mode, sizeof(e->transport_mode), "local_offline");
            snprintf(e->active_route,   sizeof(e->active_route),   "local_offline");
            e->last_rtt_ms = rtt;
            return 0;
        }
    }

    /* 2. Failover to Far (lila-relay) via relay_url (POST /relay/push/<node_id>) */
    if (allow_relay && (e->relay_url[0] || (e->relay_host[0] && e->relay_port > 0))) {
        char r_host[128] = {0}, r_base[128] = {0};
        uint16_t r_port = 0;
        if (e->relay_url[0]) {
            if (parse_relay_url(e->relay_url, r_host, sizeof(r_host), &r_port, r_base, sizeof(r_base)) != 0) {
                snprintf(e->active_route, sizeof(e->active_route), "offline");
                return -2;
            }
        } else {
            snprintf(r_host, sizeof(r_host), "%s", e->relay_host);
            r_port = e->relay_port;
        }
        char cmd_path[256];
        snprintf(cmd_path, sizeof(cmd_path), "%s/relay/push/%s", r_base, e->node_id);
        int rc = http_post_json(r_host, r_port, cmd_path, e->auth_token, body, blen, out_resp, out_cap);
        if (rc == 0) {
            snprintf(e->transport_mode, sizeof(e->transport_mode), "far_relay");
            snprintf(e->active_route,   sizeof(e->active_route),   "far_relay");
            return 0;
        }
        snprintf(e->active_route, sizeof(e->active_route), "offline");
        return rc;
    }

    snprintf(e->active_route, sizeof(e->active_route), "offline");
    return -3;
#endif
}

static void hub_json_esc(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)(src ? src : ""); *p && o + 7 < cap; ++p) {
        if (*p == '"' || *p == '\\') { dst[o++] = '\\'; dst[o++] = (char)*p; }
        else if (*p == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (*p == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (*p == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (*p >= 0x20u) dst[o++] = (char)*p;
    }
    dst[o] = '\0';
}

int lila_hub_devices_json(const LilaHub *hub, char *out_buf, size_t out_cap) {
    if (!hub || !out_buf || out_cap < 64) return -1;
    int total = 0, local_n = 0, relay_n = 0;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (!hub->edges[i].active) continue;
        total++;
        if (strcmp(hub->edges[i].active_route, "local_offline") == 0) local_n++;
        else if (strcmp(hub->edges[i].active_route, "relay_online") == 0 ||
                 strcmp(hub->edges[i].active_route, "far_relay") == 0) relay_n++;
    }
    size_t o = (size_t)snprintf(out_buf, out_cap,
        "{\"summary\":{\"total\":%d,\"close_local\":%d,\"far_relay\":%d},\"devices\":[",
        total, local_n, relay_n);
    int first = 1;
    for (int i = 0; i < hub->edge_count && o + 1100 < out_cap; ++i) {
        const LilaEdgeNode *e = &hub->edges[i];
        if (!e->active) continue;
        char z_node[160], z_type[80], z_host[300], z_rhost[300], z_mode[64], z_route[80], z_caps[300];
        char z_name[192], z_details[320], z_med[96], z_freq[96], z_relay[560];
        hub_json_esc(e->node_id, z_node, sizeof(z_node));
        hub_json_esc(e->device_type, z_type, sizeof(z_type));
        hub_json_esc(e->host, z_host, sizeof(z_host));
        hub_json_esc(e->relay_host, z_rhost, sizeof(z_rhost));
        hub_json_esc(e->transport_mode, z_mode, sizeof(z_mode));
        hub_json_esc(e->active_route, z_route, sizeof(z_route));
        hub_json_esc(e->capabilities, z_caps, sizeof(z_caps));
        hub_json_esc(e->device_name, z_name, sizeof(z_name));
        hub_json_esc(e->device_details, z_details, sizeof(z_details));
        hub_json_esc(e->link_medium, z_med, sizeof(z_med));
        hub_json_esc(e->link_freq, z_freq, sizeof(z_freq));
        hub_json_esc(e->relay_url, z_relay, sizeof(z_relay));
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"node_id\":\"%s\",\"device_type\":\"%s\",\"local_host\":\"%s\",\"local_port\":%u,"
            "\"relay_host\":\"%s\",\"relay_port\":%u,\"relay_url\":\"%s\",\"transport_mode\":\"%s\","
            "\"active_route\":\"%s\",\"rtt_ms\":%d,\"capabilities\":\"%s\","
            "\"device_name\":\"%s\",\"device_details\":\"%s\",\"link_medium\":\"%s\",\"link_freq\":\"%s\"}",
            first ? "" : ",", z_node, z_type, z_host, (unsigned)e->port,
            z_rhost, (unsigned)e->relay_port, z_relay, z_mode,
            z_route, e->last_rtt_ms, z_caps,
            z_name, z_details, z_med, z_freq);
        first = 0;
    }
    snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}

int lila_hub_status_json(const LilaHub *hub, char *out_buf, size_t out_cap) {
    if (!hub || !out_buf || out_cap < 64) return -1;
    size_t o = 0;
    o += (size_t)snprintf(out_buf + o, out_cap - o, "{\"abi_version\":%u,\"modules\":[", LILA_HUB_ABI_VERSION);
    for (int i = 0; i < hub->module_count && o + 128 < out_cap; ++i) {
        const LilaHubModule *m = &hub->modules[i];
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"id\":\"%s\",\"version\":\"%s\",\"kind\":%d}",
            (i > 0) ? "," : "", m->module_id, m->version, (int)m->kind);
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "],\"edge_nodes\":[");
    int first = 1;
    for (int i = 0; i < hub->edge_count && o + 400 < out_cap; ++i) {
        const LilaEdgeNode *e = &hub->edges[i];
        if (!e->active) continue;
        char z_node[160], z_type[80], z_host[300], z_route[80], z_caps[300];
        hub_json_esc(e->node_id, z_node, sizeof(z_node));
        hub_json_esc(e->device_type, z_type, sizeof(z_type));
        hub_json_esc(e->host, z_host, sizeof(z_host));
        hub_json_esc(e->active_route, z_route, sizeof(z_route));
        hub_json_esc(e->capabilities, z_caps, sizeof(z_caps));
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"node_id\":\"%s\",\"device_type\":\"%s\",\"host\":\"%s\",\"port\":%u,"
            "\"active_route\":\"%s\",\"capabilities\":\"%s\"}",
            first ? "" : ",", z_node, z_type, z_host, (unsigned)e->port,
            z_route, z_caps);
        first = 0;
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}
