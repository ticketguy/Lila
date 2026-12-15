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
#    include <netdb.h>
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

#if !defined(LILA_HUB_BAREMETAL) && !defined(_WIN32)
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

int lila_hub_scan_plugins_dir(LilaHub *hub, const char *plugins_dir) {
#if defined(LILA_HUB_BAREMETAL) || defined(_WIN32)
    (void)hub; (void)plugins_dir;
    return 0;
#else
    if (!hub || !plugins_dir || !plugins_dir[0]) return 0;
    DIR *dir = opendir(plugins_dir);
    if (!dir) return 0;
    int found = 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (ent->d_name[0] == '.') continue;
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "%s/%s/lila_plugin.json", plugins_dir, ent->d_name);
        FILE *f = fopen(mpath, "rb");
        if (!f) continue;
        char buf[4096] = {0};
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        if (n == 0) continue;

        char pid[64] = {0}, ver[32] = {0}, nat[256] = {0};
        if (!tiny_json_str(buf, "provider_id", pid, sizeof(pid))) {
            snprintf(pid, sizeof(pid), "%.63s", ent->d_name);
        }
        if (!tiny_json_str(buf, "version", ver, sizeof(ver))) {
            snprintf(ver, sizeof(ver), "1.0.0");
        }
        if (tiny_json_str(buf, "native_lib", nat, sizeof(nat)) && nat[0]) {
            char libpath[1024];
            snprintf(libpath, sizeof(libpath), "%s/%s/%s", plugins_dir, ent->d_name, nat);
            if (lila_hub_load_shared(hub, libpath) == 0) { found++; continue; }
        }
        /* Register manifest-only drop-in plugin entry */
        LilaPluginDescriptorV1 d;
        memset(&d, 0, sizeof(d));
        d.abi_version = LILA_HUB_ABI_VERSION;
        d.kind        = LILA_MOD_PLUGIN;
        d.module_id   = pid;
        d.version     = ver;
        if (lila_hub_register_static(hub, &d, mpath) == 0) found++;
    }
    closedir(dir);
    return found;
#endif
}

int lila_hub_invoke(LilaHub *hub, const char *module_id, const char *action,
                    const char *json_args, char *out_json, size_t out_cap) {
    const LilaHubModule *m = lila_hub_find_module(hub, module_id);
    if (!m || !m->desc.invoke_fn) return -1;
    return m->desc.invoke_fn(action, json_args ? json_args : "{}", out_json, out_cap);
}

int lila_hub_register_edge(LilaHub *hub, const char *node_id, const char *host, uint16_t port,
                           const char *auth_token, const char *capabilities) {
    if (!hub || !node_id || !node_id[0] || !host || !host[0] || port == 0) return -1;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) {
            snprintf(hub->edges[i].host, sizeof(hub->edges[i].host), "%s", host);
            hub->edges[i].port = port;
            return 0;
        }
    }
    if (hub->edge_count >= LILA_HUB_MAX_EDGE_NODES) return -2;
    LilaEdgeNode *e = &hub->edges[hub->edge_count++];
    memset(e, 0, sizeof(*e));
    e->active = 1;
    e->port   = port;
    snprintf(e->node_id, sizeof(e->node_id), "%s", node_id);
    snprintf(e->host,    sizeof(e->host),    "%s", host);
    if (auth_token)   snprintf(e->auth_token, sizeof(e->auth_token), "%s", auth_token);
    snprintf(e->capabilities, sizeof(e->capabilities), "%s",
             capabilities ? capabilities : "gpio_write,gpio_read,sensor_read,command");
    return 0;
}

const LilaEdgeNode *lila_hub_find_edge(const LilaHub *hub, const char *node_id) {
    if (!hub || !node_id) return NULL;
    for (int i = 0; i < hub->edge_count; ++i) {
        if (hub->edges[i].active && strcmp(hub->edges[i].node_id, node_id) == 0) return &hub->edges[i];
    }
    return NULL;
}

int lila_hub_edge_send_cmd(const LilaHub *hub, const char *node_id, const char *action,
                           const char *params_json, char *out_resp, size_t out_cap) {
#if defined(LILA_HUB_BAREMETAL) || defined(_WIN32)
    (void)hub; (void)node_id; (void)action; (void)params_json; (void)out_resp; (void)out_cap;
    return -1;
#else
    const LilaEdgeNode *e = lila_hub_find_edge(hub, node_id);
    if (!e || !action || !out_resp || out_cap < 16) return -1;

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct timeval tv = { 5, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(e->port);
    if (inet_pton(AF_INET, e->host, &addr.sin_addr) != 1) {
        close(fd);
        return -2;
    }
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -3;
    }

    char body[1024];
    int blen = snprintf(body, sizeof(body), "{\"node_id\":\"%s\",\"action\":\"%s\",\"params\":%s}",
                        e->node_id, action, (params_json && params_json[0]) ? params_json : "{}");
    char req[1536];
    int rlen;
    if (e->auth_token[0]) {
        rlen = snprintf(req, sizeof(req),
            "POST /cmd HTTP/1.1\r\nHost: %s:%u\r\nAuthorization: Bearer %s\r\n"
            "Content-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
            e->host, (unsigned)e->port, e->auth_token, blen, body);
    } else {
        rlen = snprintf(req, sizeof(req),
            "POST /cmd HTTP/1.1\r\nHost: %s:%u\r\nContent-Type: application/json\r\n"
            "Content-Length: %d\r\nConnection: close\r\n\r\n%s",
            e->host, (unsigned)e->port, blen, body);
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
#endif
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
    for (int i = 0; i < hub->edge_count && o + 160 < out_cap; ++i) {
        const LilaEdgeNode *e = &hub->edges[i];
        o += (size_t)snprintf(out_buf + o, out_cap - o,
            "%s{\"node_id\":\"%s\",\"host\":\"%s\",\"port\":%u,\"capabilities\":\"%s\"}",
            (i > 0) ? "," : "", e->node_id, e->host, (unsigned)e->port, e->capabilities);
    }
    o += (size_t)snprintf(out_buf + o, out_cap - o, "]}");
    return (int)o;
}
