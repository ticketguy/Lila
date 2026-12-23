#define WIN32_LEAN_AND_MEAN
#define SECURITY_WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <wincrypt.h>
#include <security.h>
#include <schannel.h>
#include <iphlpapi.h>

#ifndef SP_PROT_TLS1_2_SERVER
#define SP_PROT_TLS1_2_SERVER 0x00000400
#endif

#include "lila_companion_srv.h"
#include "../lila_companion_web.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct {
    LilaCompanionDaemonFn daemon_fn;
    SOCKET                listen_sock;
    HANDLE                thread;
    CRITICAL_SECTION      lock;
    int                   lock_init;
    volatile LONG         running;
    unsigned short        port;
    char                  lan_ip[64];
    char                  hostname_local[128];
    char                  ips[8][64];
    struct {
        char ip[64];
        char medium[24];
        char freq[24];
        char iface[64];
    }                     ip_info[8];
    int                   ip_count;
    int                   ip_idx;
    char                  token[24];
    HCERTSTORE            cert_store;
    PCCERT_CONTEXT        cert_ctx;
    CredHandle            tls_cred;
    int                   tls_ready;
    struct { char cmd[32]; char text[2048]; } cmd_q[16];
    int                   cmd_head;
    int                   cmd_count;
    char                  theme_mode[16];
    char                  palette_name[24];
    void                (*chat_sync_cb)(const char *user_msg, const char *ai_reply);
    struct {
        char     id[16];
        char     name[128];
        char     path[MAX_PATH];
        uint64_t size;
    } shared_files[16];
    int                   shared_next;
} g_srv;

static void json_esc_str(const char *s, char *out, size_t cap) {
    if (!out || cap == 0) return;
    size_t j = 0;
    for (size_t i = 0; s && s[i] && j + 7 < cap; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { out[j++] = '\\'; out[j++] = (char)c; }
        else if (c == '\n') { out[j++] = '\\'; out[j++] = 'n'; }
        else if (c == '\r') { out[j++] = '\\'; out[j++] = 'r'; }
        else if (c == '\t') { out[j++] = '\\'; out[j++] = 't'; }
        else if (c >= 0x20) { out[j++] = (char)c; }
    }
    out[j] = '\0';
}

static void init_tls_server_cred(void) {
    if (g_srv.tls_ready) return;
    HCERTSTORE store = CertOpenStore(CERT_STORE_PROV_SYSTEM_W, 0, 0,
                                     CERT_SYSTEM_STORE_CURRENT_USER, L"MY");
    if (!store) return;

    PCCERT_CONTEXT cert = CertFindCertificateInStore(
        store, X509_ASN_ENCODING | PKCS_7_ASN_ENCODING, 0,
        CERT_FIND_SUBJECT_STR_W, L"LilaCompanion", NULL);

    if (!cert) {
        HCRYPTPROV hProv = 0;
        if (!CryptAcquireContextW(&hProv, L"LilaCompanionTLSKey",
                                  MS_ENH_RSA_AES_PROV_W, PROV_RSA_AES, CRYPT_NEWKEYSET)) {
            if (GetLastError() == (DWORD)NTE_EXISTS) {
                (void)CryptAcquireContextW(&hProv, L"LilaCompanionTLSKey",
                                           MS_ENH_RSA_AES_PROV_W, PROV_RSA_AES, 0);
            }
        }
        if (hProv) {
            HCRYPTKEY hKey = 0;
            if (!CryptGetUserKey(hProv, AT_KEYEXCHANGE, &hKey)) {
                (void)CryptGenKey(hProv, AT_KEYEXCHANGE, (2048u << 16) | CRYPT_EXPORTABLE, &hKey);
            }
            if (hKey) CryptDestroyKey(hKey);

            DWORD subj_len = 0;
            if (CertStrToNameW(X509_ASN_ENCODING, L"CN=LilaCompanion",
                               CERT_X500_NAME_STR, NULL, NULL, &subj_len, NULL) && subj_len > 0) {
                BYTE *subj_buf = (BYTE *)malloc(subj_len);
                if (subj_buf && CertStrToNameW(X509_ASN_ENCODING, L"CN=LilaCompanion",
                                               CERT_X500_NAME_STR, NULL, subj_buf, &subj_len, NULL)) {
                    CERT_NAME_BLOB subjBlob = { subj_len, subj_buf };
                    CRYPT_KEY_PROV_INFO kpi;
                    memset(&kpi, 0, sizeof(kpi));
                    kpi.pwszContainerName = (LPWSTR)L"LilaCompanionTLSKey";
                    kpi.pwszProvName = (LPWSTR)MS_ENH_RSA_AES_PROV_W;
                    kpi.dwProvType = PROV_RSA_AES;
                    kpi.dwKeySpec = AT_KEYEXCHANGE;

                    CRYPT_ALGORITHM_IDENTIFIER sigAlg;
                    memset(&sigAlg, 0, sizeof(sigAlg));
                    sigAlg.pszObjId = (LPSTR)szOID_RSA_SHA256RSA;

                    SYSTEMTIME stNow, stExp;
                    GetSystemTime(&stNow);
                    stExp = stNow;
                    stExp.wYear += 5;

                    PCCERT_CONTEXT tmp = CertCreateSelfSignCertificate(
                        hProv, &subjBlob, 0, &kpi, &sigAlg, &stNow, &stExp, NULL);
                    if (tmp) {
                        (void)CertAddCertificateContextToStore(
                            store, tmp, CERT_STORE_ADD_REPLACE_EXISTING, &cert);
                        CertFreeCertificateContext(tmp);
                    }
                }
                free(subj_buf);
            }
            CryptReleaseContext(hProv, 0);
        }
    }

    if (!cert) {
        CertCloseStore(store, 0);
        return;
    }

    SCHANNEL_CRED sc;
    memset(&sc, 0, sizeof(sc));
    sc.dwVersion = SCHANNEL_CRED_VERSION;
    sc.cCreds = 1;
    sc.paCred = &cert;
    sc.grbitEnabledProtocols = SP_PROT_TLS1_2_SERVER;
    sc.dwFlags = SCH_CRED_NO_DEFAULT_CREDS;

    if (AcquireCredentialsHandleW(NULL, (LPWSTR)UNISP_NAME_W, SECPKG_CRED_INBOUND,
                                  NULL, &sc, NULL, NULL, &g_srv.tls_cred, NULL) == SEC_E_OK) {
        g_srv.cert_store = store;
        g_srv.cert_ctx = cert;
        g_srv.tls_ready = 1;
    } else {
        CertFreeCertificateContext(cert);
        CertCloseStore(store, 0);
    }
}

static void gen_pair_token(char out[24]) {
    unsigned char raw[6] = {0};
    HCRYPTPROV prov = 0;
    if (CryptAcquireContextW(&prov, NULL, NULL, PROV_RSA_FULL, CRYPT_VERIFYCONTEXT)) {
        CryptGenRandom(prov, sizeof(raw), raw);
        CryptReleaseContext(prov, 0);
    } else {
        ULONGLONG t = GetTickCount64() ^ ((ULONGLONG)GetCurrentProcessId() << 16);
        for (int i = 0; i < 6; ++i) {
            t = t * 6364136223846793005ULL + 1ULL;
            raw[i] = (unsigned char)((t >> 32) & 0xFFu);
        }
    }
    snprintf(out, 24, "%02x%02x%02x%02x%02x%02x",
             raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]);
}

static void get_pair_token_path(char out[MAX_PATH]) {
    const char *la = getenv("LOCALAPPDATA");
    if (la && la[0]) {
        snprintf(out, MAX_PATH, "%s\\LilaDesktop\\NativeIsland\\pair_token.txt", la);
    } else {
        snprintf(out, MAX_PATH, "pair_token.txt");
    }
}

static int load_pair_token(char out[24]) {
    char path[MAX_PATH];
    get_pair_token_path(path);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char buf[32] = {0};
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    while (n > 0 && (buf[n - 1] == '\r' || buf[n - 1] == '\n' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    if (n != 12) return -1;
    for (size_t i = 0; i < 12; ++i) {
        if (!isxdigit((unsigned char)buf[i])) return -1;
    }
    snprintf(out, 24, "%s", buf);
    return 0;
}

static void save_pair_token(const char *tok) {
    if (!tok || !tok[0]) return;
    char path[MAX_PATH];
    get_pair_token_path(path);
    FILE *f = fopen(path, "wb");
    if (f) {
        fprintf(f, "%s\n", tok);
        fclose(f);
    }
}

static int is_usable_ipv4(const char *ip) {
    if (!ip || !ip[0]) return 0;
    if (strncmp(ip, "127.", 4) == 0) return 0;
    if (strncmp(ip, "169.254.", 8) == 0) return 0;
    if (strcmp(ip, "0.0.0.0") == 0) return 0;
    return 1;
}

typedef struct {
    char ip[64];
    char medium[24];
    char freq[24];
    char iface[64];
} LanIpCandidate;

static void wcs_to_lower_ascii(const wchar_t *ws, char *out, size_t cap) {
    if (!out || cap == 0) return;
    size_t j = 0;
    for (size_t i = 0; ws && ws[i] && j + 1 < cap; ++i) {
        wchar_t wc = ws[i];
        char c = (wc >= 32 && wc < 127) ? (char)tolower((int)wc) : ' ';
        out[j++] = c;
    }
    out[j] = '\0';
}

static int is_virtual_adapter_desc(const char *low_desc) {
    return strstr(low_desc, "vethernet") != NULL ||
           strstr(low_desc, "wsl") != NULL ||
           strstr(low_desc, "hyper-v") != NULL ||
           strstr(low_desc, "virtualbox") != NULL ||
           strstr(low_desc, "vmware") != NULL ||
           strstr(low_desc, "loopback") != NULL;
}

static void classify_adapter_desc(const char *ip, const char *low_desc, ULONG if_type,
                                  char medium[24], char freq[24]) {
    if (strcmp(ip, "192.168.137.1") == 0 ||
        strstr(low_desc, "wi-fi direct") != NULL ||
        strstr(low_desc, "hosted network") != NULL ||
        strstr(low_desc, "mobile hotspot") != NULL) {
        snprintf(medium, 24, "hotspot");
        snprintf(freq, 24, "2.4/5 GHz AP");
    } else if (strstr(low_desc, "bluetooth") != NULL || strstr(low_desc, "pan") != NULL) {
        snprintf(medium, 24, "bluetooth");
        snprintf(freq, 24, "2.4 GHz BT");
    } else if (strstr(low_desc, "rndis") != NULL || strstr(low_desc, "usb") != NULL ||
               strstr(low_desc, "android") != NULL || strstr(low_desc, "apple mobile") != NULL) {
        snprintf(medium, 24, "usb_tether");
        snprintf(freq, 24, "USB");
    } else if (if_type == 71 || strstr(low_desc, "wi-fi") != NULL || strstr(low_desc, "wireless") != NULL) {
        snprintf(medium, 24, "wifi");
        snprintf(freq, 24, "2.4/5 GHz");
    } else {
        snprintf(medium, 24, "ethernet");
        snprintf(freq, 24, "LAN");
    }
}

static void add_unique_cand(LanIpCandidate list[8], int *cnt, const LanIpCandidate *cand) {
    if (!cand || !is_usable_ipv4(cand->ip) || *cnt >= 8) return;
    for (int i = 0; i < *cnt; ++i) {
        if (strcmp(list[i].ip, cand->ip) == 0) return;
    }
    list[*cnt] = *cand;
    (*cnt)++;
}

static void detect_lan_ips(void) {
    LanIpCandidate raw[8];
    int raw_cnt = 0;
    memset(raw, 0, sizeof(raw));
    char probe_ip[64] = {0};

    char host[128] = {0};
    if (gethostname(host, sizeof(host) - 1) == 0 && host[0]) {
        snprintf(g_srv.hostname_local, sizeof(g_srv.hostname_local), "%s.local", host);
    }

    const char *probes[2] = { "192.168.1.1", "8.8.8.8" };
    for (int p = 0; p < 2; ++p) {
        SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
        if (s == INVALID_SOCKET) continue;
        struct sockaddr_in dst;
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(53);
        inet_pton(AF_INET, probes[p], &dst.sin_addr);
        if (connect(s, (struct sockaddr *)&dst, sizeof(dst)) == 0) {
            struct sockaddr_in loc;
            int loc_len = (int)sizeof(loc);
            if (getsockname(s, (struct sockaddr *)&loc, &loc_len) == 0) {
                char buf[64] = {0};
                if (inet_ntop(AF_INET, &loc.sin_addr, buf, sizeof(buf)) && is_usable_ipv4(buf)) {
                    if (!probe_ip[0]) snprintf(probe_ip, sizeof(probe_ip), "%s", buf);
                }
            }
        }
        closesocket(s);
    }

    HMODULE hIph = LoadLibraryA("iphlpapi.dll");
    if (hIph) {
        typedef ULONG (WINAPI *pfn_GAA)(ULONG, ULONG, PVOID, PIP_ADAPTER_ADDRESSES, PULONG);
        pfn_GAA gaa = NULL;
        FARPROC fp = GetProcAddress(hIph, "GetAdaptersAddresses");
        if (fp) {
            memcpy(&gaa, &fp, sizeof(fp));
            ULONG bufsz = 16384;
            PIP_ADAPTER_ADDRESSES addrs = (PIP_ADAPTER_ADDRESSES)malloc(bufsz);
            if (addrs && gaa(AF_INET, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER,
                             NULL, addrs, &bufsz) == ERROR_SUCCESS) {
                for (PIP_ADAPTER_ADDRESSES a = addrs; a; a = a->Next) {
                    if (a->OperStatus != IfOperStatusUp || a->IfType == IF_TYPE_SOFTWARE_LOOPBACK) continue;
                    char low_desc[128] = {0};
                    wcs_to_lower_ascii(a->Description, low_desc, sizeof(low_desc));
                    if (is_virtual_adapter_desc(low_desc)) continue;
                    for (PIP_ADAPTER_UNICAST_ADDRESS ua = a->FirstUnicastAddress; ua; ua = ua->Next) {
                        if (!ua->Address.lpSockaddr || ua->Address.lpSockaddr->sa_family != AF_INET) continue;
                        struct sockaddr_in *sin = (struct sockaddr_in *)ua->Address.lpSockaddr;
                        LanIpCandidate cand;
                        memset(&cand, 0, sizeof(cand));
                        if (inet_ntop(AF_INET, &sin->sin_addr, cand.ip, sizeof(cand.ip)) && is_usable_ipv4(cand.ip)) {
                            classify_adapter_desc(cand.ip, low_desc, a->IfType, cand.medium, cand.freq);
                            snprintf(cand.iface, sizeof(cand.iface), "%s", low_desc);
                            add_unique_cand(raw, &raw_cnt, &cand);
                        }
                    }
                }
            }
            free(addrs);
        }
        FreeLibrary(hIph);
    }

    if (raw_cnt == 0) {
        if (probe_ip[0]) {
            LanIpCandidate cand;
            memset(&cand, 0, sizeof(cand));
            snprintf(cand.ip, sizeof(cand.ip), "%s", probe_ip);
            classify_adapter_desc(cand.ip, "", 71, cand.medium, cand.freq);
            add_unique_cand(raw, &raw_cnt, &cand);
        }
        if (host[0]) {
            struct addrinfo hints, *res = NULL;
            memset(&hints, 0, sizeof(hints));
            hints.ai_family = AF_INET;
            if (getaddrinfo(host, NULL, &hints, &res) == 0 && res) {
                for (struct addrinfo *it = res; it; it = it->ai_next) {
                    struct sockaddr_in *sin = (struct sockaddr_in *)it->ai_addr;
                    LanIpCandidate cand;
                    memset(&cand, 0, sizeof(cand));
                    if (inet_ntop(AF_INET, &sin->sin_addr, cand.ip, sizeof(cand.ip))) {
                        classify_adapter_desc(cand.ip, "", 0, cand.medium, cand.freq);
                        add_unique_cand(raw, &raw_cnt, &cand);
                    }
                }
                freeaddrinfo(res);
            }
        }
    }

    /* Order: 1) Default-route LAN/Wi-Fi, 2) Windows Mobile Hotspot (192.168.137.1), 3) Others */
    LanIpCandidate ordered[8];
    int out_cnt = 0;
    memset(ordered, 0, sizeof(ordered));
    if (probe_ip[0]) {
        for (int i = 0; i < raw_cnt; ++i) {
            if (strcmp(raw[i].ip, probe_ip) == 0) {
                add_unique_cand(ordered, &out_cnt, &raw[i]);
                break;
            }
        }
    }
    for (int i = 0; i < raw_cnt; ++i) {
        if (strcmp(raw[i].ip, "192.168.137.1") == 0) add_unique_cand(ordered, &out_cnt, &raw[i]);
    }
    for (int i = 0; i < raw_cnt; ++i) {
        add_unique_cand(ordered, &out_cnt, &raw[i]);
    }
    if (out_cnt == 0) {
        snprintf(ordered[0].ip, 64, "127.0.0.1");
        snprintf(ordered[0].medium, 24, "local");
        snprintf(ordered[0].freq, 24, "loopback");
        out_cnt = 1;
    }
    g_srv.ip_count = out_cnt;
    for (int i = 0; i < out_cnt; ++i) {
        snprintf(g_srv.ips[i], 64, "%s", ordered[i].ip);
        snprintf(g_srv.ip_info[i].ip, 64, "%s", ordered[i].ip);
        snprintf(g_srv.ip_info[i].medium, 24, "%s", ordered[i].medium);
        snprintf(g_srv.ip_info[i].freq, 24, "%s", ordered[i].freq);
        snprintf(g_srv.ip_info[i].iface, 64, "%s", ordered[i].iface);
    }
    if (g_srv.ip_idx < 0 || g_srv.ip_idx >= g_srv.ip_count) g_srv.ip_idx = 0;
    snprintf(g_srv.lan_ip, sizeof(g_srv.lan_ip), "%s", g_srv.ips[g_srv.ip_idx]);
}

static void lookup_ip_medium(const char *ip, char med[24], char freq[24]) {
    EnterCriticalSection(&g_srv.lock);
    for (int i = 0; i < g_srv.ip_count; ++i) {
        if (strcmp(g_srv.ip_info[i].ip, ip) == 0) {
            snprintf(med, 24, "%s", g_srv.ip_info[i].medium);
            snprintf(freq, 24, "%s", g_srv.ip_info[i].freq);
            LeaveCriticalSection(&g_srv.lock);
            return;
        }
    }
    LeaveCriticalSection(&g_srv.lock);
    classify_adapter_desc(ip ? ip : "", "", 0, med, freq);
}

typedef struct {
    SOCKET                    s;
    int                       is_tls;
    int                       has_ctxt;
    CtxtHandle                ctxt;
    SecPkgContext_StreamSizes sizes;
    uint8_t                   enc_buf[32768];
    size_t                    enc_len;
    uint8_t                   dec_buf[32768];
    size_t                    dec_pos;
    size_t                    dec_len;
} CompConn;

static int raw_send_all(SOCKET s, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, data + sent, (int)(len - sent), 0);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int comp_tls_accept(CompConn *cc) {
    SECURITY_STATUS st = SEC_E_INCOMPLETE_MESSAGE;
    while (1) {
        if (st == SEC_E_INCOMPLETE_MESSAGE || cc->enc_len == 0) {
            if (cc->enc_len >= sizeof(cc->enc_buf)) return -1;
            int n = recv(cc->s, (char *)cc->enc_buf + cc->enc_len,
                         (int)(sizeof(cc->enc_buf) - cc->enc_len), 0);
            if (n <= 0) return -1;
            cc->enc_len += (size_t)n;
        }

        SecBuffer inBufs[2];
        inBufs[0].BufferType = SECBUFFER_TOKEN;
        inBufs[0].cbBuffer = (unsigned long)cc->enc_len;
        inBufs[0].pvBuffer = cc->enc_buf;
        inBufs[1].BufferType = SECBUFFER_EMPTY;
        inBufs[1].cbBuffer = 0;
        inBufs[1].pvBuffer = NULL;
        SecBufferDesc inDesc = { SECBUFFER_VERSION, 2, inBufs };

        SecBuffer outBufs[1];
        outBufs[0].BufferType = SECBUFFER_TOKEN;
        outBufs[0].cbBuffer = 0;
        outBufs[0].pvBuffer = NULL;
        SecBufferDesc outDesc = { SECBUFFER_VERSION, 1, outBufs };

        DWORD attrs = 0;
        DWORD req = ASC_REQ_STREAM | ASC_REQ_REPLAY_DETECT |
                    ASC_REQ_SEQUENCE_DETECT | ASC_REQ_CONFIDENTIALITY |
                    ASC_REQ_ALLOCATE_MEMORY;
        st = AcceptSecurityContext(&g_srv.tls_cred,
                                   cc->has_ctxt ? &cc->ctxt : NULL,
                                   &inDesc, req, 0, &cc->ctxt,
                                   &outDesc, &attrs, NULL);
        if (st == SEC_E_OK || st == SEC_I_CONTINUE_NEEDED) cc->has_ctxt = 1;

        if (outBufs[0].pvBuffer && outBufs[0].cbBuffer > 0) {
            int sret = raw_send_all(cc->s, (const char *)outBufs[0].pvBuffer, outBufs[0].cbBuffer);
            FreeContextBuffer(outBufs[0].pvBuffer);
            if (sret != 0) return -1;
        }

        if (st == SEC_E_INCOMPLETE_MESSAGE) continue;

        if (inBufs[1].BufferType == SECBUFFER_EXTRA && inBufs[1].cbBuffer > 0 &&
            inBufs[1].cbBuffer <= cc->enc_len) {
            size_t extra = inBufs[1].cbBuffer;
            memmove(cc->enc_buf, cc->enc_buf + (cc->enc_len - extra), extra);
            cc->enc_len = extra;
        } else if (st != SEC_E_INCOMPLETE_MESSAGE) {
            cc->enc_len = 0;
        }

        if (st == SEC_E_OK) {
            if (QueryContextAttributesW(&cc->ctxt, SECPKG_ATTR_STREAM_SIZES, &cc->sizes) != SEC_E_OK) {
                return -1;
            }
            cc->is_tls = 1;
            return 0;
        }
        if (st != SEC_I_CONTINUE_NEEDED) return -1;
    }
}

static int comp_recv(CompConn *cc, char *out, int cap) {
    if (!cc || !out || cap <= 0) return -1;
    if (!cc->is_tls) return recv(cc->s, out, cap, 0);

    while (1) {
        if (cc->dec_pos < cc->dec_len) {
            size_t avail = cc->dec_len - cc->dec_pos;
            size_t take = avail < (size_t)cap ? avail : (size_t)cap;
            memcpy(out, cc->dec_buf + cc->dec_pos, take);
            cc->dec_pos += take;
            if (cc->dec_pos == cc->dec_len) { cc->dec_pos = 0; cc->dec_len = 0; }
            return (int)take;
        }

        if (cc->enc_len > 0) {
            SecBuffer bufs[4];
            bufs[0].BufferType = SECBUFFER_DATA;
            bufs[0].cbBuffer = (unsigned long)cc->enc_len;
            bufs[0].pvBuffer = cc->enc_buf;
            for (int i = 1; i < 4; ++i) {
                bufs[i].BufferType = SECBUFFER_EMPTY;
                bufs[i].cbBuffer = 0;
                bufs[i].pvBuffer = NULL;
            }
            SecBufferDesc desc = { SECBUFFER_VERSION, 4, bufs };
            SECURITY_STATUS st = DecryptMessage(&cc->ctxt, &desc, 0, NULL);
            if (st == SEC_E_OK || st == SEC_I_RENEGOTIATE) {
                for (int i = 0; i < 4; ++i) {
                    if (bufs[i].BufferType == SECBUFFER_DATA && bufs[i].cbBuffer > 0) {
                        size_t dlen = bufs[i].cbBuffer;
                        if (dlen > sizeof(cc->dec_buf)) dlen = sizeof(cc->dec_buf);
                        memcpy(cc->dec_buf, bufs[i].pvBuffer, dlen);
                        cc->dec_pos = 0;
                        cc->dec_len = dlen;
                    }
                }
                int has_extra = 0;
                for (int i = 0; i < 4; ++i) {
                    if (bufs[i].BufferType == SECBUFFER_EXTRA && bufs[i].cbBuffer > 0) {
                        size_t ex = bufs[i].cbBuffer;
                        memmove(cc->enc_buf, cc->enc_buf + (cc->enc_len - ex), ex);
                        cc->enc_len = ex;
                        has_extra = 1;
                        break;
                    }
                }
                if (!has_extra) cc->enc_len = 0;
                if (cc->dec_len > 0) continue;
            } else if (st == SEC_I_CONTEXT_EXPIRED) {
                return 0;
            } else if (st != SEC_E_INCOMPLETE_MESSAGE) {
                return -1;
            }
        }

        if (cc->enc_len >= sizeof(cc->enc_buf)) return -1;
        int n = recv(cc->s, (char *)cc->enc_buf + cc->enc_len,
                     (int)(sizeof(cc->enc_buf) - cc->enc_len), 0);
        if (n <= 0) return n;
        cc->enc_len += (size_t)n;
    }
}

static int comp_send_all(CompConn *cc, const char *data, size_t len) {
    if (!data || len == 0) return 0;
    if (!cc->is_tls) return raw_send_all(cc->s, data, len);

    size_t max_msg = cc->sizes.cbMaximumMessage ? cc->sizes.cbMaximumMessage : 16384;
    size_t pkt_cap = cc->sizes.cbHeader + max_msg + cc->sizes.cbTrailer;
    uint8_t *pkt = (uint8_t *)malloc(pkt_cap);
    if (!pkt) return -1;

    size_t off = 0;
    int rc = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > max_msg) chunk = max_msg;
        memcpy(pkt + cc->sizes.cbHeader, data + off, chunk);

        SecBuffer bufs[4];
        bufs[0].BufferType = SECBUFFER_STREAM_HEADER;
        bufs[0].cbBuffer = cc->sizes.cbHeader;
        bufs[0].pvBuffer = pkt;
        bufs[1].BufferType = SECBUFFER_DATA;
        bufs[1].cbBuffer = (unsigned long)chunk;
        bufs[1].pvBuffer = pkt + cc->sizes.cbHeader;
        bufs[2].BufferType = SECBUFFER_STREAM_TRAILER;
        bufs[2].cbBuffer = cc->sizes.cbTrailer;
        bufs[2].pvBuffer = pkt + cc->sizes.cbHeader + chunk;
        bufs[3].BufferType = SECBUFFER_EMPTY;
        bufs[3].cbBuffer = 0;
        bufs[3].pvBuffer = NULL;
        SecBufferDesc desc = { SECBUFFER_VERSION, 4, bufs };

        if (EncryptMessage(&cc->ctxt, 0, &desc, 0) != SEC_E_OK) { rc = -1; break; }
        size_t out_len = bufs[0].cbBuffer + bufs[1].cbBuffer + bufs[2].cbBuffer;
        if (raw_send_all(cc->s, (const char *)pkt, out_len) != 0) { rc = -1; break; }
        off += chunk;
    }
    free(pkt);
    return rc;
}

static void send_http_ex(CompConn *cc, int code, const char *status,
                         const char *ctype, const char *extra_hdr,
                         const char *body, size_t body_len) {
    char hdr[768];
    int hlen = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Cache-Control: no-store\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        code, status, ctype, body_len, extra_hdr ? extra_hdr : ""
    );
    if (hlen > 0) (void)comp_send_all(cc, hdr, (size_t)hlen);
    if (body && body_len > 0) (void)comp_send_all(cc, body, body_len);
}

static void send_http(CompConn *cc, int code, const char *status,
                      const char *ctype, const char *body, size_t body_len) {
    send_http_ex(cc, code, status, ctype, NULL, body, body_len);
}

static int ci_header_value(const char *req, const char *name, char *out, size_t cap) {
    size_t nlen = strlen(name);
    const char *p = req;
    while (p && *p) {
        const char *eol = strstr(p, "\r\n");
        if (!eol || eol == p) break;
        if ((size_t)(eol - p) > nlen + 1) {
            int match = 1;
            for (size_t i = 0; i < nlen; ++i) {
                if (tolower((unsigned char)p[i]) != tolower((unsigned char)name[i])) {
                    match = 0;
                    break;
                }
            }
            if (match && p[nlen] == ':') {
                const char *v = p + nlen + 1;
                while (v < eol && (*v == ' ' || *v == '\t')) ++v;
                size_t vlen = (size_t)(eol - v);
                if (vlen >= cap) vlen = cap - 1;
                memcpy(out, v, vlen);
                out[vlen] = '\0';
                return 1;
            }
        }
        p = eol + 2;
    }
    return 0;
}

static void extract_json_str(const char *json, const char *key, char *out, size_t cap, const char *defval) {
    snprintf(out, cap, "%s", defval ? defval : "");
    if (!json || !key) return;
    char pat[80];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == ':')) ++p;
    if (*p != '"') return;
    ++p;
    size_t i = 0;
    while (*p && *p != '"' && i + 1 < cap) {
        if (*p == '\\' && p[1]) ++p;
        out[i++] = *p++;
    }
    out[i] = '\0';
}

static void handle_client(SOCKET c, const char *peer_ip) {
    DWORD tv = 15000;
    setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof(tv));

    CompConn *cc = (CompConn *)calloc(1, sizeof(CompConn));
    if (!cc) { closesocket(c); return; }
    cc->s = c;

    if (g_srv.tls_ready) {
        char peek_b = 0;
        int pn = recv(c, &peek_b, 1, MSG_PEEK);
        if (pn == 1 && (unsigned char)peek_b == 0x16) {
            if (comp_tls_accept(cc) != 0) {
                if (cc->has_ctxt) DeleteSecurityContext(&cc->ctxt);
                free(cc);
                closesocket(c);
                return;
            }
        }
    }

    char *buf = (char *)malloc(4194304);
    if (!buf) {
        if (cc->has_ctxt) DeleteSecurityContext(&cc->ctxt);
        free(cc);
        closesocket(c);
        return;
    }

    int total = 0;
    int hdr_end = -1;
    int content_len = 0;
    while (total < 4194303) {
        int n = comp_recv(cc, buf + total, 4194303 - total);
        if (n <= 0) break;
        total += n;
        buf[total] = '\0';
        if (hdr_end < 0) {
            char *e = strstr(buf, "\r\n\r\n");
            if (e) {
                hdr_end = (int)(e - buf) + 4;
                char cl[32] = {0};
                if (ci_header_value(buf, "Content-Length", cl, sizeof(cl))) {
                    content_len = atoi(cl);
                    if (content_len < 0) content_len = 0;
                    if (content_len > 4000000) content_len = 4000000;
                }
            }
        }
        if (hdr_end >= 0 && total >= hdr_end + content_len) break;
    }

    if (total <= 0 || hdr_end < 0) {
        free(buf);
        if (cc->has_ctxt) DeleteSecurityContext(&cc->ctxt);
        free(cc);
        closesocket(c);
        return;
    }

    char method[16] = {0}, target[256] = {0};
    if (sscanf(buf, "%15s %255s", method, target) != 2) {
        free(buf);
        if (cc->has_ctxt) DeleteSecurityContext(&cc->ctxt);
        free(cc);
        closesocket(c);
        return;
    }

    if (!cc->is_tls && g_srv.tls_ready && strcmp(peer_ip, "127.0.0.1") != 0 && strcmp(method, "GET") == 0) {
        char host_hdr[128] = {0};
        if (!ci_header_value(buf, "Host", host_hdr, sizeof(host_hdr)) || !host_hdr[0]) {
            snprintf(host_hdr, sizeof(host_hdr), "%s:%u", g_srv.lan_ip, (unsigned)g_srv.port);
        }
        char redir[512];
        snprintf(redir, sizeof(redir), "Location: https://%s%s\r\n", host_hdr, target);
        send_http_ex(cc, 302, "Found", "text/plain", redir, "Upgrade to HTTPS", 16);
        free(buf);
        if (cc->has_ctxt) DeleteSecurityContext(&cc->ctxt);
        free(cc);
        closesocket(c);
        return;
    }

    char path[256] = {0}, query[128] = {0};
    char *q = strchr(target, '?');
    if (q) {
        size_t plen = (size_t)(q - target);
        if (plen >= sizeof(path)) plen = sizeof(path) - 1;
        memcpy(path, target, plen);
        path[plen] = '\0';
        snprintf(query, sizeof(query), "%s", q + 1);
    } else {
        snprintf(path, sizeof(path), "%s", target);
    }

    const char *body = buf + hdr_end;

    char cur_tok[24] = {0};
    EnterCriticalSection(&g_srv.lock);
    snprintf(cur_tok, sizeof(cur_tok), "%s", g_srv.token);
    LeaveCriticalSection(&g_srv.lock);

    char hdr_tok[64] = {0};
    (void)ci_header_value(buf, "X-Lila-Pair", hdr_tok, sizeof(hdr_tok));

    char qp_tok[64] = {0};
    const char *pt = strstr(query, "pair=");
    if (pt) {
        pt += 5;
        size_t i = 0;
        while (*pt && *pt != '&' && i + 1 < sizeof(qp_tok)) qp_tok[i++] = *pt++;
        qp_tok[i] = '\0';
    }

    char cookie_hdr[256] = {0}, cookie_tok[64] = {0};
    if (ci_header_value(buf, "Cookie", cookie_hdr, sizeof(cookie_hdr))) {
        const char *cp = strstr(cookie_hdr, "lila_pair=");
        if (cp) {
            cp += 10;
            size_t i = 0;
            while (*cp && *cp != ';' && *cp != ' ' && i + 1 < sizeof(cookie_tok)) {
                cookie_tok[i++] = *cp++;
            }
            cookie_tok[i] = '\0';
        }
    }

    int authed = (strcmp(hdr_tok, cur_tok) == 0) ||
                 (strcmp(qp_tok, cur_tok) == 0) ||
                 (strcmp(cookie_tok, cur_tok) == 0);

    if (strcmp(method, "GET") == 0 && strcmp(path, "/manifest.json") == 0) {
        send_http(cc, 200, "OK", "application/manifest+json; charset=utf-8",
                  LILA_COMPANION_MANIFEST_JSON, sizeof(LILA_COMPANION_MANIFEST_JSON) - 1);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/") == 0) {
        if (!authed) {
            send_http(cc, 401, "Unauthorized", "text/html; charset=utf-8",
                      LILA_COMPANION_UNAUTHORIZED_HTML, sizeof(LILA_COMPANION_UNAUTHORIZED_HTML) - 1);
        } else {
            char set_ck[160] = {0};
            if (strcmp(qp_tok, cur_tok) == 0) {
                snprintf(set_ck, sizeof(set_ck),
                         "Set-Cookie: lila_pair=%s; Path=/; Max-Age=2592000; SameSite=Lax\r\n",
                         cur_tok);
            }
            send_http_ex(cc, 200, "OK", "text/html; charset=utf-8",
                         set_ck[0] ? set_ck : NULL,
                         LILA_COMPANION_HTML, sizeof(LILA_COMPANION_HTML) - 1);
        }
    } else if (strncmp(path, "/api/", 5) == 0) {
        if (!authed) {
            const char *err = "{\"error\":\"unauthorized_pair_token\"}";
            send_http(cc, 401, "Unauthorized", "application/json", err, strlen(err));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/heartbeat") == 0) {
            char hb_node[64] = "phone-web";
            extract_json_str(body, "node_id", hb_node, sizeof(hb_node), "phone-web");
            char local_ip[64] = {0};
            struct sockaddr_in sl;
            int sl_len = (int)sizeof(sl);
            if (getsockname(cc->s, (struct sockaddr *)&sl, &sl_len) == 0) {
                inet_ntop(AF_INET, &sl.sin_addr, local_ip, sizeof(local_ip));
            }
            char hb_med[24] = "wifi", hb_freq[24] = "auto";
            EnterCriticalSection(&g_srv.lock);
            lookup_ip_medium(local_ip[0] ? local_ip : g_srv.lan_ip, hb_med, hb_freq);
            const char *hb_host = local_ip[0] ? local_ip : (g_srv.lan_ip[0] ? g_srv.lan_ip : peer_ip);
            unsigned short hb_port = g_srv.port ? g_srv.port : 8768;
            LeaveCriticalSection(&g_srv.lock);

            int touched = 0;
            if (g_srv.daemon_fn) {
                char touch_body[128], tresp[1024] = {0};
                snprintf(touch_body, sizeof(touch_body), "{\"node_id\":\"%s\"}", hb_node);
                if (g_srv.daemon_fn("POST", "/hub/devices/touch", touch_body, tresp, sizeof(tresp)) == 0 &&
                    strstr(tresp, "\"touched\":true")) {
                    touched = 1;
                } else {
                    /* Device missing (fresh daemon or lost registry): recreate it
                       from the live companion endpoint so it always loads. */
                    char reg_body[1024], rresp[1024] = {0};
                    snprintf(reg_body, sizeof(reg_body),
                             "{\"node_id\":\"%s\",\"device_type\":\"phone\",\"device_name\":\"Paired Phone\","
                             "\"link_medium\":\"%s\",\"link_freq\":\"%s\","
                             "\"local_host\":\"%s\",\"local_port\":%u,"
                             "\"transport_mode\":\"local_offline\","
                             "\"capabilities\":\"chat,voice,camera,eye,telemetry,vibrate,notify\"}",
                             hb_node, hb_med, hb_freq, hb_host, (unsigned)hb_port);
                    (void)g_srv.daemon_fn("POST", "/hub/devices/register", reg_body, rresp, sizeof(rresp));
                }
            }
            (void)touched;
            const char *ok = "{\"ok\":true}";
            send_http(cc, 200, "OK", "application/json", ok, strlen(ok));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/poll") == 0) {
            char cmd[32] = "none", txt[2048] = {0}, etxt[4096] = {0};
            EnterCriticalSection(&g_srv.lock);
            if (g_srv.cmd_count > 0) {
                snprintf(cmd, sizeof(cmd), "%s", g_srv.cmd_q[g_srv.cmd_head].cmd);
                snprintf(txt, sizeof(txt), "%s", g_srv.cmd_q[g_srv.cmd_head].text);
                g_srv.cmd_head = (g_srv.cmd_head + 1) % 16;
                g_srv.cmd_count--;
            }
            LeaveCriticalSection(&g_srv.lock);
            json_esc_str(txt, etxt, sizeof(etxt));
            char out[4300];
            snprintf(out, sizeof(out), "{\"cmd\":\"%s\",\"text\":\"%s\"}", cmd, etxt);
            send_http(cc, 200, "OK", "application/json", out, strlen(out));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/theme") == 0) {
            char tm[16] = "auto", pn[24] = "sandstone";
            EnterCriticalSection(&g_srv.lock);
            if (g_srv.theme_mode[0]) snprintf(tm, sizeof(tm), "%s", g_srv.theme_mode);
            if (g_srv.palette_name[0]) snprintf(pn, sizeof(pn), "%s", g_srv.palette_name);
            LeaveCriticalSection(&g_srv.lock);
            char out[128];
            snprintf(out, sizeof(out), "{\"mode\":\"%s\",\"palette\":\"%s\"}", tm, pn);
            send_http(cc, 200, "OK", "application/json", out, strlen(out));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/file") == 0) {
            char fid[32] = {0};
            const char *idp = strstr(query, "id=");
            if (idp) {
                idp += 3;
                size_t i = 0;
                while (*idp && *idp != '&' && i + 1 < sizeof(fid)) fid[i++] = *idp++;
                fid[i] = '\0';
            }
            char fpath[MAX_PATH] = {0}, fname[128] = {0};
            EnterCriticalSection(&g_srv.lock);
            for (int i = 0; i < 16; ++i) {
                if (g_srv.shared_files[i].id[0] && strcmp(g_srv.shared_files[i].id, fid) == 0) {
                    snprintf(fpath, sizeof(fpath), "%s", g_srv.shared_files[i].path);
                    snprintf(fname, sizeof(fname), "%s", g_srv.shared_files[i].name);
                    break;
                }
            }
            LeaveCriticalSection(&g_srv.lock);
            if (!fpath[0]) {
                const char *nf = "{\"error\":\"file_not_found\"}";
                send_http(cc, 404, "Not Found", "application/json", nf, strlen(nf));
            } else {
                FILE *fp = fopen(fpath, "rb");
                if (!fp) {
                    const char *nf = "{\"error\":\"file_unreadable\"}";
                    send_http(cc, 404, "Not Found", "application/json", nf, strlen(nf));
                } else {
                    fseek(fp, 0, SEEK_END);
                    long fsz = ftell(fp);
                    fseek(fp, 0, SEEK_SET);
                    if (fsz <= 0 || fsz > 16 * 1024 * 1024) {
                        fclose(fp);
                        const char *err = "{\"error\":\"file_too_large_or_empty\"}";
                        send_http(cc, 413, "Payload Too Large", "application/json", err, strlen(err));
                    } else {
                        char *fbuf = (char *)malloc((size_t)fsz);
                        if (!fbuf || fread(fbuf, 1, (size_t)fsz, fp) != (size_t)fsz) {
                            free(fbuf);
                            fclose(fp);
                            const char *err = "{\"error\":\"read_failed\"}";
                            send_http(cc, 500, "Internal Server Error", "application/json", err, strlen(err));
                        } else {
                            fclose(fp);
                            const char *ext = strrchr(fname, '.');
                            const char *mime = "application/octet-stream";
                            int is_img = 0;
                            if (ext) {
                                if (_stricmp(ext, ".png") == 0) { mime = "image/png"; is_img = 1; }
                                else if (_stricmp(ext, ".jpg") == 0 || _stricmp(ext, ".jpeg") == 0) { mime = "image/jpeg"; is_img = 1; }
                                else if (_stricmp(ext, ".gif") == 0) { mime = "image/gif"; is_img = 1; }
                                else if (_stricmp(ext, ".webp") == 0) { mime = "image/webp"; is_img = 1; }
                                else if (_stricmp(ext, ".pdf") == 0) mime = "application/pdf";
                                else if (_stricmp(ext, ".html") == 0 || _stricmp(ext, ".htm") == 0) mime = "text/html; charset=utf-8";
                                else if (_stricmp(ext, ".txt") == 0 || _stricmp(ext, ".md") == 0 || _stricmp(ext, ".log") == 0) mime = "text/plain; charset=utf-8";
                                else if (_stricmp(ext, ".mp3") == 0) mime = "audio/mpeg";
                                else if (_stricmp(ext, ".mp4") == 0) mime = "video/mp4";
                            }
                            char disp[256];
                            snprintf(disp, sizeof(disp), "Content-Disposition: %s; filename=\"%s\"\r\n",
                                     is_img ? "inline" : "attachment", fname);
                            send_http_ex(cc, 200, "OK", mime, disp, fbuf, (size_t)fsz);
                            free(fbuf);
                        }
                    }
                }
            }
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/endpoints") == 0) {
            char local_ip[64] = {0};
            struct sockaddr_in sl;
            int sl_len = (int)sizeof(sl);
            if (getsockname(cc->s, (struct sockaddr *)&sl, &sl_len) == 0) {
                inet_ntop(AF_INET, &sl.sin_addr, local_ip, sizeof(local_ip));
            }
            EnterCriticalSection(&g_srv.lock);
            detect_lan_ips();
            char host_l[128] = {0}, ips_json[640] = {0};
            snprintf(host_l, sizeof(host_l), "%s", g_srv.hostname_local);
            size_t o = 0;
            o += (size_t)snprintf(ips_json + o, sizeof(ips_json) - o, "[");
            for (int i = 0; i < g_srv.ip_count && o + 80 < sizeof(ips_json); ++i) {
                o += (size_t)snprintf(ips_json + o, sizeof(ips_json) - o, "%s\"%s\"", (i > 0) ? "," : "", g_srv.ips[i]);
            }
            snprintf(ips_json + o, sizeof(ips_json) - o, "]");
            unsigned short port = g_srv.port ? g_srv.port : 8768;
            int tls_on = g_srv.tls_ready;
            LeaveCriticalSection(&g_srv.lock);
            char med[24] = "wifi", freq[24] = "auto";
            lookup_ip_medium(local_ip[0] ? local_ip : g_srv.lan_ip, med, freq);
            char out[1024];
            snprintf(out, sizeof(out),
                     "{\"hostname\":\"%s\",\"port\":%u,\"scheme\":\"%s\","
                     "\"active_ip\":\"%s\",\"link_medium\":\"%s\",\"link_freq\":\"%s\",\"ips\":%s}",
                     host_l, (unsigned)port, tls_on ? "https" : "http",
                     local_ip[0] ? local_ip : g_srv.lan_ip, med, freq, ips_json);
            send_http(cc, 200, "OK", "application/json", out, strlen(out));
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/history") == 0) {
            char *resp = (char *)calloc(1, 65536);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("GET", "/conversations/history", "", resp, 65536) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *empty_hist = "{\"entries\":[]}";
                send_http(cc, 200, "OK", "application/json", empty_hist, strlen(empty_hist));
            }
            free(resp);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/agent/task") == 0) {
            char *resp = (char *)calloc(1, 8192);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("GET", "/agent/task", "", resp, 8192) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *empty_at = "{\"active\":false}";
                send_http(cc, 200, "OK", "application/json", empty_at, strlen(empty_at));
            }
            free(resp);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/agent/live") == 0) {
            char *resp = (char *)calloc(1, 16384);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("GET", "/agent/live", "", resp, 16384) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *empty_live = "{\"active\":false,\"thought\":\"\"}";
                send_http(cc, 200, "OK", "application/json", empty_live, strlen(empty_live));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/new_chat") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/conversations/new", "{}", resp, 1024) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *err = "{\"new_chat\":false,\"error\":\"daemon_unavailable\"}";
                send_http(cc, 502, "Bad Gateway", "application/json", err, strlen(err));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/steer") == 0) {
            char *resp = (char *)calloc(1, 2048);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/chat/steer", body, resp, 2048) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *err = "{\"queued\":false,\"error\":\"steer_failed\"}";
                send_http(cc, 409, "Conflict", "application/json", err, strlen(err));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/pause") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn && g_srv.daemon_fn("POST", "/chat/pause", body, resp, 1024) == 0 && resp[0])
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            else send_http(cc, 502, "Bad Gateway", "application/json", "{\"error\":\"daemon_unavailable\"}", 30);
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/resume") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn && g_srv.daemon_fn("POST", "/chat/resume", body, resp, 1024) == 0 && resp[0])
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            else send_http(cc, 502, "Bad Gateway", "application/json", "{\"error\":\"daemon_unavailable\"}", 30);
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/rewind") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn && g_srv.daemon_fn("POST", "/chat/rewind", body, resp, 1024) == 0 && resp[0])
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            else send_http(cc, 502, "Bad Gateway", "application/json", "{\"error\":\"daemon_unavailable\"}", 30);
            free(resp);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/mode") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn && g_srv.daemon_fn("GET", "/agent/mode", "", resp, 1024) == 0 && resp[0])
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            else send_http(cc, 502, "Bad Gateway", "application/json", "{\"error\":\"daemon_unavailable\"}", 30);
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/mode") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn && g_srv.daemon_fn("POST", "/agent/mode", body, resp, 1024) == 0 && resp[0])
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            else send_http(cc, 502, "Bad Gateway", "application/json", "{\"error\":\"daemon_unavailable\"}", 30);
            free(resp);
        } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/subagents") == 0) {
            char *resp = (char *)calloc(1, 32768);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("GET", "/subagents", "", resp, 32768) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *empty_sa = "{\"active\":0,\"subagents\":[]}";
                send_http(cc, 200, "OK", "application/json", empty_sa, strlen(empty_sa));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/register") == 0) {
            char node_id[64], dtype[32], caps[128];
            char dname[64], ddetails[128], cmed[32], cfreq[32];
            extract_json_str(body, "node_id", node_id, sizeof(node_id), "phone-web");
            extract_json_str(body, "device_type", dtype, sizeof(dtype), "phone");
            extract_json_str(body, "capabilities", caps, sizeof(caps), "chat,voice,camera,eye,telemetry,vibrate,notify");
            extract_json_str(body, "device_name", dname, sizeof(dname), "");
            extract_json_str(body, "device_details", ddetails, sizeof(ddetails), "");
            extract_json_str(body, "link_medium", cmed, sizeof(cmed), "");
            extract_json_str(body, "link_freq", cfreq, sizeof(cfreq), "");

            char local_ip[64] = {0};
            struct sockaddr_in sl;
            int sl_len = (int)sizeof(sl);
            if (getsockname(cc->s, (struct sockaddr *)&sl, &sl_len) == 0) {
                inet_ntop(AF_INET, &sl.sin_addr, local_ip, sizeof(local_ip));
            }
            char smed[24] = "wifi", sfreq[24] = "auto";
            lookup_ip_medium(local_ip[0] ? local_ip : g_srv.lan_ip, smed, sfreq);
            /* The PC side detects the real link medium of the accepted socket;
               client-reported codes are only a fallback. */
            const char *use_med = (smed[0] && strcmp(smed, "local") != 0)
                                ? smed : (cmed[0] ? cmed : smed);
            const char *use_freq = (sfreq[0] && strcmp(sfreq, "auto") != 0)
                                 ? sfreq : (cfreq[0] ? cfreq : sfreq);
            /* A paired phone is a client of this companion server. Register the
               reachable endpoint of the PC side (the address the phone just
               reached), never the phone's own IP with the PC port. */
            const char *reg_host = local_ip[0] ? local_ip
                                 : (g_srv.lan_ip[0] ? g_srv.lan_ip : peer_ip);

            char reg_body[1024];
            snprintf(reg_body, sizeof(reg_body),
                     "{\"node_id\":\"%s\",\"device_type\":\"%s\","
                     "\"device_name\":\"%s\",\"device_details\":\"%s\","
                     "\"link_medium\":\"%s\",\"link_freq\":\"%s\","
                     "\"local_host\":\"%s\",\"local_port\":%u,"
                     "\"transport_mode\":\"local_offline\",\"capabilities\":\"%s\"}",
                     node_id, dtype, dname, ddetails, use_med, use_freq,
                     reg_host, (unsigned)g_srv.port, caps);
            char *resp = (char *)calloc(1, 8192);
            int reg_ok = 0;
            if (resp && g_srv.daemon_fn) {
                (void)g_srv.daemon_fn("POST", "/hub/devices/register", reg_body, resp, 8192);
                reg_ok = (strstr(resp, "\"registered\":true") != NULL);
            }
            free(resp);

            if (!reg_ok) {
                const char *err = "{\"registered\":false,\"error\":\"daemon_register_failed\"}";
                send_http(cc, 502, "Bad Gateway", "application/json", err, strlen(err));
            } else {
            EnterCriticalSection(&g_srv.lock);
            detect_lan_ips();
            char host_l[128] = {0}, ips_json[640] = {0};
            snprintf(host_l, sizeof(host_l), "%s", g_srv.hostname_local);
            size_t o = 0;
            o += (size_t)snprintf(ips_json + o, sizeof(ips_json) - o, "[");
            for (int i = 0; i < g_srv.ip_count && o + 80 < sizeof(ips_json); ++i) {
                o += (size_t)snprintf(ips_json + o, sizeof(ips_json) - o, "%s\"%s\"", (i > 0) ? "," : "", g_srv.ips[i]);
            }
            snprintf(ips_json + o, sizeof(ips_json) - o, "]");
            unsigned short port = g_srv.port ? g_srv.port : 8768;
            int tls_on = g_srv.tls_ready;
            LeaveCriticalSection(&g_srv.lock);

            char out[1280];
            snprintf(out, sizeof(out),
                     "{\"registered\":true,\"node_id\":\"%s\",\"link_medium\":\"%s\","
                     "\"link_freq\":\"%s\",\"hostname\":\"%s\",\"port\":%u,\"scheme\":\"%s\",\"ips\":%s}",
                     node_id, use_med, use_freq, host_l, (unsigned)port, tls_on ? "https" : "http", ips_json);
            send_http(cc, 200, "OK", "application/json", out, strlen(out));
            }
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/cancel") == 0) {
            char *resp = (char *)calloc(1, 1024);
            if (resp && g_srv.daemon_fn) {
                (void)g_srv.daemon_fn("POST", "/chat/cancel", "{}", resp, 1024);
            }
            free(resp);
            const char *ok = "{\"ok\":true,\"cancelled\":true}";
            send_http(cc, 200, "OK", "application/json", ok, strlen(ok));
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/eye_frame") == 0) {
            char *resp = (char *)calloc(1, 2048);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/screen/frame", body, resp, 2048) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
            } else {
                const char *err = "{\"error\":\"daemon_unavailable\"}";
                send_http(cc, 502, "Bad Gateway", "application/json", err, strlen(err));
            }
            free(resp);
        } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/chat") == 0) {
            char *resp = (char *)calloc(1, 65536);
            if (resp && g_srv.daemon_fn &&
                g_srv.daemon_fn("POST", "/chat", body, resp, 65536) == 0 && resp[0]) {
                send_http(cc, 200, "OK", "application/json", resp, strlen(resp));
                if (g_srv.chat_sync_cb) {
                    char *um = (char *)calloc(1, 4096);
                    char *ar = (char *)calloc(1, 16384);
                    if (um && ar) {
                        extract_json_str(body, "text", um, 4096, "");
                        extract_json_str(resp, "response", ar, 16384, "");
                        if (um[0] || ar[0]) g_srv.chat_sync_cb(um, ar);
                    }
                    free(um);
                    free(ar);
                }
            } else {
                const char *err = "{\"error\":\"daemon_unavailable\"}";
                send_http(cc, 502, "Bad Gateway", "application/json", err, strlen(err));
            }
            free(resp);
        } else {
            const char *nf = "{\"error\":\"not_found\"}";
            send_http(cc, 404, "Not Found", "application/json", nf, strlen(nf));
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/favicon.ico") == 0) {
        send_http(cc, 204, "No Content", "image/x-icon", "", 0);
    } else {
        const char *nf = "{\"error\":\"not_found\"}";
        send_http(cc, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    free(buf);
    if (cc->has_ctxt) DeleteSecurityContext(&cc->ctxt);
    free(cc);
    closesocket(c);
}

typedef struct {
    SOCKET c;
    char   peer_ip[64];
} CompanionClientArg;

static DWORD WINAPI client_worker_fn(LPVOID arg) {
    CompanionClientArg *ca = (CompanionClientArg *)arg;
    if (ca) {
        handle_client(ca->c, ca->peer_ip);
        free(ca);
    }
    return 0;
}

static DWORD WINAPI srv_thread_fn(LPVOID arg) {
    (void)arg;
    while (InterlockedCompareExchange(&g_srv.running, 1, 1) == 1) {
        struct sockaddr_in peer;
        int plen = (int)sizeof(peer);
        SOCKET c = accept(g_srv.listen_sock, (struct sockaddr *)&peer, &plen);
        if (c == INVALID_SOCKET) {
            if (InterlockedCompareExchange(&g_srv.running, 1, 1) == 0) break;
            Sleep(50);
            continue;
        }
        CompanionClientArg *ca = (CompanionClientArg *)malloc(sizeof(CompanionClientArg));
        if (ca) {
            ca->c = c;
            snprintf(ca->peer_ip, sizeof(ca->peer_ip), "127.0.0.1");
            inet_ntop(AF_INET, &peer.sin_addr, ca->peer_ip, sizeof(ca->peer_ip));
            HANDLE th = CreateThread(NULL, 0, client_worker_fn, ca, 0, NULL);
            if (th) {
                CloseHandle(th);
            } else {
                handle_client(ca->c, ca->peer_ip);
                free(ca);
            }
        } else {
            char peer_ip[64] = "127.0.0.1";
            inet_ntop(AF_INET, &peer.sin_addr, peer_ip, sizeof(peer_ip));
            handle_client(c, peer_ip);
        }
    }
    return 0;
}

int lila_companion_srv_start(LilaCompanionDaemonFn daemon_fn) {
    WSADATA wsa;
    (void)WSAStartup(MAKEWORD(2, 2), &wsa);

    if (!g_srv.lock_init) {
        InitializeCriticalSection(&g_srv.lock);
        g_srv.lock_init = 1;
    }
    if (InterlockedCompareExchange(&g_srv.running, 1, 1) == 1) return 0;

    g_srv.daemon_fn = daemon_fn;
    EnterCriticalSection(&g_srv.lock);
    init_tls_server_cred();
    detect_lan_ips();
    if (!g_srv.token[0] && load_pair_token(g_srv.token) != 0) {
        gen_pair_token(g_srv.token);
        save_pair_token(g_srv.token);
    }
    LeaveCriticalSection(&g_srv.lock);

    SOCKET s = INVALID_SOCKET;
    unsigned short ports[2] = { 8768, 8769 };
    for (int i = 0; i < 2; ++i) {
        s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) continue;
        int yes = 1;
        setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(ports[i]);
        if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(s, 16) == 0) {
            g_srv.port = ports[i];
            break;
        }
        closesocket(s);
        s = INVALID_SOCKET;
    }
    if (s == INVALID_SOCKET) return -1;

    g_srv.listen_sock = s;
    InterlockedExchange(&g_srv.running, 1);
    g_srv.thread = CreateThread(NULL, 0, srv_thread_fn, NULL, 0, NULL);
    if (!g_srv.thread) {
        InterlockedExchange(&g_srv.running, 0);
        closesocket(s);
        g_srv.listen_sock = INVALID_SOCKET;
        return -1;
    }
    return 0;
}

void lila_companion_srv_stop(void) {
    if (InterlockedExchange(&g_srv.running, 0) == 0) return;
    if (g_srv.listen_sock != INVALID_SOCKET) {
        closesocket(g_srv.listen_sock);
        g_srv.listen_sock = INVALID_SOCKET;
    }
    if (g_srv.thread) {
        WaitForSingleObject(g_srv.thread, 1500);
        CloseHandle(g_srv.thread);
        g_srv.thread = NULL;
    }
    if (g_srv.tls_ready) {
        FreeCredentialsHandle(&g_srv.tls_cred);
        g_srv.tls_ready = 0;
    }
    if (g_srv.cert_ctx) { CertFreeCertificateContext(g_srv.cert_ctx); g_srv.cert_ctx = NULL; }
    if (g_srv.cert_store) { CertCloseStore(g_srv.cert_store, 0); g_srv.cert_store = NULL; }
}

void lila_companion_get_url(char *out, size_t cap) {
    if (!out || cap == 0) return;
    EnterCriticalSection(&g_srv.lock);
    snprintf(out, cap, "%s://%s:%u/?pair=%s",
             g_srv.tls_ready ? "https" : "http",
             g_srv.lan_ip[0] ? g_srv.lan_ip : "127.0.0.1",
             (unsigned)(g_srv.port ? g_srv.port : 8768),
             g_srv.token);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_get_masked_url(char *out, size_t cap) {
    if (!out || cap == 0) return;
    EnterCriticalSection(&g_srv.lock);
    char tail[8] = {0};
    size_t tlen = strlen(g_srv.token);
    snprintf(tail, sizeof(tail), "%s", tlen >= 4 ? g_srv.token + tlen - 4 : g_srv.token);
    snprintf(out, cap, "%s://%s:%u/?pair=****%s",
             g_srv.tls_ready ? "https" : "http",
             g_srv.lan_ip[0] ? g_srv.lan_ip : "127.0.0.1",
             (unsigned)(g_srv.port ? g_srv.port : 8768),
             tail);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_rotate_token(void) {
    if (!g_srv.lock_init) return;
    EnterCriticalSection(&g_srv.lock);
    gen_pair_token(g_srv.token);
    save_pair_token(g_srv.token);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_cycle_ip(void) {
    if (!g_srv.lock_init) return;
    EnterCriticalSection(&g_srv.lock);
    int prev_idx = g_srv.ip_idx;
    char prev_ip[64];
    snprintf(prev_ip, sizeof(prev_ip), "%s", g_srv.lan_ip);
    detect_lan_ips();
    if (g_srv.ip_count > 1) {
        g_srv.ip_idx = (prev_idx + 1) % g_srv.ip_count;
        if (strcmp(g_srv.ips[g_srv.ip_idx], prev_ip) == 0) {
            g_srv.ip_idx = (g_srv.ip_idx + 1) % g_srv.ip_count;
        }
    } else {
        g_srv.ip_idx = 0;
    }
    snprintf(g_srv.lan_ip, sizeof(g_srv.lan_ip), "%s", g_srv.ips[g_srv.ip_idx]);
    LeaveCriticalSection(&g_srv.lock);
}

int lila_companion_ip_count(void) {
    if (!g_srv.lock_init) return 0;
    EnterCriticalSection(&g_srv.lock);
    int c = g_srv.ip_count;
    LeaveCriticalSection(&g_srv.lock);
    return c;
}

void lila_companion_get_active_medium(char *out, size_t cap) {
    if (!out || cap == 0) return;
    if (!g_srv.lock_init) { snprintf(out, cap, "LAN"); return; }
    EnterCriticalSection(&g_srv.lock);
    int idx = (g_srv.ip_idx >= 0 && g_srv.ip_idx < g_srv.ip_count) ? g_srv.ip_idx : 0;
    const char *med = g_srv.ip_info[idx].medium[0] ? g_srv.ip_info[idx].medium : "wifi";
    const char *ip  = g_srv.lan_ip[0] ? g_srv.lan_ip : "127.0.0.1";
    const char *lbl = (strcmp(med, "hotspot") == 0) ? "Hotspot"
                    : (strcmp(med, "bluetooth") == 0) ? "Bluetooth"
                    : (strcmp(med, "usb_tether") == 0) ? "USB"
                    : (strcmp(med, "ethernet") == 0) ? "Ethernet"
                    : "Wi-Fi";
    snprintf(out, cap, "%s · %s", lbl, ip);
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_push_cmd(const char *cmd, const char *text) {
    if (!g_srv.lock_init || !cmd || !cmd[0]) return;
    EnterCriticalSection(&g_srv.lock);
    int tail = (g_srv.cmd_head + g_srv.cmd_count) % 16;
    if (g_srv.cmd_count == 16) {
        g_srv.cmd_head = (g_srv.cmd_head + 1) % 16;
        g_srv.cmd_count = 15;
        tail = (g_srv.cmd_head + g_srv.cmd_count) % 16;
    }
    snprintf(g_srv.cmd_q[tail].cmd, sizeof(g_srv.cmd_q[tail].cmd), "%s", cmd);
    snprintf(g_srv.cmd_q[tail].text, sizeof(g_srv.cmd_q[tail].text), "%s", text ? text : "");
    g_srv.cmd_count++;
    LeaveCriticalSection(&g_srv.lock);
}

void lila_companion_set_theme(const char *mode, const char *palette) {
    if (!g_srv.lock_init) return;
    char json[128];
    EnterCriticalSection(&g_srv.lock);
    if (mode && mode[0]) snprintf(g_srv.theme_mode, sizeof(g_srv.theme_mode), "%s", mode);
    if (palette && palette[0]) snprintf(g_srv.palette_name, sizeof(g_srv.palette_name), "%s", palette);
    snprintf(json, sizeof(json), "{\"mode\":\"%s\",\"palette\":\"%s\"}",
             g_srv.theme_mode[0] ? g_srv.theme_mode : "auto",
             g_srv.palette_name[0] ? g_srv.palette_name : "sandstone");
    LeaveCriticalSection(&g_srv.lock);
    lila_companion_push_cmd("theme", json);
}

void lila_companion_set_chat_sync_cb(void (*cb)(const char *user_msg, const char *ai_reply)) {
    g_srv.chat_sync_cb = cb;
}

int lila_companion_share_file(const char *full_path, char *out_name, size_t name_cap) {
    if (!g_srv.lock_init || !full_path || !full_path[0]) return -1;
    char wpath[MAX_PATH] = {0};
    if (strncmp(full_path, "/mnt/", 5) == 0 && full_path[5] && full_path[6] == '/') {
        char drv = (char)((full_path[5] >= 'a' && full_path[5] <= 'z') ? (full_path[5] - 32) : full_path[5]);
        snprintf(wpath, sizeof(wpath), "%c:\\%s", drv, full_path + 7);
        for (char *p = wpath; *p; ++p) if (*p == '/') *p = '\\';
    } else {
        snprintf(wpath, sizeof(wpath), "%s", full_path);
    }
    FILE *fp = fopen(wpath, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fclose(fp);
    if (sz <= 0 || sz > 16 * 1024 * 1024) return -1;

    const char *bn = strrchr(wpath, '\\');
    if (!bn) bn = strrchr(wpath, '/');
    bn = bn ? bn + 1 : wpath;
    if (out_name && name_cap > 0) snprintf(out_name, name_cap, "%s", bn);

    const char *ext = strrchr(bn, '.');
    int is_img = ext && (_stricmp(ext, ".png") == 0 || _stricmp(ext, ".jpg") == 0 ||
                         _stricmp(ext, ".jpeg") == 0 || _stricmp(ext, ".gif") == 0 ||
                         _stricmp(ext, ".webp") == 0);

    char fid[16], ename[256], json[512];
    EnterCriticalSection(&g_srv.lock);
    int idx = g_srv.shared_next % 16;
    g_srv.shared_next++;
    snprintf(fid, sizeof(fid), "f_%d", g_srv.shared_next);
    snprintf(g_srv.shared_files[idx].id, sizeof(g_srv.shared_files[idx].id), "%s", fid);
    snprintf(g_srv.shared_files[idx].name, sizeof(g_srv.shared_files[idx].name), "%s", bn);
    snprintf(g_srv.shared_files[idx].path, sizeof(g_srv.shared_files[idx].path), "%s", wpath);
    g_srv.shared_files[idx].size = (uint64_t)sz;
    LeaveCriticalSection(&g_srv.lock);

    json_esc_str(bn, ename, sizeof(ename));
    snprintf(json, sizeof(json), "{\"id\":\"%s\",\"name\":\"%s\",\"size\":%ld,\"is_image\":%s}",
             fid, ename, sz, is_img ? "true" : "false");
    lila_companion_push_cmd("file", json);
    return 0;
}
