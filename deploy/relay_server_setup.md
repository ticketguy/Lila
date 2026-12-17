# `lila-relay` VPS Deployment Guide

`lila-relay` is a zero-dependency Pure-C11 Far-Away Internet Relay for LilaHub coordinated devices (phones, microcontrollers, smart devices, and edge SBCs) when they are outside your local LAN.

## 1. Build `lila-relay`

On your Linux VPS (requires `gcc` and `pthreads`):

```bash
make -C /path/to/lila/source/native lila-relay
sudo install -m 0755 /path/to/lila/source/native/lila-relay /usr/local/bin/lila-relay
```

## 2. Create the `systemd` Service

Generate a strong shared token (e.g. `openssl rand -hex 24`) and create `/etc/systemd/system/lila-relay.service`:

```ini
[Unit]
Description=LilaHub Pure-C11 Far Relay Server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
Environment="LILA_RELAY_TOKEN=REPLACE_WITH_STRONG_HEX_TOKEN"
ExecStart=/usr/local/bin/lila-relay --port 8770
Restart=on-failure
RestartSec=3
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=true

[Install]
WantedBy=multi-user.target
```

Enable and start the service (and open port `8770/tcp` in your firewall, or front with Caddy/Nginx TLS):

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now lila-relay
```

## 3. Verify Health & Status

```bash
# Unauthenticated health probe
curl -fsS http://127.0.0.1:8770/health

# Authenticated relay status
curl -fsS -H "Authorization: Bearer REPLACE_WITH_STRONG_HEX_TOKEN" http://127.0.0.1:8770/relay/status
```
