---
issue: 17251
summary: "Refuse to start the tailnet access profile on an unsupported host"
---

The tailnet access profile verifies every login through tailscaled's LocalAPI
over a Unix domain socket at `/var/run/tailscale/tailscaled.sock`. On a host
that cannot reach that socket, such as native Windows, the listener previously
started and refused every request instead of reporting the limitation. The
profile now raises a clear startup error that names the host, the required
Linux host and the socket path, before any listener is opened. Configuration
validation still runs first, and the existing startup tests pin a Linux host
so they pass on every development machine. No route, authorization or bind
behavior changes.
