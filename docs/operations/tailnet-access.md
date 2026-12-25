# Tailnet Access Profile

The optional profile serves a private session endpoint. It does not publish
the desktop application. Desktop startup, bind settings and credentials are
unchanged. Do not use a public tunnel or Funnel.

## Startup

Use the profile only behind tailnet-only Tailscale Serve on a system with
the local tailscaled Unix socket. Configure the following in the service
environment, keeping the actual values private.

| Variable | Required Value |
| --- | --- |
| `UPSTREAMDRIFT_TAILNET` | Exactly `1`. Other values start no listener. |
| `UPSTREAMDRIFT_TAILNET_ORIGIN` | The canonical HTTPS origin used by the browser, without a path, trailing slash or explicit default port. |
| `UPSTREAMDRIFT_TAILNET_LOGINS` | Comma-separated ASCII logins. Matching ignores ASCII case. |

Run `python -m src.api.tailnet_access`. Direct the private Serve proxy to
the IPv4 loopback listener on port 8766. Leave proxy header rewriting off
in the application server. Do not route Serve to the desktop API.
If the port is occupied, startup fails without trying another port.
The profile disables access logging and does not log denied requests.

## Access Boundary

The ingress checks the proxy connection against the daemon on every request.
It also checks the forwarded device address, login, host and browser origin.
It supplies the verified login to a separate ASGI application in the same
process. The backend has no network listener of its own. Only the session
route (`GET /api/v1/session`) is available at this stage.

Restart the process after changing the allowlist. To disable the profile,
remove the Serve mapping, stop the process and unset the opt-in. This leaves
the ordinary desktop listener unchanged.
