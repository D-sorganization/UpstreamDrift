---
issue: 16485
summary: "Raise Cargo net retry/timeout and retry each maturin crate build in the Dockerfile so transient crates.io stalls no longer kill Docker CI; the Dockerfile contract accepts the bounded retry loop as fail-closed"
---
