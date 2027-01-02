---
issue: 18139
summary: "Add a recording identity to motion-layer replay records and refuse a replay opened against a different capture"
---

Motion-layer replay records now carry `recording_sha256`: the SHA-256 of the
source recording's coordinate order, clock and joint coordinates. A record
built from a different capture, even one of the same length, is refused when it
is opened against that capture. Records written before the field existed still
open on their own, but cannot be confirmed against a capture and are refused.

This identifies the recorded motion only. It does not certify a fit, a render
or physical behavior. Refs #18139.
