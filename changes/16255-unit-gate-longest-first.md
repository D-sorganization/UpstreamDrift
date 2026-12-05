---
issue: 16255
summary: "Pack unit-gate shards from full file timings and raise the leg timeout to 45 minutes."
---

The three-shard table was a list of CRC32 moves from one sample, and a later
leg was still cancelled at 35 minutes. The table now stores every measured
file, and the gate packs those files longest-first. Files measured after this
sample stay on the CRC32 fallback. A fourth CI leg would repeat the rust and
pip setup, so the timeout grows by ten minutes instead.
