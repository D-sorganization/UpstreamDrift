## Matched-Swing Partition Isolation

Use `src.shared.python.matched_swing.partition_isolation` (#18022) for fail-closed
partition scopes (`PartitionScope`, `build_partition_scope`), non-overlapping
store-root and namespace enforcement (`PartitionedSwingStore`), pinned safe path
resolution (`resolve_safe_path`), domain-separated dedup keys
(`scoped_dedup_key`), mandatory ancestry checks, and authoritative public-build
gating (`assert_public_build_eligible`, holding `CMU`, `GolfPose`, and private
tenants out of public builds).
