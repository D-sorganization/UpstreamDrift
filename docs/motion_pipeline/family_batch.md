# Batch Swing Family Generation

Save a plan as `family.json`. Give each attempt a distinct record ID. Keep
cases in execution order, with both native baselines before stress probes.

```json
{
  "operator_pipeline_version": "example-v1",
  "cases": [{
    "record_id": "synthetic-1",
    "requested_params": {"club": "7iron", "target_chs_mph": 100.0},
    "shaft_model_id": "example-iron-flex",
    "unretimed_ref_id": "example-iron-base"
  }]
}
```

Run `ud swing-family generate --spec family.json --out run-1 --register`.
The output directory must be new. All cases start as `not_run` in an
atomically published `manifest.json`. Omitting a solver leaves them pending.
Set `retiming_mode` per case if nonuniform. The default is uniform.

Pass `--solver /path/to/adapter.py` only for a trusted local Python adapter.
[Flexible-Shaft Solver Adapter](flexible_solver.md) describes the MuJoCo one.
Each invocation reads one pending WP-11 record as JSON on stdin and writes
one record to stdout. Preserve request, reference, shaft, timing mode, ID
and pipeline version. Bind measured outcomes to the actual solve inputs
in the provenance hash. Leave missing operators unrun. Only independent
admission can promote a result. The default per-process limit is 300 seconds
and can be changed with `--timeout-s`. Crashes, malformed results and
timeouts fail only that case. The adapter's stderr reaches the terminal. Each outcome replaces the manifest atomically.

`--register` stores the final records together in `swing-library.sqlite3`
beside the run directory or in `--library PATH`. Identical inserts are
idempotent. A conflicting ID rolls back the transaction. Exit codes are
0 for completion, 1 for diagnostic failure, 2 for pending cases and 64 for
input or storage errors. Failures take priority over pending cases.

Run `python3 -m pytest tests/unit/swing_comparison/test_family_batch.py` for
synthetic worker and storage tests.
