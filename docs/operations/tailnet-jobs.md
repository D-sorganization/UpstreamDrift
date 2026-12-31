# Private Job Access

For job access, run `python -m src.api.tailnet_jobs` with the
[tailnet profile settings](tailnet-access.md). This replaces the session-only
entry point on the same loopback port. Run just one entry point. The desktop
API and its job records remain separate.

## Workflow

Send a bounded Bunker Workbench evaluation to `POST /api/v1/jobs/evaluate`.
Use the returned job ID in the paths below. Mutations require the configured
browser origin. Only the verified login that submitted the job can operate on it.
The server checks that login again before starting or cancelling a job.

| Method | Path Under `/api/v1/jobs` | Action                                  |
| ------ | ------------------------- | --------------------------------------- |
| GET    | `/{job_id}`               | Read current status and progress.       |
| GET    | `/{job_id}/events`        | Receive progress as server-sent events. |
| POST   | `/{job_id}/cancel`        | Cancel an unsettled job.                |
| GET    | `/{job_id}/artifact`      | Download the completed JSON result.     |

On reconnect, read the current status. An event stream sends the current
snapshot and ends at a terminal state or when verification fails. It does
not replay past events. Downloads are unavailable until completion. The server
checks the submitting login again after preparing a status response or
download. If verification fails, it withholds the response and returns 403.

Records live in memory and follow the task manager's expiry policy. A restart
clears them. The service offers no filesystem browsing or desktop job lookup.
