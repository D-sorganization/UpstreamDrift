"""``record --hackmotion``: the hacking-motion wrist app as a supervised sidecar (#16853).

UpstreamDrift talks to hacking-motion only over its localhost API v1 (HTTP and
WebSocket on ``127.0.0.1:8765``) and never imports ``hacking_motion``.

Modules:

- :mod:`.settings` — the settings file; every number comes from it
- :mod:`.guard` — kill-on-close Job Object (Windows) or parent-PID watchdog
- :mod:`.watchdog` — the POSIX watchdog process
- :mod:`.sidecar` — port check, stdin token, start-up and the diagnostics page
- :mod:`.client` — API v1 calls and the ``/v1/events`` follower
- :mod:`.timing` — prompted tap windows and the ADR-0041 timing quality
- :mod:`.shot_matching` — MLM2PRO shots matched to marked swings by receipt time
- :mod:`.summary` — the missing-sensor offer and the one-screen Stop summary
- :mod:`.session_run` — one take: cameras always, wrists best effort
"""
