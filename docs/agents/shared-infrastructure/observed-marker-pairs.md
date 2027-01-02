### Observed Marker Pairs

`src/shared/python/motion_matching/observed_pairs.py` holds the one rule for
which model and target markers may be compared: both points finite, and allowed
by the recording's mask when it has one. Use it before any marker distance, RMS
or peak that accepts gaps. `marker_replay_report.marker_errors` stays the strict
version, which refuses a recording whose mask promises a point that is missing.
