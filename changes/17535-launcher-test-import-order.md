---
issue: 17535
summary: "Make the launcher tests independent of collection order: a per-test fixture supplies the SUITE_ROOT export that test_access_policy.py's stand-in for src.shared.python lacks, then unloads the gui_pkg it let in, replacing the collection-time load."
---
