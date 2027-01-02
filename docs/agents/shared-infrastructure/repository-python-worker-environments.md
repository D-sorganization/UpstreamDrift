### Repository Python Worker Environments

`core.repo_python_environment(repo_root, base=None)` is the public, pure
repository-worker environment builder shared by Capture Rig and Necromatcher.
Run module commands with cwd set to repo_root. It prioritizes repo_root/src for
bare package imports, preserves SDK/runtime settings and does not mutate the
parent mapping. Regression tests cover absent PYTHONPATH, duplicate source
roots, idempotence and real native workers launched by a fresh Qt parent.
