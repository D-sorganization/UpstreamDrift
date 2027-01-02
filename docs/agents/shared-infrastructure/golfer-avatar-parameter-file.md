### Golfer Avatar Parameter File

`src/shared/python/humanoid_character_builder/avatar_file.py` reads one
`golfer-avatar-v1` file and writes the current-golfer physics spec, its
`appearance-v1` sidecar and a hash lock (`load_avatar`, `export_avatar`).
Reuse it instead of per-golfer scripts. Real golfers' files stay outside the
repository. Usage: [Golfer Avatar Files](../../rendering/README.md#golfer-avatar-files).
