# Working With RW3 Files Locally

Read only authorized local files. Keep paths, header values, subject names, hashes,
sensor labels and recorded samples out of logs, prompts and commits. Use synthetic
fixtures for tests. The [viewer](rw3_quickstart.md) uses the same offline workflow.

## Inspect a Sectioned Text Export

Headers such as `[Samples]`, `[Items]`, `[Subitems]`, `[Units]` and `[Sample Rate]`
precede their values. The line below `[Data]` contains tab-separated `Item|Subitem`
names. Strip trailing header tabs only. Preserve interior cells and every data row,
even when the observed count exceeds the declaration by one.

```python
from math import isfinite, nan
from pathlib import Path

def read_table(path):
    lines = iter(Path(path).read_text(encoding="utf-8-sig").splitlines())
    if not any(line.strip().lower() == "[data]" for line in lines):
        raise ValueError("Missing data section")
    names = next(lines, "").rstrip("\t").split("\t")
    if not all(names) or len(set(names)) != len(names):
        raise ValueError("Missing or duplicate columns")
    rows, malformed = [], 0
    for line in lines:
        if line.strip().startswith("[") and "\t" not in line:
            break
        if not line.strip(" "):
            continue
        parts = line.split("\t")
        while len(parts) > len(names) and not parts[-1].strip():
            parts.pop()
        row = []
        for cell in (parts + [""] * len(names))[:len(names)]:
            try:
                row.append(float(cell))
            except ValueError:
                row.append(nan)
        malformed += len(parts) != len(names) or not all(map(isfinite, row))
        rows.append(row)
    return names, rows, malformed
```

Compare width with Items × Subitems and length with Samples. Verify a positive rate and
the position scale before deriving speed. In right-handed Z-up data, the local sensor
axes are X = (Xx, Xy, Xz), Y = (Yx, Yy, Yz) and Z = X × Y. Check unit lengths and
orthogonality before treating these axes as a rotation. Sensor positions and connecting
lines alone do not establish anatomical joint angles.

## Local Agent Prompt

> Inspect the authorized RW3 text export offline. Report only aggregate count differences,
> malformed rows, timing and unit availability, and axis quality. Preserve extra rows and
> gaps. Use synthetic examples for any reproduction. Do not upload or identify the capture.
