---
title: Momentum Visuals
tile_id: momentum_visuals
status: experimental
---

# Momentum Visuals

Render momentum representations for one swing (`mode: single`) or a two-swing comparison (`mode: compare`). The same controls are served by the tool page (`/tools/momentum_visuals`), the tool contract API, the `render_momentum` MCP tool and `python -m src.tools.momentum_visuals --help`.

Choose the views (none means all), views to animate, and local input files. Comparisons also take layouts, swing events and still scale. With no input files every frame is synthetic and marked as such. Output goes to `<root>/<output_name>`, where the root is `UPSTREAMDRIFT_MOMENTUM_OUTPUT` or `./momentum_renders`.

## Background

Theory and notation for this surface are on [AffineDrift](https://affinedrift.com/articles/drift-is-the-past-control-is-the-present.html): _Drift Is the Past, Control Is the Present_.

## Limitations

Rendering needs the Momentum Visuals renderer (#18487); without it a run fails and says so. Group partition, COM mode and colors follow the supplied payload and the renderer defaults and are not yet selectable here. Input paths are read on the machine running the server; keep capture files local.
