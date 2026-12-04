---
issue: 16020
summary: "Add React/Three.js dynamic ISP ribbon, serialized ADR-0052 MacKenzie arrow glyphs, and a live readout HUD with clamped counts."
---

Added `ispDynamicGeometry.ts` and `IspDynamicScene.tsx` in `ui/src/components/visualization/` with `ispDynamicFixtures.v1.json` and Vitest coverage for Epic #16015. Arrows arrive as ADR-0052 `ArrowGlyph` payloads and render through the shared `buildArrowMeshGroup` (no client-side scaling/clamping; clamped arrows draw the double chevron and are counted in the legend), the ribbon, arrows, and HUD share one unit-axis validity criterion, payload units, sign convention, and coordinate frame are validated before anything renders, and the ribbon gap tolerance derives from the nominal 30 Hz capture cadence.
