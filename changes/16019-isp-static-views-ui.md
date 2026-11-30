---
issue: 16019
summary: "Add isp_scene.v1 TypeScript parser/transforms, static Three.js ISP views (disc, wedge arc, Kwon FSP quad), fixture, and Vitest coverage."
---

Implemented `ui/src/types/ispScene.ts` (`parseIspSceneV1`, `zUpToThreeYUp`, `worldBasisToThreeMatrix`), `ui/src/components/visualization/IspStaticScene.tsx` (`buildIspDiscGeometry`, `buildIspWedgeArcGeometry`, `buildFspQuadGeometry`, `<IspStaticScene />`), pinned fixture `ui/src/components/visualization/fixtures/ispNominalSweep.v1.json`, and Vitest coverage in `ui/src/components/visualization/IspStaticScene.test.tsx` for Epic #16015.
