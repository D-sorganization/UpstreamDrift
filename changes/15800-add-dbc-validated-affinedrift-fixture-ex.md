---
issue: 15800
summary: "Add DbC-validated AffineDrift fixture exporter and pilot fixture"
---

The committed pilot fixture (`ui/public/fixtures/affinedrift_pilot_v1.json`) is
synthetic (`fixture_id: synthetic-pilot-placeholder`): it is a 9-frame sin/cos
curve from the exporter test helper, not two cleared public impact-aligned runs,
and its `provenance.source_commit_sha` does not describe the fixture data. Real
cleared runs replace it with the viewer and CI Artifact slices, so this PR
references #15800 instead of closing it.
