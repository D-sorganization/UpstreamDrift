# ADR-0067: Club Fitting Geometry and Sampled Head Pose

- Status: Proposed
- Date: 2026-12-31
- Decision Makers: Club fitting and physics maintainers
- Related Issues/PRs: #17998, #18062, #18063, #18064

## Context

A second loft adjustment or an independently clocked mesh changes the delivered
face. A reproducible synthetic comparison needs three contracts.

## Decision

1. Keep indexed hardware separate from sensitivity overrides. Preserve the
   address convention independently of replay or adaptive delivery.
2. Assembly owns one shaft mount and resolves the address fixture. World delivery
   uses the terminal flexible triad, without applying the fixture twice.
3. Contact and renderers consume one immutable head sample. The contact solver
   uses local curvature and the CG lever. Renderers only convert coordinates.

## Alternatives Considered

Separate renderer inputs permit disagreement. A fixed loft-to-yaw conversion
cannot reproduce a rotating bore with different shaft presentations.

## Consequences

Exporters require the native mesh in metres. A legacy run without recorded
shaft-tip positions must be replayed to produce samples. The synthetic face
model has no measured calibration.

## Validation

Run `python3 -m pytest tests/unit/physics/test_sampled_head_pose.py` for
landmarks, signed strikes, spin loft, torsional motion and import direction.
