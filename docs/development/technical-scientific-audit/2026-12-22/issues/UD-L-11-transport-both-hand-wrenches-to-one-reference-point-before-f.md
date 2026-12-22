# UD-L-11: Transport Both Hand Wrenches to One Reference Point Before Forming Net and Internal Grasp Wrenches

| Field                    | Value                                                                                                     |
| ------------------------ | --------------------------------------------------------------------------------------------------------- |
| Audit ID                 | `UD-L-11`                                                                                                 |
| Severity                 | Medium                                                                                                    |
| Category                 | scientific-accuracy                                                                                       |
| Auditor Confidence       | Confirmed-Reproduced                                                                                      |
| Independent Verification | Not independently re-verified                                                                             |
| Domain                   | [UD-L](../domains/UD-L.md) — Model Generation, Humanoid Builder, Grip/Hand Contact, Club Data and Fitting |
| Suggested Issue Template | Physics                                                                                                   |
| Suggested Labels         | `physics`, `needs-triage`                                                                                 |
| Size                     | S                                                                                                         |
| Suggested Assignee       | Low-level agent                                                                                           |
| Wave                     | 2                                                                                                         |
| Depends On               | None                                                                                                      |
| Related                  | None                                                                                                      |
| Shares Files With        | `UD-L-10`                                                                                                 |
| Owner Decision Needed    | No                                                                                                        |
| Prior Coverage           | none                                                                                                      |
| Baseline Commit          | `06eb3654b6e3`                                                                                            |

## Locations

- `src/shared/python/grip_contact/grip_margin.py` (lines 77-81, 8-10)
- `src/shared/python/grip_contact/grip_margin_swing.py` (lines 96-101)
- `src/shared/python/grip_contact/pad_contact.py` (lines 227)

## Problem

`grasp_wrenches` adds the two hands' `[force, moment]` 6-vectors component-wise. Its docstring assumes both
moments are "about the club grip origin", but each hand's moment is computed about that hand's own grip-frame
origin (`interface.left.position_m` ≠ `interface.right.position_m`; the hands are ≈ 9 cm apart along the grip).
Moments about different points are summed, so the reported net and internal moments are wrong whenever the hands
exert forces.

## Evidence

`grip_margin.py:77-81`:

```python
def grasp_wrenches(lead: PadWrench, trail: PadWrench) -> tuple[np.ndarray, np.ndarray]:
    """``(net, internal)`` 6-vectors ``[force, moment]`` of the two hands."""
    w_lead = np.concatenate([lead.force_n, lead.moment_nm])
    w_trail = np.concatenate([trail.force_n, trail.moment_nm])
    return w_lead + w_trail, 0.5 * (w_lead - w_trail)
```

`pad_contact.py:227` (moment about the side's own club state position):
`moment += cross3(sample.contact_point_m - club.position_m, f_club) - spin`, and `grip_margin_swing.py:96-101`
calls `topology_side_wrench(model, side, hand_states[side][i], club_states[side][i])` per side.

Reproduction (`../evidence/UD-L/grasp_origin.py.txt`): right grip frame at the origin, left 0.09 m up the grip and one diameter across;
hands displaced ±0.2 mm across the grip so they push in opposite directions (a pure couple).

```python
iface = GripInterface(GripFrame("L", (0.09, 0.0, 2*r), I3), GripFrame("R", (0.0, 0.0, 0.0), I3))
model = build_pad_model(iface, squeeze_per_hand_n=600.0)
club = {s: BushingState(np.eye(3), np.array(iface.frame(s).position_m), z, z) for s in "LR"}
d = np.array([0.0, 2.0e-4, 0.0])
hand = {"L": BushingState(np.eye(3), club["L"].position_m + d, z, z),
        "R": BushingState(np.eye(3), club["R"].position_m - d, z, z)}
w = {s: pad_wrench(model, s, hand[s], club[s]) for s in "LR"}
net, internal = grasp_wrenches(w["L"], w["R"])
true_M = w["R"].moment_nm + w["L"].moment_nm + np.cross(club["L"].position_m - club["R"].position_m, w["L"].force_n)
```

Actual output:

```text
L force [0, 199.956, 0] moment about own grip origin [2.5394 0 0]
R force [0, -199.956, 0] moment about own grip origin [2.5394 0 0]
grasp_wrenches net [F, M]: [0 0 0 5.0789 0 0]
true net moment about R origin: [0 0 17.996]; about L origin: [0 0 17.996]
reported net moment: [5.0789 0 0]
```

A pure 18 N·m couple is reported as 5.08 N·m about a different axis.

## Why It Is Wrong

Wrenches add only when expressed about a common point: `M_P = M_O + (O − P) × F`. The grasp map is `G = [I I]`
only after both wrenches are transported to that point (for hands at different points the map contains the
`[r×]` blocks). `static_balance.py:76-80` in the same package does the transport correctly.

## Impact

`GripMarginReport.net_wrench` / `internal_wrench` and the receipt written by `grip_margin_swing.py:253-254` carry a
wrong moment (error = `Δr × F`, tens of N·m for realistic hand forces of a few hundred newtons at 9 cm separation).
The margin itself (per-pad Coulomb ratios) is unaffected.

## Fix Specification

1. Add `reference_point_m: np.ndarray` to `PadWrench` (set by `pad_wrench` to `club.position_m` and by
   `pad_wrenches_by_role` to the side's club state position).
2. Change `grasp_wrenches(lead, trail, *, about_m)` to transport each moment to `about_m` and then form
   `net = w_L + w_R`, `internal = ½(w_L − w_R)`. Choose and document the reference: the lead hand's grip-frame
   origin (recommended, matches the docstring's intent), and write it into the report (`wrench_reference_m`).
3. Correct the module docstring (`grip_margin.py:8-10`) to state the transport explicitly.
4. Bump the receipt schema/version field if one exists; regenerate any stored receipts. Do NOT redefine the
   per-side moments to hide the difference.

## Tests to Add

`tests/unit/grip_contact/test_grasp_wrench_reference.py`: the reproduction → net moment `[0, 0, 17.996] ± 1e-3`
N·m; invariance test: translating both grip origins by the same vector leaves the net force and the net moment
about the (translated) reference unchanged; coincident grip origins reproduce the old result.

## Acceptance Criteria

- [ ] Net moment equals the independently transported sum to 1e-9 for arbitrary grip-origin separation.
- [ ] The reference point is recorded in the report and receipt.

## Size and Dependencies

S–M (≈100 lines). Independent.

## Reproduction Scripts

- [`grasp_origin.py.txt`](../evidence/UD-L/grasp_origin.py.txt)

The scripts are the auditor's originals, stored as `.txt` so they are not collected by linters
or pytest. They contain absolute paths from the audit sandbox; adjust `sys.path` and paths
before running.

## Implementation Protocol

Follow the [agent work protocol](../IMPLEMENTATION_PLAN.md#agent-work-protocol): claim the issue,
re-check every cited line against current `main`, reproduce the defect with a failing test,
implement the Fix Specification, run the repository gates, and open one ready pull request.
If the defect no longer reproduces on current `main`, record that with evidence instead of
changing code.
