# UpstreamDrift Audit Implementation Plan

This plan turns the 300 findings of the [audit](README.md) into work that agents can do in parallel. Each issue file
under [issues/](issues/) is the specification for its fix. This page says who may take an issue, in what order, and
how to prove it is done.

## Summary

| Wave     | Severity Addressed | Issues | Independent Lanes | Entry Condition                                              |
| -------- | ------------------ | -----: | ----------------: | ------------------------------------------------------------ |
| 1        | 39 High, 1 Medium  |     40 |                27 | Owner decisions that block the wave are recorded             |
| 2        | 195 Medium, 1 Low  |    196 |               116 | Wave 1 merged, or no overlap with its files and dependencies |
| 3        | 53 Low             |     53 |                47 | Any time after the lane's dependencies merge                 |
| Withheld | Security findings  |     11 |                 – | Scheduled by the owner from the private write-up             |

A lower-severity issue appears in an earlier wave when a more severe one depends on it.

Suggested assignees: low-level agent: 279; senior agent or interactive session: 16; owner decision first, then low-level agent: 5.

## Before Work Starts

1. The owner records the decisions below and chooses which draft issues to file. File security findings as private advisories.
2. Copy the text of an issue file into the GitHub issue without shortening it. The template and labels to use are in its table.
3. Initialise `vendor/ud-tools` at the pinned revision on every machine that will run a fix.
4. Assign lanes, not single issues, so that one agent keeps the context of a file.
5. Keep the fleet cap on open pull requests. Merge order matters more than starting many lanes at once.

### Owner Decisions

These choices change what the correct fix is. An agent must not guess them. Record each answer in the issue before the
work is assigned.

| Decision                                                                | Issues Affected                                                                                              | Recommendation                                                                                                                                                             |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Which ZVCF definition governs every document, API field and label?      | `UD-Q-01`, `UD-Q-02`, `UD-D-07`, `UD-C-08`, `UD-C-11`, `UD-J-12`                                             | SPEC §4: ZVCF is the control component `M⁻¹τ`, in acceleration units. Give the gravity holding torque its own name.                                                        |
| Does ZTCF keep passive joint damping, springs and muscle passive force? | `UD-D-01`, `UD-D-03`, `UD-B-04`, `UD-C-06`, `UD-E-03`, `UD-Q-02`                                             | Keep every force that acts when controls are zero, and state it in SPEC §4. Settle this before `UD-Q-02`: its sum test fails on damped models until ZTCF includes damping. |
| Which torques count as control in the 2D Simscape model?                | `UD-F-02`                                                                                                    | All actuated joints, scapula included, with both counterfactuals taken from the same stored state.                                                                         |
| Is `set_control` in joint space or actuator space?                      | `UD-D-05`, `UD-C-02`, `UD-C-03`                                                                              | Joint torque at the public interface, with the adapter mapping to actuators.                                                                                               |
| What is the canonical gravity value?                                    | `UD-D-13`                                                                                                    | 9.80665 m/s² from one constant, passed to every engine.                                                                                                                    |
| Which wind-direction convention is used?                                | `UD-A-09`                                                                                                    | One convention for all interfaces, shown in the label.                                                                                                                     |
| Which cross-tier engine comparisons are valid?                          | `UD-D-14`                                                                                                    | An explicit allow-list of tier pairs.                                                                                                                                      |
| Should legacy tools be repaired or retired?                             | `UD-J-01`, `UD-J-02`, `UD-J-10`, `UD-L-01`, `UD-L-02`, `UD-L-03`, `UD-O-05`, `UD-O-06`, `UD-F-04`, `UD-F-10` | Retire what has no user. A removal is smaller and safer than a repair, and each issue describes both.                                                                      |
| Is a network-hosted API a supported product?                            | `UD-P-03`, `UD-P-09`, `UD-P-12`                                                                              | Decide before spending effort on the hosted path. If it is not supported, fence it off.                                                                                    |
| See the issue's fix specification                                       | [`UD-D-09`](issues/UD-D-09-no-required-pull-request-check-executes-real-drake-or-pinocc.md)                  | As proposed in the issue                                                                                                                                                   |

## Agent Work Protocol

One agent takes one issue, on one branch, in one pull request. Follow these steps in order.

1. **Check the claim.** Follow the repository's lease and lane rules. Do not start an issue that another agent holds, or
   one whose listed dependencies are not merged.
2. **Read.** Read the whole issue file, its linked evidence, and `CLAUDE.md` and `AGENTS.md`. Line numbers refer to the
   baseline commit `06eb3654b6e3`. If the code has moved, find it by symbol name.
3. **Reproduce.** Write the first test listed under _Tests to Add_ and run it on unmodified `main`. It must fail for the
   reason the issue gives.
4. **Stop if it does not reproduce.** Do not change the code to fit the issue. Comment on the issue with the command, the
   output and the commit, and hand it back. The finding may be fixed already, or wrong.
5. **Fix.** Make the smallest change that satisfies the _Fix Specification_. Do not fix neighbouring findings unless the
   issue says to land them together.
6. **Prove the physics independently.** The expected value in a new test must come from a source other than the code under
   test: a closed form, a hand derivation in the test's docstring, a published value with its citation, or a different
   library. A test that calls the function under test to build its own expected value does not count.
7. **Handle changed goldens honestly.** A fix here often changes stored results. Regenerate a golden file only in the same
   pull request, list the old and new values, and explain the difference from the issue's own numbers. Never widen a
   tolerance, lower a coverage floor or skip a test to get a pass.
8. **Find the siblings.** Search for other copies of the defective code. List them in the pull request. Fix them only if the
   issue includes them.
9. **Run the gates** listed below, then every item under the issue's _Acceptance Criteria_.
10. **Open one ready pull request** to `main` with a conventional title, a `Closes #<issue>` line, the failing-then-passing
    test output, and a Handoff section. Add a change fragment.
11. **Stop after two failed CI repair attempts** and hand the issue to a senior agent with the logs.

### When to Escalate

Hand the issue back, with what you found, if any of these is true:

- the fix needs a decision listed under Owner Decisions that has no recorded answer;
- the change alters a public function used by another repository and the issue does not say so;
- the acceptance criteria cannot be met without hardware, a licensed program or private data;
- your independent reference disagrees with both the code and the issue;
- the change grows beyond about 500 lines.

### Gates

```bash
python3 -m ruff check .
python3 -m ruff format --check .
python3 -m mypy <touched files>
python3 -m pytest <new and affected tests> -n auto --timeout=60
python3 -m pytest -m unit tests/unit/dbc tests/unit/core tests/unit/utils -n auto --timeout=60
python3 scripts/ci/check_file_size_budget.py
python3 scripts/ci/check_error_handling_ratchet.py
python3 -m scripts.check_design_manual_governance      # if a calculation, manual or registry changed
python3 scripts/check_document_title_case.py --staged  # if a heading, caption or label changed
python3 -m scripts.generate_feature_parity_matrix      # if a user-facing feature changed
python3 shared_scripts/changes_fragment.py new --issue N --summary "..."
```

Set `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg MUJOCO_GL=egl SDL_VIDEODRIVER=dummy` first. The fleet rules mention
`python -m scripts.pre_pr`; that module does not exist in this repository, so run the commands above directly. Physics fixes
must be run on the pinned engine versions (`mujoco>=3.6.0,<4.0.0`), because the audit used MuJoCo 4.2.0 for most checks.

### Definition of Done

- The new test fails on the baseline and passes on the branch, and the pull request shows both outputs.
- Every acceptance criterion in the issue is checked, with evidence.
- Expected values are independent of the code under test.
- Documentation, labels and units shown to the user match the new behaviour.
- No tolerance, budget, floor or baseline was loosened.
- Local gates ran and their real results are reported, including anything that could not be run.

## Cross-Repository Work

- **Tools is the canonical home of shared code.** A fix in `vendor/ud-tools/` is lost at the next submodule update. Where an issue
  says that Tools owns the file, open the Tools pull request first, then the UpstreamDrift pin update.
- Follow `docs/shared_tools/seam_rulings.v1.json`. It rules some packages canonical here although their file headers say otherwise
  (see the note on [UD-L](domains/UD-L.md)).
- `UD-B-01` and `UD-B-02` are fixed first in Tools, which holds the source. `UD-B-10` needs a matching Tools change.
- `UD-N-01` (putting pace law) and AffineDrift's `AD-A-05` (slope gravity in the putting simulator) are the same physics: a rolling
  sphere accelerates at 5/7 of the slope component of gravity. Use one derivation for both.
- AffineDrift's audit finding `AD-G-09` asks for one corrected sentence in this repository's `SPEC.md` §4. Make it together with
  `UD-Q-01`.
- Gasification_Model also depends on Tools. Do not change a Tools public signature without checking it.

## Waves

The lanes inside each wave are listed in [LANES.md](LANES.md).

- **Wave 1.** No finding is Critical, so this wave holds the High findings and their prerequisites. Start with the lanes that repair gates (`UD-G-01`, `UD-G-03`, `UD-H-02`, `UD-J-04`, `UD-P-04`) and settle the ZTCF/ZVCF contract (`UD-Q-01`), because later fixes are judged by them. _Finished when_ every High issue is merged, retired or has a recorded owner decision, its reproduction passes on the pinned engine versions, and each repaired gate has a test that shows it failing on bad input.
- **Wave 2.** Narrower errors and misleading outputs. Most are small and suit low-level agents. _Finished when_ every Medium issue is merged or explicitly deferred with a reason.
- **Wave 3.** Small corrections. Batch several from one domain only where the issue says so. _Finished when_ the remaining issues are merged or closed as not planned by the owner.

## Preventing Recurrence

- **Require a negative control for every gate.** A new validator, parity check or acceptance gate ships with a test that feeds it a
  known-bad input and expects a failure.
- **Ban self-referential oracles in review.** An expected value may not come from the function under test or a copy of it.
- **Return a typed unavailable result.** A missing model, solver or datum must raise or return a status the caller has to handle,
  never zeros.
- **Attach units, frame and definition to exported fields.** Most label errors here would be impossible if the field carried them.
- **Run real engines on a required check.** One small model in Drake, Pinocchio and MuJoCo would have caught many adapter defects.
- **Keep one implementation of each formula.** Where Python and Rust must both exist, test both against a third source.
