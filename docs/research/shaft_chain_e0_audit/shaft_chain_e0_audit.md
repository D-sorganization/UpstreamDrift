# E0 Audit: Club Shaft Chain Flex (#18278)

Step E0 of epic #18278: audit `src/shared/python/motion_matching/club_shaft_chain.py`
before any shaft-model change. One-at-a-time study of EI, head mass, damping,
link count and acceleration filtering, plus centrifugal stiffening, the
showcase golfer's flex profile and published measured ranges. Deflection is
reported, never scaled or clamped.

Reproduce (deterministic, synthetic input; the N = 8 link case sets the run
time): `python3 -m scripts.shaft_chain_audit.e0 out.json`. Harness:
`scripts/shaft_chain_audit/e0.py`; tests: `tests/unit/scripts/test_shaft_chain_audit.py`.
The driving motion is the committed demo swing `driver_v2_bundle.npz` (impact
at 1.323 s): forward kinematics of its rigid reference gives the grip pose
track of the grip-driven chain solver, so every case sees the same hands
(#15684). `Lead` is the in-plane (toward target) and `droop` the toe-down
component of the tip deflection at impact.

## Flex Profile the Showcase Golfer Uses

`src/config/golfer_model_versions.json` (`full_body_skinned_flex_v2`) sets
`club.shaft.model = "chain"`, flex `Stiff`; a spec without `club.shaft` (the
demo bundle) gets it via `with_shaft_model(..., "chain", {})`, which builds
the default chain: 4 links, midpoint lumping `k_i = EI(s_i)/ds`,
stiffness_scale 1.0, torsion off, damping ratio 0.02 (default, not measured),
E = 80.88 GPa calibrated to the Stiff 258 cpm rating (5 in butt clamp plus
head), EI butt/mid/tip 67.2/40.0/18.6 N m^2, span 0.891 m, profile
`default_not_measured` (synthetic tube). The R11 receipt's `shaft_spec` is
this chain.

## Static Bench Against a Published 261 Cpm Shaft

MacKenzie et al. (2018, Table 1) bench values for two 261 cpm shafts, and the
model under the same loads:

| Bench load | Measured | Model |
| --- | --- | --- |
| 6 in butt clamp, 3.9 lbf at 1 in from tip | 87 mm | 96.2 mm (+10.6 %) |
| 1 in tip clamp, 2 lbf at 1 in from butt | 121-129 mm | 133.6 mm (+3.6 % to +10.5 %) |
| First frequency, 5 in butt clamp | 261 cpm | 258 cpm (calibrated) |
| First frequency, grip-end clamp (0.265 m) | - | 304.7 cpm |

Both bench deflections integrate the moment from the loaded point to the clamp:
the butt-clamped bench puts the largest moment at the stiff butt, the
tip-clamped bench at the soft tip, so the model deflects more under the lower
2 lbf tip-clamped load. The rating is met by construction, and both static
bench compliances agree with the measured 261 cpm shaft to roughly 10 %
(butt-clamped +10.6 %, tip-clamped +3.6 % to +10.5 %): the generic EI shape is
consistent with the measured shafts, not the cause of the excess flex.

## One-at-a-Time Sensitivity

Same grip track and chain except the named parameter; RK4 step chosen so the
step-stability number is at most 0.8 (RK4 loses stability near 2.6).

| Axis | Case | Impact (mm) | Lead (mm) | Droop (mm) | Peak (mm) | t_peak (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| baseline | none | 122.2 | 93.3 | 78.2 | 243.2 | -0.069 |
| EI | stiffness_scale=0.5 | 34.6 | -22.2 | 26.5 | 343.8 | -0.047 |
| EI | stiffness_scale=0.75 | 78.7 | 44.3 | 64.9 | 284.5 | -0.054 |
| EI | stiffness_scale=1.5 | 128.6 | 117.1 | 52.0 | 184.7 | -0.082 |
| EI | stiffness_scale=2 | 91.9 | 88.2 | 25.1 | 141.3 | -0.087 |
| head mass | head_mass_kg=0.15 | 123.5 | 94.8 | 78.5 | 242.8 | -0.069 |
| head mass | head_mass_kg=0.25 | 121.3 | 92.2 | 78.1 | 243.5 | -0.068 |
| head mass | head_mass_kg=0.3 | 122.1 | 86.7 | 78.9 | 243.6 | -0.068 |
| damping | damping_ratio=0 | 135.4 | 103.0 | 87.0 | 250.2 | -0.067 |
| damping | damping_ratio=0.01 | 128.6 | 98.0 | 82.5 | 246.6 | -0.068 |
| damping | damping_ratio=0.05 | 105.6 | 74.9 | 67.6 | 234.0 | -0.069 |
| damping | damping_ratio=0.1 | 79.7 | 61.5 | 50.6 | 221.3 | -0.071 |
| links | n_links=1 | 142.4 | 135.6 | 37.0 | 191.9 | -0.082 |
| links | n_links=2 | 145.4 | 119.2 | 81.7 | 230.9 | -0.073 |
| links | n_links=8 | 116.8 | 81.5 | 76.7 | 246.6 | -0.067 |
| filter | lowpass_cutoff_hz=None | 117.6 | 77.5 | 88.0 | 242.6 | -0.063 |
| filter | lowpass_cutoff_hz=10.0 | 183.9 | 163.9 | 80.3 | 264.0 | -0.069 |
| filter | lowpass_cutoff_hz=40.0 | 116.4 | 76.2 | 87.5 | 242.1 | -0.063 |

- **EI.** Peak falls monotonically with stiffness (344 to 141 mm), but the
  impact value is non-monotonic and the lead swings from -22 mm (lagging) at
  0.5 to +117 mm at 1.5. A 1.5x stiffer shaft bends more at impact than the
  rated one: the impact value is the phase of a resonant mode, not a static
  compliance.
- **Head mass.** Within 2 % for the total impact deflection over 0.15-0.3 kg
  (121.3-123.5 mm at impact; peak 242.8-243.6 mm): `build_shaft_chain`
  recalibrates E to the flex cpm for the new head mass, so the stiffer shaft
  cancels the heavier head. The lead component falls 7 % from 94.8 mm at
  0.15 kg to 86.7 mm at 0.30 kg.
- **Damping.** The 2 % default is not measured. Default 0.02 versus undamped
  changes the impact value by about 10 % (122.2 vs 135.4 mm; lead 93.3 vs
  103.0 mm). The peak stays 221-250 mm over the tested zeta 0-0.10 sweep, but
  at zeta 0.10 the impact value falls 35 % (122.2 to 79.7 mm), so damping above
  2 % cannot be excluded as a contributor. Reaching the tour lead is an
  extrapolation beyond the tested sweep: even at zeta 0.10 the lead is
  61.5 mm, and the trend needs zeta well above 0.15.
- **Link count.** N = 2 vs 4 changes the impact value 19 % (peak 5 %); N = 4
  vs 8 differs 4.4 % at impact (122.2 vs 116.8 mm) and 1.4 % in peak (243.2
  vs 246.6 mm); N = 1 is a single mid-span hinge. Lumping is not the cause.
- **Acceleration filtering.** The grip-driven solver zero-phase low-passes
  the grip pose/rotation track (default 20 Hz; its second derivative drives
  the chain). The cutoff moves the impact lead from 77.5 mm (raw) to 163.9 mm
  (10 Hz): a phase lever, a chosen setting (the pipeline trajectory filter is
  25 Hz pre-impact, 12 Hz after), not a shaft property.

## Centrifugal Stiffening

First bending frequency of the 4-link chain rotating at Omega about the
grip-end hub (tangent stiffness = springs + curvature of -1/2 Omega^2 I_axis):

| Omega (rad/s) | In-plane (Hz / cpm) | Out-of-plane (Hz / cpm) |
| ---: | ---: | ---: |
| 0 | 5.08 / 304.7 | 5.08 / 304.9 |
| 28 | 5.60 / 336.0 | 7.15 / 429.1 |
| 45 | 6.25 / 375.0 | 9.50 / 569.8 |
| 50 | 6.46 / 387.9 | 10.24 / 614.5 |

At the impact rotation rate (about 48-50 rad/s, R11 receipt) centrifugal
tension raises the in-plane (lead/lag) stiffness by 62 % and the out-of-plane
(toe-down) stiffness by 4.1x. The static 258 cpm rating understates the
in-swing stiffness; the nonlinear MuJoCo chain already carries this
stiffening (R11: the bend rate at contact is set by it), so it is not the
source of excess flex.

## Impact Deflection Against Published Measured Ranges

Committed showcase evidence (anthro_driver_seeds run, same chain): R11
receipt max deflection 0.195 m, at impact 0.076 m, max joint angle 0.138 rad;
C4 tip deflection 0.102 m at impact (lead 0.096, toe-down 0.032) and peak
0.195 m. E0 reduced run (baseline row): 122 mm at impact (lead 93, droop 78),
peak 243 mm at -69 ms.

| Reference | Value | Kind | E0 baseline | Ratio | C4 full body | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| GEARS tour, horizontal bend at impact | 48.41 +/- 13.37 mm | measured | 93.3 mm lead | 1.93x, +3.36 SD | 96.1 mm | 1.99x, +3.57 SD |
| GEARS tour, vertical bend at impact | 29.76 +/- 7.33 mm | measured | 78.2 mm droop | 2.63x, +6.61 SD | 32.4 mm | 1.09x, +0.36 SD |
| MacKenzie & Sprigings (2009), simulated lead | 62.5 mm | simulation | 93.3 mm | 1.49x | 96.1 mm | 1.54x |
| MacKenzie & Sprigings (2009), simulated toe-down | 22.7 mm | simulation | 78.2 mm | 3.4x | 32.4 mm | 1.43x |
| Newman et al. (1997), max deflection | up to 75 mm | measured | peak 243.2 mm | 3.24x | peak 195 mm | 2.60x |
| Mather & Jowett (2000), post-impact bend | up to 200 mm | measured | peak 243.2 mm | 1.22x | peak 195 mm | 0.98x |

GEARS labels the vertical bend "Deflection" and the horizontal bend "Droop",
the reverse of the academic lead/toe-down names; the comparison uses the
directions. The full-body vertical bend matches the tour mean; the excess is
the horizontal lead at impact (about 2x the tour mean, above the simulated
regular-flex lead) and the pre-impact peak, which reaches the range only
measured after impact (Mather & Jowett) and is 2.6-3.2x Newman's pre-impact
maximum.

## Cause of the Excessive Flex

1. **Not stiffness, mass or lumping.** EI is anchored to the Stiff 258 cpm
   rating and matches a measured 261 cpm shaft's static bench compliance to
   roughly 10 % in both clamp directions; the grip-end clamp makes the chain
   stiffer (304.7 cpm). Head mass cancels through calibration, and N = 4 is
   within 4.4 % of N = 8 at impact. Damping above the assumed 2 % is
   unmeasured and cannot be excluded as a contributor (at zeta 0.10 the impact
   value falls 35 %). Centrifugal stiffening is large and present.
2. **A resonantly driven first bending mode, with the input phase setting
   the impact value.** 4.3-5.1 Hz at rest and 6.5-10 Hz at 50 rad/s, 2 %
   damping, rigid grip clamp (no hand or wrist compliance, no golfer
   adaptation). The release drives a lag peak of 243 mm at -69 ms; the impact
   value is where the ring is (EI scale and the 20 Hz acceleration low-pass
   move the lead from -22 to +164 mm). The default 20 Hz filter adds about
   16 mm of lead over the raw track.
3. **The residual factor of about two at impact is consistent with the input
   frame.** The rigid-fit swing carries the real shaft's bend (absorbed-bend
   caveat, `flex_sweep.DISCLOSURES["capture_absorbed_bend_caveat"]`, #15150
   C9/C23), so re-driving a flexible chain from it applies the real bend
   again on top of the chain's own. The E0 lead (93-96 mm) is about twice the
   tour mean (48.4 mm), and the full-body vertical component already matches
   the tour mean while the horizontal does not. Splitting it out needs the
   private capture's hand and club markers (C9/C23 refit or E3 validation);
   E0 does not claim the split.
4. **Ruled out as a fix:** scaling or clamping deflection; a constant EI or
   flex change (phase-sensitive, wrong-signed at some settings); head mass;
   non-physical damping. Next: the input-bend treatment and a measured EI and
   damping profile (E1/E3).

## Sources

- GEARS Golf, Findings (Tour Testing Program), https://gearsgolf.com/pages/findings: vertical bend ("Deflection") 29.76 +/- 7.33 mm and horizontal bend ("Droop") 48.41 +/- 13.37 mm at impact, driver, tour players; sample size not stated.
- MacKenzie & Sprigings (2009), Proc. IMechE Part P 223:13-19; MacKenzie (2005) PhD thesis, https://harvest.usask.ca/items/d01289e5-c107-4ce1-91ee-16852e37f6b8: forward-dynamics model, regular flex, 45 m/s: lead 6.25 cm, toe-down 2.27 cm at impact (simulation).
- MacKenzie, Henrikson, Macdonald & Hillier (2018), J. Sports Sci., doi:10.1080/02640414.2018.1479133: 40 golfers, optical motion capture, 261 cpm shafts; Table 1 bench compliances.
- Newman, Clay & Strickland (1997), Proc. 4th Ann. Conf. Mechatronics and Machine Vision in Practice, pp. 265-270, doi:10.1109/MMVIP.1997.625343: maximum deflections up to 75 mm (post-impact vibrations excluded), as reported in Betzler's PhD thesis (Edinburgh Napier).
- Mather & Jowett (2000), The Engineering of Sport, pp. 77-85: deflection change during impact only a few mm; post-impact backward bend up to 200 mm, as reported in Betzler's PhD thesis.
