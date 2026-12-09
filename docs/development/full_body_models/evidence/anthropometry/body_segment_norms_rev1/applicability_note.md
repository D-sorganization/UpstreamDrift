# Applicability Note: Anthropometric & Inertial Parameter Selection for Athletic/Golfing Humanoid Simulation (UpstreamDrift #15299 & #15297)

## 1. Dataset Selection Guide: de Leva (1996) vs. Winter (2009) vs. Dempster (1955)

* **Primary Recommendation for 3D Golf Dynamics — de Leva (1996):**
  Use **de Leva (1996)** (`DOI: 10.1016/0021-9290(95)00178-6`, Table 4) as the default inertial and link-length baseline for an adult athletic/golfing humanoid. Unlike cadaver datasets, de Leva's parameters are derived from in vivo gamma-ray scanning of living, young, physically active adults (Zatsiorsky et al., 1990a) re-referenced directly to 3D joint centers (`SJC`, `EJC`, `WJC`, `HJC`, `KJC`) and standard bony landmarks (`VERT`, `CERV`, `LMAL`, `HEEL`, `TTIP`). Crucially for 3D golf swing simulation, de Leva provides **all three principal radii of gyration** (sagittal, transverse, and longitudinal) for limb segments and **separate male and female parameter sets**.
* **When to Use Winter (2009) (`DOI: 10.1002/9780470549148`):**
  Winter combines **Drillis & Contini (1966)** stature-normalized landmark heights (Figure 4.1, p. 83) with **Dempster (1955)** cadaver mass/CoM/RoG values (Table 4.1, p. 86). Use Winter (2009) primarily for **2D sagittal-plane inverse dynamics**, rapid orthographic stature-proportion sanity checks, or legacy clinical gait benchmarks. Avoid using Winter Table 4.1 alone for high-speed 3D axial-rotation tasks (such as the golf downswing) because Table 4.1 provides only a single planar radius of gyration (`C of G`), omits an isolated trunk radius of gyration, and lacks longitudinal-axis moments of inertia required for segment internal/external rotation torques.
* **When to Use Dempster (1955) (`WADC TR 55-159`):**
  Retain Dempster (1955) strictly for historical compatibility with legacy ergonomic/cockpit models or existing inverse-dynamics pipelines calibrated to Dempster's segmentation planes. Do not mix Dempster's mass fractions (`thigh = 0.100`, `trunk = 0.497`) with de Leva's link definitions (`thigh = 0.1416 M / 0.1478 F`, `trunk = 0.4346 M / 0.4257 F`), as their hip/pelvis dissection boundaries differ fundamentally.

---

## 2. Key Engineering Limitations

1. **Population Bias (College Athletes vs. Older Cadavers vs. General Adults):**
   * *de Leva (1996) / Zatsiorsky et al. (1990a):* Sampled young Caucasian physical-education students (males: `73.0 kg`, `1.741 m`; females: `61.9 kg`, `1.735 m`). Compared to recreational middle-aged or older golfers, this cohort exhibits higher lower-limb muscularity and lower central visceral adiposity, underestimating trunk mass fraction and transverse trunk inertia in higher-BMI adults.
   * *Dempster (1955) / Winter (2009, Table 4.1):* Derived from older, low-body-mass male cadavers experiencing post-mortem fluid shift and muscle atrophy, underestimating athletic thigh and upper-limb muscularity.
   * *ANSUR (Gordon et al., 1989):* Reflects fit U.S. Army personnel and was used by de Leva (1996) for landmark adjustments, offering better external dimensional representativeness for working-age adults than small cadaver samples, though still leaner than general civilian golfers.
2. **Rigid-Body Segment Definitions & Golf Spine Articulation:**
   * *Hip/Trunk Partitioning Mismatch:* Dempster/Winter sever the thigh along the inguinal ligament plane, assigning gluteal mass to the trunk (`trunk = 0.497`, `thigh = 0.100`), whereas Zatsiorsky/de Leva include greater gluteal/hip musculature with the thigh (`trunk = 0.4346 M`, `thigh = 0.1416 M`) and define trunk length from `CERV` (`C7`) to `MIDH` (`0.3465 H` in males) rather than `glenohumeral joint` to `greater trochanter` (`0.288 H` in Winter).
   * *Single-Rigid-Link Trunk Inadequacy for Golf:* A single rigid trunk (`CERV–MIDH`) cannot represent **pelvis–thorax axial dissociation (X-Factor)**, thoracic lateral bend, or distributed thoracolumbar flexion at golf address. For UpstreamDrift golf simulations, subdivide the trunk into at least three articulated rigid bodies (pelvis, abdomen/lumbar, thorax + shoulder girdle) using de Leva's sub-trunk parameters or Winter's thorax/abdomen/pelvis sub-rows while preserving whole-trunk mass and composite CoM.
   * *Distal Segment Reference Lengths:* Winter's hand (`wrist axis to knuckle II`) and foot (`lateral malleolus to metatarsal II`) use shorter denominator lengths than their Figure 4.1 stature fractions (`0.108 H` wrist-to-fingertip; `0.152 H` heel-to-toe) and de Leva's `STYL–DAC3` / `HEEL–TTIP` definitions. Applying Winter's `47.5%` foot RoG to full `0.152 H` foot length artificially inflates foot rotational inertia.
3. **Male vs. Female Scaling:**
   * Uniformly scaling a male rig by stature and body mass introduces systematic kinematic and kinetic errors for female models. In de Leva (1996), females exhibit a shorter thigh-to-stature ratio (`0.2124 H` vs. `0.2425 H` in males), longer trunk-to-stature ratio (`0.3544 H` vs. `0.3465 H`), more proximal thigh CoM (`36.12%` vs. `40.95%`), higher thigh sagittal RoG (`36.9%` vs. `32.9%`), and lower upper-extremity mass fractions (`upper arm + forearm + hand = 4.49%` unilateral vs. `4.94%` in males). Always instantiate sex-specific tables when available rather than applying isotropic stature scaling to male cadaver tables.

---

## 3. Validating Segment Proportions Against Target Stature (`H`)

When instantiating or unit-testing a humanoid rig of target standing stature `H` and total body mass `M`:

1. **Distinguish Projected Vertical Intervals from 3D Euclidean Link Lengths:**
   * *Drillis & Contini (1966) / Winter (2009, Fig. 4.1)* define **collinear vertical elevation intervals** that close to `1.000 H` identically in upright stance:
     `0.039 H (floor-to-ankle) + 0.246 H (shank) + 0.245 H (thigh) + 0.288 H (trunk) + 0.052 H (neck) + 0.130 H (head) = 1.000 H`.
   * *de Leva (1996, Table 4)* defines **3D point-to-point joint-center/landmark distances** (`VERT–CERV`, `CERV–MIDH`, `HJC–KJC`, `KJC–LMAL`) and excludes malleolus-to-floor height (`z_LMAL`). Consequently, scalar summation of de Leva's axial + lower-limb link fractions yields `0.1395 + 0.3465 + 0.2425 + 0.2493 = 0.9778 H` (males) and `0.1405 + 0.3544 + 0.2124 + 0.2492 = 0.9565 H` (females).
   * *Rig Closure Test:* In your neutral upright (`q = 0`) T-pose or anatomical pose, compute the world-frame vertical coordinate `z_vertex - z_sole` via forward kinematics (including ankle-joint/malleolus height above the sole, typically `~0.039 H`, and actual 3D offsets between `CERV`, `MIDH`/`HJC`, and `LMAL`). Require `|(z_vertex - z_sole) - H| / H <= 0.005` (`0.5%`), adjusting ankle plantar offset `z_ankle` or `CERV` neck offset rather than distorting limb link lengths.
2. **Whole-Body Mass Closure Check:**
   Assert exact mass conservation across all `N` rigid bodies:
   `m_head + m_trunk + 2 * (m_upper_arm + m_forearm + m_hand + m_thigh + m_shank + m_foot) == M` within `1e-4 * M` (`1.0000 M` in de Leva Male and Winter Table 4.1; `0.9999 M` before rounding normalization in de Leva Female).
3. **Whole-Body Standing CoM & Wingspan Cross-Checks:**
   * Verify quiet-standing whole-body vertical CoM height falls within `0.54 H` to `0.57 H` above the plantar plane.
   * Verify fingertip-to-fingertip arm span in T-pose (`biacromial_width + 2 * [L_upper_arm + L_forearm + L_hand]`, accounting for wrist-to-stylion endpoint convention) lies within `1.00 H` to `1.06 H` (cross-checked against Gordon et al., 1989 ANSUR stature-to-span distributions; note that naively summing `2 * [0.129 + 0.186 + 0.146 + 0.108] H = 1.138 H` in Winter Figure 4.1 overestimates true wingspan unless joint-axis overlaps are respected).
