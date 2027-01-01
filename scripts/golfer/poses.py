"""Pose a golfer from a supplied kinematic driver without changing the fit."""

import csv
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Ro
from src.shared.python.anatomical_angles.wrist_rom import evaluate_rom

RB = 0.021335
# Beyond this distance past the wrist a hand is rigid on the club (metres).
HAND_BLEND_M = 0.025
# Dimensionless residual / bind forearm length (99.05 micrometres at 0.283 m).
SEATED_TOL_RATIO = 3.5e-4


def unit(v):
    """Return ``v`` scaled to unit length."""
    return v / np.linalg.norm(v)


def q2R(q):
    """Convert a MuJoCo ``wxyz`` quaternion to a rotation matrix."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(q, float))
    return R.reshape(3, 3)


def sst(x):
    """Clamp ``x`` to [0, 1] and apply the smoothstep polynomial."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def between(a, b):
    """Return the shortest rotation taking direction ``a`` onto ``b``."""
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    n = np.linalg.norm(c)
    return (
        np.eye(3)
        if n < 1e-9
        else Ro.from_rotvec(c / n * np.arctan2(n, a @ b)).as_matrix()
    )


class Golfer:
    """A golfer posed from the kinematic driver."""

    last: dict[str, float | None]
    info: tuple[np.floating | float, np.floating | float]

    def __init__(s, g, contact):
        """Bind the skin to driver ``g`` and place the ball at sample ``contact``."""
        s.g = g
        m = s.m = g.m
        s.d = g.d
        s.sk = list(range(m.nskin))
        s.b0 = m.skin("body_skin_skin").id

        def nm(t):
            """Return the first body whose name ends with ``t``."""
            return [i for i in range(m.nbody) if m.body(i).name.endswith(t)][0]

        s.club = nm("Clubface Vector")
        s.B = {
            "L": (nm("Left Elbow Joint/Spherical Solid"), nm("LLowerForearm"), s.club),
            "R": (nm("Spherical Solid1"), nm("RLowerForearm"), nm("RHandStandoff")),
        }
        s.bones = {
            m.skin_bonebodyid[j]: j
            for j in range(
                m.skin_boneadr[s.b0], m.skin_boneadr[s.b0] + m.skin_bonenum[s.b0]
            )
        }
        start = int(g.kn[0])
        s.trail = s._mean_trail_hand(start)
        s.bind_hands()
        s.G = [
            i
            for i in range(m.ngeom)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
            and m.geom_group[i] < 3
            and m.geom_rgba[i][3] > 0
            and m.geom(i).name.startswith("visual")
            and "_hand" not in m.geom(i).name
        ]
        s._unwrap_twist(start)
        s.check_hands_seated()
        s._place_ball(contact)

    def bind_hands(s):
        """Bind the forearm skin and both grip-hand meshes to the wrist bones.

        Requires ``m``, ``b0``, ``B``, ``bones`` and ``trail``; sets ``V`` and
        ``side``. Subclasses that build their own driver call this rather than
        estimating a pivot from the mesh, then ``check_hands_seated``.
        """
        m = s.m
        a, n = m.skin_vertadr[s.b0], m.skin_vertnum[s.b0]
        s.V = m.skin_vert[a : a + n].astype(float)
        s.side = {
            q: s._bind_side(q, mesh)
            for q, mesh in (
                ("L", "visual_vmesh_0_lead_hand"),
                ("R", "visual_vmesh_0_trail_hand"),
            )
        }

    def check_hands_seated(s):
        """Require both drawn hands to stay where the model authored them on the grip.

        Requires finite bind data and posed transforms, a positive bind forearm
        length, and ``last``. Leaves ``last`` unchanged, including on failure.

        Raises:
            ValueError: on invalid inputs or evaluated positions, no vertex past
                the wrist blend, or a placement residual / bind forearm length
                greater than ``SEATED_TOL_RATIO``.
        """
        Rc, pc = s.d.xmat[s.club].reshape(3, 3), s.d.xpos[s.club]
        last = dict(s.last)
        try:
            for q in "LR":
                z = s.side[q]
                for name in ("hv", "grip", "E", "W", "ax", "Re", "Rh", "Rv", "pv"):
                    if not np.isfinite(z[name]).all():
                        raise ValueError(f"{q} hand {name} must be finite")
                elbow, _, wrist = s.B[q]
                for transform in (Rc, pc, s.d.xmat[elbow], s.d.xpos[[elbow, wrist]]):
                    if not np.isfinite(transform).all():
                        raise ValueError(f"{q} hand posed transforms must be finite")
                length = np.linalg.norm(z["E"] - z["W"])
                if not (np.isfinite(length) and length > 0):
                    raise ValueError(
                        f"{q} hand bind forearm length must be finite and positive"
                    )
                held = (z["hv"] - z["W"]) @ z["ax"] < -HAND_BLEND_M
                if not held.any():
                    raise ValueError(f"{q} hand has no vertex past the wrist blend")
                s.last[q] = None
                drawn = s.move(q, z["hv"][held])
                authored = z["grip"][held] @ Rc.T + pc
                if not (np.isfinite(drawn).all() and np.isfinite(authored).all()):
                    raise ValueError(f"{q} hand evaluated positions must be finite")
                worst = np.linalg.norm(drawn - authored, axis=1).max()
                if not worst / length <= SEATED_TOL_RATIO:
                    raise ValueError(
                        f"{q} hand drawn {worst * 1000:.1f} mm off the grip"
                    )
        finally:
            s.last = last

    def _mean_trail_hand(s, start):
        """Return the trail hand pose in the club frame, averaged to impact."""
        d = s.d
        hand = s.B["R"][2]
        Rs, Ps = [], []
        for t in range(start, s.g.I, 6):
            s.pose(t)
            Rc = d.xmat[s.club].reshape(3, 3)
            Rs.append(Rc.T @ d.xmat[hand].reshape(3, 3))
            Ps.append(Rc.T @ (d.xpos[hand] - d.xpos[s.club]))
        return Ro.from_matrix(np.array(Rs)).mean().as_matrix(), np.mean(Ps, 0)

    def _mesh_points(s, gi, R, p):
        """Return the mesh vertices of geom ``gi`` rotated by ``R`` and moved by ``p``."""
        m = s.m
        k = m.geom_dataid[gi]
        a, n = m.mesh_vertadr[k], m.mesh_vertnum[k]
        return m.mesh_vert[a : a + n].astype(float) @ R.T + p

    def _bind_side(s, q, mesh):
        """Return the bind data of the hand ``mesh`` and forearm on side ``q``."""
        m = s.m
        gi = m.geom(mesh).id
        k = m.geom_dataid[gi]
        v = s._mesh_points(gi, q2R(m.geom_quat[gi]), m.geom_pos[gi])
        a, n = m.mesh_faceadr[k], m.mesh_facenum[k]
        Rv, pv = (np.eye(3), np.zeros(3)) if q == "L" else s.trail
        je, jf, jh = (s.bones[i] for i in s.B[q])
        Rb, pb = q2R(m.skin_bonebindquat[jh]), m.skin_bonebindpos[jh].astype(float)
        w = np.zeros(len(s.V))
        for j in (je, jf, jh):
            z = slice(
                m.skin_bonevertadr[j], m.skin_bonevertadr[j] + m.skin_bonevertnum[j]
            )
            w[m.skin_bonevertid[z]] += m.skin_bonevertweight[z]
        E = m.skin_bonebindpos[je].astype(float)
        return {
            "w": w,
            "hv": (v - pv) @ Rv @ Rb.T + pb,
            "grip": v,
            "f": m.mesh_face[a : a + n],
            "E": E,
            "W": pb,
            "ax": unit(E - pb),
            "Re": q2R(m.skin_bonebindquat[je]),
            "Rh": Rb,
            "ph": pb,
            "Rv": Rv,
            "pv": pv,
            "mat": m.mat(m.geom_matid[gi]).name,
            "others": [j for j in s.bones.values() if j not in (je, jf, jh)],
        }

    def _unwrap_twist(s, start):
        """Record continuous forearm twist and closure, outward from ``start``."""
        N = len(s.g.r["face"])
        s.TW = np.zeros((N, 2))
        s.chk = np.zeros((N, 2, 2))
        for seq in (range(start, N), range(start, -1, -1)):
            s.last = {"L": None, "R": None}
            for i in seq:
                s.pose(i)
                for j, q in enumerate("LR"):
                    s.move(q, s.side[q]["W"][None])
                    s.TW[i, j] = s.last[q]
                    s.chk[i, j] = s.info

    def _place_ball(s, c):
        """Set the ball so it touches the drawn face at sample ``c``, on the turf."""
        s.pose(c)
        p = s.g.val(s.g.r["face"], c)
        s.facec = p
        gi = s.m.geom("visual_vmesh_10_head").id
        v = s._mesh_points(gi, s.d.geom_xmat[gi].reshape(3, 3), s.d.geom_xpos[gi])
        near = v[np.hypot(v[:, 0] - p[0], v[:, 2] - RB) < 0.016]
        s.O = np.array(
            [p[0], (near[:, 1].min() if len(near) else p[1]) - RB - 0.001, 0.0]
        )
        s.head = v

    def pose(s, u):
        """Pose the underlying model at fractional sample ``u``."""
        s.g.pose(float(u))

    def cw(s, p):
        """Map world points into the ball-origin course frame."""
        return np.asarray(p, float) - s.O

    def move(s, q, v):
        """Map wrist-local bind vertices ``v`` of side ``q`` into the world."""
        z = s.side[q]
        d = s.d
        Xe = d.xpos[s.B[q][0]]
        Rc, pc = d.xmat[s.club].reshape(3, 3), d.xpos[s.club]
        RC = Rc @ z["Rv"] @ z["Rh"].T
        Xw = d.xpos[s.B[q][2]]
        aw = unit(Xe - Xw)
        Lb = np.linalg.norm(z["E"] - z["W"])
        Re = d.xmat[s.B[q][0]].reshape(3, 3) @ z["Re"].T
        Fw = between(RC @ z["ax"], aw) @ RC
        Fe = between(Re @ z["ax"], aw) @ Re
        rv = Ro.from_matrix(Fw @ Fe.T).as_rotvec()
        ph = rv @ aw
        ref = s.last[q]
        if ref is not None:
            ph -= 2 * np.pi * np.round((ph - ref) / (2 * np.pi))
        s.last[q] = ph
        s.info = (
            (np.linalg.norm(Xe - Xw) / Lb - 1) * 100,
            np.degrees(np.arccos(np.clip((RC @ z["ax"]) @ aw, -1, 1))),
        )
        u = (v - z["W"]) @ z["ax"]
        sh = np.clip(1 - u / Lb, 0, 1)
        # Axial twist ends at the joint. Swing the cross-section around
        # that joint, then absorb closure residual on the palm side only.
        arm = Ro.from_rotvec((ph * sh)[:, None] * aw).apply((v - z["W"]) @ Fe.T)
        bend = Ro.from_matrix(RC @ Fw.T).as_rotvec()
        hand_weight = sst((0.014 - u) / 0.028)
        offset = pc + Rc @ z["pv"] - Xw
        return (
            Xw
            + Ro.from_rotvec(hand_weight[:, None] * bend).apply(arm)
            + sst(-u / HAND_BLEND_M)[:, None] * offset
        )

    def audit(s, path, samples):
        """Check all native and rendered samples, including fractional contact."""
        with open(path, "w", newline="", encoding="utf-8") as stream:
            out = csv.writer(stream)
            out.writerow(
                [
                    "frame",
                    "side",
                    "hinge_mm",
                    "stretch_pct",
                    "flex_deg",
                    "radial_deg",
                    "pronation_deg",
                    "Q",
                    "outside",
                ]
            )
            for u in np.union1d(np.arange(len(s.TW)), samples):
                s.pose(u)
                for j, q in enumerate("LR"):
                    s.last[q] = s.TW[int(u), j]
                    z = s.side[q]
                    wrist, elbow = s.move(q, np.array([z["W"], z["E"]]))
                    anchor = s.d.xanchor[s.m.joint(q + "WInputX").id]
                    error = np.linalg.norm(wrist - anchor) * 1000
                    stretch = 100 * (
                        np.linalg.norm(elbow - wrist)
                        / np.linalg.norm(s.d.xpos[s.B[q][0]] - anchor)
                        - 1
                    )
                    if not (error <= 5 and abs(stretch) <= 0.5):
                        raise ValueError((u, q, error, stretch))
                    y, x, f = [
                        s.d.joint(q + name).qpos[0]
                        for name in ("WInputY", "WInputX", "FInput")
                    ]
                    angles = np.array([[-y, x, -f]])
                    rom = evaluate_rom(angles)
                    out.writerow(
                        [
                            u,
                            q,
                            error,
                            stretch,
                            *np.degrees(angles[0]),
                            rom.q[0],
                            rom.violated[0],
                        ]
                    )

    def lbs(s, sk, only=None):
        """Linear-blend skin ``sk``, optionally over the bones in ``only``."""
        m, d = s.m, s.d
        a, n = m.skin_vertadr[sk], m.skin_vertnum[sk]
        V = m.skin_vert[a : a + n].astype(float)
        o = np.zeros((n, 3))
        for j in range(m.skin_boneadr[sk], m.skin_boneadr[sk] + m.skin_bonenum[sk]):
            if only is not None and j not in only:
                continue
            z = slice(
                m.skin_bonevertadr[j], m.skin_bonevertadr[j] + m.skin_bonevertnum[j]
            )
            i, w = m.skin_bonevertid[z], m.skin_bonevertweight[z]
            b = m.skin_bonebodyid[j]
            R = d.xmat[b].reshape(3, 3) @ q2R(m.skin_bonebindquat[j]).T
            np.add.at(
                o, i, w[:, None] * ((V[i] - m.skin_bonebindpos[j]) @ R.T + d.xpos[b])
            )
        return o

    def at(s, u):
        """Vertices of every skin then both hands (course frame), and position and rotation of each rigid part."""
        s.pose(u)
        i = int(u)
        j = min(i + 1, len(s.TW) - 1)
        tw = s.TW[i] * (1 - (u - i)) + s.TW[j] * (u - i)
        s.last = {"L": tw[0], "R": tw[1]}
        out = [s.lbs(sk) for sk in s.sk]
        P = out[s.sk.index(s.b0)]
        for q in "LR":
            z = s.side[q]
            ix = np.flatnonzero(z["w"] > 1e-4)
            acc = s.lbs(s.b0, z["others"])
            P[ix] = acc[ix] + z["w"][ix, None] * s.move(q, s.V[ix])
        out += [s.move(q, s.side[q]["hv"]) for q in "LR"]
        return (
            s.cw(np.concatenate(out)).astype(np.float32),
            s.cw(s.d.geom_xpos[s.G]).astype(np.float32),
            s.d.geom_xmat[s.G].astype(np.float32),
        )

    def static(s):
        """Return the frame-independent skin, geom and material tables."""
        m = s.m
        o: dict = {"skins": [], "geoms": []}
        a = 0
        for i in s.sk:
            n = int(m.skin_vertnum[i])
            o["skins"].append(
                {
                    "name": m.skin(i).name,
                    "mat": m.mat(m.skin_matid[i]).name,
                    "va": a,
                    "vn": n,
                    "faces": m.skin_face[
                        m.skin_faceadr[i] : m.skin_faceadr[i] + m.skin_facenum[i]
                    ].tolist(),
                }
            )
            a += n
        for q in "LR":
            z = s.side[q]
            o["skins"].append(
                {
                    "name": f"hand_skin_{q}",
                    "mat": z["mat"],
                    "va": a,
                    "vn": len(z["hv"]),
                    "faces": z["f"].tolist(),
                }
            )
            a += len(z["hv"])
        for g in s.G:
            k = m.geom_dataid[g]
            o["geoms"].append(
                {
                    "name": m.geom(g).name,
                    "mat": m.mat(m.geom_matid[g]).name,
                    "verts": m.mesh_vert[
                        m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]
                    ].tolist(),
                    "faces": m.mesh_face[
                        m.mesh_faceadr[k] : m.mesh_faceadr[k] + m.mesh_facenum[k]
                    ].tolist(),
                }
            )
        o["mats"] = {
            m.mat(i).name: {"rgba": m.mat(i).rgba.tolist()} for i in range(m.nmat)
        }
        return o
