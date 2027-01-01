"""Pose a golfer from a supplied kinematic driver without changing the fit."""

import csv
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Ro
from src.shared.python.anatomical_angles.wrist_rom import evaluate_rom

RB = 0.021335


def unit(v):
    return v / np.linalg.norm(v)


def q2R(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.array(q, float))
    return R.reshape(3, 3)


def sst(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def between(a, b):
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    n = np.linalg.norm(c)
    return (
        np.eye(3)
        if n < 1e-9
        else Ro.from_rotvec(c / n * np.arctan2(n, a @ b)).as_matrix()
    )


class Golfer:
    def __init__(s, g, contact):
        s.g = g
        m = s.m = g.m
        d = s.d = g.d
        s.sk = list(range(m.nskin))
        b0 = m.skin("body_skin_skin").id
        s.b0 = b0

        def nm(t):
            return [i for i in range(m.nbody) if m.body(i).name.endswith(t)][0]

        s.club = nm("Clubface Vector")
        s.B = {
            "L": (nm("Left Elbow Joint/Spherical Solid"), nm("LLowerForearm"), s.club),
            "R": (nm("Spherical Solid1"), nm("RLowerForearm"), nm("RHandStandoff")),
        }
        s.bones = {
            m.skin_bonebodyid[j]: j
            for j in range(m.skin_boneadr[b0], m.skin_boneadr[b0] + m.skin_bonenum[b0])
        }
        A = int(g.kn[0])
        impact = g.I
        # trail hand in the club frame, averaged over the swing
        Rs, Ps = [], []
        for t in range(A, impact, 6):
            g.pose(float(t))
            Rc = d.xmat[s.club].reshape(3, 3)
            h = s.B["R"][2]
            Rs.append(Rc.T @ d.xmat[h].reshape(3, 3))
            Ps.append(Rc.T @ (d.xpos[h] - d.xpos[s.club]))
        s.trail = (Ro.from_matrix(np.array(Rs)).mean().as_matrix(), np.mean(Ps, 0))
        s.side = {}
        a, n = m.skin_vertadr[b0], m.skin_vertnum[b0]
        V = m.skin_vert[a : a + n].astype(float)
        s.V = V
        for q, mesh in (
            ("L", "visual_vmesh_0_lead_hand"),
            ("R", "visual_vmesh_0_trail_hand"),
        ):
            gi = m.geom(mesh).id
            k_ = m.geom_dataid[gi]
            v = (
                m.mesh_vert[
                    m.mesh_vertadr[k_] : m.mesh_vertadr[k_] + m.mesh_vertnum[k_]
                ].astype(float)
                @ q2R(m.geom_quat[gi]).T
                + m.geom_pos[gi]
            )
            f = m.mesh_face[
                m.mesh_faceadr[k_] : m.mesh_faceadr[k_] + m.mesh_facenum[k_]
            ]
            Rv, pv = (np.eye(3), np.zeros(3)) if q == "L" else s.trail
            je, jf, jh = (s.bones[i] for i in s.B[q])
            Rb, pb = q2R(m.skin_bonebindquat[jh]), m.skin_bonebindpos[jh].astype(float)
            hv = (v - pv) @ Rv @ Rb.T + pb
            w = np.zeros(n)
            for j in (je, jf, jh):
                z = slice(
                    m.skin_bonevertadr[j], m.skin_bonevertadr[j] + m.skin_bonevertnum[j]
                )
                w[m.skin_bonevertid[z]] += m.skin_bonevertweight[z]
            E = m.skin_bonebindpos[je].astype(float)
            wr = pb
            ax = unit(E - wr)
            s.side[q] = {
                "w": w,
                "hv": hv,
                "f": f,
                "E": E,
                "W": wr,
                "ax": ax,
                "Re": q2R(m.skin_bonebindquat[je]),
                "Rh": Rb,
                "ph": pb,
                "Rv": Rv,
                "pv": pv,
                "mat": m.mat(m.geom_matid[gi]).name,
                "others": [j for j in s.bones.values() if j not in (je, jf, jh)],
            }
        s.G = [
            i
            for i in range(m.ngeom)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH
            and m.geom_group[i] < 3
            and m.geom_rgba[i][3] > 0
            and m.geom(i).name.startswith("visual")
            and "_hand" not in m.geom(i).name
        ]
        s.last = {"L": None, "R": None}
        N = len(g.r["face"])
        s.TW = np.zeros((N, 2))
        s.chk = np.zeros((N, 2, 2))
        for seq in (range(A, N), range(A, -1, -1)):
            s.last = {"L": None, "R": None}
            for i in seq:
                g.pose(float(i))
                for j, q in enumerate("LR"):
                    s.move(q, s.side[q]["W"][None])
                    s.TW[i, j] = s.last[q]
                    s.chk[i, j] = s.info
        c = contact
        s.pose(c)
        p = g.val(g.r["face"], c)
        s.facec = p
        # ball: touches the drawn face at contact, on the turf
        gi = m.geom("visual_vmesh_10_head").id
        k_ = m.geom_dataid[gi]
        v = (
            m.mesh_vert[
                m.mesh_vertadr[k_] : m.mesh_vertadr[k_] + m.mesh_vertnum[k_]
            ].astype(float)
            @ d.geom_xmat[gi].reshape(3, 3).T
            + d.geom_xpos[gi]
        )
        near = v[np.hypot(v[:, 0] - p[0], v[:, 2] - RB) < 0.016]
        s.O = np.array(
            [p[0], (near[:, 1].min() if len(near) else p[1]) - RB - 0.001, 0.0]
        )
        s.head = v

    def pose(s, u):
        s.g.pose(float(u))

    def cw(s, p):
        return np.asarray(p, float) - s.O

    def move(s, q, v):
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
            + sst(-u / 0.025)[:, None] * offset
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
