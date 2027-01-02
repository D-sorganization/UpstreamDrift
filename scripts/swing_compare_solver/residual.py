"""Recover the time history of the fit's unexplained pelvis load: repeat the stored fit's own force allocation and keep its root residual.
Accepted only if it reproduces the stored peak and joint torques. usage: residual.py OUT_DIR KEY -> residual_raw_<key>.npz (native frames, generalised root forces)"""

# ruff: noqa: E401, E701, E702, E703, SIM115
# mypy: disable-error-code="arg-type"
# fmt: off
import sys, json, time
import numpy as np
def main(out,key):
    """Write residual_raw_<key>.npz, or raise ValueError on a mismatch."""; from common import OUT, InputBundle
    from src.shared.python.motion_matching import kinetic_match as km
    t0=time.time(); keep={}; b=InputBundle.load(OUT/(key+'_g.npz')); f=InputBundle.load(OUT/(key+'_fin.npz')); rec=json.load(open(OUT/(key+'_fin.kinetic_receipt.json'))); s=km.KineticMatchSettings(**{k:(tuple(v) if isinstance(v,list) else v) for k,v in rec['settings'].items()})
    def allocate(*a): keep['r']=km._allocate(*a); return keep['r']
    from src.shared.python.motion_matching.multi_engine_torque_allocator import MujocoForceAdapter as mk
    o,r=km.kinetic_match(b,s,mk(b.spec_bytes),allocate=allocate); R=keep['r']; peak=float(np.linalg.norm(np.asarray(R.delta_tau_root)[:,:3],axis=1).max()); de=float(np.abs(o.efforts-f.efforts).max())
    print('peak',peak,'stored',rec['peaks']['root_residual_n'],'largest torque difference',de,'%.0f s'%(time.time()-t0)); 
    if abs(peak-rec['peaks']['root_residual_n'])>=.5 or de>=1.: raise ValueError('recovered residual does not reproduce the stored fit')
    np.savez(out+f'/residual_raw_{key}.npz',time_s=R.time_s,delta_tau_root=np.asarray(R.delta_tau_root),peak=peak,torque_difference=de)
if __name__=='__main__': main(*sys.argv[1:3])
