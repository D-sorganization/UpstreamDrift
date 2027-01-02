"""Closure checks on a dynamics file -> checks.json and a printed table. usage: checks.py DYNAMICS_NPZ"""

# ruff: noqa: C408, E401, E701, E702, E731, E741, UP031
# fmt: off
import sys, json
from pathlib import Path
import numpy as np
def entry(err,ref,unit):
    """One closure result: absolute error, its scale and the ratio (None for a zero scale)."""
    return dict(error=float(err),reference=float(ref),percent=float(100*err/ref) if ref else None,unit=unit)
def main(path):
    """Write checks.json beside the dynamics file at path and print it."""; from scipy.integrate import cumulative_simpson
    path=Path(path); z=dict(np.load(path)); r=float(z['rate']); I=int(z['last_pre_impact']); Tr=int(z['last_trusted']); A,TP=int(z['ev_frames'][0]),int(z['ev_frames'][1]); w=slice(A,Tr+1); o={}; dot=lambda a,b:(a*b).sum(-1); from scipy.constants import g as G
    def put(n,err,ref,u): o[n]=entry(err,ref,u)
    ig=lambda x,a,b:cumulative_simpson(x[a:b+1],dx=1/r,axis=0,initial=0)
    def balance(n,E,P):
        for tag,a,b in (('address-trusted',A,Tr),('top-trusted',TP,Tr),('top-impact',TP,I)): e=ig(P,a,b)-(E[a:b+1]-E[a]); put(f'{n} {tag}',np.abs(e).max(),np.ptp(E[a:b+1]),'J')
    Ec=z['club_KE_trans']+z['club_KE_rot']+z['club_PE']+z['club_SE']; Pg=z['grip_P_force']+z['grip_P_moment']; balance('club energy: grip work - damping vs dE',Ec,Pg-z['club_damping_loss'])
    Es=(z['body_KE_trans']+z['body_KE_rot']+z['body_PE']).sum(1)+z['club_SE']; Ps=z['dof_power'].sum(1)+z['foot_power'].sum(1)+z['closure_power']-z['club_damping_loss']; balance('whole system: joints + feet + grip gap - damping vs dE',Es,Ps)
    put('club power: sum of sources vs grip power',np.abs(z['club_power_by_source'].sum(1)-Pg)[w].max(),np.abs(Pg[w]).max(),'W')
    for n,q in (('joint force',('joint_F','joint_F_ztcf','joint_F_zvcf')),('joint moment',('joint_M','joint_M_ztcf','joint_M_zvcf')),('grip force',('grip_F','grip_F_ztcf','grip_F_zvcf')),('grip couple',('grip_M','grip_M_ztcf','grip_M_zvcf'))): a,b,c=[z[k][w] for k in q]; put(n+': ZTCF + ZVCF - total',np.abs(b+c-a).max(),np.abs(a).max(),'N or N m')
    gf=z['grip_F']+[0,0,-G*float(z['club_mass'])]
    for tag,a,b in (('address-trusted',A,Tr),('top-impact',TP,I)):
        e=ig(gf,a,b)-(z['club_p'][a:b+1]-z['club_p'][a]); put('club impulse vs momentum '+tag,np.abs(e).max(),np.abs(np.ptp(z['club_p'][a:b+1],axis=0)).max(),'N s')
        e=ig(z['grf_F']+[0,0,-G*float(z['total_mass'])],a,b)-(z['sys_p'][a:b+1]-z['sys_p'][a]); put('body+club impulse vs momentum '+tag,np.abs(e).max(),np.abs(np.ptp(z['sys_p'][a:b+1],axis=0)).max(),'N s')
        e=ig(z['grf_M_com'],a,b)-(z['sys_H'][a:b+1]-z['sys_H'][a]); put('angular impulse vs angular momentum '+tag,np.abs(e).max(),np.abs(np.ptp(z['sys_H'][a:b+1],axis=0)).max(),'N m s')
    put('feet forces sum vs GRF',np.abs(z['foot_F'].sum(1)-z['grf_F'])[w].max(),np.abs(z['grf_F'][w]).max(),'N')
    mf=(z['foot_M']+np.cross(z['foot_pos']-z['sys_com'][:,None],z['foot_F'])).sum(1); put('feet moments about COM vs dH/dt',np.abs(mf-z['grf_M_com'])[w].max(),np.abs(z['grf_M_com'][w]).max(),'N m')
    put('pelvis root: leftover force',np.abs(z['joint_F'][w,0]).max(),np.abs(z['grf_F'][w]).max(),'N'); put('pelvis root: leftover moment',np.abs(z['joint_M'][w,0]).max(),np.abs(z['grf_M_com'][w]).max(),'N m')
    put('Newton-Euler joint moment vs torque',z['chk_tau_err'][w].max(),np.abs(z['dof_tau'][w]).max(),'N m'); put('two hands vs net grip wrench',z['chk_hands_err'][w].max(),np.linalg.norm(z['grip_F'][w],axis=1).max(),'N or N m')
    dp=np.stack([z['dof_power'][:,z['dof_body']==b].sum(1) for b in range(28)],1); dj=z['joint_power'].copy(); dj[:,0]=0; k=[i for i in range(28) if not 9<=i<=12]; put('joint power: moment x relative spin vs torque x rate',np.abs(dj-dp)[w][:,k].max(),np.abs(dp[w]).max(),'W')
    # independent: positions differentiated twice, no Jacobians
    a2=np.gradient(np.gradient(z['body_com'][:I],1/r,axis=0),1/r,axis=0); e=(a2-z['body_acom'][:I])[A:Tr-2]; put('body COM acceleration vs twice-differentiated position (frame-rate stencil)',np.abs(e).max(),np.abs(z['body_acom'][A:Tr-2]).max(),'m/s^2')
    o['stored fit pelvis residual (N)']=dict(peak=float(z['fit_residual_peak_N']),limit=float(z['fit_residual_limit_N']))
    path.with_name('checks.json').write_text(json.dumps(o,indent=1))
    for k,v in o.items(): sys.stdout.write(f'{k:74} ' + str(v if 'peak' in v else '%.3g of %.4g %s  (%.2g%%)'%(v['error'],v['reference'],v['unit'],v['percent']))+'\n')
if __name__=='__main__': main(sys.argv[1])
