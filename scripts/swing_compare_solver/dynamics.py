"""Rigid-body dynamics of one fitted swing -> <key>_dynamics.npz.

Method, per captured frame:
 1. q(t): the fitted joint angles, low-passed at 20 Hz on each side of the strike separately (metrics2_i.splitq).
    v, a: analytic derivatives of one quintic spline through the filtered q, so position, velocity and acceleration agree.
    Shaft bend: the shaft model's own response to the hand motion; its acceleration comes from its equation of motion.
 2. Equation of motion M a + h - p = tau + J' lam. J: trail hand welded to the grip (6 rows) and each heel body (6 rows each).
    a is the captured one, J a is held at the captured value. tau (44 joint torques, none at the pelvis) is the minimum-norm
    solution; lam (grip closure wrench and foot wrenches) then follows uniquely.
 3. Repository split ADR-0062 at the same state and constraint set: ztcf/1 = zero joint torque, zvcf/2 = total - ztcf/1.
 4. Newton-Euler over the tree gives the force and moment the proximal body puts on the distal one at each joint centre.
usage: dynamics.py OUT_DIR KEY SCENE_DIR FIT_DIR
The fit toolkit (core_i, metrics2_i, shaftode, tlo) is local only; put it on PYTHONPATH."""

# ruff: noqa: B023, B905, C408, E401, E701, E702, E731, E741
# mypy: disable-error-code="arg-type, assignment, attr-defined, operator, var-annotated"
# fmt: off
import sys, json
from pathlib import Path
import numpy as np
from scipy.constants import g as G
from scipy.interpolate import make_interp_spline; gv=np.array([0,0,-G])
BODY=['pelvis','lumbar_trunk','thorax','head','l_scapula','l_upper_arm','l_elbow_forearm','l_forearm','hands_grip','shaft_1','shaft_2','shaft_3','shaft_4_head','r_scapula','r_upper_arm','r_elbow_forearm','r_forearm','r_wrist_link','r_thigh','r_shank','r_talus','r_heel','r_toes','l_thigh','l_shank','l_talus','l_heel','l_toes']
JNT=['root','lumbar','thoracic','neck','l_scapular','l_shoulder','l_elbow','l_forearm_rotation','l_wrist','shaft_bend_1','shaft_bend_2','shaft_bend_3','shaft_bend_4','r_scapular','r_shoulder','r_elbow','r_forearm_rotation','r_wrist','r_hip','r_knee','r_ankle','r_subtalar','r_mtp','l_hip','l_knee','l_ankle','l_subtalar','l_mtp']
SEG={'pelvis':[0],'lumbar_trunk':[1],'thorax':[2],'head':[3],'l_scapula':[4],'l_upper_arm':[5],'l_forearm':[6,7],'r_scapula':[13],'r_upper_arm':[14],'r_forearm':[15,16,17],'r_thigh':[18],'r_shank':[19],'r_foot':[20,21,22],'l_thigh':[23],'l_shank':[24],'l_foot':[25,26,27]}
CASES=('total','ztcf','zvcf','zvbl')
def q2R(q):
    """Return the 3x3 rotation matrix of quaternion q."""; import mujoco
    R=np.zeros(9); mujoco.mju_quat2Mat(R,np.array(q,float)); return R.reshape(3,3)
def kinematics(s,key,fc=20.):
    """Return filtered q, its derivatives v and a, extra data and the rate."""; import metrics2_i as mt, shaftode as so
    R=mt.analyse(key); I,rate=R['e']['impact'],R['rate']; Q=mt.splitq(s.q,rate,I,fc); K=so.Club(s.spec); H,X=K.handle(Q[:I]); B,Bv=K.respond(H,X,rate); V=np.zeros_like(Q); A=np.zeros_like(Q); T=len(Q)
    for w in (slice(0,I),slice(I,T)): f=make_interp_spline(np.arange(T)[w]/rate,Q[w],k=5); t=np.arange(T)[w]/rate; V[w]=f(t,1); A[w]=f(t,2)
    Q[:I,K.cols]=B; V[:I,K.cols]=Bv; return Q[:,s.take],V[:,s.take],A[:,s.take],I,rate
class Model:
    def __init__(s,g):
        s.g=g; m=s.m=g.m; s.nb=m.nbody-1; s.par=m.body_parentid[1:].astype(int)-1; s.sub=np.zeros((s.nb,s.nb),bool)
        for b in range(s.nb):
            a=b
            while a>=0: s.sub[a,b]=True; a=s.par[a]
        s.Ib=[q2R(m.body_iquat[b+1])@np.diag(m.body_inertia[b+1])@q2R(m.body_iquat[b+1]).T for b in range(s.nb)]
        sol={x['name'].split('/')[-1]:x for b in g.doc['bodies'] if b['name'].endswith('Clubface Vector') for x in b['solids']}; s.hand={}
        for h,ns in (('lead',('LHand','LHandStandoff')),('trail',('RHand',))):   # hand solids inside the grip body, body frame
            ms=np.array([sol[n]['mass_kg'] for n in ns]); P=[np.array(sol[n]['placement']) for n in ns]; x=[p[:3,:3]@np.array(sol[n]['com_m'])+p[:3,3] for p,n in zip(P,ns)]; c=sum(a*b for a,b in zip(ms,x))/ms.sum()
            J=sum(p[:3,:3]@np.array(sol[n]['inertia_com_kg_m2'])@p[:3,:3].T+a*((y-c)@(y-c)*np.eye(3)-np.outer(y-c,y-c)) for p,n,a,y in zip(P,ns,ms,x)); s.hand[h]=(ms.sum(),c,J)
        # the doc places solids in the native club frame; the model's body frame is offset by a rigid transform, found from the two club point masses and checked against the body's total mass and COM
        s.Rn=None
    def fit_native(s):
        """Rigid transform native club frame -> model body frame, from mass, COM and inertia of the grip body."""
        d=s.g.doc; b=[x for x in d['bodies'] if x['name'].endswith('Clubface Vector')][0]; ms=[];xs=[]
        for x in b['solids']: ms.append(x['mass_kg']); xs.append(np.array(x['placement'])[:3,:3]@np.array(x['com_m'])+np.array(x['placement'])[:3,3])
        nat=dict(zip([x['name'].split('/')[-1] for x in b['solids']],xs)); P=[nat['Shaft Root'],nat['Grip']]; Qm=[s.g.pieces[0][1],s.g.pieces[1][1]]; c=sum(a*y for a,y in zip(ms,xs))/sum(ms); cm=s.m.body_ipos[9]
        A=np.array([P[1]-P[0],c-P[0]]).T; B=np.array([Qm[1]-Qm[0],cm-Qm[0]]).T; A=np.c_[A,np.cross(A[:,0],A[:,1])]; B=np.c_[B,np.cross(B[:,0],B[:,1])]; U,_,Vt=np.linalg.svd(B@A.T); R=U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt; t=Qm[0]-R@P[0]
        s.nat_err=max(np.abs(R@c+t-cm).max(),np.abs(R@P[1]+t-Qm[1]).max()); return R,t
def frame(M,q,v,a):
    """All dynamics at one state. Rows ordered as BODY / JNT; world frame."""
    import mujoco
    from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
    g,m,d=M.g,M.m,M.g.d; nb,nv=M.nb,m.nv
    g.set(q,v*0); grav=d.qfrc_bias.copy(); spring=d.qfrc_passive.copy(); g.set(q,v); Mm=full_mass_matrix(mujoco,m,d); Mm=.5*(Mm+Mm.T); h=d.qfrc_bias.copy(); damp=d.qfrc_passive-spring
    sh,act=g.shaft,g.act; a=a.copy(); p0=spring+damp; a[sh]=np.linalg.solve(Mm[np.ix_(sh,sh)],p0[sh]-h[sh]-Mm[np.ix_(sh,~sh)]@a[~sh])
    Jc,k=g.constraints(); nc=len(Jc); Kinv=np.linalg.inv(np.block([[Mm,-Jc.T],[Jc,np.zeros((nc,nc))]])); P=Kinv[:nv,:nv]
    need=P@(Mm@a+h-p0); tau=np.zeros(nv); tau[act]=np.linalg.lstsq(P[:,act],need,rcond=1e-9)[0]
    # sources, one column each (generalised force, constraint acceleration)
    names=['gravity','velocity','shaft_spring','shaft_damping','captured_foot_and_grip_motion']; F=[-grav,-(h-grav),spring,damp,np.zeros(nv)]; r0=np.zeros(nc); b=[r0,-k,r0,r0,Jc@a+k]
    aj=np.flatnonzero(act); FF=np.c_[np.array(F).T,np.diag(tau)[:,aj]]; BB=np.c_[np.array(b).T,np.zeros((nc,len(aj)))]; X=Kinv@np.vstack([FF,BB]); As,Ls=X[:nv],X[nv:]
    ns=len(F); isv=np.zeros(As.shape[1]); isv[1]=1; isg=np.zeros(As.shape[1]); isg[0]=1; one=np.ones(As.shape[1]); z=np.r_[np.ones(ns),np.zeros(len(aj))]; zb=z.copy(); zb[[1,3,4]]=0
    comb=np.c_[one,z,one-z,zb]                                        # columns: total, ztcf, zvcf (zvcf/2), zvbl (velocity and control zero, foot and grip-gap acceleration zero)
    W=np.c_[comb,np.eye(As.shape[1])]                                 # then every single source
    ac,lc,vw,gw=As@W,Ls@W,isv@W,isg@W                                 # gw, vw: does the case include gravity / velocity terms
    o=dict(resid=np.abs(Mm@a+h-p0-tau-Jc.T@lc[:,0]).max()/max(1,np.abs(tau).max()),acc=np.abs(ac[:,0]-a).max()/max(1,np.abs(a).max())); n=W.shape[1]
    f=np.zeros((nb,n,3)); mo=np.zeros((nb,n,3)); x=d.xipos[1:].copy(); R=d.xmat[1:].reshape(-1,3,3).copy(); vc=np.zeros((nb,3)); w=np.zeros((nb,3)); acom=np.zeros((nb,3)); al=np.zeros((nb,3)); Iw=np.zeros((nb,3,3)); J9=None
    for i in range(nb):
        J,kk=g.jac(i+1,x[i]); vc[i],w[i]=J[:3]@v,J[3:]@v; Iw[i]=R[i]@M.Ib[i]@R[i].T; ma=float(m.body_mass[i+1]); aa=J@ac+np.outer(kk,vw); acom[i],al[i]=aa[:3,0],aa[3:,0]
        f[i]=(ma*(aa[:3]-np.outer(gv,gw))).T; mo[i]=(Iw[i]@aa[3:]+np.outer(np.cross(w[i],Iw[i]@w[i]),vw)).T
    # external wrenches: closure (on the trail wrist link, reaction on the grip body) and feet
    cp=d.site_xpos[g.src._closure[0]].copy(); ex=[(17,cp,lc[0:3],lc[3:6]),(8,cp,-lc[0:3],-lc[3:6])]+[(ft-1,d.xpos[ft].copy(),lc[6+6*j:9+6*j],lc[9+6*j:12+6*j]) for j,ft in enumerate(g.feet)]
    jc=np.array([d.xanchor[m.body_jntadr[i+1]+m.body_jntnum[i+1]-1] for i in range(nb)]); JF=np.zeros((nb,n,3)); JM=np.zeros((nb,n,3))
    for i in range(nb):
        s=np.flatnonzero(M.sub[i]); JF[i]=f[s].sum(0); JM[i]=(mo[s]+np.cross((x[s]-jc[i])[:,None],f[s])).sum(0)
        for b_,p_,Fe,Me in ex:
            if M.sub[i,b_]: JF[i]-=Fe.T; JM[i]-=Me.T+np.cross(p_-jc[i],Fe.T)
    # joint torque read back from the Newton-Euler moment, against tau + spring + damping
    gen=np.array([JM[m.jnt_bodyid[j]-1,0]@d.xaxis[j] for j in range(nv) if m.jnt_type[j]==3]); hin=np.flatnonzero(m.jnt_type==3); o['tau_err']=np.abs(gen-(tau+p0)[hin]).max()
    # bare club: grip pieces and shaft links; wrench given by the hands about mid-hands
    # (grip_point_world moves the model, so the state is restored right after it)
    gpt={hn:np.array(g.src.grip_point_world(hn,g.co)) for hn in ('lead','trail')}; ref=(gpt['lead']+gpt['trail'])/2; g.set(q,v); R9=R[8]; w9=w[8]; J,kk=g.jac(9,ref); vref=J[:3]@v; CF=np.zeros((n,3)); CM=np.zeros((n,3)); E=np.zeros(5); mc=0; xc=np.zeros(3); pc=np.zeros(3); L0=np.zeros(3)
    for b_,pp,mi,ine in g.pieces:
        y=g.world(b_,pp); J,kk=g.jac(b_,y); aa=J@ac+np.outer(kk,vw); fi=(mi*(aa[:3]-np.outer(gv,gw))).T; CF+=fi; CM+=np.cross(y-ref,fi); vy=J[:3]@v; mc+=mi; xc+=mi*y; pc+=mi*vy; L0+=np.cross(y,mi*vy); E[0]+=.5*mi*vy@vy; E[2]+=mi*G*y[2]
        if ine is not None: ii=ine-1; CM+=mo[ii]; L0+=Iw[ii]@w[ii]; E[1]+=.5*w[ii]@Iw[ii]@w[ii]
    qs=q[sh]-m.qpos_spring[sh]; E[3]=.5*(m.jnt_stiffness[sh]*qs**2).sum(); E[4]=-(damp[sh]@v[sh]); xc/=mc; vc_=pc/mc
    # each hand: inertia force of the hand itself plus what it receives gives what it passes to the grip
    hd={}
    for hn,(mh,ch,Ih) in M.hand.items():
        y=d.xpos[9]+R9@(M.Rn@ch+M.tn); J,kk=g.jac(9,y); aa=J@ac+np.outer(kk,vw); fi=(mh*(aa[:3]-np.outer(gv,gw))).T; Ix=R9@M.Rn@Ih@M.Rn.T@R9.T; mi=(Ix@aa[3:]+np.outer(np.cross(w9,Ix@w9),vw)).T; vy=J[:3]@v
        inF,inM,ip=(JF[8],JM[8],jc[8]) if hn=='lead' else (-lc[0:3].T,-lc[3:6].T,cp); gp=gpt[hn]; hd[hn]=dict(F=inF-fi,M=inM+np.cross(ip-gp,inF)-mi-np.cross(y-gp,fi),x=gp,com=y,vcom=vy,acom=aa[:3,0],m=mh,I=Ix,inF=inF,inM=inM,inx=ip)
    tF=hd['lead']['F']+hd['trail']['F']; tM=sum(hd[n_]['M']+np.cross(hd[n_]['x']-ref,hd[n_]['F']) for n_ in hd); o['hands_err']=max(np.abs(tF-CF)[:4].max(),np.abs(tM-CM)[:4].max())
    vj=np.array([g.jac(i+1,jc[i])[0][:3]@v for i in range(nb)])
    ax=np.zeros((nv,3)); ax[hin]=d.xaxis[hin]
    # power each source gives the club: wrench dotted with the captured hand motion
    Pind=CF[4:]@vref+CM[4:]@w9
    o.update(body_pos=d.xpos[1:].copy(),body_R=R,com=x,vcom=vc,acom=acom,omega=w,alpha=al,inertia=Iw,jc=jc,jv=vj,JF=JF[:,:4],JM=JM[:,:4],tau=tau,qdot=v.copy(),axis=ax,ref=ref,vref=vref,w_grip=w9.copy(),CF=CF[:4],CM=CM[:4],E=E,club_com=xc,club_vcom=vc_,club_p=pc,club_H=L0-np.cross(xc,pc),Pind=Pind,
        foot_x=np.array([e[1] for e in ex[2:]]),foot_F=np.array([e[2].T[:4] for e in ex[2:]]),foot_M=np.array([e[3].T[:4] for e in ex[2:]]),foot_v=np.array([g.jac(ft,d.xpos[ft])[0]@v for ft in g.feet]),clos_x=cp,clos_F=lc[0:3].T[:4],clos_M=lc[3:6].T[:4],clos_rel=Jc[:6]@v,hands=hd,grav_a=0)
    # face centre and clubhead for convenience
    y=g.world(g.tip,g.face); J,_=g.jac(g.tip,y); o['face']=y; o['face_v']=J[:3]@v; return o
def main(out,key,scene,fit_dir):
    """Write <key>_dynamics.npz into out from the fitted swing."""; import core_i as C, tlo
    scene,fits=Path(scene),Path(fit_dir)
    g=C.Golfer(key); M=Model(g); M.Rn,M.tn=M.fit_native(); Q,V,A,I,rate=kinematics(g,key); T=len(Q); O=np.load(scene/f'mesh_{key}.npz')['O']; ev=json.loads((scene/'events.json').read_text())[key]; L=[]
    for i in range(T): g.co=dict(zip(g.names,Q[i])); L.append(frame(M,Q[i],V[i],A[i]))
    st=lambda k:np.array([z[k] for z in L]); Z={}; c_=ev['contact']; t=(np.arange(T)-c_)/rate; nb=M.nb; mass=M.m.body_mass[1:].copy()
    Z.update(frame=np.arange(T),t=t,rate=rate,origin_world=O,ev_names=np.array(['address','top','transition','delivery','impact','finish']),ev_frames=np.array([ev[n] for n in('address','top','transition','delta','contact','finish')],float),last_pre_impact=I-1,last_trusted=int(np.floor(c_-.020*rate)),first_valid=int(round(.06*rate)))
    Z['vid_u']=np.array(tlo.samples(key)); Z['vid_t']=(Z['vid_u']-c_)/rate
    Z.update(body_names=np.array(BODY),body_parent=M.par,body_mass=mass,body_pos=st('body_pos')-O,body_R=st('body_R'),body_com=st('com')-O,body_vcom=st('vcom'),body_acom=st('acom'),body_omega=st('omega'),body_alpha=st('alpha'),body_inertia=st('inertia'))
    ke=.5*mass*(Z['body_vcom']**2).sum(-1); kr=.5*np.einsum('tbi,tbij,tbj->tb',Z['body_omega'],Z['body_inertia'],Z['body_omega']); pe=mass*G*Z['body_com'][...,2]; Z.update(body_KE_trans=ke,body_KE_rot=kr,body_PE=pe)
    JF,JM=st('JF'),st('JM'); Z.update(joint_names=np.array(JNT),joint_parent=np.array(['ground']+[BODY[p] for p in M.par[1:]]),joint_child=np.array(BODY),joint_pos=st('jc')-O,joint_vel=st('jv'))
    for j,c in enumerate(CASES): Z['joint_F'+('' if j==0 else '_'+c)]=JF[:,:,j]; Z['joint_M'+('' if j==0 else '_'+c)]=JM[:,:,j]
    w=Z['body_omega']; wp=np.concatenate([np.zeros((T,1,3)),w[:,M.par[1:]]],1); dot=lambda a,b:(a*b).sum(-1)
    for c in ('','_ztcf','_zvcf'): F,Mo=Z['joint_F'+c],Z['joint_M'+c]; Z['joint_P_force'+c]=dot(F,Z['joint_vel']); Z['joint_P_moment_distal'+c]=dot(Mo,w); Z['joint_P_moment_proximal'+c]=-dot(Mo,wp); Z['joint_power'+c]=dot(Mo,w-wp)
    tau,qd=st('tau'),st('qdot'); Z.update(dof_names=np.array(g.names),dof_body=M.m.dof_bodyid-1,dof_axis=st('axis'),dof_tau=tau,dof_qdot=qd,dof_power=tau*qd,dof_q=Q)
    CF,CM=st('CF'),st('CM'); Z.update(hands_pos=st('ref')-O,hands_vel=st('vref'),grip_omega=st('w_grip'),grip_R=Z['body_R'][:,8])
    for j,c in enumerate(CASES): x='' if j==0 else '_'+c; Z['grip_F'+x]=CF[:,j]; Z['grip_M'+x]=CM[:,j]; Z['grip_P_force'+x]=dot(CF[:,j],Z['hands_vel']); Z['grip_P_moment'+x]=dot(CM[:,j],Z['grip_omega'])
    E=st('E'); Z.update(club_mass=g.mass,club_com=st('club_com')-O,club_vcom=st('club_vcom'),club_p=st('club_p'),club_H=st('club_H'),club_KE_trans=E[:,0],club_KE_rot=E[:,1],club_PE=E[:,2],club_SE=E[:,3],club_damping_loss=E[:,4],face_pos=st('face')-O,face_vel=st('face_v'))
    for n in ('lead','trail'):
        h=[z['hands'][n] for z in L]; q=lambda k:np.array([y[k] for y in h]); Z.update({f'{n}_hand_mass':h[0]['m'],f'{n}_hand_com':q('com')-O,f'{n}_hand_vcom':q('vcom'),f'{n}_hand_acom':q('acom'),f'{n}_hand_inertia':q('I'),f'{n}_grip_pos':q('x')-O,f'{n}_wrist_in_pos':q('inx')-O})
        for j,c in enumerate(CASES): x='' if j==0 else '_'+c; Z[f'{n}_grip_F'+x]=q('F')[:,j]; Z[f'{n}_grip_M'+x]=q('M')[:,j]; Z[f'{n}_wrist_in_F'+x]=q('inF')[:,j]; Z[f'{n}_wrist_in_M'+x]=q('inM')[:,j]
    Mt=mass.sum(); X=(mass[:,None]*Z['body_com']).sum(1)/Mt; Vc=(mass[:,None]*Z['body_vcom']).sum(1)/Mt; Ac=(mass[:,None]*Z['body_acom']).sum(1)/Mt; r=Z['body_com']-X[:,None]; H=(np.einsum('tbij,tbj->tbi',Z['body_inertia'],w)+np.cross(r,mass[:,None]*(Z['body_vcom']-Vc[:,None]))).sum(1); Io=Z['body_inertia']
    Hd=(np.einsum('tbij,tbj->tbi',Io,Z['body_alpha'])+np.cross(w,np.einsum('tbij,tbj->tbi',Io,w))+np.cross(r,mass[:,None]*Z['body_acom'])).sum(1)
    Z.update(total_mass=Mt,sys_com=X,sys_vcom=Vc,sys_acom=Ac,sys_p=Mt*Vc,sys_H=H,grf_F=Mt*(Ac-gv),grf_M_com=Hd)
    ff,fm=st('foot_F'),st('foot_M'); Z.update(foot_names=np.array(['r_heel','l_heel'] if BODY[g.feet[0]-1].startswith('r') else ['l_heel','r_heel']),foot_pos=st('foot_x')-O,foot_vel=st('foot_v'))
    for j,c in enumerate(CASES): x='' if j==0 else '_'+c; Z['foot_F'+x]=ff[:,:,j]; Z['foot_M'+x]=fm[:,:,j]
    Z.update(closure_pos=st('clos_x')-O,closure_rel_vel=st('clos_rel')); Z['closure_power']=dot(st('clos_F')[:,0],Z['closure_rel_vel'][:,:3])+dot(st('clos_M')[:,0],Z['closure_rel_vel'][:,3:]); Z['foot_power']=dot(ff[:,:,0],Z['foot_vel'][...,:3])+dot(fm[:,:,0],Z['foot_vel'][...,3:])
    Z.update(source_names=np.array(['gravity','velocity','shaft_spring','shaft_damping','captured_foot_and_grip_motion']+[n for n,a in zip(g.names,g.act) if a]),club_power_by_source=st('Pind'))
    # stored fit: only its peak unexplained pelvis force is on record (receipt), no time history
    rec=json.loads((fits/f'{key}_fin.kinetic_receipt.json').read_text()); Z['fit_residual_peak_N']=rec['peaks']['root_residual_n']; Z['fit_residual_limit_N']=rec['settings']['root_residual_limit_n']
    b=np.load(fits/f'{key}_fin.npz'); o=json.loads(str(b['manifest']))['coordinate_order']; ef=np.vstack([b['efforts'],b['efforts'][-1:]]); Z['fit_efforts']=ef[:,[o.index(n) for n in g.names]]
    q_=np.load(fits/f'res_{key}.npz'); n_=q_['fspn']*(np.sign(Z['grip_omega'][int(ev['delta'])-6]@q_['fspn']) or 1); Z.update(fsp_normal=n_,fsp_point=q_['fspc']-O)   # functional swing plane; normal points so that the downswing turns positively about it
    rp=Path(out)/f'residual_raw_{key}.npz'
    if rp.exists():   # recovered residual history (residual.py): generalised root loads -> force and moment about the whole-body COM
        rr=np.load(rp); tt=np.arange(T)/rate; D=np.stack([np.interp(tt,rr['time_s'],rr['delta_tau_root'][:,k]) for k in range(6)],1); RF=D[:,:3].copy(); RM=np.zeros((T,3))
        for i in range(T):
            g.set(Q[i],V[i]); ax_=np.array([g.d.xaxis[g.m.joint(n).id] for n in ('HipInputX','HipInputY','HipInputZ')]); RM[i]=np.linalg.solve(ax_,D[i,3:6])
        p1=st('body_pos')[:,0]-O; w_=slice(ev['address'],int(Z['last_trusted'])+1); R_=np.linalg.norm(RF,axis=1); Mc=RM+np.cross(p1-Z['sys_com'],RF); Z.update(fit_residual_F=RF,fit_residual_M_com=Mc,grf_F_minus_residual=Z['grf_F']-RF,grf_M_com_minus_residual=Z['grf_M_com']-Mc,fit_residual_peak_window_N=R_[w_].max(),fit_residual_rms_N=np.sqrt((R_[w_]**2).mean()),fit_residual_impulse_Ns=R_[w_].sum()/rate,fit_residual_vector_impulse_Ns=RF[w_].sum(0)/rate,fit_residual_M_peak_Nm=np.linalg.norm(Mc[w_],axis=1).max(),fit_residual_M_rms_Nm=np.sqrt((Mc[w_]**2).sum(1).mean()))
    segs=list(SEG)+['l_hand','r_hand','club']; Z['seg_names']=np.array(segs); mm=[];cc=[];vv=[];aa=[];kk=[];rr=[];pp=[]
    for n in segs:
        if n in SEG: ix=SEG[n]; mb=mass[ix]; mm.append(mb.sum()); f=lambda a:(mb[:,None]*a[:,ix]).sum(1)/mb.sum(); cc.append(f(Z['body_com'])); vv.append(f(Z['body_vcom'])); aa.append(f(Z['body_acom'])); kt=.5*mm[-1]*dot(vv[-1],vv[-1]); kk.append(kt); rr.append(ke[:,ix].sum(1)+kr[:,ix].sum(1)-kt)
        elif n=='club': mm.append(g.mass); cc.append(Z['club_com']); vv.append(Z['club_vcom']); aa.append(CF[:,0]/g.mass+gv); kt=.5*g.mass*dot(vv[-1],vv[-1]); kk.append(kt); rr.append(E[:,0]+E[:,1]-kt)
        else: h='lead' if n[0]=='l' else 'trail'; mm.append(Z[h+'_hand_mass']); cc.append(Z[h+'_hand_com']); vv.append(Z[h+'_hand_vcom']); aa.append(Z[h+'_hand_acom']); kk.append(.5*mm[-1]*dot(vv[-1],vv[-1])); rr.append(.5*np.einsum('ti,tij,tj->t',Z['grip_omega'],Z[h+'_hand_inertia'],Z['grip_omega']))
        pp.append(mm[-1]*G*cc[-1][:,2])
    Z.update(seg_mass=np.array(mm),seg_com=np.stack(cc,1),seg_vcom=np.stack(vv,1),seg_acom=np.stack(aa,1),seg_KE_trans=np.stack(kk,1),seg_KE_rot=np.stack(rr,1),seg_PE=np.stack(pp,1)); Z['seg_SE']=np.zeros_like(Z['seg_PE']); Z['seg_SE'][:,-1]=Z['club_SE']
    for k in ('resid','acc','tau_err','hands_err'): Z['chk_'+k]=st(k)
    Z['chk_native_frame_m']=M.nat_err; np.savez_compressed(Path(out)/f'{key}_dynamics.npz',**Z); return Z
if __name__=='__main__': main(*sys.argv[1:5])
