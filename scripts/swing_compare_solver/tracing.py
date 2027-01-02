"""Where the club's energy came from: energy tracing by proportional sharing, plus the flow network used by T01.
Each segment holds a mix of energy labelled by source. Energy leaving a segment carries that segment's current mix; energy made at a joint carries the joint's label.
Pool of a segment = KE + shaft strain energy + weight x height above its lowest point in the window, so it is never negative; what is there at the start is labelled 'stored at top'."""

# ruff: noqa: B007, B023, E701, E702, E731, E741
# mypy: disable-error-code="arg-type"
# fmt: off
import numpy as np
S=['pelvis','lumbar_trunk','thorax','head','l_scapula','l_upper_arm','l_forearm','r_scapula','r_upper_arm','r_forearm','r_thigh','r_shank','r_foot','l_thigh','l_shank','l_foot','l_hand','r_hand','club']
# (joint, proximal segment, distal segment, label)
EDGE=[('lumbar','pelvis','lumbar_trunk','Spine'),('thoracic','lumbar_trunk','thorax','Spine'),('neck','thorax','head','Neck'),('l_scapular','thorax','l_scapula','Lead shoulder'),('l_shoulder','l_scapula','l_upper_arm','Lead shoulder'),('l_elbow','l_upper_arm','l_forearm','Lead elbow'),('l_wrist','l_forearm','l_hand','Lead wrist'),
 ('r_scapular','thorax','r_scapula','Trail shoulder'),('r_shoulder','r_scapula','r_upper_arm','Trail shoulder'),('r_elbow','r_upper_arm','r_forearm','Trail elbow'),('r_hip','pelvis','r_thigh','Trail hip'),('r_knee','r_thigh','r_shank','Trail knee'),('r_ankle','r_shank','r_foot','Trail ankle'),('l_hip','pelvis','l_thigh','Lead hip'),('l_knee','l_thigh','l_shank','Lead knee'),('l_ankle','l_shank','l_foot','Lead ankle')]
LAB=['Stored at top','Spine','Lead hip','Trail hip','Lead knee','Trail knee','Lead ankle','Trail ankle','Neck','Lead shoulder','Lead elbow','Lead wrist','Trail shoulder','Trail elbow','Trail wrist','Feet and grip slip']
def flows(z):
    """Per edge: power out of the proximal segment and into the distal one (W), and the net made at the joint. Extra internal joints (forearm rotation, foot joints) act inside a segment."""
    J=list(z['joint_names']); o=[]
    for j,p,d,l in EDGE:
        i=J.index(j); a=z['joint_P_force'][:,i]-z['joint_P_moment_proximal'][:,i]; b=z['joint_P_force'][:,i]+z['joint_P_moment_distal'][:,i]; o.append((p,d,l,a,b))
    dot=lambda a,b:(a*b).sum(-1); w=z['grip_omega']
    # trail forearm to trail hand through the grip closure: the hand moves with the club, the forearm with its own link
    i=J.index('r_wrist'); F,M=z['trail_wrist_in_F'],z['trail_wrist_in_M']; b=dot(F,vpt(z,z['trail_wrist_in_pos']))+dot(M,w); r=z['closure_power']; Pw=z['joint_power'][:,i]; o.append(('r_forearm','r_hand','Trail wrist',b-Pw-0*r,b)); slip=r
    for h,s in (('lead','l_hand'),('trail','r_hand')): q=dot(z[h+'_grip_F'],vpt(z,z[h+'_grip_pos']))+dot(z[h+'_grip_M'],w); o.append((s,'club',None,q,q))
    # work inside a lumped segment
    inn={'l_forearm':('Lead elbow',z['joint_power'][:,J.index('l_forearm_rotation')]),'r_forearm':('Trail elbow',z['joint_power'][:,J.index('r_forearm_rotation')])}
    for s in 'lr': inn[s+'_foot']=(('Lead' if s=='l' else 'Trail')+' ankle',z['joint_power'][:,J.index(s+'_subtalar')]+z['joint_power'][:,J.index(s+'_mtp')])
    k=list(z['foot_names']); ex={'r_foot':('Feet and grip slip',z['foot_power'][:,k.index('r_heel')]),'l_foot':('Feet and grip slip',z['foot_power'][:,k.index('l_heel')])}; return o,inn,ex,slip
def vpt(z,p): """Rigid-body velocity of grip point p."""; return z['hands_vel']+np.cross(z['grip_omega'],p-z['hands_pos'])
def energies(z): """Energy pool of every segment."""; return z['seg_KE_trans']+z['seg_KE_rot']+z['seg_PE']+z['seg_SE']
def balance(z):
    """dE/dt of every segment minus the sum of its flows, W (T,19)."""
    o,inn,ex,slip=flows(z); P=np.zeros((len(z['t']),len(S)))
    for p,d,l,a,b in o: P[:,S.index(p)]-=a; P[:,S.index(d)]+=b
    for q in (inn,ex):
        for s,(l,x) in q.items(): P[:,S.index(s)]+=x
    P[:,S.index('r_forearm')]+=slip; P[:,-1]-=z['club_damping_loss']; return P
def trace(z,a,b,sub=20):
    """Composition of every segment from frame a to b -> C (n frames, segment, label) in J and pools E."""
    o,inn,ex,slip=flows(z); E=energies(z)[a:b+1].copy(); from scipy.constants import g as G; pe=z['seg_PE'][a:b+1]; E-=pe.min(0); nS,nL=len(S),len(LAB); C=np.zeros((b-a+1,nS,nL)); C[0,:,0]=E[0]; dt=1/float(z['rate'])/sub; made=np.zeros((b-a+1,nL)); lost=np.zeros((b-a+1,nL)); ix=lambda s:S.index(s); acc=np.zeros(nL); al=np.zeros(nL); X=C[0].copy()
    src=[(ix(s),LAB.index(l),x) for q in (inn,ex) for s,(l,x) in q.items()]+[(ix('r_forearm'),LAB.index('Feet and grip slip'),slip),(nS-1,LAB.index('Stored at top'),-z['club_damping_loss'])]
    for f in range(b-a):
        for q in range(sub):
            u=(q+.5)/sub; at=lambda x:x[a+f]*(1-u)+x[a+f+1]*u; T=np.zeros((nS,nS)); I=np.zeros((nS,nL)); out=np.zeros(nS); los=np.zeros(nS)
            for p,d,l,pa,pb in o:
                A,B=at(pa),at(pb); i,j=ix(p),ix(d); s=B-A if l else 0.   # A leaves p, B enters d, s made at the joint
                inp=[(i,A)] if A>0 else []; inp+=[(j,-B)] if B<0 else []; mk=max(s,0.); ab=max(-s,0.); tot=sum(x for _,x in inp)+mk
                if tot<=1e-12: continue
                for n,x in inp: out[n]+=x*dt; los[n]+=x*dt*ab/tot
                for n,x in ([(j,B)] if B>0 else [])+([(i,-A)] if A<0 else []):
                    for m,y in inp: T[n,m]+=x*y/tot*dt
                    if mk: I[n,LAB.index(l)]+=x*mk/tot*dt
                if mk: acc[LAB.index(l)]+=mk*dt; al+=0
                if mk and ab==0 and not ((B>0) or (A<0)): pass
            for n,l,x in src:
                y=at(x)*dt
                if y>0: I[n,l]+=y; acc[l]+=y
                else: out[n]-=y; los[n]-=y
            e0=X.sum(1); den=e0+T.sum(1)+I.sum(1); K=np.eye(nS)*np.maximum(den,1e-9)[:,None]; K-=T   # implicit: den_n c_n = X_n + sum T_nm c_m + I_n
            c=np.linalg.solve(K,X+I); al+=los@c; X=np.maximum(den-out,0)[:,None]*c
        C[f+1]=X; made[f+1]=acc; lost[f+1]=al
    return C,E,made,lost
