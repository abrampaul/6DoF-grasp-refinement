# Rough analysis script (start-pose and grasp-set study, 2026-12-14). Usage: ./run.sh reach_study.py ../robots/syncro5/generated/syncro5.urdf
import sys,numpy as np,pinocchio as pin,coal
U=sys.argv[1]
TCP_Z=0.177  # keep equal to capture_env.TCP_OFFSET (link_2 pad centre)
m=pin.buildModelFromUrdf(U,mimic=True) if 'mimic' in (pin.buildModelFromUrdf.__doc__ or '') else pin.buildModelFromUrdf(U)
g=pin.buildGeomFromUrdf(m,U,pin.GeometryType.COLLISION)
print("nq",m.nq,list(m.names))
for o in g.geometryObjects:
    o.geometry.buildConvexHull(True,"Qt"); o.geometry=o.geometry.convex
d=m.createData()
MULT=dict(gripper_finger_joint=1,left_link_2_joint=-1,left_link_3_joint=1,left_link_4_joint=1,right_link_1_joint=-1,right_link_2_joint=1,right_link_3_joint=-1,right_link_4_joint=-1)
def Q(arm,grip):
    q=pin.neutral(m)
    for i,a in enumerate(arm): q[m.joints[m.getJointId(f"Joint_{i+1}")].idx_q]=a
    for n,k in MULT.items():
        j=m.joints[m.getJointId(n)]
        if j.nq==1 and j.idx_q>=0: q[j.idx_q]=k*grip
    return q
gb=m.getFrameId("gripper_base_link")
# ---- home pose search
lim=np.array([[-3.1,3.1],[-1.5,1.7],[-1.5,3.3],[-2.9,2.9],[-1.5,1.5],[-6.26,6.26]])
isg=lambda o:o.name.startswith(("left","right","gripper"))
N=len(g.geometryObjects)
for i in range(N):
    for j in range(i+1,N):
        A,B=g.geometryObjects[i],g.geometryObjects[j]
        if isg(A) and isg(B): continue
        pa,pb=sorted((min(A.parentJoint,7),min(B.parentJoint,7)))
        if pb-pa<=1: continue   # neighbours share a joint
        if A.parentJoint>=6 and B.parentJoint>=6: continue
        g.addCollisionPair(pin.CollisionPair(i,j))
print("pairs",len(g.collisionPairs))
gd=pin.GeometryData(g)
def coll(arm,grip=-1.1):
    q=Q(arm,grip); pin.computeCollisions(m,d,g,gd,q,False)
    return [(g.geometryObjects[c.first].name,g.geometryObjects[c.second].name) for k,c in enumerate(g.collisionPairs) if gd.collisionResults[k].isCollision()]
va=[m.joints[m.getJointId(f"Joint_{i+1}")].idx_v for i in range(6)]
def tcp(arm):
    q=Q(arm,-1.1); pin.computeJointJacobians(m,d,q); pin.framesForwardKinematics(m,d,q)
    T=d.oMf[gb]; J=pin.getFrameJacobian(m,d,gb,pin.LOCAL_WORLD_ALIGNED)[:,va].copy()
    r=T.rotation@np.array([0,0,TCP_Z]); J[:3]+= -pin.skew(r)@J[3:]
    return T.translation+r,T.rotation,J
0 and print("zero pose coll",coll([0]*6),"tcp",tcp([0]*6)[0].round(3))
rng=np.random.default_rng(0); best=[]; nc=0;cnt={}
for k in range(60000):
    a=rng.uniform(lim[:,0]*.9,lim[:,1]*.9); a[0]=0
    p,R,J=tcp(a); s=np.linalg.svd(J*np.array([1,1,1,.3,.3,.3])[:,None],compute_uv=False)[-1]
    margin=((np.minimum(a-lim[:,0],lim[:,1]-a))/(lim[:,1]-lim[:,0]))[1:].min()
    # forward-facing gripper (any horizontal/outward dir), in front of the base
    out=np.array([p[0],p[1],0]); out/=np.linalg.norm(out)+1e-9
    if R[:,2]@out<.9 or not .3<p[2]<.7 or np.hypot(p[0],p[1])>.45 or np.hypot(p[0],p[1])<.2: continue
    if coll(a): continue
    best.append((s+0.2*margin,s,margin,a.round(2).tolist(),p.round(3).tolist(),R[:,2].round(2).tolist()))

from multiprocessing import Pool
best.sort(reverse=True,key=lambda t:t[0]); pick=[]
for b in best:
    if all(np.abs(np.array(b[3])[1:]-np.array(c[3])[1:]).max()>.35 for c in pick): pick.append(b)
pick=pick[:96]
CAND=[((-1,0,0),(0,1,0)),((1,0,0),(0,1,0)),((-1,0,0),(0,-1,0)),((1,0,0),(0,-1,0))]
SETS={"side2":CAND}
def fan(angs): return [((float(np.sin(t)),0.,float(np.cos(t))),(0,k,0)) for t in np.radians(angs) for k in (1,-1)]
SETS["rear fan +-45"]=fan([-45,-22.5,0,22.5,45]); SETS["rear fan +-90"]=fan([-90,-67.5,-45,-22.5,0,22.5,45,67.5,90])
def look(ap,pi):
    z=np.array(ap,float);x=np.array(pi,float); return np.stack([x,np.cross(z,x),z],1)
def roll(arm0,op,oR,C=CAND,only=None):
    G=[(op+oR@np.array([0,0,-.014]),oR@look(*c)) for c in C]
    p,R,_=tcp(arm0)
    sc=[np.arccos(np.clip((np.trace(R.T@gR)-1)/2,-1,1))+4*np.linalg.norm(gp-.1*gR[:,2]-p) for gp,gR in G]
    gp,gR=G[int(np.argmin(sc)) if only is None else only]; a=np.array(arm0,float); ph=0
    for t in range(275):
        p,R,J=tcp(a); goal=gp-.1*gR[:,2] if ph==0 else gp
        ang=np.arccos(np.clip((np.trace(R.T@gR)-1)/2,-1,1))
        if ph==0 and np.linalg.norm(p-goal)<.015 and ang<.1: ph=1; continue
        if ph==1 and np.linalg.norm(p-gp)<.004 and ang<.05: return "ok",t/25
        v=4*(goal-p); n=np.linalg.norm(v); v*=min(1,.25/max(n,1e-9))
        w=3*pin.log3(gR@R.T); n=np.linalg.norm(w); w*=min(1,1./max(n,1e-9))
        qd=J.T@np.linalg.solve(J@J.T+.03**2*np.eye(6),np.r_[v,w]); qd*=min(1,.5/max(np.abs(qd).max(),1e-9))
        a=np.clip(a+qd/25,lim[:,0],lim[:,1])
        if t%8==0 and coll(a): return "coll",t/25
    return ("limit" if ((a-lim[:,0]<1e-3)|(lim[:,1]-a<1e-3)).any() else "timeout"),11.

def ev(arg):
    a,name,plan,n,seed=arg; C=SETS[name]; r=np.random.default_rng(seed); p,R,_=tcp(a); o=[];ts=[]
    for _ in range(n):
        op=p+R@np.array([r.uniform(-.08,.08),r.uniform(-.08,.08),r.uniform(.12,.28)])
        q=r.normal(size=4); oR=pin.Quaternion(q/np.linalg.norm(q)).toRotationMatrix()
        if plan:
            z=[roll(a,op,oR,C,k) for k in range(len(C))]; ok=[t for x,t in z if x=="ok"]; x,t=("ok",min(ok)) if ok else z[0]
        else: x,t=roll(a,op,oR,C)
        o.append(x); x=="ok" and ts.append(t)
    return o.count("ok")/n,o.count("coll"),o.count("limit"),o.count("timeout"),round(float(np.median(ts)) if ts else 0,1)
if __name__=="__main__":
    H=[b[3] for b in pick]
    with Pool(15) as P:
        sc=P.map(ev,[(h,"rear fan +-90",True,16,3) for h in H],chunksize=1)
        top=[H[i] for i in np.argsort([-x[0] for x in sc])[:5]]+[[0.0,0.81,0.89,-0.79,-0.8,-0.11]]
        J=[(h,n,pl,150,11) for h in top for n in SETS for pl in (False,True)]
        for j,x in sorted(zip(J,P.map(ev,J,chunksize=1)),key=lambda t:(top.index(t[0][0]),-t[1][0])): print("R",j[0],"|",j[1],"| planned" if j[2] else "| nearest",x,"tcp",tcp(j[0])[0].round(2).tolist(),flush=True)
