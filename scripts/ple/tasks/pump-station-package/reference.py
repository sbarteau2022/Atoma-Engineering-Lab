"""The reference solution: reference.py INPUTS OUT.json

Provenance: written in this repository (packet PLE-2, 2026-12-23).
"""

import csv,json,sys,numpy as np,itertools
from math import pi,sqrt,tan,radians,log10
from scipy.linalg import eigh
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
I=sys.argv[1]+"/"; g=9.81; E=210e6
rd=lambda f:list(csv.DictReader(open(I+f)))
sec={r["section"]:(float(r["mass_kg_m"]),float(r["A_cm2"])*1e-4,float(r["I_cm4"])*1e-8,float(r["W_cm3"])*1e-6) for r in rd("sections.csv")}
sp=np.array([[float(x) for x in r.values()] for r in rd("spectrum.csv")])
X=[0,8.0,15.0]; Y=[0,4.5,8.1,11.7]; KR=[25000,55000,25000]
DL={1:(24.,24.),2:(31.,24.),3:(17.,17.)}; LL={1:18.,2:18.,3:6.}; WN={1:21.,2:19.5,3:11.}
fy=355e3; ST=np.linspace(0,1,11)
nid=lambda c,l:l*3+c
def frame(ec,ic,bm):
    mem=[]  # n1,n2,props,group,wD,wL
    for l in (1,2,3):
        for c in range(3): mem.append((nid(c,l-1),nid(c,l),sec[ic if c==1 else ec],0 if c!=1 else 1,0,0))
        for b in (0,1): mem.append((nid(b,l),nid(b+1,l),sec[bm],2,DL[l][b]+sec[bm][0]*g/1e3,LL[l]))
    xy=[(X[c],Y[l]) for l in range(4) for c in range(3)]
    K=np.zeros((36,36)); data=[]
    for n1,n2,s,gr,wD,wL in mem:
        dx,dy=xy[n2][0]-xy[n1][0],xy[n2][1]-xy[n1][1]; L=np.hypot(dx,dy); c,s_=dx/L,dy/L
        A,In=s[1],s[2]; k=np.zeros((6,6)); a=E*A/L; k[0,0]=k[3,3]=a;k[0,3]=k[3,0]=-a
        e=E*In; B=np.array([[12*e/L**3,6*e/L**2,-12*e/L**3,6*e/L**2],[6*e/L**2,4*e/L,-6*e/L**2,2*e/L],[-12*e/L**3,-6*e/L**2,12*e/L**3,-6*e/L**2],[6*e/L**2,2*e/L,-6*e/L**2,4*e/L]])
        ix=[1,2,4,5]; k[np.ix_(ix,ix)]=B
        R=np.zeros((6,6)); r=np.array([[c,s_,0],[-s_,c,0],[0,0,1]]); R[:3,:3]=r;R[3:,3:]=r
        d=[3*n1,3*n1+1,3*n1+2,3*n2,3*n2+1,3*n2+2]; K[np.ix_(d,d)]+=R.T@k@R; data.append((d,R,k,L,s,gr,wD,wL))
    for c in range(3): K[3*c+2,3*c+2]+=KR[c]
    free=[i for i in range(36) if not(i<9 and i%3!=2)]
    FD=np.zeros(36);FL=np.zeros(36);FW=np.zeros(36)
    feq=lambda w,L:np.array([0,-w*L/2,-w*L*L/12,0,-w*L/2,w*L*L/12])
    for d,R,k,L,s,gr,wD,wL in data:
        FD[d]+=R.T@feq(wD,L);FL[d]+=R.T@feq(wL,L)
    mass=[]
    for l in (1,2,3):
        h=Y[l]-Y[l-1]; tot=0
        for c in range(3):
            p=sec[ic if c==1 else ec][0]*h*g/1e3; FD[3*nid(c,l)+1]-=p; tot+=p
        for b in (0,1): tot+=(DL[l][b]+sec[bm][0]*g/1e3+.3*LL[l])*(X[b+1]-X[b])
        mass+= [tot/g*f for f in (.25,.5,.25)]
        FW[3*nid(0,l)]=WN[l]
    Kf=K[np.ix_(free,free)]; Ki=np.linalg.inv(Kf)
    def sol(F):
        u=np.zeros(36);u[free]=Ki@F[free];return u
    def forces(u,wf):
        out=[]
        for d,R,k,L,s,gr,wD,wL in data:
            w=wf(wD,wL); f=k@(R@u[d])-feq(w,L); x=ST*L
            out.append((np.full(11,-f[0]), -f[2]+f[1]*x-w*x*x/2))
        return np.array(out) # mem,2,11
    def reac(u): return np.array([ (K[i]@u) for i in (3,4)]+[KR[1]*u[5]]) # H,V,M of B; no loads at base nodes
    uD,uL,uW=sol(FD),sol(FL),sol(FW)
    fD,fL,fW=forces(uD,lambda a,b:a),forces(uL,lambda a,b:b),forces(uW,lambda a,b:0)
    xd=[3*nid(c,l) for l in(1,2,3) for c in range(3)]; pos=[free.index(i) for i in xd]
    m=np.array(mass); flex=Ki[np.ix_(pos,pos)]; Kc=np.linalg.inv(flex)
    w2,ph=eigh((Kc+Kc.T)/2,np.diag(m)); w=np.sqrt(w2);T=2*pi/w; G=ph.T@m; meff=G**2
    Sa=np.interp(T,sp[:,0],sp[:,1])*g
    um=[];
    for i in range(9):
        F=np.zeros(36);F[xd]=m*ph[:,i]*G[i]*Sa[i]; um.append(sol(F))
    z=.05; b=w[:,None]/w[None,:]; rho=8*z*z*(1+b)*b**1.5/((1-b*b)**2+4*z*z*b*(1+b)**2)
    cqc=lambda a:np.sqrt(np.maximum(np.einsum('i...,ij,j...->...',a,rho,a),0))
    Vb=cqc(meff*Sa); fE=cqc(np.array([forces(u,lambda a,b:0) for u in um]))
    def drift(f):
        o=[]
        for l in(1,2,3):
            for c in range(3): o.append(f(3*nid(c,l),3*nid(c,l-1))/(Y[l]-Y[l-1]))
        return max(o)
    dW=drift(lambda i,j:abs(uW[i]-uW[j])); U=np.array(um); dE=drift(lambda i,j:3*cqc(U[:,i]-U[:,j]))
    combos=[1.35*fD+1.5*fL]+[1.35*fD+1.05*fL+s*1.5*fW for s in(1,-1)]+[fD+s*1.5*fW for s in(1,-1)]+[abs(fD+.3*fL)+fE]
    ut=np.zeros(3)
    for f in combos:
        for i,dd in enumerate(data):
            s=dd[4]; v=(abs(f[i,0])/(s[1]*fy)+abs(f[i,1])/(s[3]*fy)).max(); ut[dd[5]]=max(ut[dd[5]],v)
    rD,rL,rW=reac(uD),reac(uL),reac(uW); rE=cqc(np.array([reac(u) for u in um]))
    steel=sum(d[3]*d[4][0] for d in data)
    return dict(T=T,ratio=meff[0]/m.sum(),mass=m.sum(),Vb=float(Vb),uW=uW[3*nid(0,3)]*1e3,dW=dW,dE=dE,ut=ut,r=(rD,rL,rW,rE),steel=steel,totV=(FD+FL)[1::3].sum())
def ok(c): 
    f=frame(*c); return c,f["steel"],bool((f["ut"]<=1).all() and f["dW"]<=1/400 and f["dE"]<=1/100),f["ut"].round(3).tolist(),f["dW"]*400,f["dE"]*100
def footing(r):
    rD,rL,rW,rE=r; lay=[]
    for q in rd("borehole.csv"):
        lay.append((float(q["top_m"])-.4,float(q["bottom_m"])-.4,float(q["unit_weight_kN_m3"]),*[float(q[k] or 0) for k in("cu_kPa","e0","Cc","Cr","OCR")]))
    cs=[(1.35*rD+1.5*rL,1.35)]+[(1.35*rD+1.05*rL+s*1.5*rW,1.35) for s in(1,-1)]+[(rD+s*1.5*rW,1.) for s in(1,-1)]
    cases=[(abs(a[0]),a[1],abs(a[2]),f) for a,f in cs]; a=rD+.3*rL
    cases+=[(abs(a[0])+rE[0],a[1]+s*rE[1],abs(a[2])+rE[2],1.) for s in(1,-1)]
    for i in range(20,200):
        B=i*.05; G=B*B*(.6*25+.9*18); mx=0
        cu=sum(max(0,min(b,1.5+B)-max(t,1.5))*c for t,b,_,c,*_ in lay)/B
        for H,N,M,f in cases:
            Nf=N+f*G; e=(M+.6*H)/Nf; Be=B-2*e
            if Be<=0: mx=9e9;break
            mx=max(mx,Nf/((5.14*cu*(1+.2*Be/B)*(1+.4*1.5/B)+27)*Be*B/1.4))
        q=a[1]/B**2+.6*7; st=0; s0top=0; 
        def sig(z): return sum(max(0,min(z,b)-max(t,0))*gm for t,b,gm,*_ in lay)
        for t,b,gm,c,e0,Cc,Cr,O in lay:
            t=max(t,1.5)
            if b<=t: continue
            n=int(np.ceil((b-t)/.05)); h=(b-t)/n
            for k in range(n):
                z=t+(k+.5)*h; s0=sig(z); ds=q*B*B/(B+z-1.5)**2; sp_=O*s0; s1=s0+ds
                st+=h/(1+e0)*(Cr*log10(min(s1,sp_)/s0)+(Cc*log10(s1/sp_) if s1>sp_ else 0))
        if mx<=1 and st<=.025: return dict(B=B,util=mx,settle=st*1e3,N=cases[0][1],ME=rE[2])
def basin():
    h=np.array([[float(x) if x else np.nan for x in r.values()] for r in rd("hydrograph.csv")]); h=h[~np.isnan(h[:,1])]
    t=h[:,0]*60;q=h[:,1]/1e3; b=np.array([[float(x) for x in r.values()] for r in rd("basin.csv")])
    vol=np.trapezoid(q,t); dt=2.0; tt=np.arange(0,20000,dt)
    def run(D):
        qo=lambda s:(.61*pi*D*D/4*(sqrt(2*g*(s-D/2)) if s>=D else sqrt(g*D)*(max(s,0)/D)**1.5)+(1.7*4*(s-2)**1.5 if s>2 else 0))
        f=lambda ti,s:(np.interp(ti,t,q)-qo(s))/np.interp(s,b[:,0],b[:,1])
        s=0.;best=(0,0,0)
        for ti in tt:
            k1=f(ti,s);k2=f(ti+dt/2,s+dt/2*k1);k3=f(ti+dt/2,s+dt/2*k2);k4=f(ti+dt,s+dt*k3); s=max(s+dt/6*(k1+2*k2+2*k3+k4),0)
            if s>best[1]: best=(qo(s)*1e3,s,(ti+dt)/60)
        return best
    a=run(.45); ch=[(D/100,)+run(D/100) for D in range(20,60)]
    return vol,a,ch
def wall():
    q=12.;H=5.15;ka=lambda p:tan(radians(45-p/2))**2; k1,k2=ka(32),ka(29); gw=9.81;hw=H-3
    seg=[] # (z0,z1,p0,p1)
    seg.append((0,2,k1*q,k1*(q+37))); s2=q+37; seg.append((2,3,k2*s2,k2*(s2+19))); s3=s2+19; seg.append((3,H,k2*s3,k2*(s3+hw*(20.5-gw))))
    Pa=Ma=0
    for a,b,p,r in seg:
        h=b-a; Pa+=(p+r)/2*h; Ma+=p*h*(H-b+h/2)+(r-p)/2*h*(H-b+h/3)
    Pw=gw*hw*hw/2; Mw=Pw*hw/3
    for i in range(1,200):
        x=i*.05; B=.9+.45+x
        W=[(25*.45*4.6,.9+.225),(25*.55*B,B/2),((37+19+1.6*20.5+q)*x,B-x/2)]
        V=sum(w for w,_ in W); Mr=sum(w*a for w,a in W); U=gw*hw*B/2; Mu=U*2*B/3
        n=V-U; so=n*tan(radians(26))/(Pa+Pw); ot=Mr/(Ma+Mw+Mu); xr=(Mr-Ma-Mw-Mu)/n; e=B/2-xr; toe=n/B*(1+6*e/B)
        if so>=1.5 and ot>=2 and abs(e)<=B/6 and toe<=190: return dict(Pa=Pa,Pw=Pw,heel=x,so=so,ot=ot,toe=toe,e=e)
if __name__=="__main__":
    t=frame("H300x200","H300x300","H450x190"); print(t)
    with ProcessPoolExecutor(4) as p: al=list(p.map(ok,itertools.product(sec,sec,sec),chunksize=100))
    good=sorted([a for a in al if a[2]],key=lambda a:a[1]); print(*good[:6],sep="\n"); near=[a for a in al if not a[2] and a[1]<=good[0][1]]
    near=sorted(near,key=lambda a:max(max(a[3]),a[4],a[5]))[:4]; print("near miss",*near,sep="\n")
    c=good[0][0]; f=frame(*c); ft=footing(f["r"]); vol,a,ch=basin(); 
    print([x for x in ch if x[1]<700]); cc=[x for x in ch if x[1]<=450 and x[2]<=2.6][-1]; w=wall(); print(f,ft,a,cc,w,sep="\n")
    ref={"frame_tendered":{"T1_s":t["T"][0],"T2_s":t["T"][1],"T3_s":t["T"][2],"mode1_mass_ratio":t["ratio"],"seismic_mass_t":t["mass"],"base_shear_cqc_kN":t["Vb"],"roof_disp_wind_mm":t["uW"],"max_wind_drift_ratio":t["dW"],"max_seismic_drift_ratio":t["dE"],"util_external_columns":t["ut"][0],"util_internal_columns":t["ut"][1],"util_beams":t["ut"][2]},
     "frame_chosen":{"external_columns":c[0],"internal_columns":c[1],"beams":c[2],"steel_mass_kg":f["steel"],"T1_s":f["T"][0],"base_shear_cqc_kN":f["Vb"],"util_external_columns":f["ut"][0],"util_internal_columns":f["ut"][1],"util_beams":f["ut"][2]},
     "footing":{"N_C1_kN":ft["N"],"M_E_kNm":ft["ME"],"B_m":ft["B"],"bearing_utilisation":ft["util"],"settlement_mm":ft["settle"]},
     "basin":{"inflow_volume_m3":vol,"tendered_peak_outflow_L_s":a[0],"tendered_peak_stage_m":a[1],"tendered_peak_time_min":a[2],"chosen_orifice_m":cc[0],"chosen_peak_outflow_L_s":cc[1],"chosen_peak_stage_m":cc[2]},
     "wall":{"active_thrust_kN_m":w["Pa"],"water_thrust_kN_m":w["Pw"],"heel_m":w["heel"],"FS_sliding":w["so"],"FS_overturning":w["ot"],"toe_pressure_kPa":w["toe"],"eccentricity_m":w["e"]}}
    json.dump(ref,open(sys.argv[2],"w"),indent=1,default=float)
