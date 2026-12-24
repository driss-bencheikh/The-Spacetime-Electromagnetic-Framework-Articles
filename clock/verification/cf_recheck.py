"""Checks cf-20 to cf-22: an independent recheck of the cones of Section 5. Shares no code with cf_checks.py: own basis F_{mu nu}, own algebra."""
import sys
import numpy as np, sympy as sp, itertools
from scipy.linalg import null_space
rng=np.random.default_rng(77); ok_all=[]
def report(k,ok,text): ok_all.append(bool(ok)); print(('PASS' if ok else 'FAIL')+f' cf-{k}: {text}')
I=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
w=lambda a,b: np.array([a[i]*b[j]-a[j]*b[i] for i,j in I])
# symbolic: degree of det M(s) for a completely general G, n=e0, k=e1, u=(1,0,0,0)
gs=sp.Matrix(6,6,lambda i,j: sp.Symbol(f"g{min(i,j)}{max(i,j)}")); s=sp.Symbol('s')
wS=lambda a,b: sp.Matrix([a[i]*b[j]-a[j]*b[i] for i,j in I]); n=[1,s,0,0]; B=[[0,1,0,0],[0,0,1,0],[0,0,0,1]]
M=sp.Matrix(3,3,lambda i,j:(wS(n,B[i]).T*gs*wS(n,B[j]))[0]); P=sp.Poly(sp.expand(M.det()),s)
report(20, P.degree()==4 and sp.diff(M[0,0],s)==0, "exact, all 21 coefficients free: det M(s) has degree 4 in s and the (k,k) entry does not depend on s")
def law(cond,cc):  # the most general law with (dt, d_t) positive: E block >0, B block <0, any mixed block
    def pd(): q=np.linalg.qr(rng.normal(size=(3,3)))[0]; return q@np.diag(np.exp(rng.uniform(-cond,cond,3)))@q.T
    C=cc*rng.normal(size=(3,3)); G=np.block([[pd(),C],[C.T,-pd()]]); return G
def Nmat(G,n): A=null_space(n[None]).T; V=np.array([w(n,a) for a in A]); return V@G@V.T
def Umat(G,u): A=null_space(u[None]).T; V=np.array([w(A[i],A[j]) for i,j in ((0,1),(0,2),(1,2))]); return V@G@V.T
N=lambda G,n: np.linalg.eigvalsh(Nmat(G,n))[0]>1e-12
U=lambda G,u: np.linalg.eigvalsh(Umat(G,u))[-1]<-1e-12
e0=np.array([1.,0,0,0]); bad=dict(pair=0,convN=0,convU=0,real=0,mult=0,light=0,neg=0); tot=0; ratio=[]
for t in range(150):
    G=law(2.0,rng.choice([0,1,5])); assert N(G,e0) and U(G,e0)
    def samp(f,k):
        out=[]; sg=1.
        while len(out)<k:
            v=np.r_[1,rng.normal(size=3)*sg]
            if f(G,v): out.append(v); sg=min(sg*1.3,30)
            else: sg*=.85
        return out
    ns,us=samp(N,12),samp(U,12)
    bad['pair']+=sum(a@b<=0 for a in ns for b in us)
    for a,b in itertools.combinations(ns,2): bad['convN']+=not N(G,.5*(a+b))
    for a,b in itertools.combinations(us,2): bad['convU']+=not U(G,.5*(a+b))
    for _ in range(12):
        nn,u=ns[rng.integers(12)],us[rng.integers(12)]; nn=nn/(nn@u); A=null_space(u[None]); k=A@rng.normal(size=3)
        Mf=lambda s:(lambda V:V@G@V.T)(np.array([w(nn+s*k,a) for a in A.T]))
        # exact quartic by interpolation at scaled nodes
        lead=np.linalg.eigvalsh((lambda V:V@G@V.T)(np.array([w(k,a) for a in A.T]))); 
        x=np.cos(np.pi*(np.arange(5)+.5)/5); T=1.
        for _ in range(3):
            r=np.roots(np.polyfit(x*T,[np.linalg.det(Mf(s)) for s in x*T],4)); T=np.abs(r).max()
        bad['real']+=np.abs(r.imag).max()>1e-5*T; bad['mult']+=(r.real>0).sum()!=2; tot+=1
        ew=np.linalg.eigvalsh((lambda V:V@G@V.T)(np.array([w(k,a) for a in null_space(k[None]).T]))); bad['light']+=not(ew[1]<0<ew[2])
        rp=np.sort(r.real[r.real>0]); 
        if len(rp)==2: ratio.append(rp[1]/rp[0])
    bad['neg']+=any(U(-G,rng.normal(size=4)) or N(-G,rng.normal(size=4)) for _ in range(100))
report(21, not any(bad.values()), "150 laws of the most general form with a positive pair, %d lines: n(u) > 0, both cones convex, 2 + 2 real light covectors, signature (1,2) if k(u) = 0, -G never positive; fast/slow ratio up to %.0f" % (tot, max(ratio)))
# symmetry algebra: orbit dimension on motions
def ext(a): # action on two-forms components, (F -> a^T F + F a)
    R=np.zeros((6,6))
    for c,(i,j) in enumerate(I):
        F=np.zeros((4,4)); F[i,j]=1; F[j,i]=-1; H=a.T@F+F@a; R[:,c]=[H[p,q] for p,q in I]
    return R
def orbit(G):
    cols=[]; gens=[]
    for i,j in itertools.product(range(4),repeat=2): a=np.zeros((4,4)); a[i,j]=1; gens.append(a); R=ext(a); cols.append((R.T@G+G@R).ravel())
    ker=null_space(np.array(cols+[-G.ravel()]).T,rcond=1e-9); alg=[sum(c*g for c,g in zip(v[:16],gens)) for v in ker.T]
    us=[u for u in (np.r_[1,.15*rng.normal(size=3)] for _ in range(60)) if U(G,u)]
    return len(alg), max(np.linalg.matrix_rank(np.array([a@u for a in alg]),tol=1e-7) for u in us)
E3=lambda x,y=None: np.diag([*x,-(y or x)[2],-(y or x)[1],-(y or x)[0]]).astype(float)
AX=np.zeros((6,6)); 
for a,b,sg in((0,5,1),(1,4,-1),(2,3,1)): AX[a,b]=AX[b,a]=sg
nu=np.array([1,0,0,1.]); f1,f2=w(nu,np.array([0,1.,0,0])),w(nu,np.array([0,0,1.,0]))
tests={"Maxwell":E3([1,1,1]),"Maxwell+axion":E3([1,1,1])+.7*AX,"isotropic, c'=1.3":E3([1,1,1],[1.69]*3),"two equal weights":E3([1,1,2]),"uniaxial eps only":E3([1,1,2],[1,1,1]),
 "three weights":E3([1,2,3]),"Maxwell+.2 null (type N)":E3([1,1,1])+.2*(np.outer(f1,f1)-np.outer(f2,f2)),"Maxwell+.2|null|^2":E3([1,1,1])+.2*(np.outer(f1,f1)+np.outer(f2,f2)),"generic":law(.5,.3)}
want={"Maxwell":4,"Maxwell+axion":4,"isotropic, c'=1.3":4,"two equal weights":3,"uniaxial eps only":3,"three weights":1,"Maxwell+.2 null (type N)":3,"Maxwell+.2|null|^2":4,"generic":1}
got={k:int(orbit(G)[1]) for k,G in tests.items()}
# Maxwell + c |null|^2 is the law of another metric, h^{-1} + c' nu nu
h=np.diag([1.,-1,-1,-1]); q=h-.2*np.outer(nu,nu); LG=np.array([[-(q[a,c]*q[b,d]-q[a,d]*q[b,c]) for c,d in I] for a,b in I]); q2=h+.2*np.outer(nu,nu); LG2=np.array([[-(q2[a,c]*q2[b,d]-q2[a,d]*q2[b,c]) for c,d in I] for a,b in I])
T=tests["Maxwell+.2|null|^2"]; ks=min(np.abs(LG-T).max(),np.abs(LG2-T).max())<1e-12
report(22, got==want and ks, f"orbit dimension of the symmetries on the positive motions: {got}; it is 4 exactly for the laws of a metric (Maxwell + .2|null|^2 is the law of h^-1 + c nu nu)")
print("ALL PASS" if all(ok_all) else "SOME FAIL"); sys.exit(not all(ok_all))
