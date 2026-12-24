"""Field of point charges with all its derivatives at one event, exactly (no step size): truncated Taylor series in four variables.
A charge is a row (e, d, v, a, j, ...): size e (units e/4pi = 1), d = the space part of the displacement from the charge to the event (0,0,0,0), then the
velocity and the higher time derivatives of its position at the retarded time. F_{0i} = E_i; metric (+,-,-,-)."""
import numpy as np, itertools, math
from functools import lru_cache
@lru_cache(None)
def table(M):
    mon=[m for m in itertools.product(range(M+1),repeat=4) if sum(m)<=M]; mon.sort(key=lambda m:(sum(m),m)); ix={m:i for i,m in enumerate(mon)}
    L=sorted((ix[tuple(p+q for p,q in zip(a,b))],i,j) for i,a in enumerate(mon) for j,b in enumerate(mon) if sum(a)+sum(b)<=M); K,I,J=map(np.array,zip(*L))
    D=np.zeros((4,len(mon),len(mon)))
    for i,m in enumerate(mon):
        for mu in range(4):
            if m[mu]: q=list(m); q[mu]-=1; D[mu,ix[tuple(q)],i]=m[mu]
    return mon,ix,I,J,np.r_[0,np.flatnonzero(np.diff(K))+1],D
def mul(a,b,M): _,_,I,J,c,_=table(M); return np.add.reduceat(a[:,I]*b[:,J],c,axis=1)
def inv(a,M):
    b=np.zeros_like(a); b[:,0]=1/a[:,0]; k=1
    while k<=M: t=-mul(a,b,M); t[:,0]+=2; b=mul(b,t,M); k*=2
    return b
def jetF(p,m,kin):                    # p: (batch, 4+3kin) -> Taylor coefficients of F up to order m, shape (batch, 6*n)
    M=m+1; mon,ix,_,_,_,D=table(M); B,n=len(p),len(mon); e=p[:,:1]; d=p[:,1:4]; r=np.sqrt((d*d).sum(1)); ks=[p[:,4+3*i:7+3*i] for i in range(kin)]
    X=np.zeros((4,1,n)); 
    for i in range(4): X[i,0,ix[tuple(int(j==i) for j in range(4))]]=1
    tau=np.zeros((B,n),p.dtype)
    def geo(tau):
        z=[np.zeros((B,n),p.dtype) for _ in range(3)]; v=[np.zeros((B,n),p.dtype) for _ in range(3)]; pw=np.zeros((B,n),p.dtype); pw[:,0]=1
        for i in range(3): z[i][:,0]=-d[:,i]
        for k,c in enumerate(ks):
            for i in range(3): v[i]=v[i]+c[:,i:i+1]*pw/math.factorial(k)
            pw=mul(pw,tau,M)
            for i in range(3): z[i]=z[i]+c[:,i:i+1]*pw/math.factorial(k+1)
        T=X[0]-tau; T[:,0]+=r; Q=[X[i+1]-z[i] for i in range(3)]; return T,Q,v,T-sum(mul(Q[i],v[i],M) for i in range(3))
    k=1
    while k<=M:
        T,Q,v,den=geo(tau); G=mul(T,T,M)-sum(mul(q,q,M) for q in Q); tau=tau+mul(G,inv(2*den,M),M); k*=2
    T,Q,v,den=geo(tau); den=e*inv(den,M); A=[den]+[-mul(den,v[i],M) for i in range(3)]; keep=sum(sum(q)<=m for q in mon)
    return np.concatenate([(A[b]@D[a].T-A[a]@D[b].T)[:,:keep] for a in range(4) for b in range(a+1,4)],axis=1)
def total(P,m,kin): return jetF(np.asarray(P).reshape(-1,4+3*kin),m,kin).sum(0)
def jac(P,m,kin):
    w=4+3*kin; Q=np.repeat(np.asarray(P,float).reshape(-1,w),w,axis=0).astype(complex); Q[np.arange(len(Q)),np.tile(np.arange(w),len(Q)//w)]+=1e-30j; return (jetF(Q,m,kin).imag/1e-30).T
def ranks(P, m, kin):                 # rank of the map (data of the charges) -> (jet of F), kernel, singular values at the gap
    J = jac(P, m, kin); c = np.linalg.norm(J, axis=0); _, s, V = np.linalg.svd(J / np.where(c > 0, c, 1)); r = int((s > 1e-10 * s[0]).sum()); return r, V[r:].reshape(len(V) - r, -1, 4 + 3 * kin), s[r - 1] / s[0], (s[r] / s[0] if r < len(s) else 0.)
def random_charges(g, N, kin):
    L = []
    for _ in range(N): n = g.normal(size=3); n /= np.linalg.norm(n); v = g.normal(size=3); v *= g.uniform(.1, .6) / np.linalg.norm(v); L.append(np.r_[g.choice([-1, 1]) * g.uniform(.5, 2), n * g.uniform(.7, 2), v, g.normal(size=3 * (kin - 1)) * .4])
    return np.array(L)
