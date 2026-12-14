"""Piloto: a informação ajuda a escolher QUE TIPO de mutação tentar?  4 qubits, alvo GHZ.
Ações explícitas: fase +pi/2, fase -pi/2 (Rz), inserir CX/CZ no fim, remover uma porta."""
import numpy as np, itertools, json, sys, time
rng=np.random.default_rng(7)
N=4; D=2**N
I2=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1]).astype(complex)
H=np.array([[1,1],[1,-1]],complex)/np.sqrt(2); S=np.diag([1,1j]); T=np.diag([1,np.exp(1j*np.pi/4)])
def one(U,q):
    m=np.eye(1,dtype=complex)
    for j in range(N): m=np.kron(m,U if j==q else I2)
    return m
def ctrl(U,c,t):
    P0=np.diag([1,0]).astype(complex); P1=np.diag([0,1]).astype(complex)
    a=np.eye(1,dtype=complex); b=np.eye(1,dtype=complex)
    for j in range(N):
        a=np.kron(a,P0 if j==c else I2); b=np.kron(b,P1 if j==c else (U if j==t else I2))
    return a+b
def rot(P,th): return np.cos(th/2)*I2-1j*np.sin(th/2)*P
CX={(a,b):ctrl(X,a,b) for a in range(N) for b in range(N) if a!=b}
CZ={(a,b):ctrl(Z,a,b) for a in range(N) for b in range(a+1,N)}
CY={(a,b):ctrl(Y,a,b) for a in range(N) for b in range(N) if a!=b}
tgt=np.zeros(D,complex); tgt[0]=tgt[-1]=1/np.sqrt(2)
psi0=np.zeros(D,complex); psi0[0]=1
FIX=[X,Y,Z,H,S,S.conj().T,T,T.conj().T]
def rand_gate():
    k=rng.integers(0,15); q=int(rng.integers(0,N))
    if k<8: return (one(FIX[k],q),0)
    if k<11: return (one(rot([X,Y,Z][k-8],rng.uniform(0,2*np.pi)),q),0)
    a,b=rng.choice(N,2,replace=False); a,b=int(a),int(b)
    return ((CX[(a,b)],1) if k==11 else (CZ[(min(a,b),max(a,b))],1) if k==12 else (CY[(a,b)],1))
def rand_circ(L): return [rand_gate() for _ in range(L)]
def run(c,start=None,psi=None):
    p=psi0 if psi is None else psi
    for U,_ in c: p=U@p
    return p
def fid(p): return abs(np.vdot(tgt,p))**2
def sv(p):
    t=p.reshape((2,)*N); s=0
    for j in range(N):
        m=np.moveaxis(t,j,0).reshape(2,-1); r=m@m.conj().T
        w=np.linalg.eigvalsh(r); w=w[w>1e-12]; s+=-(w*np.log2(w)).sum()
    return s/N
# ---- QFI(F) = -log2 P(F) estimado por amostragem de circuitos aleatórios (200 faixas) ----
def build_qfi(nsamp=60000):
    f=np.array([fid(run(rand_circ(int(rng.integers(1,51))))) for _ in range(nsamp)])
    h,e=np.histogram(f,bins=200,range=(0,1)); P=(h+1)/(h.sum()+200)
    return lambda x: -np.log2(P[min(int(x*200),199)]), f
# ---- ações ----
Rp=[one(rot(Z,np.pi/2),q) for q in range(N)]; Rm=[one(rot(Z,-np.pi/2),q) for q in range(N)]
INS=[(CX[k],1) for k in CX]+[(CZ[k],1) for k in CZ]
CLASSES=['fase+','fase-','inserir','remover']
def actions(c,cls):
    if cls==0: return [c+[(Rp[q],0)] for q in range(N)]
    if cls==1: return [c+[(Rm[q],0)] for q in range(N)]
    if cls==2: return [c+[g] for g in INS]
    return [c[:k]+c[k+1:] for k in range(len(c))]
def rand_action(c,cls):
    if cls==0: return c+[(Rp[int(rng.integers(N))],0)]
    if cls==1: return c+[(Rm[int(rng.integers(N))],0)]
    if cls==2: return c+[INS[int(rng.integers(len(INS)))]]
    k=int(rng.integers(len(c))); return c[:k]+c[k+1:]
def feats(c,qfi):
    p=run(c); F=fid(p)
    ov=np.vdot(tgt,p)
    return dict(F=F,Q=qfi(F),Sv=sv(p),L=len(c),n2=sum(g[1] for g in c),ph=np.sign(ov.imag)*abs(ov.imag)), F
def label(c,F0):
    best=[]
    for cls in range(4):
        if cls==3 and len(c)<2: best.append(-1); continue
        best.append(max(fid(run(a)) for a in actions(c,cls))-F0)
    return best
if __name__=='__main__':
    t0=time.time()
    qfi,fs=build_qfi(); print('QFI pronto',round(time.time()-t0),'s; F medio aleatório',fs.mean().round(3),flush=True)
    # dados de treino: circuitos aleatórios + estados de subidas aleatórias
    rows=[];lab=[]
    def add(c):
        f,F0=feats(c,qfi); rows.append(f); lab.append(label(c,F0))
    for _ in range(3000): add(rand_circ(int(rng.integers(2,45))))
    print('treino aleatório',round(time.time()-t0),'s',flush=True)
    for _ in range(150):
        c=rand_circ(15); F=fid(run(c))
        for step in range(300):
            if F>=0.95: break
            n=rand_action(c,int(rng.integers(4)))
            if len(n)==0: continue
            Fn=fid(run(n))
            if Fn>F: c,F=n,Fn
            if step%8==0: add(c)
    print('treino subidas',len(rows),round(time.time()-t0),'s',flush=True)
    import pickle; pickle.dump((rows,lab),open('train.pkl','wb')); pickle.dump(fs,open('fs.pkl','wb'))
