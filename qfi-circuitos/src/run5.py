"""v3 CONFIRMATÓRIA. Pré-definido ANTES de rodar:
 - limite de 50 portas p/ todos; acréscimo que passaria de 50 vira remoção aleatória (mesma regra p/ todos)
 - T escolhido só no desenvolvimento (circuitos dev), depois CONGELADO
 - comparação principal: F+QFI vs sorteio, melhor F após 1500 aval., Δ pareado por circuito inicial, IC95% bootstrap, n=300 circuitos NOVOS
 - ganho que vale a pena: +0.05.  Se limite superior do IC < +0.05 -> 'descartamos ganho >= 0.05 nestas condições'; senão -> 'não detectado / inconclusivo'
 - secundárias: F+QFI vs só F; sorteio+fase paga (volta ao SORTEIO quando a fase não indica) vs sorteio
"""
import pickle, numpy as np, time, json
import pilot as P
from run4 import qfi, phase_info, rand_circ
from sklearn.tree import DecisionTreeClassifier
NCL=5; CLN=['fase+','fase-','inserir','remover','ajustar']; CK=[100,500,1500]; CPH=5; CAP=50; DELTA=0.05
PAULI=[P.X,P.Y,P.Z]
def ract(c,cls,r):
    if cls!=3 and len(c)>=CAP: cls=3                       # regra do limite
    if cls==0: return c+[(P.Rp[int(r.integers(4))],0)]
    if cls==1: return c+[(P.Rm[int(r.integers(4))],0)]
    if cls==2: return c+[P.INS[int(r.integers(len(P.INS)))]]
    if cls==3:
        if len(c)<2: return c
        k=int(r.integers(len(c))); return c[:k]+c[k+1:]
    return c+[(P.one(P.rot(PAULI[int(r.integers(3))],float(r.uniform(-0.5,0.5))),int(r.integers(4))),0)]
def stats(c,F0,r):
    g=[]
    for cls in range(NCL):
        if cls==3 and len(c)<2: g.append(0.0); continue
        if cls==4 or len(c)>=CAP and cls!=3: g.append(float(np.mean([max(0.0,P.fid(P.run(ract(c,cls,r)))-F0) for _ in range(12)]))); continue
        g.append(float(np.mean([max(0.0,P.fid(P.run(a))-F0) for a in P.actions(c,cls)])))
    return g
def climb(method,seed,T,models=None,FS=None):
    r=np.random.default_rng(seed); c=rand_circ(r,int(r.integers(5,41))); F=P.fid(P.run(c)); best=F; ev=1; out={}; ck=list(CK); Ls=[]
    while ev<CK[-1]:
        kind=method[0]; cost=0
        if kind=='rand': cands=[ract(c,int(r.integers(NCL)),r)]
        elif kind=='inf':
            f,_=P.feats(c,qfi); m=models[method[1]]; pr=m.predict_proba(np.array([[f[q] for q in FS[method[1]]]]))[0]
            full=np.zeros(NCL); full[m.classes_]=pr; cands=[ract(c,int(r.choice(NCL,p=full/full.sum())),r)]
        elif kind=='phase':
            cost=CPH; phi,amp=phase_info(c)
            cands=[ract(c,0 if phi<0 else 1,r)] if (abs(phi)>np.pi/4 and amp>0.05) else [ract(c,int(r.integers(NCL)),r)]
            if cands[0] is not None and (abs(phi)>np.pi/4 and amp>0.05): # Rz em qubit 0 (não aleatório)
                cands=[c+[((P.Rp if phi>0 else P.Rm)[0],0)]] if len(c)<CAP else [ract(c,3,r)]
        ev+=cost; bc,bF=None,-1
        for n in cands:
            if len(n)==0: continue
            Fn=P.fid(P.run(n)); ev+=1
            if Fn>bF: bc,bF=n,Fn
        if bc is not None and (bF>F or (T>0 and r.random()<np.exp((bF-F)/T))): c,F=bc,bF
        best=max(best,F); Ls.append(len(c))
        while ck and ev>=ck[0]: out[ck.pop(0)]=best
    for k in ck: out[k]=best
    out['L']=float(np.mean(Ls)); return out
if __name__=='__main__':
    t0=time.time(); print(__doc__)
    dev={}
    for T in (0.03,0.06,0.1,0.2):
        dev[T]=np.mean([climb(('rand',),90000+i,T)[1500] for i in range(40)]); print('dev T=',T,'melhor F médio',round(dev[T],3),flush=True)
    T=max(dev,key=dev.get); print('T escolhido (congelado):',T,flush=True)
    rows=[];lab=[]
    for g in range(120):
        r=np.random.default_rng(70000+g); c=rand_circ(r,int(r.integers(5,41))); F=P.fid(P.run(c))
        for step in range(300):
            if step%4==0:
                f,_=P.feats(c,qfi); rows.append(f); lab.append(stats(c,F,r))
            n=ract(c,int(r.integers(NCL)),r)
            if len(n)==0: continue
            Fn=P.fid(P.run(n))
            if Fn>F or (T>0 and r.random()<np.exp((Fn-F)/T)): c,F=n,Fn
    lab=np.array(lab); y=lab.argmax(1); ok=lab.max(1)>0
    FS={'só F':['F'],'F+QFI':['F','Q']}
    models={k:DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,random_state=0).fit(np.array([[x[f] for f in v] for x in rows])[ok],y[ok]) for k,v in FS.items()}
    print('treino',len(rows),'estados | classes:',{CLN[i]:int((y[ok]==i).sum()) for i in range(NCL)},'|',round(time.time()-t0),'s  TUDO CONGELADO',flush=True)
    M=[('sorteio',('rand',)),('previsor F+QFI',('inf','F+QFI')),('previsor só F',('inf','só F')),('sorteio + fase paga',('phase',))]
    NT=300; R={}
    for name,m in M:
        R[name]=[climb(m,120000+i,T,models,FS) for i in range(NT)]; print(name,'ok',round(time.time()-t0),'s',flush=True)
    A=lambda n,k:np.array([x[k] for x in R[n]]); ix=np.random.default_rng(5).integers(0,NT,(10000,NT))
    def pair(a,b,k=1500):
        d=A(a,k)-A(b,k); s=d[ix].mean(1); return float(d.mean()),*[float(v) for v in np.percentile(s,[2.5,97.5])]
    print(f'\nn={NT} circuitos iniciais novos | melhor F após 1500 aval.')
    for n,_ in M: print(f'  {n:22s} F={A(n,1500).mean():.3f} (500: {A(n,500).mean():.3f}, 100: {A(n,100).mean():.3f}) | L médio {np.mean([x["L"] for x in R[n]]):.1f}')
    P1=pair('previsor F+QFI','sorteio'); print(f'\nPRINCIPAL  F+QFI − sorteio: {P1[0]:+.3f} [{P1[1]:+.3f}, {P1[2]:+.3f}]  ->', 'descartamos ganho >= %.2f nestas condições'%DELTA if P1[2]<DELTA else ('não detectado' if P1[1]<=0<=P1[2] else 'ganho detectado (mas ver IC)'))
    for a,b in [('previsor F+QFI','previsor só F'),('previsor só F','sorteio'),('sorteio + fase paga','sorteio')]:
        d=pair(a,b); print(f'secundária {a} − {b}: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]')
    json.dump(dict(T=T,dev={str(k):float(v) for k,v in dev.items()},principal=P1,
        medias={n:float(A(n,1500).mean()) for n,_ in M}),open('resultado_v3.json','w'),ensure_ascii=False,indent=1)
