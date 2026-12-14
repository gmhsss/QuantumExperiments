"""v2: busca ajustada NO DESENVOLVIMENTO (circuitos dev), congelada, testada em circuitos iniciais NOVOS.
Resultado principal: melhor F após 1500 avaliações. Comparador principal: sorteio. IC pareado direto por método."""
import pickle, numpy as np, time, json
import pilot as P
from sklearn.tree import DecisionTreeClassifier
fs=pickle.load(open('fs.pkl','rb')); h,_=np.histogram(fs,bins=200,range=(0,1)); Pp=(h+1)/(h.sum()+200)
qfi=lambda x:-np.log2(Pp[min(int(x*200),199)])
NCL=5; CLN=['fase+','fase-','inserir','remover','ajustar']; CK=[100,500,1500]; CPH=5
PAULI=[P.X,P.Y,P.Z]
def ract(c,cls,r):
    if cls==0: return c+[(P.Rp[int(r.integers(4))],0)]
    if cls==1: return c+[(P.Rm[int(r.integers(4))],0)]
    if cls==2: return c+[P.INS[int(r.integers(len(P.INS)))]]
    if cls==3:
        if len(c)<2: return c
        k=int(r.integers(len(c))); return c[:k]+c[k+1:]
    return c+[(P.one(P.rot(PAULI[int(r.integers(3))],float(r.uniform(-0.5,0.5))),int(r.integers(4))),0)]
def rand_circ(r,L): P.rng=r; return P.rand_circ(L)
def stats(c,F0,r):
    g=[]
    for cls in range(NCL):
        if cls==3 and len(c)<2: g.append(0.0); continue
        if cls==4: g.append(float(np.mean([max(0.0,P.fid(P.run(ract(c,4,r)))-F0) for _ in range(12)]))); continue
        g.append(float(np.mean([max(0.0,P.fid(P.run(a))-F0) for a in P.actions(c,cls)])))
    return g
def phase_info(c):
    p=P.run(c); z=p[0]*np.conj(p[-1]); return float(np.angle(z)),float(abs(z))
def climb(method,seed,T,models=None,FS=None,sur_ck=CK):
    r=np.random.default_rng(seed); c=rand_circ(r,int(r.integers(5,41))); F=P.fid(P.run(c)); best=F; ev=1; out={}; ck=list(sur_ck); Ls=[]
    while ev<sur_ck[-1]:
        kind=method[0]; cost=0
        if kind=='rand': cands=[ract(c,int(r.integers(NCL)),r) for _ in range(method[1])]
        elif kind=='rem': cands=[ract(c,3,r)]
        elif kind=='inf':
            f,_=P.feats(c,qfi); m=models[method[1]]; pr=m.predict_proba(np.array([[f[q] for q in FS[method[1]]]]))[0]
            full=np.zeros(NCL); full[m.classes_]=pr; cands=[ract(c,int(r.choice(NCL,p=full/full.sum())),r)]
        elif kind=='phase':
            cost=CPH; phi,amp=phase_info(c)
            cands=[c+[((P.Rp if phi>0 else P.Rm)[0],0)]] if (abs(phi)>np.pi/4 and amp>0.05) else [ract(c,3,r)]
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
    t0=time.time(); rt=np.random.default_rng(2027)
    # ---- DESENVOLVIMENTO: escolher a busca (só sorteio, 30 circuitos dev) ----
    dev={}
    for T in (0.0,0.01,0.03):
        dev[T]=np.mean([climb(('rand',1),90000+i,T)[1500] for i in range(30)]); print('dev T=',T,'melhor F médio',round(dev[T],3),flush=True)
    T=max(dev,key=dev.get); print('busca escolhida T =',T,flush=True)
    # ---- treino dos previsores: descendentes de 120 circuitos de TREINO ----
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
    FS={'só F':['F'],'F+QFI':['F','Q'],'estrutura':['F','Q','Sv','L','n2']}
    models={k:DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,random_state=0).fit(np.array([[x[f] for f in v] for x in rows])[ok],y[ok]) for k,v in FS.items()}
    print('treino',len(rows),'estados; melhor classe:',{CLN[i]:int((y[ok]==i).sum()) for i in range(NCL)},'|',round(time.time()-t0),'s  CONGELADO',flush=True)
    # ---- TESTE em 100 circuitos iniciais novos ----
    M=[('sorteio (1 tentativa)',('rand',1)),('sempre remover',('rem',)),('testar 3, ficar com a melhor',('rand',3)),
       ('previsor só F',('inf','só F')),('previsor F+QFI',('inf','F+QFI')),('previsor estrutura',('inf','estrutura')),('fase paga (5 med./passo)',('phase',))]
    NT=100; R={}
    for name,m in M:
        R[name]=[climb(m,50000+i,T,models,FS) for i in range(NT)]; print(name,'ok',round(time.time()-t0),'s',flush=True)
    A=lambda n,k:np.array([x[k] for x in R[n]]); rb=np.random.default_rng(5); ix=rb.integers(0,NT,(10000,NT))
    def pair(a,b,k):
        d=A(a,k)-A(b,k); s=d[ix].mean(1); return d.mean(),*np.percentile(s,[2.5,97.5])
    out=[]
    print('\nmelhor F após 1500 aval. (média, n=%d) | L médio da trajetória | Δ pareado vs SORTEIO [IC95%%] | Δ vs sempre remover'%NT)
    for name,_ in M:
        d1=pair(name,'sorteio (1 tentativa)',1500); d2=pair(name,'sempre remover',1500)
        print(f'{name:30s} F={A(name,1500).mean():.3f} L={np.mean([x["L"] for x in R[name]]):5.1f} | {d1[0]:+.3f} [{d1[1]:+.3f},{d1[2]:+.3f}] | {d2[0]:+.3f} [{d2[1]:+.3f},{d2[2]:+.3f}]')
        out.append(dict(m=name,F1500=float(A(name,1500).mean()),F500=float(A(name,500).mean()),F100=float(A(name,100).mean()),L=float(np.mean([x['L'] for x in R[name]])),vs_sorteio=d1,vs_remover=d2))
    print('\npares diretos entre previsores (Δ F@1500 [IC95%]):')
    for a,b in [('previsor F+QFI','previsor só F'),('previsor estrutura','previsor F+QFI'),('previsor estrutura','previsor só F')]:
        d=pair(a,b,1500); print(f'  {a} − {b}: {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]'); out.append(dict(par=[a,b],d=d))
    json.dump(dict(T=T,dev={str(k):float(v) for k,v in dev.items()},res=out),open('resultado_v2.json','w'),ensure_ascii=False,indent=1)
