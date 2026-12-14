import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
"""v1: avaliação refeita. (1) split por circuito inicial; (2) melhor F em 100/500/1500 avaliações, pareado + IC;
(3) fase como informação PAGA (oscilação de paridade: c medições por passo). Mutações iguais às da v0."""
import pickle, numpy as np, time, json
import pilot as P
from sklearn.tree import DecisionTreeClassifier
rng0=np.random.default_rng(2026)
fs=pickle.load(open('fs.pkl','rb')); h,_=np.histogram(fs,bins=200,range=(0,1)); Pp=(h+1)/(h.sum()+200)
qfi=lambda x:-np.log2(Pp[min(int(x*200),199)])
CK=[100,500,1500]; CPH=5          # custo de medir a coerência de fase (N+1 ângulos de paridade)
def stats(c,F0):
    g=[]
    for cls in range(4):
        if cls==3 and len(c)<2: g.append(0.0); continue
        g.append(float(np.mean([max(0.0,P.fid(P.run(a))-F0) for a in P.actions(c,cls)])))
    return g
def phase_info(c):
    p=P.run(c); z=p[0]*np.conj(p[-1]); return float(np.angle(z)),float(abs(z))
# ---------- 1) treino só com descendentes de circuitos de TREINO ----------
P.rng=rng0
t0=time.time(); rows=[];lab=[]
for g in range(120):                       # 120 circuitos iniciais de treino
    c=P.rand_circ(int(rng0.integers(5,41))); F=P.fid(P.run(c))
    for step in range(260):
        if step%4==0:
            f,_=P.feats(c,qfi); rows.append(f); lab.append(stats(c,F))
        if F>=0.95: break
        n=P.rand_action(c,int(rng0.integers(4)))
        if len(n)==0: continue
        Fn=P.fid(P.run(n))
        if Fn>F: c,F=n,Fn
lab=np.array(lab); y=lab.argmax(1); ok=lab.max(1)>0
FS={'só F':['F'],'F+QFI':['F','Q'],'estrutura (F,Q,Sv,L,n2)':['F','Q','Sv','L','n2']}
models={k:DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,random_state=0).fit(np.array([[r[f] for f in v] for r in rows])[ok],y[ok]) for k,v in FS.items()}
print('treino:',len(rows),'estados de 120 circuitos; ',round(time.time()-t0),'s. MÉTODOS CONGELADOS — abrindo o teste.',flush=True)
# ---------- 2) teste: circuitos iniciais NOVOS ----------
def choose_cls(name,c):
    f,_=P.feats(c,qfi); m=models[name]; pr=m.predict_proba(np.array([[f[q] for q in FS[name]]]))[0]
    full=np.zeros(4); full[m.classes_]=pr; return int(r.choice(4,p=full/full.sum()))
def climb(method,seed):
    global r
    r=np.random.default_rng(seed); P.rng=r
    c=P.rand_circ(int(r.integers(5,41))); F=P.fid(P.run(c)); ev=1; out={}
    ck=list(CK)
    while ev<CK[-1]:
        cands=[]; cost=0
        kind=method[0]
        if kind=='rand':
            cands=[P.rand_action(c,int(r.integers(4))) for _ in range(method[1])]
        elif kind=='rem': cands=[P.rand_action(c,3)]
        elif kind=='pm':                                   # testar +π/2 e −π/2 direto (2 avaliações)
            q=int(r.integers(4)); cands=[c+[(P.Rp[q],0)],c+[(P.Rm[q],0)]]
        elif kind=='inf':
            cost=method[2]; cands=[P.rand_action(c,choose_cls(method[1],c))]
        elif kind=='phase':                                # paga CPH medições p/ saber a fase, depois age
            cost=CPH; phi,amp=phase_info(c)
            if abs(phi)>np.pi/4 and amp>0.05: cands=[c+[((P.Rp if phi>0 else P.Rm)[0],0)]]
            else: cands=[P.rand_action(c,3)]
        ev+=cost; best=None; bF=F
        for n in cands:
            if len(n)==0: continue
            Fn=P.fid(P.run(n)); ev+=1
            if Fn>bF: best,bF=n,Fn
        if best is not None: c,F=best,bF
        while ck and ev>=ck[0]: out[ck.pop(0)]=F
    for k in ck: out[k]=F
    return out
M=[('sempre remover',('rem',)),('sorteio (1 tentativa)',('rand',1)),('testar 3, ficar com a melhor',('rand',3)),('testar 5, ficar com a melhor',('rand',5)),
   ('testar +π/2 e −π/2 (2 aval.)',('pm',)),('previsor só F',('inf','só F',0)),('previsor F+QFI',('inf','F+QFI',0)),
   ('previsor estrutura (custo 0)',('inf','estrutura (F,Q,Sv,L,n2)',0)),('previsor estrutura (custo 5/passo)',('inf','estrutura (F,Q,Sv,L,n2)',5)),
   ('fase paga (5 medições/passo)',('phase',))]
NT=100; res={}
for name,m in M:
    res[name]={ck:np.array([climb(m,50000+i)[ck] for i in range(NT)]) for ck in CK}   # mesma semente = mesmo circuito inicial
    print(name,'ok',round(time.time()-t0),'s',flush=True)
base=res['sempre remover']; rb=np.random.default_rng(5); ix=rb.integers(0,NT,(10000,NT)); rep=[]
print('\nmelhor F (média) e diferença pareada vs "sempre remover" [IC95%% por circuito inicial], n=%d'%NT)
for name,_ in M:
    line=f'{name:36s}'
    for ck in CK:
        d=res[name][ck]-base[ck]; bs=d[ix].mean(1); lo,hi=np.percentile(bs,[2.5,97.5])
        line+=f' | {ck:4d}: {res[name][ck].mean():.3f} Δ={d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]'
        rep.append(dict(m=name,ck=ck,F=float(res[name][ck].mean()),d=float(d.mean()),lo=float(lo),hi=float(hi)))
    print(line)
json.dump(rep,open('resultado_v1.json','w'),ensure_ascii=False,indent=1)
