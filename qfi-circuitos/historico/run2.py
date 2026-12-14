import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import pickle, numpy as np, time, json
import pilot as P
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
rng=P.rng
fs=pickle.load(open('fs.pkl','rb')); h,_=np.histogram(fs,bins=200,range=(0,1)); Pp=(h+1)/(h.sum()+200)
qfi=lambda x:-np.log2(Pp[min(int(x*200),199)])
FS={'só F':['F'],'F+QFI':['F','Q'],'F+QFI+Sv':['F','Q','Sv'],'+L,n2':['F','Q','Sv','L','n2'],'+fase (diagnóstico)':['F','Q','Sv','L','n2','ph']}
def stats(c,F0):
    """ganho médio (parte positiva) de UMA ação aleatória de cada classe = o que 1 avaliação rende"""
    g=[]
    for cls in range(4):
        if cls==3 and len(c)<2: g.append(0.0); continue
        g.append(float(np.mean([max(0.0,P.fid(P.run(a))-F0) for a in P.actions(c,cls)])))
    return g
t0=time.time(); rows=[];lab=[]
def add(c):
    f,F0=P.feats(c,qfi); rows.append(f); lab.append(stats(c,F0))
for _ in range(3000): add(P.rand_circ(int(rng.integers(2,45))))
for _ in range(150):
    c=P.rand_circ(15); F=P.fid(P.run(c))
    for step in range(300):
        if F>=0.95: break
        n=P.rand_action(c,int(rng.integers(4)))
        if len(n)==0: continue
        Fn=P.fid(P.run(n))
        if Fn>F: c,F=n,Fn
        if step%8==0: add(c)
lab=np.array(lab); y=lab.argmax(1); ok=lab.max(1)>0
print('treino',len(y),'em',round(time.time()-t0),'s; classe de maior ganho esperado:',{P.CLASSES[i]:int((y[ok]==i).sum()) for i in range(4)},flush=True)
idx=np.where(ok)[0]; tr,te=train_test_split(idx,test_size=0.3,random_state=1)
X={k:np.array([[r[f] for f in v] for r in rows]) for k,v in FS.items()}
models={}
print('ganho esperado por 1 avaliação (média no teste): sempre remover',lab[te,3].mean().round(4),'| classe sorteada',lab[te].mean().round(4),'| oráculo',lab[te].max(1).mean().round(4))
for k in FS:
    m=GradientBoostingClassifier(n_estimators=100,max_depth=3,random_state=0).fit(X[k][tr],y[tr]); models[k]=m
    pr=m.predict(X[k][te]); print(f'  {k:22s} acerta classe {np.mean(pr==y[te]):.3f} | ganho esperado {np.mean([lab[i][c] for i,c in zip(te,pr)]):.4f}',flush=True)
pickle.dump((models,FS),open('models2.pkl','wb'))
# ---- subida gulosa: avaliações até F>=0.95 ----
def climb(strategy,seed,budget=1500,sur=0):
    r=np.random.default_rng(seed); P.rng=r
    c=P.rand_circ(20); F=P.fid(P.run(c)); ev=1
    while F<0.95 and ev<budget:
        if strategy[0]=='rand': kk=strategy[1]; cls=lambda:int(r.integers(4))
        if strategy[0]=='rem': kk=1; cls=lambda:3
        if strategy[0]=='inf':
            f,_=P.feats(c,qfi); xx=np.array([[f[q] for q in FS[strategy[1]]]]); pr=models[strategy[1]].predict_proba(xx)[0]
            full=np.zeros(4); full[models[strategy[1]].classes_]=pr; kk=1; ev+=sur
            cls=lambda:int(r.choice(4,p=full/full.sum()))
        bestc,bestF=None,F
        for _ in range(kk):
            n=P.rand_action(c,cls())
            if len(n)==0: continue
            Fn=P.fid(P.run(n)); ev+=1
            if Fn>bestF: bestc,bestF=n,Fn
        if bestc is not None: c,F=bestc,bestF
    return ev if F>=0.95 else None
strats=[('aleatória, 1 tentativa',('rand',1)),('testar 3 e ficar com a melhor',('rand',3)),('testar 5 e ficar com a melhor',('rand',5)),('testar 10 e ficar com a melhor',('rand',10)),('sempre remover porta',('rem',)),
        ('prever só com F',('inf','só F')),('prever com F+QFI',('inf','F+QFI')),('prever com F+QFI+Sv+L,n2',('inf','+L,n2')),('prever com +fase (diagnóstico)',('inf','+fase (diagnóstico)'))]
out={}
for name,s in strats:
    for sur in ([0,5] if s[0]=='inf' else [0]):
        res=[climb(s,1000+i,sur=sur) for i in range(80)]
        ok_=[x for x in res if x is not None]
        key=name+(f' [custo extra {sur}/passo]' if s[0]=='inf' else '')
        out[key]=dict(sucesso=len(ok_)/80,mediana=float(np.median(ok_)) if ok_ else None,media=float(np.mean(ok_)) if ok_ else None)
        print(f'{key:58s} chega a F>=0.95: {len(ok_)/80:.0%} | mediana de avaliações: {out[key]["mediana"]}',flush=True)
json.dump(out,open('resultado.json','w'),ensure_ascii=False,indent=1)
