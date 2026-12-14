"""Metricas de informacao em bits, sem e com limiar, sobre a MESMA paisagem do qfi_compare.

Sem limiar:  S(p) (Shannon), D(p||u)=n-S(p), <I_F>.
Com limiar h: P_prob(h), I_F(h), P_C(h), I_F^C(h)=-log2 P_C(h), G_F=I_F(h)-I_F^C(h)=log2(P_C/P_prob).
Identidades verificadas numericamente (regra da cadeia de S e de D, e I_F+S=n para p uniforme em F_h).
Uso (em qfi-mis/src):  python qfi_metricas.py     (usa N=14, grafo 11, como o qfi_sensibilidade.py)
"""
import numpy as np, json
from scipy.optimize import minimize
import qfi_compare as q
N, OM = q.N, q.OM
e = q.make_graph(11); H, IF = q.landscape(e)
hstar = H.min()

def train(p, seed=0):
    r = np.random.default_rng(seed); x0 = np.concatenate([r.uniform(0, .5, p), r.uniform(0, .8, p)])
    f = lambda x: float(q.qaoa_p(x, H, p) @ H)
    return minimize(f, x0, method="COBYLA", options={"maxiter": 300, "rhobeg": .3}).x
dist = {"Uniforme": np.full(OM, 1 / OM)}
for p in (1, 2, 3): dist[f"QAOA p={p}"] = q.qaoa_p(train(p), H, p)
r = np.random.default_rng(0); pv = np.full(N, .5)
for _ in range(60):
    X = (r.random((64, N)) < pv).astype(np.int8); idx = X @ (1 << np.arange(N))
    pv = np.clip(X[np.argsort(H[idx])[:32]].mean(0), .02, .98)
dist["UMDA"] = q.prod_dist(pv)

def ent(p):                      # Shannon em bits (0 log 0 = 0)
    p = p[p > 0]; return float(-(p * np.log2(p)).sum())
def kl(p, u):                    # D(p||u) em bits, u>0 em todo o suporte de p
    m = p > 0; return float((p[m] * np.log2(p[m] / u[m])).sum())
def hb(a):                       # entropia binaria
    return 0.0 if a <= 0 or a >= 1 else float(-a * np.log2(a) - (1 - a) * np.log2(1 - a))
def dkb(a, b):                   # KL binaria D(a||b)
    t = 0.0
    if a > 0: t += a * np.log2(a / b)
    if a < 1: t += (1 - a) * np.log2((1 - a) / (1 - b))
    return t

U = np.full(OM, 1 / OM)
levels = np.unique(H)            # limiares possiveis (energias distintas)
Pprob = np.array([(H <= h).sum() / OM for h in levels]); IFh = -np.log2(Pprob)
pick = [int(np.argmin(abs(IFh - t))) for t in (2, 5, 8, 11)] + [0]   # 0 = otimo
pick = sorted(set(pick), key=lambda i: IFh[i])

out = {"n": N, "edges": len(e), "E_otimo": float(hstar), "IF_otimo": float(IFh[0]), "algos": {}, "limiares": []}
res_chain = []
for i in pick: out["limiares"].append({"h": float(levels[i]), "M": int((H <= levels[i]).sum()), "IFh": float(IFh[i])})
for k, p in dist.items():
    S = ent(p); D = kl(p, U); mi = float(p @ IF)
    row = {"S": S, "D": D, "n_menos_S": N - S, "meanIF": mi, "thr": []}
    assert abs(D - (N - S)) < 1e-9
    for i in pick:
        h = levels[i]; F = H <= h; qm = float(p[F].sum()); P0 = Pprob[i]
        IFC = float("inf") if qm == 0 else -np.log2(qm); G = float("-inf") if qm == 0 else float(np.log2(qm / P0))
        if 0 < qm < 1:
            pF, pC = p[F] / qm, p[~F] / (1 - qm)
            S_chain = hb(qm) + qm * ent(pF) + (1 - qm) * ent(pC)
            uF, uC = U[F] / P0, U[~F] / (1 - P0)
            D_chain = dkb(qm, P0) + qm * kl(pF, uF) + (1 - qm) * kl(pC, uC)
            res_chain.append((abs(S - S_chain), abs(D - D_chain)))
            row["thr"].append({"h": float(h), "q": qm, "IFC": IFC, "G": G, "hb": hb(qm), "SF": ent(pF), "dkb": dkb(qm, P0), "DF": kl(pF, uF)})
        else:
            row["thr"].append({"h": float(h), "q": qm, "IFC": IFC, "G": G})
    out["algos"][k] = row
# I_F + S = n para p uniforme sobre F_h (verificacao numerica)
chk = []
for i in pick:
    F = H <= levels[i]; pu = np.where(F, 1 / F.sum(), 0.0)
    chk.append(abs(-np.log2(F.sum() / OM) + ent(pu) - N))
out["chk_IF_plus_S_eq_n_max_err"] = float(max(chk))
out["chk_chain_max_err_S"] = float(max(a for a, b in res_chain)); out["chk_chain_max_err_D"] = float(max(b for a, b in res_chain))
# referencia: uniforme sobre as M melhores configuracoes (empates por ordem)
order = np.argsort(H, kind="stable"); Ms = np.unique(np.round(2 ** np.linspace(0, N, 60)).astype(int)); Ms = Ms[Ms <= OM]
front = []
for M in Ms:
    pu = np.zeros(OM); pu[order[:M]] = 1 / M; front.append((ent(pu), float(pu @ IF)))
out["front"] = front
# curvas de capacidade G_F(h)
curves = {}
for k, p in dist.items():
    cs = np.cumsum(p[order]); curves[k] = []
    for i in range(len(levels)):
        F = H <= levels[i]; qm = float(p[F].sum())
        curves[k].append((float(IFh[i]), float(np.log2(qm / Pprob[i])) if qm > 0 else None))
out["curves"] = curves
json.dump(out, open("metricas_n14.json", "w"), indent=1)
print(f"n={N} arestas={len(e)} E*={hstar:.0f} I_F(h*)={IFh[0]:.2f}")
print("checks: IF+S=n err %.1e | cadeia S err %.1e | cadeia D err %.1e" % (out["chk_IF_plus_S_eq_n_max_err"], out["chk_chain_max_err_S"], out["chk_chain_max_err_D"]))
print("limiares (h, M, I_F(h)):", [(l["h"], l["M"], round(l["IFh"], 2)) for l in out["limiares"]])
print(f"{'algo':10s} {'S':>6s} {'D=n-S':>6s} {'<I_F>':>6s} | " + " | ".join(f"h={l['h']:.0f}: q  G" for l in out["limiares"]))
for k, row in out["algos"].items():
    print(f"{k:10s} {row['S']:6.2f} {row['D']:6.2f} {row['meanIF']:6.2f} | " + " | ".join(f"{t['q']:.4f} {t['G']:6.2f}" for t in row["thr"]))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cols = {"Uniforme": "gray", "QAOA p=1": "#c0392b", "QAOA p=2": "#e67e22", "QAOA p=3": "#8e44ad", "UMDA": "#2471a3"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for k, c in curves.items():
    xs = [a for a, b in c if b is not None]; ys = [b for a, b in c if b is not None]
    ax[0].plot(xs, ys, label=k, color=cols[k], lw=2 if k != "Uniforme" else 1, marker="o", ms=3)
ax[0].axhline(0, c="k", lw=.7); ax[0].set_xlabel("raridade do limiar  $I_F(h)$ (bits)"); ax[0].set_ylabel("ganho funcional  $G_F(h)$ (bits)")
ax[0].set_title("Capacidade: quantos bits o algoritmo ganha por limiar"); ax[0].legend(fontsize=8)
fs = np.array(front); ax[1].plot(fs[:, 0], fs[:, 1], "k--", lw=1, label="referência: uniforme nas M melhores (não é limite)")
for k, row in out["algos"].items(): ax[1].scatter(row["S"], row["meanIF"], color=cols[k], s=60, label=k, zorder=3)
ax[1].set_xlabel("entropia de Shannon  $S(p)$ (bits)"); ax[1].set_ylabel(r"$\langle I_F\rangle$ (bits)"); ax[1].legend(fontsize=7)
ax[1].set_title("Concentração × qualidade")
plt.tight_layout(); plt.savefig("metricas_n14.png", dpi=170)
