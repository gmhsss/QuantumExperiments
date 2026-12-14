"""Contraexemplo exato: dois estados com a MESMA fidelidade, a MESMA QFI (função só da fidelidade) e a MESMA
entropia de emaranhamento reagem de forma OPOSTA à mesma mutação. A diferença está na fase relativa.
Alvo: Bell |Phi+> = (|00>+|11>)/sqrt2.  Estados: (|00> +- i|11>)/sqrt2.  Mutações: S† e S em um qubit.
Não prova que um circuito melhora mais EM MÉDIA (com S em vez de S† os papéis se invertem)."""
import numpy as np
s = 1/np.sqrt(2)
tgt = np.array([s, 0, 0, s], complex)
estados = {"(|00>+i|11>)/√2": np.array([s, 0, 0, 1j*s]), "(|00>-i|11>)/√2": np.array([s, 0, 0, -1j*s])}
S = np.diag([1, 1j]); Sd = S.conj().T; I = np.eye(2)
fid = lambda p: abs(np.vdot(tgt, p))**2
def entropia(psi):
    w = np.linalg.svd(psi.reshape(2, 2), compute_uv=False)**2; w = w[w > 1e-12]
    return float(-(w*np.log2(w)).sum())
for nome, g in [("S† no qubit 0", np.kron(Sd, I)), ("S  no qubit 0", np.kron(S, I))]:
    print(nome)
    for n, p in estados.items():
        print(f"  {n}: F={fid(p):.2f}  entropia={entropia(p):.2f} bit  ->  F={fid(g @ p):.2f}")
