# qfi-circuitos — a informação funcional ajuda a escolher a mutação?

Projeto: **Investigação da informação funcional quântica em evolução de circuitos** (PIBIC PUCPR 2026/2027).

**Pergunta.** Em circuitos aleatórios de 4 qubits (alvo GHZ, função = fidelidade F com o alvo), a QFI (raridade da fidelidade, QFI = −log₂P(F)) enxerga algo que a fidelidade sozinha não enxerga? Medido de forma prática: ela ajuda a escolher **que tipo de mutação** tentar (fase +π/2, fase −π/2, inserir CX/CZ, remover porta, ajuste fino de ângulo) num algoritmo evolutivo, com o mesmo orçamento de avaliações?

Parte do artigo de Pasti e Krause (2025), [arXiv:2509.11409](https://arxiv.org/abs/2509.11409). O trabalho anterior (QAOA vs EDA/GA no MIS) está em [`../arquivo/qfi-mis/`](../arquivo/qfi-mis/).

## Resultados (estado em 14/12/2026)

**1. Contraexemplo exato** (`src/contraexemplo_fase.py`). Os estados (|00⟩ ± i|11⟩)/√2 têm a mesma fidelidade (0,50) com o alvo |Φ⁺⟩, logo a mesma QFI, e a mesma entropia de emaranhamento (1 bit). Aplicando S† em um qubit, um vai a F = 1 e o outro a F = 0. A diferença está na fase relativa. Vale para essa porta: com S os papéis se invertem, então **não** prova que um circuito melhora mais em média.

**2. Piloto confirmatório** (`src/run5.py`; protocolo fixado antes de rodar). 300 circuitos iniciais novos, 1.500 avaliações de fidelidade por circuito, limite de 50 portas, busca com recozimento (T = 0,1 escolhido só em circuitos de desenvolvimento), previsores treinados só com descendentes de circuitos de treino. Resultado principal: melhor F após 1.500 avaliações, diferença pareada contra o sorteio do tipo de mutação, IC 95% por bootstrap. Ganho que valeria a pena, fixado antes: +0,05.

| Método | Melhor F (média) | Δ vs sorteio [IC 95%] |
|---|---|---|
| Sorteio | 0,749 | (referência) |
| Previsor só F | 0,771 | +0,023 [+0,003; +0,042] |
| Previsor F+QFI | 0,771 | +0,023 [+0,003; +0,042] |
| Sorteio + fase paga (5 medições/passo) | 0,531 | −0,218 [−0,240; −0,195] |

- A QFI não acrescentou nada além de F (resultados idênticos, circuito a circuito): ela é função da fidelidade.
- O limite superior (+0,042) ficou abaixo de +0,05: **descartamos, nestas condições, um ganho de 0,05 ou mais**. Há um ganho pequeno do previsor guiado por fidelidade, perto de zero no limite inferior.
- A fase paga foi pior que o sorteio: 5 medições por passo reduzem os passos úteis de 1.500 para ~250. O custo de 5 é uma suposição e não foi variado.

## Limitações
- 4 qubits, alvo GHZ, um tipo de previsor (árvore de decisão), um conjunto de mutações, 300 circuitos.
- O limite de 50 portas vem da amostragem aleatória do artigo (§4); não confirmado que vale na evolução.
- A QFI aqui é estimada com 60.000 circuitos aleatórios e 200 faixas de F: versão simplificada, sem o ajuste por árvore de decisão e spline do artigo.
- F média final ≈ 0,75 a 0,77: o resultado é sobre eficiência de busca com orçamento fixo, não sobre convergência.
- Com 300 circuitos, efeitos menores que ~0,02 a 0,04 de F não se distinguem de zero.

## Como rodar
```
pip install numpy scikit-learn
cd src
python contraexemplo_fase.py      # instantâneo
python pilot.py                   # ~1 min: estima P(F) e grava fs.pkl (usado pelos demais)
python run5.py                    # ~8 min: piloto confirmatório; grava resultado_v3.json
```

## Estrutura
- `src/pilot.py` — circuitos, portas, fidelidade, QFI(F), entropia de um qubit, ações de mutação.
- `src/run4.py` — funções auxiliares (QFI, fase, circuitos); contém também a v2 (exploratória).
- `src/run5.py` — **piloto confirmatório** (o resultado acima).
- `src/contraexemplo_fase.py` — contraexemplo exato de fase.
- `historico/` — rodadas exploratórias v0 (`run2.py`) e v1 (`run3.py`): treino e teste compartilhavam trajetórias / mutações mais pobres. Ajustaram o protocolo, **não sustentam conclusões**.
- `results/` — saídas de cada versão (`v0` a `v3_confirmatorio`, `.json` e `.log`).
