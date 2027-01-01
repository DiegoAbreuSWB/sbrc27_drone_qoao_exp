# T10 — Ablação A0–A6 do pipeline temporal de canais: relatório

Os números vêm de duas fontes:
- **[SIM-ID]**: braços A1–A6, montados a partir de `temporal_adaptive/results/full/windows.csv` (validação C2: 20 trajetórias × 20 janelas, 8 enlaces, treino por shots, não circular). Nenhuma execução de QAOA foi refeita e nenhum número de C2 foi alterado.
- **[CLÁSS]**: braço A0, novo e determinístico, calculado aqui sobre a mesma sequência de QUBOs.

Script: `run_ablation.py`. Saídas em `results/`: `ablation_arms.csv`, `ablation_per_trajectory.csv`, `ablation_tests.csv` e `manifest.json` (com SHA-256 da fonte e do script).

**Natureza exploratória.** As comparações foram fixadas no código antes de ler a tabela montada. Porém os dados de C2 já existiam, então os testes são **exploratórios, não pré-registrados**.
- Wilcoxon pareado por trajetória (n = 20), com Holm sobre a lista inteira.
- IC bootstrap 95%.

O braço **A7** (A6 + compilação C3 + REM) só existe em hardware. Depende de E2, que não foi executado (ver `ibm_campaign/`).

## Braços

| Braço | Definição | Avaliações on-line por trajetória |
|---|---|---|
| A0_keep | mantém a atribuição anterior (sem otimizar) | 0 |
| A0_ls | incumbente: busca local de maior descida a partir da atribuição anterior (ms) | 0 |
| A1 | ansatz padrão, p = 0 (amostragem uniforme) | 0 |
| A2 | warm-start, p = 0 (estado produto no incumbente, ε = 0,1) | 0 |
| A3 | QAOA padrão p = 2, re-treinado a cada janela | 2373 |
| A4 | QAOA warm p = 2, re-treinado a cada janela | 2363 |
| A5 | transferência congelada (treina na janela 0) | ~120 |
| A6 | transferência adaptativa por D(t); τ = ∞, portanto idêntica a A5 | ~120 |

## Resultados (médias sobre 20 trajetórias)

| Braço | q5 bruto | q5 após local | melhor-de-16 (local) | melhor-de-256 (local) | sucesso de prazo (1 shot) |
|---|---|---|---|---|---|
| A0_keep | 0,623 | 0,683 | 0,683 | 0,683 | 0,738 |
| A0_ls | 0,683 | 0,683 | 0,683 | 0,683 | 0,739 |
| A1 padrão p0 | 0,011 | 0,641 | 0,998 | 1,000 | 0,634 |
| A2 warm p0 | 0,278 | 0,710 | 0,945 | 1,000 | 0,702 |
| A3 padrão sempre | 0,089 | 0,614 | 0,997 | 1,000 | 0,698 |
| A4 warm sempre | 0,459 | 0,694 | 0,856 | 0,996 | 0,730 |
| A5/A6 padrão | 0,088 | 0,614 | 0,997 | 1,000 | 0,697 |
| A5/A6 warm | 0,459 | 0,694 | 0,867 | 0,997 | 0,730 |

Definições das métricas:
- "q5": probabilidade por shot de cair a ≤ 5% do ótimo da janela.
- "melhor-de-S": P(pelo menos um de S shots refinados a ≤ 5%) = 1 − (1 − q5_local)^S. É exato para shots independentes da distribuição exata.
- Para A0, que é determinístico, as colunas melhor-de-S são o indicador da solução única.

## Comparações (exploratórias, Holm sobre 11 testes)

| Comparação | Métrica | Diferença [IC95%] | V/D | Holm p |
|---|---|---|---|---|
| A3 − A1 (QAOA padrão vs seu p0) | q5 bruto | +0,079 [0,069; 0,088] | 20/0 | <1e-4 |
| A3 − A1 | q5 após local | −0,027 [−0,042; −0,014] | 3/16 | 0,005 |
| A4 − A2 (QAOA warm vs seu p0) | q5 bruto | +0,181 [0,138; 0,222] | 20/0 | <1e-4 |
| A4 − A2 | q5 após local | −0,016 [−0,030; −0,002] | 6/13 | 0,16 |
| A2 − A1 (warm vs uniforme) | q5 bruto | +0,268 [0,206; 0,323] | 18/2 | 1e-4 |
| A2 − A1 | q5 após local | +0,070 [−0,048; 0,194] | 12/7 | 0,67 |
| A6 − A3 (transferência vs re-treino, padrão) | q5 bruto | −0,002 [−0,004; 0,001] | 6/14 | 0,16 |
| A6 − A4 (transferência vs re-treino, warm) | q5 bruto | −0,001 [−0,007; 0,004] | 11/9 | 0,81 |
| A1 − A0_ls (uniforme + local, 16 shots, vs incumbente) | melhor-de-16 | +0,316 [0,179; 0,468] | 14/5 | 0,008 |
| A6 warm − A0_ls | melhor-de-16 | +0,184 [0,106; 0,275] | 14/1 | 0,006 |
| A6 warm − A0_ls | sucesso de prazo de 1 shot | −0,010 [−0,017; −0,003] | 6/14 | 0,068 |

## Leitura

1. **O efeito de cada componente quântico aparece só na amostragem bruta.**
   - Evoluir com p = 2 aumenta q5 bruto: padrão +0,079; warm +0,181; ambos 20/20.
   - Após o mesmo refinamento local, esse ganho some ou se inverte: padrão −0,027, Holm 0,005; warm −0,016, n.s.
   - Isto reproduz em ablação o achado de C2 e do hardware R1: o QAOA concentra probabilidade, mas não melhora o que um refinamento clássico barato já alcança.
2. **O componente de maior efeito no bruto é o estado inicial warm, não o circuito:** A2 − A1 = +0,268.
3. **Transferência (A5/A6) ≈ re-treino (A3/A4)**, com ~95% menos avaliações. A6 ≡ A5 porque a calibração escolheu τ = ∞ (ver C2).
4. **Diversidade versus concentração.**
   - Com 16 shots refinados, a amostragem uniforme (A1, 0,998) supera o QAOA warm (A6, 0,867).
   - O warm-start concentra os shots na bacia do incumbente e perde diversidade.
   - Com 256 shots, todos os braços amostrados chegam a ≥ 0,996.
   - Em n = 8 (256 estados), "uniforme + local com 16 shots" é uma busca local multi-partida clássica. A vantagem de A1 sobre A0_ls vem de **multi-partida**, não de efeito quântico.
5. **O incumbente clássico de partida única (A0_ls) fica a ≤ 5% do ótimo em só 68% das janelas.**
   - Qualquer multi-partida o supera.
   - Um solver exato resolve a janela em ~1,6 ms (ver `classical_benchmark`, [CLÁSS]).
   - Portanto nenhum braço desta ablação é competitivo com o exato nesta escala.
   - A ablação isola **o que cada componente do pipeline QAOA contribui**, não uma vantagem sobre o clássico.
6. **Sucesso de prazo de 1 shot:**
   - A6 warm fica 0,010 abaixo do incumbente (Holm 0,068, n.s.).
   - A ordem dos braços em prazo segue a do q5 bruto.
   - O proxy QUBO e o desfecho físico não estão perfeitamente alinhados (ver `classical_benchmark`, seção de alinhamento).

## Limitações

- Só canais com n = 8, onde a enumeração exata é trivial. Os braços de offloading e as escalas maiores ficam fora (C1/representação e escala NISQ são tratados em outros estudos).
- Testes exploratórios, sem pré-registro.
- A7 não foi executado.
