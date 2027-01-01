# C2 — Transferência temporal adaptiva de parâmetros guiada por D(t): relatório

Todos os números são **[SIM-ID]**: simulação ideal com treino **não circular**, em que o otimizador vê só estimativas de 256 shots. Fontes: `results/full/{summary_by_policy,tests,thresholds,calibration_grid}.csv|json` e `preregistration.json`, congelado em 2026-12-14T02:07:30Z, antes da execução de validação.

## Desenho (pré-registrado)

- **Trajetórias.** 4 famílias de canais (`channels.long_trajectory`):
  - calibração: sementes 9250000+1000f+k;
  - validação: sementes 9200000+1000f+k, com k = 0..4;
  - 20 trajetórias de validação × 20 janelas.
- **Mesma sequência de QUBOs para todas as políticas.** O estado evolui por busca local clássica.
- **Configuração do QAOA:** p = 2.
  - Treino completo: 120 avaliações de 256 shots, com partidas {LR calibrado, rampa, aleatória}.
  - Treino parcial: 20 avaliações a partir dos ângulos anteriores.
- **Políticas comparadas:**
  - `always`: re-treina em toda janela;
  - `frozen`: treina na janela 0 e reutiliza;
  - `periodic5`, `drift20pct`, `partial`;
  - `adaptive_D`: D(t) = distância relativa da matriz Q desde a última atualização, com limiares τ1/τ2;
  - `transfer_median`: ângulos medianos da calibração, sem treino on-line;
  - `lr_qaoa`: rampa linear, sem treino;
  - `p0`: só o estado inicial.
- **Calibração dos limiares.** τ1 e τ2 vêm de uma grade de quantis da deriva nas trajetórias de calibração. O critério escolhe o par que minimiza o número de avaliações sujeito a perda relativa ≤ 10%.
- **Desfecho primário:** p_quality5 bruto por shot, médio por trajetória.
- **Testes:**
  - Wilcoxon pareado por trajetória, com Holm;
  - IC bootstrap 95%;
  - não-inferioridade de `adaptive_D` frente a `always`, com margem de 10% da média de `always`.

## Resultados

**1. A calibração escolheu τ1 = τ2 = ∞.** A política mais barata que cumpre a margem na calibração é nunca re-treinar após a janela 0.
- Perda relativa média na calibração: 1,9%.
- Assim, `adaptive_D` ficou idêntica a `frozen` na validação: diferença 0 em todas as métricas, 20/20 trajetórias.
- A deriva é pequena: nas trajetórias de calibração, a mediana de D é 0,031 e o quantil 90% é 0,18 (`thresholds.json`, `drift_quantiles`).

**2. Não-inferioridade frente a re-treinar sempre: aceita nos dois ansätze.**

| Ansatz | adaptive_D (= frozen) | always | Diferença [IC95%] | Margem | Avaliações (adaptive vs always) |
|---|---|---|---|---|---|
| padrão | 0,0876 | 0,0894 | −0,0019 [−0,0041; 0,0006] | 0,0089 | 119,6 vs 2373,0 (−95%) |
| warm-start | 0,4586 | 0,4593 | −0,0008 [−0,0066; 0,0041] | 0,0459 | 119,1 vs 2362,7 (−95%) |

**3. Transferência sem nenhum treino on-line é equivalente.**
- `transfer_median` e `lr_qaoa` usam zero avaliações on-line e ficam a ≤ 0,005 de `adaptive_D` em p_quality5 bruto.
- Única diferença significativa após Holm: `lr_qaoa` no ansatz padrão, −0,0054, Holm p = 0,0015. No warm-start não há diferença (Holm p = 0,25).

**4. O re-treino parcial aumenta p_quality5 bruto e piora a qualidade após refinamento local.** No ansatz padrão:
- p_quality5 bruto: +0,0089 (Holm p = 0,012);
- após refinamento local: −0,0053 (Holm p = 0,079).

**5. Após refinamento local, p = 0 com busca local é igual ou melhor que qualquer QAOA.**
- Ansatz padrão: p0 + local = 0,641, contra 0,614 para `adaptive_D` + local; diferença −0,026, Holm p = 0,0027.
- Warm-start: 0,710 contra 0,694; Holm p = 0,49.
- Antes do refinamento, o QAOA supera p0 por larga margem:
  - padrão: +0,077, Holm p = 1,5e-5;
  - warm-start: +0,180, Holm p = 1,5e-5.

## Interpretação

Nestas trajetórias, a variação temporal dos QUBOs de canal é pequena (D mediano ≈ 3%). A concentração de parâmetros então domina: ângulos treinados uma vez, ou mesmo ângulos medianos/rampa sem treino, preservam a qualidade da amostragem.

- **Contribuição C2 sustentada pelos dados:** reduzir em ~95% o custo de treino on-line, de ~2.370 para ~120 avaliações por trajetória de 20 janelas, sem perda estatisticamente detectável. Re-treinar a cada janela de 2 s exigiria ~120 avaliações por janela, o que equivale a ~30 mil shots por janela.
- **O que os dados não sustentam:** que o gatilho D(t) seja necessário ou que supere a reutilização simples.
- **Leitura honesta:** o mecanismo adaptativo funciona como salvaguarda. Com a deriva observada, a calibração nunca o acionou. Um cenário de deriva maior (mobilidade abrupta, entrada/saída de enlaces) seria necessário para testar seu valor; isso está registrado como limitação e trabalho futuro.
- **O QAOA não é a melhor ferramenta de otimização aqui.** O ganho do QAOA é na distribuição de amostragem bruta. Após refinamento local, partir de p0 é igual ou melhor, e solvers clássicos exatos resolvem cada janela em milissegundos (ver `classical_benchmark`).
