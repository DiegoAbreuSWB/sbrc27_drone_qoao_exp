# Ruído NISQ, supressão e mitigação (Fases 6 e 10; T18/T19): relatório

Pré-registro: `preregistration.json` (2026-12-13T22:55Z). Unidade estatística: a instância (20 instâncias do plano de hardware). Testes: Wilcoxon pareado, Holm, IC bootstrap 95%.

Rótulos usados:
- [SIM-R]: simulação ruidosa com o snapshot S5 do ibm_fez;
- [PROJ]: projeção com erros escalados por λ < 1;
- [HW]: dados reais da rodada 1.

## 1. Saturação em profundidade (`results/full/depth`)

- **Com o ruído do S5, aumentar p ajuda pouco.**
  - A diferença de qualidade entre p = 5 e p = 2 só é significativa para offloading com rampa LR: +0,016, Holm p = 0,016.
  - Nos outros casos não há ganho detectável (H1).
- **Profundidade ótima p\* com o ruído completo do S5:**
  - canais: mediana 3–4;
  - offloading: mediana 5, porque o circuito de offloading tem poucas portas de 2 qubits por camada.
- **Projeção [PROJ] com λ = 0,1.** O p\* volta ao máximo testado; com rampa LR, +0,7 camada, Holm p = 0,004 (H2).
- **Com erros 2× ou 4× maiores, o p\* de canais cai para 1–2.**
- **A despolarização de 2 qubits é a fonte dominante de perda em canais.** Ela supera 1q, amortecimento, defasagem, relaxação ociosa e leitura em 10/10 instâncias, com Holm p = 0,0098 (H3).
- **Ociosidade.** A relaxação durante tempos ociosos custa 3,7% de qualidade relativa (Holm p = 3e-4, H4). Isso motiva critérios de seleção que penalizam duração e ociosidade, não só o número de portas.

## 2. Desacoplamento dinâmico (DD) em simulação (`results/full/dd`)

- **Só com o ruído markoviano calibrado do S5 (ζ = 0), o DD piora levemente.** É o efeito dos pulsos extras:
  - TV +0,0014 (XX) e +0,0027 (XY4);
  - Holm p < 1e-4.
- **Com acoplamento ZZ sintético de 30 a 300 kHz, o DD reduz a TV.**
  - A 100 kHz: −0,036 (XX) e −0,043 (XY4), Holm p < 5e-4.
- **Leitura.** O benefício do DD depende de ruído coerente e não markoviano (crosstalk ZZ), que o snapshot de calibração não descreve. Só um experimento em hardware com DD isolado pode responder; ver E2.

## 3. Twirling de Pauli em simulação (`results/full/twirling`)

- **Com erro coerente sintético (δ = 0,01 a 0,30 rad), o twirling converte erro coerente em estocástico.**
  - A TV cai em 20/20 instâncias em todos os níveis sem ruído de fundo, e em ≥ 19/20 com o ruído estocástico do S5 como fundo.
  - δ = 0,10: −0,12 com twirling exato e −0,11 com K = 32 randomizações; Holm p ≤ 1e-5.
- **Sem erro coerente, o twirling é neutro por construção.**

## 4. ZNE (`results/full/zne`)

**ZNE mitiga valores esperados, não amostras.** Serve para estimar a energia (treino), não para melhorar a distribuição da qual se extrai a solução.

- **Estimativa de energia:**
  - fatores {1,3,5}, extrapolação exponencial: RMSE −0,064 contra a energia não mitigada, Holm p = 1e-5;
  - linear: −0,038;
  - Richardson: −0,057.
- **Custo:**
  - 7× (fatores 1,3,5) a 12× (1,3,5,7) mais tempo de QPU;
  - 4,6× a 57× mais shots para igualar o erro padrão (`zne_summary.csv`).
- **H9.** Em 472 de 480 células, a qualidade de amostragem com fator 1 é igual ou melhor que a de qualquer circuito dobrado. A ZNE não ajuda a etapa de amostragem.

## 5. DD + twirling em hardware: reanálise da rodada 1 (`results/full/hw_dd`), [HW] exploratório

- **O braço suprimido (DD e twirling juntos, sequência de DD não registrada) perdeu.**
  - p_quality5: −0,0054, IC [−0,0077; −0,0033], Holm p = 0,020;
  - 9 circuitos; 16 de 18 pares rodada × circuito com o braço suprimido abaixo.
- **Confusão de ordem de execução.** Nas duas rodadas, o job básico executou antes do suprimido, na mesma janela de calibração. O efeito não pode ser atribuído ao DD nem ao twirling (`hw_dd_confound.json`).
- **Consequência.** Este é o principal motivo para o fatorial DD × twirling aleatorizado e intercalado de E2.

## 6. Modelo de ruído calibrado no hardware (`nisq_analysis/results/v3/noise_fit.json`)

**Ajuste.**
- Feito nos circuitos S0 da rodada 1 [HW], com divisão treino/teste por instância (10/10).
- Fatores obtidos:
  - erro de 2q ×2,75;
  - erro de 1q ×0,63;
  - leitura ×0,76;
  - T1/T2 ÷2,86;
  - ociosidade explícita.

**Resultado no teste fora da amostra (p > 0, 10 instâncias).**
- Erro absoluto da previsão de p_quality5:
  - modelo ajustado: 0,017;
  - S5 sem ajuste: 0,047;
  - ideal: 0,097.
  - Holm p = 0,012 nas comparações do modelo ajustado contra os dois outros.
- Spearman entre simulação e hardware por circuito:
  - ajustado: 0,971;
  - S5: 0,955.

**Critério pré-registrado: não aprovado.** O critério exige viés com IC contendo 0 e Spearman acima do ideal, para cada problema.
- Canais passa: viés +0,007, IC [−0,006; 0,020].
- Offloading falha por pouco: viés +0,010, IC [0,0005; 0,021]. O modelo ainda é levemente otimista no offloading.

**Uso permitido.**
- Ranquear compilações, por exemplo no estudo C3.
- Não prever valores absolutos de hardware sem ressalva.

## 7. Mitigação de leitura: quasi-probabilidades sobre os dados da rodada 1 (`results/full/readout`)

Rótulo: [HW] pós-processado. Comparação: quasi-probabilidade completa (equivalente à de M3, diferença máxima 0,02) contra contagens brutas e contra a inversa projetada no simplex.

**Redução do erro.** Com a calibração S5, o erro absoluto de qualidade de energia em relação ao ideal cai:
- canais, p = 0: −0,022 (Holm p = 0,008);
- canais, p ≥ 1: −0,022 (Holm p = 0,008);
- offloading, p ≥ 1: −0,020 (Holm p = 0,008);
- offloading, p = 0: −0,006 (Holm p = 0,059).

**Quasi-probabilidade contra inversa projetada.** São equivalentes, exceto no offloading com p ≥ 1, em que a quasi-probabilidade é melhor por −0,004 (Holm p = 0,008).

**Idade da calibração: resultado oposto ao esperado.**
- A calibração mais recente reportada (S5, salva 13,4 h antes da execução) deu erro **maior** que a mais antiga (S3):
  - offloading: +0,006 (Holm p = 0,014);
  - canais: +0,005 (Holm p = 0,004).
- Os erros de leitura reportados nas propriedades do backend são um proxy imperfeito. Isso justifica os circuitos de calibração de leitura no mesmo job, previstos em E2.

**Custo.** A mitigação aumenta o erro padrão por bootstrap em 3–9% (quasi S5 contra bruto; `rem_quasi_se_summary.csv`).
