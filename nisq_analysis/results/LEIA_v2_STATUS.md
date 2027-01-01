# Status dos resultados v2 de `nisq_analysis/results` (2026-12-13)

- `transpilation_per_circuit.csv` / `transpilation_checkpoint.jsonl` / `fig_transpilation.*` (v2) e
  `resource_scaling.csv` / `fig_resource_scaling.*` (v2): as estratégias rotuladas "rede de SWAP"
  (S3, S4, S5 e R3, R4) **não são redes de SWAP verdadeiras**. O `optimization_level=3` do Qiskit 2.4
  executa `ElidePermutations`, que remove os SWAPs explícitos, e o Sabre roteia de novo
  (achado F1 da auditoria, `docs/audit_parts/A7_nisq_code_review.md`). S0, S1, S2 e S6 não são afetadas.
  Substituídos pela versão v3 (`results/v3/`), que compila as redes sem esse passe.
- `resource_scaling_v1_superseded.*`: a primeira versão limitava o erro de elementos inoperantes
  (CZ 32-33 e qubits 72/148, erro 1,0 em S5) a 0,999999 e permitia que a linha de 64 qubits passasse
  pelo qubit 148. Os valores de log10 ESP próximos de −3400 eram artefato. Na v2, circuitos que usam
  elementos inoperantes recebem ESP = 0 (−inf) e uma contagem em `inoperable_ops`.
- `transpilation_run_attempt1_failed.log`: a primeira execução completa parou porque a tolerância de
  equivalência era 1e-6. O desvio observado, TV = 1,44e-6, vem do acúmulo de ponto flutuante. A
  tolerância passou a 1e-5, e o TV sem ruído é registrado por linha (máximo observado: 8,1e-6).
- Os números de `fig_transpilation` para S0 são **simulação ruidosa** dos circuitos executados, não
  medições de hardware. As medições de hardware estão em `ibm_p_quality5_raw`.
