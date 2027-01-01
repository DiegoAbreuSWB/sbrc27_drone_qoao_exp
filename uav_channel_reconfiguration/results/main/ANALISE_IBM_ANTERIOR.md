# Analise da campanha IBM anterior: concluida

Os quatro jobs terminaram em 08/11/2026. Foram conferidos 84 circuitos,
172032 shots e 56 segundos de uso QPU. Os metadados confirmam os perfis
DD/twirling enviados. As duas rodadas ficaram separadas por 16,70 minutos.

| Modelo de 8 qubits, p=3 | Perfil | Sucesso por shot | Viabilidade |
|---|---|---:|---:|
| coupled_v2 | basic | 3.076% | 63.460% |
| coupled_v2 | suppressed | 2.238% | 60.173% |
| independent_pairs | basic | 76.465% | 92.993% |
| independent_pairs | suppressed | 76.025% | 93.433% |

Amostra pequena: duas rodadas e tres instancias acopladas. O pacote DD+
twirling nao melhorou consistentemente os resultados. Nos modelos acoplados
p=3, o sucesso medio caiu de cerca de 3,076% para 2,238%; isso e uma observacao
descritiva, nao uma prova causal nem uma generalizacao sobre essas tecnicas.
A viabilidade dos acoplados ficou perto de 63,46% no perfil basico: uma parte
relevante das medicoes ainda viola capacidade. Profundidade maior trouxe pouco
ganho nos acoplados, ao contrario do grande ganho nos pares independentes.
Os mesmos subproblemas foram resolvidos exatamente por HiGHS/CP-SAT em
2,5-6,8 ms. Nao ha evidencia de vantagem computacional quantica.

Consequencia para o novo estudo: dois canais por enlace eliminam violacoes
de exclusividade por construcao. Ainda podem existir falhas de SINR/prazo;
elas sao medidas como QoS, nao confundidas com atribuicao binaria invalida.

Relatorio e fontes completas anteriores: C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/complexity_study/results/extended/RELATORIO_FINAL.md
Pacote de fontes revisadas: C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/complexity_study/results/extended/manuscript_updated.zip
