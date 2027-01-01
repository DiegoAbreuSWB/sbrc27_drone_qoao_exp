# Reconfiguracao de canais UAV: modelo e resultados

**Estudo local concluido. Piloto IBM dbo80n0qtr0c73ae50ig submetido em 08/11/2026. Consulte results/ibm_pilot4/status.json para o estado e hardware_results.csv para resultados coletados.**

## Modelo fisico e objetivo

Um enlace ativo por drone/receptor e previamente escalonado. Cada enlace escolhe
um de dois canais ortogonais com propagacao, ruido e largura de banda iguais.
A cada janela sao fixados posicoes, potencias e receptores. Priorizacao critica
e custo de trocar o canal entram no objetivo. As potencias interferentes somam
no receptor. O objetivo e a soma ponderada dos inversos das SINRs mais custo
de troca; sua expansao em pares e exata sob essas hipoteses. Nao e a soma
das vazoes nem a taxa de sucesso de prazo. Essas metricas sao avaliadas separadamente.

Um bit por enlace escolhe canal A/B. Toda saida binaria e uma atribuicao legal;
isso nao garante SINR ou prazo. Nao ha slack ou penalidade one-hot. O modelo
e uma extensao de Max-Cut ponderado com campos de reconfiguracao. O problema
da janela e representado por inteiro; o escalonamento dos enlaces, destinos e
trajetorias continua classico e fixado fora desta etapa.

Geometrias sinteticas: spread, clustered, corridor e ring (ID interno crossing).
O ultimo caso tem receptores em anel, nao trajetorias de voo cruzadas. Nao sao traces
reais ou um canal calibrado em campo. 2,4 GHz, 10 MHz, altura 60-100 m,
potencias 18-23 dBm, expoente de perda 2,2, sombra fixa de 2 dB, noise figure
7 dB. O movimento suave dura 2 s; a mudanca abrupta desloca posicoes com
desvio de 65 m, como stress discreto sem validacao cinematica continua.
Deadlines de 60 ms para criticos e 150 ms para outros.

Foram 600 trajetorias, 1800 configuracoes, 6/8/12 enlaces,
quatro geometrias e 50 sementes por geometria/tamanho. Os tres primeiros
offsets, fixados sem consultar desempenho, formam a bateria quantica.

Enumeração e MILP concordaram em **108/108** verificacoes independentes.

Na figura: triangulos sao drones, quadrados sao receptores, azul/laranja
representam os dois canais; triangulos maiores indicam transmissao critica.
As linhas mostram o enlace desejado. Todas as interferencias cruzadas
continuam no modelo, mesmo sem serem desenhadas.

![Cenarios](<C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/uav_channel_reconfiguration/results/main/figures/physical_scenarios.png>)

## Baselines classicos

| Metodo | Casos | Gap medio ao otimo (%) | Otimo encontrado |
|---|---:|---:|---:|
| Exact enumeration | 1800 | -0.0000 | 1800/1800 |
| Multistart local | 1800 | 0.0296 | 1761/1800 |
| Reuse previous | 1800 | 36.8698 | 386/1800 |
| SA | 1800 | 0.1765 | 1647/1800 |
| Update previous + local | 1800 | 13.1048 | 763/1800 |
| SDP + hyperplane rounding (subconjunto) | 108 | 0.0149 | 106/108 |

O SDP usa uma ancora de canal; a segunda ancora antipodal e eliminada
analiticamente para evitar uma face singular. Os 108 casos foram reavaliados
com essa formulacao equivalente, e os resultados iniciais foram preservados.
Os candidatos arredondados sao validos; o valor numerico do SDP nao e tratado
como limite certificado. Nao ha arredondamento dos pesos no MILP.

Metricas fisicas medias (mesmos 1800 casos):

| Metodo | Vazao total (Mbit/s) | Prazos atendidos | Prazos criticos atendidos | Latencia media (ms) |
|---|---:|---:|---:|---:|
| Reuse previous | 121.227 | 71.00% | 55.39% | 109.437 |
| Update previous + local | 121.255 | 71.63% | 59.93% | 103.020 |
| Multistart local | 122.437 | 72.27% | 66.65% | 104.330 |
| SA | 122.435 | 72.28% | 66.63% | 104.302 |
| Exact enumeration | 122.433 | 72.28% | 66.69% | 104.330 |

O otimo do objetivo de interferencia ainda pode perder prazos. Minimizar
inverso de SINR nao equivale a minimizar diretamente latencia ou garantir QoS.

## Transferencia temporal e ablaçao

Treina-se somente no instante inicial. Angulos sao congelados nos dois
instantes seguintes; os pesos fisicos e as camadas de custo sao atualizados.
A inicializacao warm usa uma politica classica comum de canais anteriores,
nao o otimo calculado por enumeracao. O controle warm p=0 usa a mesma
distribuicao inicial sem evolucao QAOA; o controle standard p=0 e uniforme.
O refinamento classico deterministico e identico para todos.

| Movimento | Ansatz p=3 | Sucesso bruto QAOA | Controle p=0 | Apos refinamento QAOA | Apos refinamento controle |
|---|---|---:|---:|---:|---:|
| smooth | standard | 6.142% | 0.747% | 28.933% | 31.428% |
| smooth | warm | 15.673% | 12.091% | 30.427% | 35.346% |
| abrupt | standard | 5.130% | 0.747% | 32.668% | 34.583% |
| abrupt | warm | 14.214% | 13.640% | 48.176% | 55.738% |

Ha transferencia util no desempenho bruto, especialmente contra uniforme.
**O ganho independente nao se mantem consistentemente apos o mesmo refinamento
classico.** O controle warm ja incorpora uma politica classica forte. A escolha
de estatistica primaria muda a interpretacao: melhor que uniforme nao e melhor
que busca local ou SDP. O estudo nao estabelece vantagem quantica.

![Transferencia](<C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/uav_channel_reconfiguration/results/main/figures/temporal_transfer.png>)

Os testes classicos sao pareados por semente (50 casos por grupo); os quanticos
usam 12 trajetorias por grupo (quatro geometrias x tres sementes). Wilcoxon,
bootstrap de 2000 reamostragens, rank-biserial, teste t e Shapiro sao registrados.
Holm corrige os 72 testes classicos e, separadamente, os 72 testes quanticos.
O pequeno numero de trajetorias quanticas limita generalizacao. Os instantes
sao analisados separadamente, sem tratar snapshots da mesma trajetoria como
novas amostras independentes. Os arquivos estatisticos incluem todos os testes.

Na familia de 72 testes, houve 22/36 comparacoes brutas favoraveis
ao QAOA com significancia apos Holm. Apos refinamento identico, houve
0/36 favoraveis e 8/36 desfavoraveis ao QAOA.
Esse contraste limita a interpretacao de utilidade independente.

## Simulacao com ruido

48 circuitos QAOA e 16 controles p=0 foram simulados com 2048 shots por perfil.
Perfis: ideal, depolarizacao/readout baixo e alto, FakeFez e FakeJakarta.
Foram 288 execucoes e 32 linhas explicitamente puladas: FakeJakarta possui
sete qubits e nao comporta os casos de oito. As simulacoes usam matriz
densidade e um subtarget fisico nativo de qubits 0..n-1, com roteamento. A
calibracao fake nao e a calibracao atual do hardware, nem inclui todos os erros.
Os perfis parametrizados e ideal usam a topologia FakeFez. Comparar chips
tambem muda topologia e compilacao, nao apenas intensidade do ruido.

![Ruido](<C:/Users/diego/Desktop/PROJETOS DE DESENVOLVIMENTO/Drones/uav_channel_reconfiguration/results/main/figures/noise_sensitivity.png>)

A qualidade apos refinamento pode subir quando o ruido diversifica amostras.
Isso precisa ser comparado ao mesmo controle classico, e nao interpretado
automaticamente como beneficio quantico ou da decoerencia.

## Circuitos pequenos prontos para IBM

1. `results/ibm_ready`: seis circuitos de seis qubits, ambas inicializacoes,
   p=1/2/3, primeira geometria spread na janela suave. Selecao fixada antes
   de observar ruido. A compilacao densa pode exigir muitas portas.
2. `results/ibm_pilot4`: piloto adicional de quatro qubits em p=1, standard
   e warm, escolhido por tamanho de recurso e fora das conclusoes estatisticas.
   Primeiro spread de quatro enlaces, semente fixa; nao foi procurado um
   caso com bom resultado. Validado idealmente e com os tres perfis de ruido.
   QPY/QASM e contagens locais estao disponiveis. Dois circuitos x 2048 shots.
A submissao recompila no subtarget atual do backend. A chave continua sendo
lida do arquivo externo. O piloto de quatro qubits foi submetido no job
dbo80n0qtr0c73ae50ig; os seis circuitos de seis qubits continuam apenas preparados.

## Proximos testes justificados pelos dados

Validar o piloto pequeno em hardware; testar transferencia em trajetorias
mais longas; avaliar se variantes de mixer/treinamento preservam ganhos apos
o refinamento classico comum; estudar esparsificacao com erro fisico controlado
para reduzir portas; calibrar propagacao com traces/medicoes. Nao aumentar
qubits ou afirmar novidade de Max-Cut wireless sem comparar literatura existente.

O treinamento ideal usa custos enumerados, portanto nao e um procedimento
escalavel para muitos qubits. Os tempos de treinamento/evaluacoes e simulacao
sao registrados, mas nao ha comparacao quantica completa de ponta a ponta.
A melhor amostra em 256 draws e secundaria: em tamanhos pequenos, esse
orcamento pode saturar sucesso mesmo com amostragem classica.

Referencias: [QAOA para alocacao com interferencia](https://arxiv.org/abs/2602.07483),
[QAOA warm-start](https://arxiv.org/abs/2112.11354),
[Aer e snapshots fake](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode).
