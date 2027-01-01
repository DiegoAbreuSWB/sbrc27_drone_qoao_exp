# Reconfiguração de canais em redes UAV

## Escopo operacional

Em uma janela curta, um escalonador clássico já definiu quais enlaces drone–gateway
estarão ativos. Há um transmissor por drone e um enlace escalonado por receptor.
Destinos, potências e posições ficam fixos durante essa janela. O problema estudado
é escolher um de dois canais ortogonais para cada enlace ativo. O processamento de
borda entra apenas como atraso constante; este estudo não otimiza conjuntamente
trajetória, admissão, potência ou offloading.

Os dois canais possuem a mesma largura de banda, propagação e ruído. A interferência
co-canal é aditiva. Todo vetor binário atribui legalmente canais; isso não significa
que os enlaces atendam SINR mínima ou prazos. A falha de QoS é uma métrica física.

## Modelo de comunicação

Seja R[j,i] a potência recebida do transmissor j no receptor i. A distância é
tridimensional, considerando altura do drone e receptor no solo. Usamos:

`R[j,i] = P[j] * (lambda/(4*pi))² * d[j,i]^(-alpha) * 10^(shadow[j,i]/10)`.

É um modelo sintético de perda de percurso com referência em um metro, não uma
calibração de campo. Os parâmetros estão em cada JSON: 2,4 GHz; 10 MHz; alpha=2,2;
potência 18–23 dBm; altura 60–100 m; sombra de 2 dB; noise figure=7 dB. A mesma
realização de sombra vale nos três snapshots, isolando a mudança de geometria.

Defina S[i]=R[i,i], prioridade q[i] e x[i] em {0,1}. Então:

`SINR[i] = S[i] / (N + sum(j != i) R[j,i] * 1[x[j] == x[i]])`.

A taxa é `B*log2(1+SINR[i])`. O atraso inclui transmissão do payload, 5 ms de
processamento e 1 ms se houver troca de canal. Os prazos sintéticos são 60 ms
para transmissões críticas e 150 ms para as demais. Não há fila ou retransmissões
neste primeiro modelo.

## Objetivo e QUBO exato da janela

Minimizamos a soma ponderada dos inversos das SINRs e um custo de reconfiguração:

`C(x) = sum(i) q[i]/SINR[i] + sum(i) rho[i] * 1[x[i] != previous[i]]`.

Usamos q=8 para críticos e q=1 para os demais; rho[i]=0,02*q[i]. Esse coeficiente
é uma escolha de estudo, não uma medida monetária ou energética.

Defina, para i<j:

`w[i,j] = q[i]*R[j,i]/S[i] + q[j]*R[i,j]/S[j]`.

Como `1[x[i]==x[j]] = 1-x[i]-x[j]+2*x[i]*x[j]`, o objetivo é exatamente:

`C(x) = constant + sum(i) a[i]*x[i] + sum(i<j) b[i,j]*x[i]*x[j]`,

onde:

- `a[i] = -sum(j != i) w[i,j] + rho[i]*(1-2*previous[i])`;
- `b[i,j] = 2*w[i,j]`;
- `constant = sum(i) q[i]*N/S[i] + sum(i<j) w[i,j] + sum(i) rho[i]*previous[i]`.

Logo, não há aproximação por pares na expansão desse objetivo específico. Isso
não torna o objetivo equivalente a maximizar vazão ou garantir prazo: a relação
com essas métricas é verificada nos resultados físicos. Nenhuma interação fraca
é removida para facilitar o circuito.

Sem custo de troca, o problema equivale a Max-Cut ponderado. O custo de troca
adiciona campos locais. A dificuldade do Max-Cut geral não prova que nossa família
geométrica seja difícil; os casos pequenos são comparados a soluções exatas.

## Cenários e mobilidade

As quatro geometrias são distribuída, agrupada, corredor e anel. O identificador
interno `crossing` foi preservado para o caso em anel; ele não representa trajetórias
de voo efetivamente cruzadas. São 6/8/12 enlaces e 50 sementes por geometria/tamanho.

Cada trajetória possui três snapshots: inicial; movimento suave de dois segundos;
perturbação abrupta de posições com desvio de 65 m. A terceira janela é um stress
discreto, sem garantir uma trajetória cinemática contínua entre posições.

A política implantada é comum aos métodos: inicialmente canais alternados; depois,
busca local determinística a partir da configuração implantada anteriormente.
O ótimo exato nunca define a configuração anterior utilizada pelos algoritmos.

## QAOA e transferência

O QAOA standard começa em superposição uniforme. O warm começa em um produto com
probabilidade 0,9 de preservar o bit anterior e 0,1 de trocá-lo. Seu mixer é alinhado
a esse estado inicial: `B[i]=cos(theta[i])*Z+sin(theta[i])*X`. O controle p=0 utiliza
a mesma distribuição inicial sem camadas de custo/mixer.

Treinamento: COBYLA, três inícios e até 100 avaliações por início, em p=1/2/3.
Somente o snapshot inicial treina os parâmetros. Nas janelas seguintes, os ângulos
ficam congelados e os coeficientes de custo são atualizados. Para warm, o estado
inicial utiliza a nova configuração anterior comum. Uma subamostra predefinida
também é reotimizada nos alvos, com tempo/avaliações registrados separadamente.

O simulador vetorial próprio foi conferido por fidelidade contra Statevector do
Qiskit para ambos os mixers. Ele usa enumeração completa das energias e não é
apresentado como solução escalável para muitos qubits.

O mesmo refinamento clássico é aplicado a todas as distribuições. O mapa completo
de refinamento é um atalho de análise exata em instâncias pequenas, não um benchmark
de execução de pós-processamento em hardware. A melhor amostra entre 256 draws
é secundária; a distribuição e o custo esperado são reportados separadamente.

## Ruído e hardware

O estudo usa Aer density_matrix com modelos de depolarização/readout e snapshots
FakeFez/FakeJakarta. A compilação fica no subtarget de qubits físicos 0..n-1, mantendo
calibrações nativas e roteamento. FakeJakarta não comporta oito qubits; esses casos
são pulados explicitamente. Não se extrapola o resultado de snapshot para a QPU
atual. Os perfis não representam todas as fontes de erro, crosstalk ou drift.

O pacote de seis qubits segue a seleção inicial. Um piloto adicional de quatro
qubits, p=1, foi preparado para reduzir portas e custo de validação. Ele usa uma
semente fixa e não entra nas estatísticas da campanha. Não foi escolhido por
desempenho. A submissão recompila contra o target atual da IBM.

Referências próximas, que impedem tratar a ideia geral como novidade:

- https://arxiv.org/abs/2602.07483
- https://arxiv.org/abs/2004.11229
- https://arxiv.org/abs/2112.11354
