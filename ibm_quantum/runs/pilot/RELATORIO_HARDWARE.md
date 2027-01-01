# Piloto em hardware IBM Quantum

Dispositivo fisico: **ibm_fez**. Job: `dbnsec5t7fqc73ak5a4g`.
Circuitos: 12; shots totais: 24576.
Uso de QPU informado pela IBM: **9 segundos**.
Tempo entre inicio e termino do job: 22.52 s. Espera antes do inicio: 35.74 min.
Essas medidas sao distintas e nao incluem o treinamento local dos angulos.

| Qubits | p | Sucesso hardware | IC 95% por shots | Ideal | Uniforme |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 32.47% | [30.48%, 34.53%] | 34.14% | 25.00% |
| 2 | 2 | 85.94% | [84.36%, 87.38%] | 87.26% | 25.00% |
| 2 | 3 | 97.12% | [96.30%, 97.76%] | 99.49% | 25.00% |
| 4 | 1 | 13.09% | [11.69%, 14.62%] | 11.40% | 6.25% |
| 4 | 2 | 68.80% | [66.76%, 70.77%] | 72.11% | 6.25% |
| 4 | 3 | 90.82% | [89.49%, 92.00%] | 96.51% | 6.25% |
| 6 | 1 | 0.44% | [0.23%, 0.83%] | 0.26% | 1.56% |
| 6 | 2 | 54.30% | [52.13%, 56.44%] | 64.83% | 1.56% |
| 6 | 3 | 84.42% | [82.79%, 85.93%] | 94.79% | 1.56% |
| 8 | 1 | 0.05% | [0.01%, 0.28%] | 0.03% | 0.39% |
| 8 | 2 | 48.14% | [45.99%, 50.31%] | 56.82% | 0.39% |
| 8 | 3 | 75.68% | [73.78%, 77.49%] | 90.94% | 0.39% |

## Interpretacao

Uma instancia por tamanho e uma repeticao por circuito. Os intervalos Wilson
medem incerteza binomial dos shots; nao variabilidade entre dias, instancias
ou dispositivos. Angulos foram otimizados idealmente e congelados antes do envio.
A tabela permite comparar profundidades nesta amostra; nao isola causas de
diferencas entre hardware e ideal nem estabelece significancia em populacoes.
Os conflitos compactos deste piloto sao pares independentes. A solucao exata
classica e simples. Resultado melhor que uniforme nao demonstra vantagem
quantica sobre um solver classico especializado. Nenhum novo job e enviado
por este programa. Contagens, circuitos QPY, propriedades do backend, layouts
e metricas permanecem na pasta do job para reproducao.
