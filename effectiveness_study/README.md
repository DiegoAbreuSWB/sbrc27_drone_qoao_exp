# Efetividade híbrida UAV

Esta campanha amplia os dois estudos com critérios predefinidos de qualidade,
orçamentos de amostragem, integração ao escalonamento completo, trajetórias
longas, esparsificação e uma campanha física controlada. Simulação e hardware
permanecem separados. Nenhuma estimativa IID é tratada como nova medição.

## Estado da campanha

Experimentos locais concluídos: 20 escalonamentos completos, 20 trajetórias
(400 janelas), 84 instâncias de escala, 84 referências CP-SAT, 12 relaxações SDP,
48 ablações exploratórias de inicialização e 225.280 shots simulados com ruído.
O protocolo principal foi congelado antes dos experimentos. A ablação de
inicialização é suplementar e exploratória, conforme seu próprio protocolo.

A primeira rodada física ampliada foi submetida ao ibm_fez: job
`dbof02lt7fqc7387p6ag`, 120 circuitos, 1.024 shots cada. Na consolidação do
relatório, permanecia QUEUED. A segunda rodada aguarda a coleta da primeira e
um intervalo mínimo de dez minutos. Não confundir esses shots programados com
medições já coletadas. O piloto de quatro qubits tem submissão separada.

## Reprodução

Execute no diretório `effectiveness_study`, com Python e pacotes nas versões
registradas em `environment.json`. Os modelos originais são dependências do
projeto; o pacote inclui suas fontes em diretórios irmãos, preservando caminhos.

```powershell
$py = '..\.venv_qiskit\Scripts\python.exe'
& $py -m unittest test_effectiveness.py
& $py campaign.py retrospective
& $py campaign.py integration
& $py channels.py temporal
& $py channels.py scale
& $py channels.py resources
& $py strong_classical.py
& $py pruning.py
& $py analyze.py
& $py warm_extension.py
& $py analyze.py
```

`retrospective` requer os dados anteriores do projeto, que não são duplicados
no pacote. Os resultados derivados já estão incluídos. As demais baterias geram
seus cenários a partir das sementes preservadas. Não rerode uma bateria apenas
para atualizar o relatório: isso sobrescreve seus arquivos e tempos locais.

Os circuitos físicos já foram preparados, validados e submetidos. Para retomar
a coleta sem duplicar a primeira submissão:

```powershell
& $py hardware.py watch
# Após a conclusão das rodadas:
& $py analyze.py
```

Use apenas um coletor por campanha. Ele preserva a ordem dos shots e verifica
os arquivos de submissão existentes. Falhas ambíguas de submissão exigem
verificação da conta IBM antes de qualquer novo envio. Não remova as travas.
O coletor não regenera sozinho o PDF: execute `analyze.py` e depois
`report_pdf.py`, este com um Python que contenha ReportLab e Pillow.

A chave permanece externa: configure `results/hardware/config.json` ou a
variável `IBM_QUANTUM_API_KEY`. Nenhum conteúdo da chave acompanha o pacote.

## Interpretação dos resultados

- Offloading: 0/20 casos atingiram gap global de até 5%. Mesmo o ótimo exato
  das duas alternativas por tarefa ficou, em média, 74% acima do ótimo completo.
- Canais: transferência ideal standard atingiu o critério probabilístico nas
  380 janelas futuras; o controle clássico com busca local também o atingiu.
- QoS: em 270/400 janelas nenhuma atribuição cumpre o limiar diagnóstico
  proposto com os recursos fixos. Esse limiar não foi validado por um operador.
- Escala até 64 enlaces significa baselines, compilação e blocos de oito qubits.
  A simulação ideal do estado completo foi limitada a 16 qubits.
- Inicialização forte preserva qualidade, mas o controle p=0 também o faz;
  não houve melhoria do incumbente nos 48 bairros aleatórios testados.

Probabilidades calculadas por `1-(1-p)^K` são previsões condicionais IID,
não novas réplicas físicas. Instâncias, trajetórias e rodadas são unidades
distintas. Tempos locais não representam um benchmark isolado de velocidade.
Consulte o PDF, os CSVs por instância e os testes pareados com correção de Holm.
