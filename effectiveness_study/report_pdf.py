"""Standalone report authoring from audited CSVs, using the bundled PDF runtime."""
from pathlib import Path
import csv,json,html,statistics
from datetime import datetime,timezone
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage
ROOT=Path(__file__).resolve().parent;D=ROOT/'results';O=ROOT/'output';O.mkdir(exist_ok=True)
def read(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def f(v,d=2):return '-' if v in [None,'','nan'] else f'{float(v):.{d}f}'.replace('.',',')
def pc(v,d=2):return f(100*float(v),d)+'%'
summary=load(D/'summary.json');sections=[]
def section(title,text,table=None,figure=None,source=''):
    sections.append(dict(title=title,text=text,table=table,figure=figure,source=source))
section('Conclusões da campanha ampliada',[
'O objetivo é avaliar efetividade, sem exigir vantagem quântica: solução viável a até 5% de uma referência, com orçamento de 256 medições e probabilidade-alvo de 95%. A referência é ótima somente quando existe certificação; nos demais casos, a comparação usa a melhor solução clássica conhecida e informa essa limitação.',
'Os resultados positivos em subproblemas pequenos não se transferem automaticamente ao problema completo. No offloading, a seleção fixa de duas alternativas por tarefa impõe uma limitação expressiva mesmo quando o bairro é resolvido exatamente. Nos canais, há efetividade ideal de amostragem e transferência temporal em oito enlaces, mas os controles com busca local continuam fortes.',
'A extensão a 64 enlaces foi estudada por baselines clássicos, blocos quânticos pequenos e compilação de recursos. Não houve simulação quântica densa completa ou execução física de um circuito de 64 qubits. A campanha IBM ampliada permanece separada das simulações.'
],table=[['Evidência','Resultado principal'],['Offloading global','0/20 casos atingiram gap global <=5% nesta montagem'],['Transferência ideal standard','380/380 janelas futuras atingem probabilidade prevista >=95%'],['QoS estrita nos canais','270/400 janelas inviáveis mesmo com enumeração exata'],['Escala','84 instâncias, 8 a 64 enlaces; estado quântico completo até 16'],['Hardware ampliado','20 instâncias, 120 circuitos por rodada; duas rodadas planejadas']],source='summary.json; protocolos e CSVs especificados nas páginas seguintes.')
section('Protocolo, controles e volumes',[
'O protocolo principal foi congelado antes da geração dos resultados novos. Critério primário: gap de até 5%, orçamento 256 e probabilidade-alvo de 95%. Orçamentos 16/32/64/128/256 e gaps 0%/1%/5% são análises secundárias. Uma taxa favorável em 20 instâncias não comprova uma taxa populacional de 95% com 95% de confiança.',
'A campanha preserva as instâncias desfavoráveis. O refinamento local é idêntico entre QAOA e seu controle p=0. O método standard começa uniforme; warm concentra probabilidade na política clássica de referência. A busca local usa a função original, inclusive nos experimentos de esparsificação.',
'Os testes suplementares de inicialização forte são exploratórios: foram acrescentados após o resultado fraco da varredura única, usam TODOS os 48 casos grandes e não substituem os resultados originais. Tempos de processos locais podem se sobrepor; não constituem um benchmark isolado de velocidade.'
],table=[['Bateria','Volume executado localmente'],['Dados anteriores por orçamento','36.720 linhas de análise derivada'],['Offloading integrado','20 instâncias / 200 resultados / 800 passos'],['Trajetórias longas','20 trajetórias / 400 janelas / 8.000 linhas quânticas'],['Escala clássica e blocos','84 instâncias / 528 resultados'],['Referências adicionais','84 CP-SAT e 12 SDP em casos grandes'],['Ruído adicional','220 execuções / 225.280 shots simulados'],['Esparsificação','48 verificações exatas de limite e 56 compilações']],source='protocol.json; environment.json; protocolos suplementares; arquivos COMPLETE.json de cada bateria.')
r=read('old_hardware_budget_summary.csv')
section('Offloading: interpretação dos dados IBM anteriores',[
'Esta análise usa contagens FÍSICAS previamente coletadas em três subproblemas acoplados de oito bits, p=3, perfil básico e duas rodadas. O sucesso agora significa ao menos uma solução viável a até 5% do ótimo do SUBPROBLEMA. Não equivale ao ótimo global do escalonamento.',
'A probabilidade de uma boa amostra individual pode ser baixa e o conjunto de medições ainda ser efetivo. A tabela calcula 1-(1-p)^K para cada execução e depois agrega os resultados. Não se aplica essa fórmula apenas à probabilidade média entre instâncias.',
'Os números são previsões condicionais IID a partir de distribuições empíricas. Não são novas réplicas de hardware nem garantia para outras calibrações. O CSV detalhado também contém intervalos por shots e subamostragem hipergeométrica do conjunto finito. A campanha nova preservará a ordem dos shots para medir blocos contíguos reais.'
],table=[['Medições K','QAOA: qualidade <=5%','Uniforme']]+[[x['budget'],pc(x['QAOA']),pc(x['Uniform'])] for x in r],figure='old_hardware_budgets.png',source='retrospective/offloading_hardware_budgets.csv; old_hardware_budget_summary.csv; contagens originais em ibm_quantum/runs/replication_coupled.')
it={r['method']:r for r in read('integration_summary.csv')}
methods=[('Local block','Busca local no bloco'),('Exact block','Bloco exato'),('QAOA standard','QAOA standard'),('QAOA standard + local','QAOA + busca'),('QAOA warm + local','QAOA warm + busca'),('Uniform + local','Uniforme + busca')]
section('Offloading: integração ao escalonamento completo',[
'Foram 20 instâncias novas com 16 ou 32 tarefas. Cada execução considera quatro blocos de até oito decisões, insere a candidata no escalonamento e verifica capacidade durante toda a duração. Mantém-se um incumbente viável: a viabilidade final é uma propriedade desse mecanismo clássico, não uma taxa de sucesso exclusiva da QPU.',
'A melhor política de blocos reduz o custo inicial em média 8,67%, mas mantém gap global médio de 82,83%. Nenhum dos métodos testados atinge o critério global de 5% nesses 20 casos. As distribuições QAOA desta integração são simulações ideais.',
f'O diagnóstico de representação é decisivo: resolver EXATAMENTE todas as escolhas restritas a duas alternativas por tarefa ainda deixa gap global médio de {f(summary["restricted_oracle_mean_gap_full_pct"])}%. Assim, aumentar medições ou melhorar a execução quântica desse mesmo bairro não elimina a principal limitação.',
'QAOA e controles com o mesmo refinamento produzem os mesmos resultados finais nesta bateria. A análise pareada usa 20 instâncias e correção de Holm. A próxima alteração necessária é ampliar/reconstruir os bairros, antes de atribuir efetividade global ao escalonador.'
],table=[['Método','Melhora inicial','Gap global','Casos <=5%']]+[[label,f(it[name]['mean_improvement_pct'])+'%',f(it[name]['mean_full_gap_pct'])+'%',it[name]['within5pct_full_count']+'/20'] for name,label in methods],source='offloading_integration/results.csv e traces.csv; integration_summary.csv; integration_paired_tests.csv.')
temp=read('temporal_acceptance.csv');tr=read('temporal_summary.csv');train=read('temporal_training_summary.csv')
def find(rows,**keys):return next(r for r in rows if all(str(r[k])==str(v) for k,v in keys.items()))
table=[['Estado / política','Janelas com P>=95%','Prob. média prevista','Treino até o fim']]
for a,pol,ref in [('standard','P0','raw'),('standard','frozen','raw'),('standard','always','raw'),('standard','P0','local'),('warm','P0','raw'),('warm','frozen','raw'),('warm','frozen','local')]:
    q=find(temp,ansatz=a,policy=pol,refinement=ref);v=find(tr,ansatz=a,policy=pol,refinement=ref);t=find(train,ansatz=a,policy=pol)
    table.append([a+' / '+pol+(' + busca' if ref=='local' else ''),q['windows_meeting_probability95']+'/380',pc(v['mean_batch_success']),f(t['mean_training_s'])+' s'])
section('Canais: transferência em trajetórias longas',[
'São 20 trajetórias independentes, com quatro geometrias e cinco sementes por geometria. Cada trajetória contém 20 janelas, oito enlaces e passos de 2 s. O movimento horizontal respeita até 10 m/s e 0,5 m/s². Os eventos nas janelas 7 e 14 alteram sombra/interferência, sem deslocamento instantâneo dos drones.',
'O QAOA standard com ângulos congelados atende ao critério de probabilidade prevista em todas as 380 janelas futuras avaliadas. O controle uniforme sem refinamento atende em 153. Isso é evidência de efetividade de amostragem e transferência neste modelo IDEAL pequeno, sem demonstrar vantagem sobre busca local.',
'O controle uniforme com busca local também atende em todas as 380 janelas. Warm não melhora automaticamente o resultado: a concentração na política anterior pode prejudicar a exploração. O treinamento enumerativo é offline; seus tempos não representam treinamento com avaliações ruidosas na QPU.',
'As políticas de comparação treinam a cada janela, a cada cinco janelas ou quando o peso de interferência muda 20%. Os testes usam a trajetória como unidade independente, separando as 400 janelas correlacionadas das 20 réplicas.'
],table=table,source='channel_temporal/quantum_results.csv; temporal_acceptance.csv; temporal_summary.csv; temporal_training_summary.csv; temporal_paired_tests.csv.')
svc=read('channel_temporal/service_feasibility.csv');feasible=[x for x in svc if x['service_feasible']=='True'];trade=[100*(float(x['service_constrained_optimum'])-float(x['proxy_optimum']))/float(x['proxy_optimum']) for x in feasible]
section('Canais: quando o problema de serviço é inviável',[
'O diagnóstico de serviço exige pelo menos 95% dos prazos gerais E críticos. Em oito enlaces, a discretização implica que todos os oito prazos devem ser atendidos. Essa meta foi proposta para teste e ainda precisa de validação com requisitos de um operador.',
f'A enumeração exata dos 256 estados em cada janela encontrou {len(feasible)}/400 janelas com alguma atribuição que atende ao serviço. Nas outras 270, nenhum solver poderia cumprir a meta mantendo apenas dois canais, as potências e a largura de banda fixadas.',
'O ótimo do proxy de inverso de SINR atende à meta em 93/400 janelas. Há 37 janelas nas quais existe uma atribuição de serviço adequada, mas o ótimo do proxy escolhe outra. Isso evidencia a necessidade de impor QoS explicitamente ou rever o objetivo.',
f'Entre as janelas com serviço viável, o acréscimo médio no proxy ao impor a restrição é {f(statistics.mean(trade))}%. Esse é um compromisso de modelagem, distinto de erro do algoritmo.',
'A extensão operacional deve considerar admissão de enlaces, potência, largura de banda ou escalonamento. Os resultados não permitem concluir que uma rede UAV real seja inviável: trata-se desta família sintética sob recursos fixados e desta meta específica.'
],table=[['Diagnóstico exato','Janelas'],['Alguma atribuição atende QoS','130 / 400'],['Ótimo do proxy atende QoS','93 / 400'],['Proxy perde QoS apesar de existir solução','37 / 400'],['Sem solução com os recursos fixos','270 / 400']],source='channel_temporal/service_feasibility.csv; enumeração completa de oito bits; função physical_arrays.')
scale=read('scale_effectiveness_summary.csv');refs=read('channel_scale/classical_and_block_results.csv');t=[['Enlaces','Ótimos MILP certificados','Bloco QAOA: gap à melhor clássica','Bloco: casos <=5%']]
for n in [8,12,16,24,32,48,64]:
    certified=sum(r['method']=='MILP' and r['reference_status']=='OPTIMAL' and int(r['links'])==n for r in refs)
    if n>=24:
        x=find(scale,links=n,method='Block QAOA warm + local');t.append([str(n),str(certified)+'/12',f(x['mean_gap_to_best_known_pct'])+'%',x['cases_within5pct']+'/12'])
    else:t.append([str(n),str(certified)+'/12','Estado completo avaliado','Ver CSV ideal_quantum'])
section('Escala: o que foi testado de 8 a 64 enlaces',[
'Foram 84 cenários: sete tamanhos, quatro geometrias e três sementes por grupo. MILP certificou 42 ótimos. CP-SAT foi executado nos mesmos 84 casos com três segundos e uma thread, e SDP em 12 casos grandes predefinidos.',
'CP-SAT usa coeficientes inteiros com escala 10^6. O relatório aplica um limite explícito da soma dos erros de arredondamento ao limite inferior. Ótimo do modelo inteiro não é chamado de ótimo exato do modelo original de pesos reais. O valor numérico do SDP não é usado como limite certificado.',
'Até 16 qubits houve simulação ideal completa, em 12 instâncias predefinidas. Para 24/32/48/64 enlaces, a extensão usa blocos de até oito qubits, em uma varredura com início alternado. O bloco QAOA, os controles clássicos e o bloco exato coincidem nesta montagem.',
'A qualidade dessa varredura é insuficiente frente às melhores soluções clássicas conhecidas. Isso identifica uma limitação de inicialização e política de blocos; não estabelece um limite fundamental de qubits ou uma prova de intratabilidade.'
],table=t,source='channel_scale; strong_classical; scale_effectiveness_summary.csv; scale_relative_to_classical.csv.')
ws=read('warm_extension_summary.csv');t=[['Enlaces','QAOA warm: candidatos satisfatórios','Controle warm: candidatos satisfatórios','Melhora inicial']]
for n in [24,32,48,64]:
    q=find(ws,links=n,ansatz='warm',method='QAOA',refinement='raw');p=find(ws,links=n,ansatz='warm',method='P0',refinement='raw')
    t.append([str(n),q['candidates_meeting95pct']+'/12',p['candidates_meeting95pct']+'/12',pc(q['mean_chance_improve_initial'])])
section('Sensibilidade à inicialização clássica',[
'Uma ablação suplementar exploratória utiliza TODOS os 48 casos de 24/32/48/64 enlaces. A inicialização vem de busca local clássica com 16 partidas, sem usar o solver exato. Um bloco de oito variáveis é escolhido por semente, com as demais decisões fixadas.',
'O experimento mede a qualidade das candidatas do lote sem injetar obrigatoriamente o incumbente. A preservação clássica do incumbente é informada separadamente. O custo do candidato é verificado diretamente no modelo completo para todos os 256 estados locais.',
'Com uma boa inicialização, os blocos QAOA podem preservar qualidade satisfatória do problema completo. O controle p=0 também o faz. Nas janelas testadas, não surge melhora do incumbente com o bloco aleatório de oito variáveis.',
'Isso permite estudar a efetividade do componente, mas não creditar a qualidade global ao circuito: a solução clássica inicial já é boa e a parte fixa do custo pode tornar o limiar global de 5% pouco discriminante. A métrica de melhora local continua necessária.'
],table=t,source='warm_extension/protocol.json, results.csv e COMPLETE.json; warm_extension_summary.csv.')
resources=read('pruning_noise/resources.csv');t=[['Qubits do modelo','Portas 2q, p=2 completo','Portas 2q, p=2 / 90% peso']]
for n in [8,12,16,24,32,48,64]:
    a=find(resources,links=n,depth_p=2,retained_weight=1.0);b=find(resources,links=n,depth_p=2,retained_weight=.9);t.append([str(n),a['two_qubit_gates'],b['two_qubit_gates']])
section('Recursos e esparsificação controlada',[
'A compilação completa de 64 qubits em p=2 exigiu 26.766 portas de dois qubits no snapshot FakeFez, com otimização nível 1 e prefixo físico fixo. Esse resultado mede custo de circuito, sem demonstrar execução ou qualidade nesse tamanho.',
'A esparsificação remove os menores pesos não negativos de interferência, mantendo 99%, 95% ou 90% do peso total. Toda candidata é avaliada no objetivo ORIGINAL. A diferença entre os objetivos é limitada pela soma dos pesos removidos.',
'Verificamos esse limite em 336 soluções heurísticas e, independentemente, em 48 comparações dos ótimos exatos de problemas pequenos. O limite de perturbação não elimina o erro de uma heurística nem fornece automaticamente uma garantia de fidelidade do circuito.',
'Somente canais recebeu essa poda. Remover penalidades de capacidade do offloading poderia mudar a viabilidade e não faz parte do procedimento.'
],table=t,figure='resource_frontier.png',source='resources/compiled_resources.csv; pruning_noise/resources.csv; exact_transfer_bounds.csv; channel_scale/sparsification.csv.')
noise=read('hardware_noise_summary.csv');t=[['Problema / estado','p','Sem busca: casos P>=95%','Com busca: casos P>=95%']]
for prob in ['offloading','channels']:
    for a in ['standard','warm']:
        for p in [0,1,2]:
            r=find(noise,problem=prob,profile='FakeFez',ansatz=a,depth=p,refinement='raw');l=find(noise,problem=prob,profile='FakeFez',ansatz=a,depth=p,refinement='local');t.append([prob+' / '+a,str(p),r['cases_meeting_95pct']+'/10',l['cases_meeting_95pct']+'/10'])
section('Ruído e controles da campanha nova',[
'A validação offline dos 120 circuitos novos executou 160 simulações: FakeFez em todos e ruído paramétrico baixo nos circuitos p=2. A ablação de poda acrescentou 60 execuções, somando 225.280 shots SIMULADOS. Ideal de Qiskit e simulador próprio concordaram nos 120 circuitos antes do envio.',
'A tabela aplica o mesmo critério de qualidade ao orçamento 256 usando as distribuições estimadas por 1.024 shots simulados. As probabilidades são calculadas sob hipótese IID; a classificação por estimativa pontual não é uma garantia de cobertura de 95%. Os CSVs incluem limites por shots.',
'FakeFez representa um snapshot de calibração, não o backend vivo nem todos os erros reais. Os resultados positivos são evidência sob esse modelo de ruído. A validação física e os controles p=0 foram incluídos para testar essa extrapolação.'
],table=t,source='hardware/local_noise/results.csv e COMPLETE.json; hardware_noise_summary.csv; pruning_noise/results.csv e COMPLETE.json.')
states=summary['new_hardware'];t=[['Rodada','Estado disponível','Job']]
for key in ['1','2']:
    x=states[key];t.append([key,(x['status'] or {}).get('status','Submetida' if x['job'] else 'Ainda não submetida'),(x['job'] or {}).get('job_id','Aguarda a rodada 1 e separação de 10 min')])
section('IBM: campanha ampliada e estado de coleta',[
'A campanha contém 20 instâncias novas: dez subproblemas de offloading com oito qubits e dez casos de canais com seis qubits. Cada instância tem standard/warm em p=0/1/2, totalizando 120 circuitos por rodada, 1.024 shots por circuito e duas rodadas planejadas.',
'A primeira rodada foi submetida ao ibm_fez, com 122.880 shots programados. A segunda só é submetida após coleta da primeira e intervalo mínimo de 10 minutos. Mudança de calibração é verificada por snapshots, não presumida apenas pela passagem do tempo.',
'DD e gate/measurement twirling foram explicitamente desativados. As ordens dos circuitos são aleatórias e predefinidas por rodada. O coletor preserva contagens e shots ordenados, permitindo medir blocos contíguos reais, além das previsões baseadas em distribuição.',
f'Estado registrado ao consolidar: {summary["generated_utc"]}. Rodadas físicas coletadas: {summary.get("new_physical_rounds_collected",0)}. Shots físicos novos coletados: {summary.get("new_physical_shots_collected",0)}. Nenhuma simulação foi tratada como resultado físico.',
'O piloto anterior de quatro qubits, job dbo80n0qtr0c73ae50ig, é uma submissão separada e mantém seus próprios arquivos. O plano novo não altera nem duplica esse piloto.'
],table=t,source='hardware/manifest.json; plan.json; round1/job.json; status.json de cada rodada; hardware.py collect/watch.')
section('Interpretação, verificações e rastreabilidade',[
'Conclusão de efetividade: os dados físicos anteriores sustentam amostragem útil de subproblemas pequenos de offloading. A integração com a seleção fixa atual não atinge o alvo global, inclusive com oráculo exato. Nos canais, a transferência ideal standard é efetiva no critério de lote em oito enlaces, com controle clássico forte e limitações claras de QoS.',
'Extensão futura: há uma relação explícita entre enlaces, qubits de problema e portas. A simulação ideal completa termina em 16 qubits neste estudo; problemas de até 64 enlaces usam blocos de oito. A preservação de qualidade com início forte não constitui contribuição quântica isolada nem aceleração.',
'Estatística: comparações pareadas por instância ou trajetória, bootstrap de 2.000 reamostragens e Holm. No hardware anterior, três instâncias não viram seis réplicas independentes por terem duas rodadas. Na campanha nova, a análise agrega rodadas dentro de cada instância.',
'Verificações: condicionamento QUBO versus custo original, estatísticas de ordem versus enumeração independente, continuidade da mobilidade, limites de esparsificação e fidelidade entre simuladores distintos nos 120 circuitos. O tempo de treinamento enumerativo e a concorrência entre processos impedem uma alegação de desempenho operacional em tempo real.',
'Reprodução: campaign.py retrospective/integration; channels.py temporal/scale/resources; strong_classical.py; pruning.py; warm_extension.py; hardware.py prepare/validate/submit/collect/watch; analyze.py. O coletor só envia a segunda rodada dentro do protocolo e trava reenvios ambíguos.',
'As credenciais continuam em arquivo externo. O pacote do estudo inclui modelos, resultados, protocolos, hashes e scripts, mas não o conteúdo da chave IBM. Fonte dos resultados: '+str(ROOT)+'.'
],source='protocol.json; environment.json; test_effectiveness.py; resultados e traces por instância; relatórios estatísticos CSV.')
pdfmetrics.registerFont(TTFont('Calibri','C:/Windows/Fonts/calibri.ttf'));pdfmetrics.registerFont(TTFont('Calibri-Bold','C:/Windows/Fonts/calibrib.ttf'))
styles={'body':ParagraphStyle('body',fontName='Calibri',fontSize=10.8,leading=14.8,spaceAfter=10,textColor=colors.HexColor('#25364a')),
 'title':ParagraphStyle('title',fontName='Calibri-Bold',fontSize=22,leading=26,spaceAfter=17,textColor=colors.HexColor('#122942')),
 'small':ParagraphStyle('small',fontName='Calibri',fontSize=8.2,leading=10.5,spaceAfter=9,textColor=colors.HexColor('#526477'),wordWrap='CJK'),
 'cell':ParagraphStyle('cell',fontName='Calibri',fontSize=9.5,leading=11.5,textColor=colors.HexColor('#25364a'))}
def P(s,style='body'):return Paragraph(html.escape(str(s).replace('–','-').replace('—','-')),styles[style])
def T(values):
    n=len(values[0]);width=[479*.32]+[479*.68/(n-1)]*(n-1)
    table=Table([[P(v,'cell') for v in rr] for rr in values],colWidths=width,repeatRows=1,hAlign='LEFT')
    table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e5edf5')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7fa')])]))
    return table
story=[Spacer(1,25),P('EFETIVIDADE HÍBRIDA EM REDES UAV','title'),P('Campanha ampliada: offloading e reconfiguração de canais','title'),P('Relatório complementar ao estudo consolidado. Análise clássica, simulação ideal, ruído, integração, escala e campanha IBM.'),P('Gerado em '+datetime.now(timezone.utc).strftime('%d/%m/%Y %H:%M UTC'),'small'),PageBreak()]
for i,s in enumerate(sections):
    story.append(P(f'{i+1:02d}  '+s['title'],'title'))
    for j,text in enumerate(s['text']):
        story.append(P(text))
        if s['table'] and j==1:story.extend([Spacer(1,3),T(s['table']),Spacer(1,13)])
    if s['figure']:
        img=D/'figures'/s['figure'];w,h=PILImage.open(img).size;height=min(230,479*h/w);width=height*w/h
        story.extend([Spacer(1,7),Image(str(img),width=width,height=height),Spacer(1,12)])
    story.append(P('Fontes: '+s['source'],'small'))
    if i<len(sections)-1:story.append(PageBreak())
def footer(c,d):
    c.saveState();c.setFont('Calibri',8);c.setFillColor(colors.HexColor('#526477'));c.drawString(58,29,'UAV / efetividade e extensão / campanha ampliada');c.drawRightString(537,29,str(d.page));c.restoreState()
path=O/'Relatorio_Efetividade_UAV_Campanha_Ampliada.pdf'
SimpleDocTemplate(str(path),pagesize=(595.28,841.89),rightMargin=58,leftMargin=58,topMargin=50,bottomMargin=49,title='Efetividade híbrida UAV: campanha ampliada',author='Estudo experimental UAV').build(story,onFirstPage=footer,onLaterPages=footer)
print(path)
