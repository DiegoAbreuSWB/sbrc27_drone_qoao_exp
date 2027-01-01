"""Physical round-one analysis; no submission and no manuscript modification."""
from hardware import *
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import timedelta

A=OUT/'ibm_analysis_2026_11_09';A.mkdir(exist_ok=True)
def md(df):
    return '\n'.join(['| '+' | '.join(map(str,df.columns))+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(str(round(v,5)) if isinstance(v,float) else str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])
def paired(frame,metric):
    results=[]
    for problem in ['offloading','channels']:
        rr=[]
        for refinement in ['raw','local']:
            for ansatz in ['standard','warm']:
                w=frame[(frame.problem==problem)&(frame.refinement==refinement)&(frame.ansatz==ansatz)].pivot(index='instance',columns='depth',values=metric)
                for depth in [1,2]:
                    d=(w[depth]-w[0]).to_numpy().copy();d[abs(d)<1e-12]=0
                    boot=np.random.default_rng(961109).choice(d,(10000,len(d)),replace=True).mean(axis=1)
                    rr.append(dict(problem=problem,ansatz=ansatz,refinement=refinement,depth=depth,metric=metric,n_instances=len(d),
                     difference=float(d.mean()),ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),
                     wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum()),wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d) else 1.))
        running=0
        for rank,j in enumerate(np.argsort([r['wilcoxon_p'] for r in rr])):
            running=max(running,min(1,(len(rr)-rank)*rr[j]['wilcoxon_p']));rr[j]['holm_p']=running
        results+=rr
    return results

plan=load(H/'plan.json');manifest=check();order=load(H/'round1/order.json');resources={r['id']:r for r in load(H/'round1/resources.json')}
assert len(plan)==len(order)==120 and sorted(order)==list(range(120))
rows=[];raw_shots=0
for pub,index in enumerate(order):
    r=plan[index];m=decode(r);e=ch.all_energies(m);valid=feasibility_mask(r['payload']) if r['problem']=='offloading' else np.ones(len(e),bool)
    reference=float(e[valid].min());ref=ch.local_refinement_map(e,m.qubits)
    counts=load(H/f'round1/counts_{pub:03d}.json');shots=load(H/f'round1/shots_{pub:03d}.json');p,total=bitprobs(counts,m.qubits)
    from collections import Counter
    assert Counter(shots)==Counter(counts) and total==len(shots)==1024
    raw_shots+=total
    ideal=abs(qa.state(m,r['gammas'],r['betas'],energies=e,start=r['start']))**2
    fake,_=bitprobs(load(H/f'local_noise/counts_{index:03d}_FakeFez.json'),m.qubits)
    physical=ch.physical_arrays(r['data'],1,m) if r['problem']=='channels' else None
    for source,pdist in [('Ideal',ideal),('FakeFez',fake),('IBM',p)]:
        for label,idx in [('raw',np.arange(len(e))),('local',ref)]:
            good=valid[idx]&(e[idx]<=reference*1.05+1e-7);opt=valid[idx]&(abs(e[idx]-reference)<1e-7)
            feasible=float(pdist[valid[idx]].sum());quality=float(pdist[good].sum())
            row=dict(instance=r['instance'],problem=r['problem'],ansatz=r['ansatz'],depth=r['depth'],refinement=label,source=source,
                p_quality5=quality,p_optimal=float(pdist[opt].sum()),p_feasible=feasible,
                expected_penalized_cost=float(pdist@e[idx]),conditional_feasible_cost=float(pdist[valid[idx]]@e[idx[valid[idx]]]/feasible) if feasible else None,
                reference=reference,predicted_batch256=1-(1-quality)**256,predicted_batch16=1-(1-quality)**16,
                two_qubit_gates=resources[r['id']]['two_qubit_gates'],compiled_depth=resources[r['id']]['compiled_depth'],
                tv_to_ideal=float(.5*abs(pdist-ideal).sum()),tv_to_fake=float(.5*abs(pdist-fake).sum()))
            if physical is not None:
                row.update(expected_deadline_success=float(pdist@physical['deadline_success'][idx]),expected_critical_success=float(pdist@physical['critical_deadline_success'][idx]))
                service=(physical['deadline_success'][idx]>=.95-1e-9)&(physical['critical_deadline_success'][idx]>=.95-1e-9)
                row['p_quality_and_service']=float(pdist[good&service].sum());row['any_service_assignment']=bool(np.any(service))
            rows.append(row)
assert raw_shots==122880
d=pd.DataFrame(rows);d.to_csv(A/'per_circuit_comparison.csv',index=False)
summary=d.groupby(['problem','source','ansatz','depth','refinement']).agg(instances=('instance','size'),p_quality5=('p_quality5','mean'),p_optimal=('p_optimal','mean'),p_feasible=('p_feasible','mean'),predicted_batch256=('predicted_batch256','mean'),expected_deadline_success=('expected_deadline_success','mean'),expected_critical_success=('expected_critical_success','mean')).reset_index();summary.to_csv(A/'comparison_summary.csv',index=False)
physical=d[d.source=='IBM'];tests=paired(physical,'p_quality5');write_csv(A/'paired_single_shot_exploratory.csv',tests)
eb=pd.read_csv(H/'round1/empirical_blocks.csv');k256=eb[eb.budget==256].copy();k16=eb[eb.budget==16].copy()
write_csv(A/'paired_blocks256_primary.csv',paired(k256,'success_fraction'));write_csv(A/'paired_blocks16_exploratory.csv',paired(k16,'success_fraction'))
bs=eb.groupby(['problem','ansatz','depth','refinement','budget']).agg(successful=('successful_blocks','sum'),blocks=('blocks','sum'),mean=('success_fraction','mean')).reset_index();bs.to_csv(A/'observed_blocks_summary.csv',index=False)
coverage=k256.groupby(['problem','ansatz','depth','refinement']).agg(instances=('instance','size'),instances_all4_success=('success_fraction',lambda x:int((x==1).sum()))).reset_index();coverage.to_csv(A/'observed_case_coverage.csv',index=False)
runtime=load(H/'round1/runtime_metrics.json');ts=runtime['timestamps'];parse=lambda s:datetime.fromisoformat(s.replace('Z','+00:00'))
times=dict(submitted_utc=ts['created'],running_utc=ts['running'],finished_utc=ts['finished'],
 finished_sao_paulo=(parse(ts['finished'])-timedelta(hours=3)).strftime('%d/%m/%Y %H:%M:%S'),queue_hours=(parse(ts['running'])-parse(ts['created'])).total_seconds()/3600,
 execution_wall_s=(parse(ts['finished'])-parse(ts['running'])).total_seconds(),qpu_usage_s=runtime['usage']['quantum_seconds'])
save(A/'audit.json',dict(generated_utc=now(),circuits=120,physical_shots=raw_shots,instances=20,rounds=1,ordered_shots_match_counts=True,plan_sha256=manifest['plan_sha256'],runtime=times,
 article_unchanged=True,round2_submitted=(H/'round2/job.json').exists(),interpretation='Four blocks of 256 per circuit, ten paired instances per scenario; no population guarantee. Secondary metrics exploratory.'))

pilot=PROJECT/'uav_channel_reconfiguration/results/ibm_pilot4';pilot_rows=[]
for i,r in enumerate(load(pilot/'plan.json')):
    m=ch.ChannelModel.deserialize(r['model']);e=ch.all_energies(m);rf=ch.local_refinement_map(e,m.qubits);p,n=bitprobs(load(pilot/f'counts_{i}.json'),m.qubits);assert n==2048
    for name,pdist in [('IBM',p),('Ideal p1',abs(qa.state(m,r['gammas'],r['betas'],energies=e,start=r['start']))**2),('Analytical p0',abs(qa.initial_state(m.qubits,r['start']))**2)]:
        pilot_rows.append(dict(ansatz=r['ansatz'],source=name,p_optimal=float(pdist[abs(e-e.min())<1e-8].sum()),p_optimal_refined=float(pdist[abs(e[rf]-e.min())<1e-8].sum()),expected_cost=float(pdist@e),expected_refined_cost=float(pdist@e[rf])))
pilotdf=pd.DataFrame(pilot_rows);pilotdf.to_csv(A/'pilot4_comparison.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
fig,axs=plt.subplots(1,2,figsize=(10,3.7))
for ax,problem in zip(axs,['offloading','channels']):
    for ansatz,style in [('standard','-'),('warm','--')]:
        for source,color in [('Ideal','#26745a'),('FakeFez','#d46b21'),('IBM','#17639b')]:
            t=summary[(summary.problem==problem)&(summary.ansatz==ansatz)&(summary.source==source)&(summary.refinement=='raw')]
            ax.plot(t.depth,100*t.p_quality5,marker='o',linestyle=style,color=color,label=source+' / '+ansatz)
    ax.set_title('Offloading: 8 qubits' if problem=='offloading' else 'Canais: 6 qubits');ax.set_xlabel('Profundidade p');ax.set_ylabel('Probabilidade por shot: viável e gap ≤5% (%)');ax.set_xticks([0,1,2]);ax.grid(alpha=.2)
axs[1].legend(fontsize=7);fig.tight_layout();fig.savefig(A/'ideal_noise_ibm.png',dpi=180);fig.savefig(A/'ideal_noise_ibm.svg');plt.close(fig)
primary=pd.DataFrame(paired(k256,'success_fraction'));secondary=pd.DataFrame(tests)
lines=['# Análise física IBM: primeira rodada ampliada e piloto de quatro qubits','',
 'Análise independente do manuscrito; nenhum arquivo do artigo foi alterado. Nenhum novo job foi submetido por este script.','',
 f'Rodada 1: 120 circuitos, 122.880 shots, 20 instâncias (dez por problema), uma rodada física. Finalizada em {times["finished_sao_paulo"]} (São Paulo), com {times["qpu_usage_s"]} s de uso QPU e {times["queue_hours"]:.2f} h de fila. Piloto separado: dois circuitos/4.096 shots. Segunda rodada ainda não submetida na coleta atual.','',
 '## Resultado principal: blocos realmente medidos de 256 shots','',md(bs[bs.budget==256]),'',
 'Cada linha contém 40 blocos, quatro por circuito/instância; não são 40 cenários independentes. Passar quatro blocos não estabelece taxa populacional de 95%. O mesmo critério de qualidade é aplicado a QAOA e controles.','',md(primary),'',
 'Nenhuma comparação primária contra seu p=0 alcançou significância após Holm. Há saturação em canais standard e em todos os métodos refinados. Isso não prova equivalência nem ausência de efeito.','',
 '## Distribuição por shot: ideal, snapshot ruidoso e QPU','',md(summary), '',
 'As probabilidades por shot e os orçamentos menores abaixo são análises secundárias/exploratórias. Os testes usam dez pares de instâncias; não tratam 10.240 shots como dez mil cenários. Holm é aplicado em famílias de oito comparações por problema e por métrica, sem reivindicação confirmatória conjunta entre métricas.','',md(secondary),'',
 '## Orçamento secundário de 16 shots','',md(bs[bs.budget==16]),'',md(pd.DataFrame(paired(k16,'success_fraction'))),'',
 '## Piloto separado de quatro qubits','',md(pilotdf),'',
 'O piloto possui uma única instância e não executou controle p=0 físico: Analytical p0 é cálculo exato da distribuição inicial. Não usar comparações entre warm/standard ou o aumento de warm sob ruído como prova de contribuição quântica.','',
 '## Interpretação e limites','',
 '- Offloading: analisar efeito bruto contra standard p=0, mas comparar também com warm p=0 e com o refinamento comum. A referência é o ótimo do subproblema de oito bits, não do escalonamento global.',
 '- Canais: distinguir ganho da distribuição bruta de sucesso já saturado no orçamento de 256. Viabilidade binária não implica prazos.',
 '- Após refinamento, os controles também podem saturar qualidade; a amostra útil é uma propriedade do híbrido, sem contribuição exclusiva comprovada da QPU.',
 '- FakeFez usa snapshot e compilação próprios; diferenças para hardware não isolam causalmente uma fonte de erro. Distâncias de distribuição incluem ruído de amostragem.',
 '- Uma única rodada ampliada não permite medir reprodutibilidade entre rodadas ou dias; a segunda rodada prevista permanece necessária.',
 '- Os novos dados físicos não corrigem a perda de representação global do offloading nem a inviabilidade de serviço já diagnosticada nos cenários grandes.',
 '', 'Arquivos: comparação por circuito, resumos, testes pareados, blocos, cobertura por instância, gráfico e audit.json. Dados brutos preservados em hardware/round1 e no diretório do piloto.']
executive=['## Leitura principal dos resultados','',
 '1. O hardware entregou soluções úteis nos subproblemas pequenos: em standard p=2, todos os 40 blocos de 256 shots tiveram solução viável a até 5% do ótimo em cada cenário. Esses são blocos observados, não probabilidades projetadas.',
 '2. Standard melhorou a probabilidade bruta por shot nas dez instâncias de cada problema: offloading 0,850% → 3,359% → 4,072%; canais 2,910% → 5,117% → 5,264%, para p=0/1/2. Nos testes secundários, p ajustado=0,015625 para p1 e p2 versus p0 em cada cenário.',
 '3. O critério primário em blocos de 256 não teve comparações significativas após Holm (dez pares). Offloading standard passou de 30/40 para 39/40 e 40/40; canais standard já passou 40/40 no p0. Após busca local comum, todas as variantes e controles passaram 40/40.',
 '4. Warm não é uniformemente beneficiado pelas camadas. Offloading: qualidade bruta por shot 39,717% → 45,234% → 43,994%, sem diferença ajustada significativa. Canais: 33,916% → 20,674% → 11,982%; em sete casos perde massa de qualidade, mas em três casos difíceis ganha cobertura. Por isso a média por shot cai enquanto os blocos de 256 melhoram de 33/40 para 38/40 e 39/40. Não é uma contradição: a agregação é por instância e a relação entre p e sucesso de lote é não linear.',
 '5. Profundidade aumenta custo físico: canais standard exige 78 portas de dois qubits em p1 e 146 em p2, com pouco ganho bruto adicional. No mesmo p2, a qualidade standard por shot foi 12,184% ideal, 7,813% FakeFez e 5,264% IBM. A configuração p2 não deve ser declarada melhor em todos os objetivos.',
 '6. No piloto separado de quatro qubits, a probabilidade de ótimo físico foi 27,393% standard e 11,572% warm. São 2.048 shots por circuito e uma só instância; não há p0 físico nesse piloto. O comportamento warm sob ruído deve ser interpretado como redistribuição, não como prova de benefício da decoerência.',
 '7. Resultado defensável: efetividade de amostragem física em subproblemas pequenos, com sinal bruto claro contra standard p0 e sem ganho independente consistente após o refinamento comum. Não resolve a perda global do offloading nem assegura QoS.',
 '8. A segunda rodada prevista não foi submetida: a repetibilidade temporal ampliada segue pendente. Nenhum manuscrito foi modificado.','']
lines[4:4]=executive
(A/'ANALISE_IBM.md').write_text('\n'.join(lines),encoding='utf-8')
print(summary[summary.source=='IBM'].to_string(index=False));print('\nEXPLORATORY SINGLE-SHOT TESTS\n',secondary.to_string(index=False));print('\nPRIMARY\n',primary.to_string(index=False));print('\n',A)
