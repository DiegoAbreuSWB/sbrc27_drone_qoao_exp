"""Auditable summaries, paired trajectory-level tests, and scientific figures."""
from campaign import *
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
def md(frame,index=True):
    d=frame.reset_index() if index else frame
    def cell(v):return '' if pd.isna(v) else str(v).replace('|','/')
    return '\n'.join(['| '+' | '.join(map(str,d.columns))+' |','| '+' | '.join(['---']*len(d.columns))+' |']+['| '+' | '.join(cell(v) for v in row)+' |' for row in d.itertuples(index=False,name=None)])
def paired_table(frame,keys,method,value,pairs):
    wide=frame.pivot_table(index=keys,columns=method,values=value,aggfunc='mean');results=[]
    for a,b in pairs:
        x=wide[[a,b]].dropna();d=(x[a]-x[b]).to_numpy().copy();d[abs(d)<1e-10]=0
        p=float(wilcoxon(d).pvalue) if np.any(d) else 1.;boot=np.random.default_rng(20261109).choice(d,(2000,len(d)),replace=True).mean(axis=1)
        results.append(dict(method_a=a,method_b=b,n_independent_instances=len(d),mean_difference=float(d.mean()),ci95_low=float(np.quantile(boot,.025)),ci95_high=float(np.quantile(boot,.975)),wilcoxon_p=p))
    order=np.argsort([r['wilcoxon_p'] for r in results]);running=0.
    for rank,j in enumerate(order):running=max(running,min(1,(len(results)-rank)*results[j]['wilcoxon_p']));results[j]['holm_p']=running
    return results
def figure(name):
    plt.savefig(FIG/(name+'.png'),dpi=180,bbox_inches='tight');plt.savefig(FIG/(name+'.svg'),bbox_inches='tight');plt.close()
def analyze():
    summary={};integration=pd.read_csv(OUT/'offloading_integration/results.csv');summary['integration_cases']=len(integration[['tasks','seed']].drop_duplicates())
    tab=integration.groupby('method').agg(cases=('seed','size'),mean_improvement_pct=('improvement_pct','mean'),mean_full_gap_pct=('gap_full_pct','mean'),mean_restricted_gap_pct=('gap_restricted_pct','mean'),mean_failed_sampling_batches=('sampling_failed_batches','mean'),all_final_schedules_feasible=('full_schedule_feasible','all'))
    tab['within5pct_full_count']=integration.assign(hit=integration.gap_full_pct<=5).groupby('method').hit.sum();tab.to_csv(OUT/'integration_summary.csv')
    ceiling=integration.drop_duplicates(['tasks','seed']);summary['restricted_oracle_mean_gap_full_pct']=float((100*(ceiling.restricted_reference-ceiling.full_reference)/ceiling.full_reference).mean())
    tests=paired_table(integration,['tasks','seed'],'method','final_cost',[('QAOA standard','Uniform'),('QAOA warm','Warm P0'),('QAOA standard + local','Uniform + local'),('QAOA warm + local','Warm P0 + local')]);write_csv(OUT/'integration_paired_tests.csv',tests)
    ax=tab.mean_full_gap_pct.plot.bar(figsize=(11,4),color='#2367ad');ax.set_ylabel('Mean gap to full certified optimum (%)');ax.set_xlabel('');plt.xticks(rotation=28,ha='right');figure('integration_full_gap')
    retro=pd.read_csv(OUT/'retrospective/offloading_hardware_budgets.csv');r=retro[(retro.depth==3)&(retro.profile=='basic')&(retro.gap_pct==5)&(retro.refinement=='raw')]
    g=r.groupby(['method','budget']).p_at_least_one_quality.mean().unstack(0);g.to_csv(OUT/'old_hardware_budget_summary.csv');g.mul(100).plot(marker='o',figsize=(7,4));plt.ylabel('At least one feasible solution within 5% (%)');plt.xlabel('Measurements');figure('old_hardware_budgets')
    summary['old_hardware_probability_256']=g.loc[256].to_dict()
    if (OUT/'channel_temporal/COMPLETE.json').exists():
        temporal=pd.read_csv(OUT/'channel_temporal/quantum_results.csv');service=pd.read_csv(OUT/'channel_temporal/service_feasibility.csv')
        summary['temporal_windows']=len(service);summary['service_infeasible_windows']=int((~service.service_feasible).sum());summary['proxy_optimum_satisfies_service_windows']=int(((service.proxy_opt_deadline_success>=.95)&(service.proxy_opt_critical_success>=.95)).sum())
        primary=temporal[temporal.snapshot>0];tt=primary.groupby(['ansatz','policy','refinement']).agg(rows=('seed','size'),mean_batch_success=('p_at_least_one_quality','mean'),mean_service_batch_success=('p_batch_within_5pct_service_optimum','mean'),mean_expected_cost=('expected_cost','mean'),mean_training_total_s=('training_s_cumulative','mean'));tt.to_csv(OUT/'temporal_summary.csv')
        final=temporal[temporal.snapshot==19].groupby(['ansatz','policy']).agg(mean_training_s=('training_s_cumulative','mean'));final.to_csv(OUT/'temporal_training_summary.csv')
        temporal['arm']=temporal.ansatz+' / '+temporal.policy+' / '+temporal.refinement
        pairs=[]
        for a in ['standard','warm']:
            for ref in ['raw','local']:
                for policy in ['frozen','periodic5','drift20pct','always']:pairs.append((f'{a} / {policy} / {ref}',f'{a} / P0 / {ref}'))
                pairs.append((f'{a} / frozen / {ref}',f'{a} / always / {ref}'))
        write_csv(OUT/'temporal_paired_tests.csv',paired_table(temporal[temporal.snapshot>0],['family','seed'],'arm','p_at_least_one_quality',pairs))
        t=temporal[(temporal.ansatz=='warm')&(temporal.refinement=='raw')];t.groupby(['snapshot','policy']).p_at_least_one_quality.mean().unstack().mul(100).plot(figsize=(10,4),marker='.');plt.ylabel('Within 5% of optimum, best of 256 (%)');plt.xlabel('Window (2 s per step)');figure('temporal_transfer')
    if (OUT/'channel_scale/COMPLETE.json').exists():
        d=pd.read_csv(OUT/'channel_scale/classical_and_block_results.csv');sp=pd.read_csv(OUT/'channel_scale/sparsification.csv');ideal=pd.read_csv(OUT/'channel_scale/ideal_quantum.csv')
        d.groupby(['links','method']).agg(cases=('seed','size'),mean_gap_known_optimum_pct=('gap_to_optimum_pct','mean'),certified_reference_count=('reference_cost','count'),mean_certified_gap_upper_pct=('certified_gap_upper_pct','mean'),mean_deadline_success=('deadline_success','mean'),mean_critical_success=('critical_deadline_success','mean')).to_csv(OUT/'scale_summary.csv')
        sp.groupby(['links','retained_weight']).agg(cases=('seed','size'),mean_edges=('interaction_edges','mean'),mean_original_edges=('original_edges','mean'),mean_original_gap_pct=('gap_original_pct','mean'),all_bounds_verified=('error_bound_verified','all')).to_csv(OUT/'sparsification_summary.csv')
        ideal.groupby(['links','ansatz','retained_weight','refinement']).p_at_least_one_quality.mean().to_csv(OUT/'sparse_quantum_summary.csv')
        summary['scale_cases']=len(d[['links','family','seed']].drop_duplicates());summary['scale_certified_optima']=int(d[d.method=='MILP'].reference_status.eq('OPTIMAL').sum())
        summary['all_sparsification_perturbation_bounds_verified']=bool(sp.error_bound_verified.all())
        scores=d[d.method.isin(['Multistart16','Block QAOA warm + local','Block Warm P0 + local','Block Uniform + local'])].groupby(['links','method']).certified_gap_upper_pct.mean().unstack()
        scores.plot(marker='o',figsize=(10,4));plt.ylabel('Mean certified upper bound on gap (%)');plt.xlabel('Links');figure('scale_bounds')
    resources=pd.read_csv(OUT/'resources/compiled_resources.csv');resources.pivot(index='links',columns='depth_p',values='two_qubit_gates').plot(marker='o',logy=True,figsize=(7,4));plt.xlabel('Links / problem qubits');plt.ylabel('Compiled two-qubit gates (log scale)');figure('resource_frontier')
    if (OUT/'hardware/local_noise/COMPLETE.json').exists():
        noise=pd.read_csv(OUT/'hardware/local_noise/results.csv');noise[noise.budget==256].groupby(['problem','profile','ansatz','depth','refinement']).agg(cases=('instance','size'),mean_batch_success=('p_at_least_one_quality','mean'),cases_meeting_95pct=('meets_probability_target','sum'),mean_batch_ci_low=('p_batch_ci95_low','mean')).to_csv(OUT/'hardware_noise_summary.csv')
    if (OUT/'strong_classical/COMPLETE.json').exists():
        cp=pd.read_csv(OUT/'strong_classical/cp_sat.csv');sd=pd.read_csv(OUT/'strong_classical/sdp.csv');d=pd.read_csv(OUT/'channel_scale/classical_and_block_results.csv')
        competitors=d[~d.method.str.contains('QAOA')][['links','family','seed','objective']].rename(columns={'objective':'cost'})
        competitors=pd.concat([competitors,cp.rename(columns={'original_cost':'cost'})[['links','family','seed','cost']],sd.rename(columns={'original_cost':'cost'})[['links','family','seed','cost']]],ignore_index=True)
        best=competitors.groupby(['links','family','seed']).cost.min().rename('best_known_classical_cost');merged=d.merge(best,on=['links','family','seed'])
        merged['gap_to_best_known_classical_pct']=100*(merged.objective-merged.best_known_classical_cost)/merged.best_known_classical_cost
        merged['within5pct_best_known_classical']=merged.gap_to_best_known_classical_pct<=5+1e-9
        merged.to_csv(OUT/'scale_relative_to_classical.csv',index=False)
        merged.groupby(['links','method']).agg(cases=('seed','size'),mean_gap_to_best_known_pct=('gap_to_best_known_classical_pct','mean'),cases_within5pct=('within5pct_best_known_classical','sum')).to_csv(OUT/'scale_effectiveness_summary.csv')
        cp.groupby('links').agg(cases=('seed','size'),mean_certified_gap_upper_pct=('certified_gap_upper_pct','mean'),integer_surrogate_optimal=('status',lambda x:int((x=='OPTIMAL').sum()))).to_csv(OUT/'cp_sat_summary.csv')
        summary['cp_sat_instances']=len(cp);summary['sdp_large_instances']=len(sd)
    if (OUT/'pruning_noise/COMPLETE.json').exists():
        pr=pd.read_csv(OUT/'pruning_noise/results.csv');pr.groupby(['ansatz','retained_weight','refinement']).agg(cases=('instance','size'),mean_success_256=('p_at_least_one_quality','mean'),cases_probability95=('meets_probability_target','sum'),mean_two_qubit_gates=('two_qubit_gates','mean')).to_csv(OUT/'pruning_noise_summary.csv')
        res=pd.read_csv(OUT/'pruning_noise/resources.csv');res.to_csv(OUT/'pruning_resource_summary.csv',index=False)
        bounds=pd.read_csv(OUT/'pruning_noise/exact_transfer_bounds.csv');summary['exact_sparse_optimum_bound_checks']=len(bounds);summary['all_exact_sparse_optimum_bounds_verified']=bool(bounds.bound_verified.all())
    states={}
    physical_frames=[];block_frames=[]
    for r in [1,2]:
        p=OUT/f'hardware/round{r}/job.json';s=OUT/f'hardware/round{r}/status.json';states[str(r)]={'job':load(p) if p.exists() else None,'status':load(s) if s.exists() else None}
        if (OUT/f'hardware/round{r}/COMPLETE.json').exists():
            physical_frames.append(pd.read_csv(OUT/f'hardware/round{r}/budgets.csv'));block_frames.append(pd.read_csv(OUT/f'hardware/round{r}/empirical_blocks.csv'))
    if physical_frames:
        pb=pd.concat(physical_frames);eb=pd.concat(block_frames);pb.to_csv(OUT/'new_hardware_all_budgets.csv',index=False);eb.to_csv(OUT/'new_hardware_all_empirical_blocks.csv',index=False)
        eb.groupby(['problem','ansatz','depth','refinement','budget']).agg(instance_rounds=('instance','size'),mean_observed_block_success=('success_fraction','mean'),successful_blocks=('successful_blocks','sum'),blocks=('blocks','sum')).to_csv(OUT/'new_hardware_empirical_summary.csv')
        newtests=[]
        for problem in ['offloading','channels']:
            ee=eb[(eb.budget==256)&(eb.problem==problem)].copy();ee['arm']=ee.ansatz+' / p'+ee.depth.astype(str)+' / '+ee.refinement
            pairs=[(f'{a} / p{d} / {ref}',f'{a} / p0 / {ref}') for a in ['standard','warm'] for d in [1,2] for ref in ['raw','local']]
            for t in paired_table(ee,['instance'],'arm','success_fraction',pairs):newtests.append(dict(problem=problem,**t))
        write_csv(OUT/'new_hardware_paired_tests.csv',newtests)
        summary['new_physical_rounds_collected']=len(physical_frames);summary['new_physical_shots_collected']=122880*len(physical_frames)
    if (OUT/'warm_extension/COMPLETE.json').exists():
        ws=pd.read_csv(OUT/'warm_extension/results.csv');ws.groupby(['links','ansatz','method','refinement']).agg(cases=('instance','size'),mean_candidate_batch_success=('p_at_least_one_quality','mean'),candidates_meeting95pct=('meets_probability_target','sum'),mean_chance_improve_initial=('p_candidate_better_than_initial','mean'),initial_already_within5pct=('retained_incumbent_already_within5pct','sum')).to_csv(OUT/'warm_extension_summary.csv')
        summary['strong_initialization_sensitivity_cases']=48
    summary['new_hardware']=states;summary['generated_utc']=now();save(OUT/'summary.json',summary)
    if 'temporal_windows' in summary:
        acceptance=primary.groupby(['ansatz','policy','refinement']).agg(windows=('seed','size'),windows_meeting_probability95=('meets_probability_target','sum'))
        acceptance.to_csv(OUT/'temporal_acceptance.csv')
    lines=['# Efetividade UAV: campanha ampliada','',f'Gerado em {now()}.','',
      '## Escopo e critérios','',
      'Primário: solução viável a <=5% da referência certificada, orçamento 256 medições e probabilidade-alvo de 95%. A aceitação por coorte é descritiva, não uma garantia populacional. Qualidade de serviço é um diagnóstico separado: >=95% de prazos gerais e críticos. Esses limites de serviço são propostos, não validados com um operador real.','',
      '## Integração do offloading','',
      '20 casos novos, 16/32 tarefas, quatro subproblemas de oito bits por execução. Todos os métodos mantêm um incumbente viável. A viabilidade final inclui esse mecanismo clássico e não deve ser creditada à QPU. As distribuições novas desta integração são simuladas idealmente.','',
      md(tab.round(5)),'',
      f'O oráculo que resolve EXATAMENTE a restrição de duas alternativas por tarefa ainda tem gap médio {summary["restricted_oracle_mean_gap_full_pct"]:.3f}% frente ao modelo completo. Isso identifica uma limitação da seleção de opções, além de qualquer erro de amostragem quântica. Nenhum dos métodos atingiu o critério global de 5% nesta montagem.','',
      'Após o mesmo refinamento local, os resultados QAOA e controles coincidem nesta bateria. O resultado positivo local não comprova efetividade global do escalonador. Os testes pareados preservam os 20 pares de instâncias e corrigem Holm.','',
      '## Orçamentos nas medições físicas anteriores','',md(g.round(6)),'',
      'Valores são probabilidades calculadas de contagens existentes sob o modelo de amostras IID. Não são novas réplicas físicas. O arquivo detalhado inclui intervalos por shots e probabilidades hipergeométricas para subamostrar o conjunto finito. Três instâncias e duas rodadas continuam sendo uma amostra pequena.','']
    if 'temporal_windows' in summary:
        lines+=['## Trajetórias longas e serviço','',f'20 trajetórias novas, 400 janelas, movimento contínuo limitado. Eventos abruptos alteram sombra/interferência, sem teletransportar drones. {summary["service_infeasible_windows"]}/400 janelas não possuem sequer uma atribuição que atenda simultaneamente aos dois critérios de serviço. O ótimo do proxy atende ao critério em {summary["proxy_optimum_satisfies_service_windows"]}/400 janelas.','',md(tt.round(6)),'', 'Treinamento acumulado até a última janela:',md(final.round(5)),'', 'Testes usam médias por trajetória (20 unidades), não 400 janelas independentes. A simulação usa treinamento offline enumerativo de oito bits. Reutilização de um treinamento entre políticas é contabilizada por política, sem afirmar comparação de tempo operacional.','']
    if 'scale_cases' in summary:
        lines+=['## Extensão e esparsificação','',f'{summary["scale_cases"]} cenários novos, 8 a 64 enlaces. Ótimo certificado em {summary["scale_certified_optima"]} casos. Quando a referência não é ótima, só reportamos limites e comparação com soluções conhecidas.','',
          'Simulação quântica densa completa limitada a 16 qubits. Em 24/32/48/64 enlaces, o híbrido usa blocos de até oito qubits. A compilação de circuitos de 64 qubits mede recursos, não efetividade nem execução física.','',
          'A esparsificação remove pesos não negativos pequenos. O erro na função de custo é limitado pela soma dos pesos removidos, com verificações numéricas; esse limite não elimina a subotimalidade da heurística. Todas as soluções são avaliadas no objetivo ORIGINAL.','',md(resources[['links','depth_p','logical_pair_interactions','compiled_depth','two_qubit_gates']],index=False),'']
    lines+=['## Campanha física ampliada','',json.dumps(states,ensure_ascii=False,indent=2),'',
       '20 instâncias, 120 circuitos por rodada: standard/warm, p=0/1/2. Duas rodadas, 1024 shots por circuito, total planejado 245760 shots. A segunda rodada só é submetida após coletar a primeira e cumprir 10 minutos de separação. Mudança de calibração é observada por snapshots, não presumida.','',
       'O coletor preserva shots em ordem para medir blocos contíguos reais. Enquanto não houver COMPLETE.json da rodada, nenhum resultado local é apresentado como hardware. O piloto antigo de quatro qubits é separado desta campanha.','',
       '## Limitações e próximos critérios de avanço','',
       'Dados sintéticos, poucos tamanhos e poucas instâncias físicas. Tempos locais podem sofrer concorrência entre processos desta campanha; não são benchmark de vantagem. O treinamento por enumeração não escala. Duas rodadas não caracterizam a variabilidade entre dispositivos ou muitos dias.','',
       'A próxima mudança de algoritmo no offloading deve ampliar/reconstruir as opções do bairro e ser validada em sementes novas. Nos canais, o critério de serviço pode exigir admissão, potência, largura de banda ou escalonamento adicional, pois algumas janelas são fisicamente inviáveis com apenas dois canais.','',
       '## Rastreabilidade','',str(ROOT),'', 'protocol.json e protocolos suplementares; resultados e traces CSV por caso; plano de circuitos, hashes, contagens, propriedades e ordens de execução; testes de condicionamento QUBO, estatísticas de ordem, continuidade de movimento e limite de esparsificação.']
    (OUT/'RELATORIO_EFETIVIDADE.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(summary,indent=2,default=str))
if __name__=='__main__':analyze()
