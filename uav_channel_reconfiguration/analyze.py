"""Paired analysis, physical interpretation, plots, and previous-IBM audit."""
from pathlib import Path
import json
import statistics
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import *


def paired_statistics(differences,seed=1):
    d=np.asarray(differences,dtype=float).copy();d[np.abs(d)<1e-10]=0.;n=len(d)
    nonzero=d[np.abs(d)>1e-10]
    p=1. if not len(nonzero) else float(stats.wilcoxon(d,zero_method='wilcox',method='auto').pvalue)
    ranks=stats.rankdata(abs(nonzero)) if len(nonzero) else np.array([])
    effect=float(np.sum(ranks*np.sign(nonzero))/ranks.sum()) if len(nonzero) else 0.
    boot=np.random.default_rng(seed).choice(d,(2000,n),replace=True).mean(axis=1)
    normality=float(stats.shapiro(d).pvalue) if n>=3 and np.ptp(d)>1e-10 else None
    paired_t=(float(stats.ttest_1samp(d,0).pvalue) if np.std(d)>1e-10 else (0. if abs(d.mean())>1e-10 else 1.))
    return {'n':n,'mean_difference':float(d.mean()),'ci95_low':float(np.quantile(boot,.025)),
            'ci95_high':float(np.quantile(boot,.975)),'wilcoxon_p_raw':p,
            'paired_t_p':paired_t,'shapiro_p':normality,'rank_biserial':effect}


def holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]['wilcoxon_p_raw']);last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,rows[i]['wilcoxon_p_raw']*(len(rows)-rank)))
        rows[i]['wilcoxon_p_holm']=last


def old_campaign(out):
    old=ROOT.parent/'complexity_study/results/extended'
    if not (old/'hardware_all_results.csv').exists():return
    df=pd.read_csv(old/'hardware_all_results.csv')
    subset=df[(df.qubits==8)&(df.depth==3)]
    table=subset.groupby(['kind','profile'])[['p_optimal','full_schedule_feasible_probability']].mean()
    lines=['# Analise da campanha IBM anterior: concluida','',
        'Os quatro jobs terminaram em 08/11/2026. Foram conferidos 84 circuitos,',
        '172032 shots e 56 segundos de uso QPU. Os metadados confirmam os perfis',
        'DD/twirling enviados. As duas rodadas ficaram separadas por 16,70 minutos.','',
        '| Modelo de 8 qubits, p=3 | Perfil | Sucesso por shot | Viabilidade |',
        '|---|---|---:|---:|']
    for (kind,profile),r in table.iterrows():
        lines.append(f'| {kind} | {profile} | {100*r.p_optimal:.3f}% | {100*r.full_schedule_feasible_probability:.3f}% |')
    lines+=['','Amostra pequena: duas rodadas e tres instancias acopladas. O pacote DD+',
        'twirling nao melhorou consistentemente os resultados. Nos modelos acoplados',
        'p=3, o sucesso medio caiu de cerca de 3,076% para 2,238%; isso e uma observacao',
        'descritiva, nao uma prova causal nem uma generalizacao sobre essas tecnicas.',
        'A viabilidade dos acoplados ficou perto de 63,46% no perfil basico: uma parte',
        'relevante das medicoes ainda viola capacidade. Profundidade maior trouxe pouco',
        'ganho nos acoplados, ao contrario do grande ganho nos pares independentes.',
        'Os mesmos subproblemas foram resolvidos exatamente por HiGHS/CP-SAT em',
        '2,5-6,8 ms. Nao ha evidencia de vantagem computacional quantica.','',
        'Consequencia para o novo estudo: dois canais por enlace eliminam violacoes',
        'de exclusividade por construcao. Ainda podem existir falhas de SINR/prazo;',
        'elas sao medidas como QoS, nao confundidas com atribuicao binaria invalida.','',
        f'Relatorio e fontes completas anteriores: {old.as_posix()}/RELATORIO_FINAL.md',
        f'Pacote de fontes revisadas: {old.as_posix()}/manuscript_updated.zip','']
    (out/'ANALISE_IBM_ANTERIOR.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    out=ROOT/'results/main';figures=out/'figures';figures.mkdir(exist_ok=True)
    classical=pd.read_csv(out/'classical_results.csv');q=pd.read_csv(out/'quantum_ideal.csv')
    sdp=pd.read_csv(out/'sdp_results.csv');validation=pd.read_csv(out/'exact_validation.csv')
    noise=pd.concat([pd.read_csv(out/folder/'results.csv') for folder in ['noise','noise_controls']],ignore_index=True)
    write_csv(out/'all_noise_results.csv',noise.to_dict('records'))
    classical_stats=[]
    for (family,n,snapshot),g in classical.groupby(['family','links','snapshot']):
        if snapshot==0:continue
        base=g[g.method=='Reuse previous'].set_index('seed')
        for method in ['Update previous + local','Multistart local','SA']:
            chosen=g[g.method==method].set_index('seed')
            dif=(chosen.objective-base.objective)/base.optimum*100
            classical_stats.append({'family':family,'links':int(n),'snapshot':int(snapshot),
                'method':method,'comparison':'versus reuse previous, paired objective difference / exact optimum (%)',
                **paired_statistics(dif)})
    holm(classical_stats);write_csv(out/'classical_statistics.csv',classical_stats)
    quantum_stats=[]
    for (n,snapshot,ansatz,depth),g in q[q['mode']=='frozen_transfer'].groupby(['links','snapshot','ansatz','depth']):
        control=q[(q.links==n)&(q.snapshot==snapshot)&(q.ansatz==ansatz)&(q['mode']=='sampling_control')]
        paired=g.merge(control,on=['family','links','seed','snapshot','ansatz'],suffixes=('_q','_control'),validate='one_to_one')
        for metric in ['expected_cost','expected_refined_cost']:
            d=(paired[metric+'_q']-paired[metric+'_control'])/paired.optimum_q*100
            quantum_stats.append({'links':int(n),'snapshot':int(snapshot),'ansatz':ansatz,'depth':int(depth),
                'metric':metric,'comparison':'versus matched p=0 sampler; difference / exact optimum (%)',
                **paired_statistics(d)})
    # One correction family for all 72 quantum tests; no significance selection.
    holm(quantum_stats);write_csv(out/'quantum_ablation_statistics.csv',quantum_stats)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for i,(family,ax) in enumerate(zip(FAMILIES,axes.flat)):
        seed=8000000+i*100000+800;record=load(out/'scenarios'/f'{family}_8_{seed}.json')
        data=record['data'];m=ChannelModel.deserialize(record['models'][1])
        e=all_energies(m);channels=bits_table(8)[int(e.argmin())]
        tx=np.array(data['transmitter_snapshots'][1]);rx=np.array(data['receiver_xyz'])
        for j in range(8):
            color='#1565c0' if channels[j]==0 else '#d55e00'
            ax.plot([tx[j,0],rx[j,0]],[tx[j,1],rx[j,1]],color=color,alpha=.7,lw=1)
            ax.scatter(*tx[j,:2],marker='^',s=70 if data['priority'][j]>1 else 35,color=color)
            ax.scatter(*rx[j,:2],marker='s',s=25,color=color)
        ax.set_title('ring (dataset ID: crossing)' if family=='crossing' else family)
        ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.15)
    fig.savefig(figures/'physical_scenarios.png',bbox_inches='tight');fig.savefig(figures/'physical_scenarios.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ansatz,color in [('standard','#1565c0'),('warm','#d55e00')]:
        for control,ls in [(False,'-'),(True,'--')]:
            g=q[(q.ansatz==ansatz)&((q['mode']=='sampling_control') if control else ((q.depth==3)&q['mode'].isin(['trained_initial','frozen_transfer'])))]
            means=g.groupby('snapshot')[['normalized_gap','p_optimal_refined']].mean()
            label=ansatz+(' p=0 control' if control else ' QAOA p=3')
            axes[0].plot(means.index,means.normalized_gap,'o'+ls,label=label,color=color)
            axes[1].plot(means.index,100*means.p_optimal_refined,'o'+ls,label=label,color=color)
    for ax in axes:
        ax.set_xticks([0,1,2],['initial','smooth','abrupt']);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean normalized expected-cost gap');axes[1].set_ylabel('Optimal probability after same refinement (%)')
    axes[0].legend(fontsize=8)
    fig.savefig(figures/'temporal_transfer.png',bbox_inches='tight');fig.savefig(figures/'temporal_transfer.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    executed=noise[(noise.status=='EXECUTED')&(noise.links==6)]
    for ax,ansatz in zip(axes,['standard','warm']):
        for profile,g in executed[executed.ansatz==ansatz].groupby('profile'):
            mean=g.groupby('depth').p_optimal.mean()
            ax.plot(mean.index,100*mean,'o-',label=profile)
        ax.set_title(f'6 links, {ansatz}');ax.set_xlabel('QAOA depth (0 = sampling control)')
        ax.set_ylabel('Optimal-sample probability (%)');ax.set_xticks([0,1,2,3]);ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(figures/'noise_sensitivity.png',bbox_inches='tight');fig.savefig(figures/'noise_sensitivity.svg',bbox_inches='tight');plt.close(fig)
    summary=load(out/'COMPLETE.json')
    pilot=ROOT/'results/ibm_pilot4'
    hardware_note='Estudo local concluido. Os novos circuitos foram preparados, mas nao enviados a IBM.'
    if (pilot/'job.json').exists():
        job_info=load(pilot/'job.json')
        hardware_note=('Estudo local concluido. Piloto IBM '+job_info['job_id']+' submetido; '+
                       ('resultados fisicos coletados em results/ibm_pilot4.' if (pilot/'hardware_results.csv').exists() else 'aguardando resultado fisico.'))
    lines=['# Reconfiguracao de canais UAV: modelo e resultados','',
        '**'+hardware_note+'**','',
        '## Modelo fisico e objetivo','',
        'Um enlace ativo por drone/receptor e previamente escalonado. Cada enlace escolhe',
        'um de dois canais ortogonais com propagacao, ruido e largura de banda iguais.',
        'A cada janela sao fixados posicoes, potencias e receptores. Priorizacao critica',
        'e custo de trocar o canal entram no objetivo. As potencias interferentes somam',
        'no receptor. O objetivo e a soma ponderada dos inversos das SINRs mais custo',
        'de troca; sua expansao em pares e exata sob essas hipoteses. Nao e a soma',
        'das vazoes nem a taxa de sucesso de prazo. Essas metricas sao avaliadas separadamente.','',
        'Um bit por enlace escolhe canal A/B. Toda saida binaria e uma atribuicao legal;',
        'isso nao garante SINR ou prazo. Nao ha slack ou penalidade one-hot. O modelo',
        'e uma extensao de Max-Cut ponderado com campos de reconfiguracao. O problema',
        'da janela e representado por inteiro; o escalonamento dos enlaces, destinos e',
        'trajetorias continua classico e fixado fora desta etapa.','',
        'Geometrias sinteticas: spread, clustered, corridor e ring (ID interno crossing).',
        'O ultimo caso tem receptores em anel, nao trajetorias de voo cruzadas. Nao sao traces',
        'reais ou um canal calibrado em campo. 2,4 GHz, 10 MHz, altura 60-100 m,',
        'potencias 18-23 dBm, expoente de perda 2,2, sombra fixa de 2 dB, noise figure',
        '7 dB. O movimento suave dura 2 s; a mudanca abrupta desloca posicoes com',
        'desvio de 65 m, como stress discreto sem validacao cinematica continua.',
        'Deadlines de 60 ms para criticos e 150 ms para outros.','',
        f'Foram {summary["trajectories"]} trajetorias, {summary["snapshots"]} configuracoes, 6/8/12 enlaces,',
        'quatro geometrias e 50 sementes por geometria/tamanho. Os tres primeiros',
        'offsets, fixados sem consultar desempenho, formam a bateria quantica.','',
        f'Enumeração e MILP concordaram em **{len(validation)}/{len(validation)}** verificacoes independentes.','',
        'Na figura: triangulos sao drones, quadrados sao receptores, azul/laranja',
        'representam os dois canais; triangulos maiores indicam transmissao critica.',
        'As linhas mostram o enlace desejado. Todas as interferencias cruzadas',
        'continuam no modelo, mesmo sem serem desenhadas.','',
        f'![Cenarios](<{(figures/"physical_scenarios.png").as_posix()}>)','',
        '## Baselines classicos','',
        '| Metodo | Casos | Gap medio ao otimo (%) | Otimo encontrado |',
        '|---|---:|---:|---:|']
    for name,g in classical.groupby('method'):
        lines.append(f'| {name} | {len(g)} | {g.gap_pct.mean():.4f} | {sum(abs(g.gap_pct)<1e-6)}/{len(g)} |')
    lines+=[f'| SDP + hyperplane rounding (subconjunto) | {len(sdp)} | {sdp.gap_pct.mean():.4f} | {sum(abs(sdp.gap_pct)<1e-6)}/{len(sdp)} |','',
        'O SDP usa uma ancora de canal; a segunda ancora antipodal e eliminada',
        'analiticamente para evitar uma face singular. Os 108 casos foram reavaliados',
        'com essa formulacao equivalente, e os resultados iniciais foram preservados.',
        'Os candidatos arredondados sao validos; o valor numerico do SDP nao e tratado',
        'como limite certificado. Nao ha arredondamento dos pesos no MILP.','',
        'Metricas fisicas medias (mesmos 1800 casos):','',
        '| Metodo | Vazao total (Mbit/s) | Prazos atendidos | Prazos criticos atendidos | Latencia media (ms) |',
        '|---|---:|---:|---:|---:|']
    for name in ['Reuse previous','Update previous + local','Multistart local','SA','Exact enumeration']:
        g=classical[classical.method==name]
        lines.append(f'| {name} | {g.sum_rate_mbps.mean():.3f} | {100*g.deadline_success.mean():.2f}% | '
                     f'{100*g.critical_deadline_success.mean():.2f}% | {g.mean_latency_ms.mean():.3f} |')
    lines+=['','O otimo do objetivo de interferencia ainda pode perder prazos. Minimizar',
        'inverso de SINR nao equivale a minimizar diretamente latencia ou garantir QoS.','',
        '## Transferencia temporal e ablaçao','',
        'Treina-se somente no instante inicial. Angulos sao congelados nos dois',
        'instantes seguintes; os pesos fisicos e as camadas de custo sao atualizados.',
        'A inicializacao warm usa uma politica classica comum de canais anteriores,',
        'nao o otimo calculado por enumeracao. O controle warm p=0 usa a mesma',
        'distribuicao inicial sem evolucao QAOA; o controle standard p=0 e uniforme.',
        'O refinamento classico deterministico e identico para todos.','',
        '| Movimento | Ansatz p=3 | Sucesso bruto QAOA | Controle p=0 | Apos refinamento QAOA | Apos refinamento controle |',
        '|---|---|---:|---:|---:|---:|']
    for snapshot in [1,2]:
        for ansatz in ['standard','warm']:
            g=q[(q.snapshot==snapshot)&(q.ansatz==ansatz)&(q.depth==3)&(q['mode']=='frozen_transfer')]
            ctrl=q[(q.snapshot==snapshot)&(q.ansatz==ansatz)&(q['mode']=='sampling_control')]
            lines.append(f'| {"smooth" if snapshot==1 else "abrupt"} | {ansatz} | {100*g.p_optimal.mean():.3f}% | '
                         f'{100*ctrl.p_optimal.mean():.3f}% | {100*g.p_optimal_refined.mean():.3f}% | {100*ctrl.p_optimal_refined.mean():.3f}% |')
    lines+=['','Ha transferencia util no desempenho bruto, especialmente contra uniforme.',
        '**O ganho independente nao se mantem consistentemente apos o mesmo refinamento',
        'classico.** O controle warm ja incorpora uma politica classica forte. A escolha',
        'de estatistica primaria muda a interpretacao: melhor que uniforme nao e melhor',
        'que busca local ou SDP. O estudo nao estabelece vantagem quantica.','',
        f'![Transferencia](<{(figures/"temporal_transfer.png").as_posix()}>)','',
        'Os testes classicos sao pareados por semente (50 casos por grupo); os quanticos',
        'usam 12 trajetorias por grupo (quatro geometrias x tres sementes). Wilcoxon,',
        'bootstrap de 2000 reamostragens, rank-biserial, teste t e Shapiro sao registrados.',
        'Holm corrige os 72 testes classicos e, separadamente, os 72 testes quanticos.',
        'O pequeno numero de trajetorias quanticas limita generalizacao. Os instantes',
        'sao analisados separadamente, sem tratar snapshots da mesma trajetoria como',
        'novas amostras independentes. Os arquivos estatisticos incluem todos os testes.','',
        f'Na familia de 72 testes, houve {sum(r["metric"]=="expected_cost" and r["mean_difference"]<0 and r["wilcoxon_p_holm"]<.05 for r in quantum_stats)}/36 comparacoes brutas favoraveis',
        'ao QAOA com significancia apos Holm. Apos refinamento identico, houve',
        f'{sum(r["metric"]=="expected_refined_cost" and r["mean_difference"]<0 and r["wilcoxon_p_holm"]<.05 for r in quantum_stats)}/36 favoraveis e '
        f'{sum(r["metric"]=="expected_refined_cost" and r["mean_difference"]>0 and r["wilcoxon_p_holm"]<.05 for r in quantum_stats)}/36 desfavoraveis ao QAOA.',
        'Esse contraste limita a interpretacao de utilidade independente.','',
        '## Simulacao com ruido','',
        '48 circuitos QAOA e 16 controles p=0 foram simulados com 2048 shots por perfil.',
        'Perfis: ideal, depolarizacao/readout baixo e alto, FakeFez e FakeJakarta.',
        'Foram 288 execucoes e 32 linhas explicitamente puladas: FakeJakarta possui',
        'sete qubits e nao comporta os casos de oito. As simulacoes usam matriz',
        'densidade e um subtarget fisico nativo de qubits 0..n-1, com roteamento. A',
        'calibracao fake nao e a calibracao atual do hardware, nem inclui todos os erros.',
        'Os perfis parametrizados e ideal usam a topologia FakeFez. Comparar chips',
        'tambem muda topologia e compilacao, nao apenas intensidade do ruido.','',
        f'![Ruido](<{(figures/"noise_sensitivity.png").as_posix()}>)','',
        'A qualidade apos refinamento pode subir quando o ruido diversifica amostras.',
        'Isso precisa ser comparado ao mesmo controle classico, e nao interpretado',
        'automaticamente como beneficio quantico ou da decoerencia.','',
        '## Circuitos pequenos prontos para IBM','',
        '1. `results/ibm_ready`: seis circuitos de seis qubits, ambas inicializacoes,',
        '   p=1/2/3, primeira geometria spread na janela suave. Selecao fixada antes',
        '   de observar ruido. A compilacao densa pode exigir muitas portas.',
        '2. `results/ibm_pilot4`: piloto adicional de quatro qubits em p=1, standard',
        '   e warm, escolhido por tamanho de recurso e fora das conclusoes estatisticas.',
        '   Primeiro spread de quatro enlaces, semente fixa; nao foi procurado um',
        '   caso com bom resultado. Validado idealmente e com os tres perfis de ruido.',
        '   QPY/QASM e contagens locais estao disponiveis. Dois circuitos x 2048 shots.',
        'A submissao recompila no subtarget atual do backend. A chave continua sendo',
        'lida do arquivo externo. Estado atual do piloto: '+hardware_note,'',
        '## Proximos testes justificados pelos dados','',
        'Validar o piloto pequeno em hardware; testar transferencia em trajetorias',
        'mais longas; avaliar se variantes de mixer/treinamento preservam ganhos apos',
        'o refinamento classico comum; estudar esparsificacao com erro fisico controlado',
        'para reduzir portas; calibrar propagacao com traces/medicoes. Nao aumentar',
        'qubits ou afirmar novidade de Max-Cut wireless sem comparar literatura existente.','',
        'O treinamento ideal usa custos enumerados, portanto nao e um procedimento',
        'escalavel para muitos qubits. Os tempos de treinamento/evaluacoes e simulacao',
        'sao registrados, mas nao ha comparacao quantica completa de ponta a ponta.',
        'A melhor amostra em 256 draws e secundaria: em tamanhos pequenos, esse',
        'orcamento pode saturar sucesso mesmo com amostragem classica.','',
        'Referencias: [QAOA para alocacao com interferencia](https://arxiv.org/abs/2602.07483),',
        '[QAOA warm-start](https://arxiv.org/abs/2112.11354),',
        '[Aer e snapshots fake](https://quantum.cloud.ibm.com/docs/en/guides/local-testing-mode).','']
    (out/'RELATORIO.md').write_text('\n'.join(lines),encoding='utf-8')
    old_campaign(out)
    save(out/'analysis_provenance.json',{'classical_tests':len(classical_stats),'quantum_tests':len(quantum_stats),
        'noise_executed':int(sum(noise.status=='EXECUTED')),'noise_skipped':int(sum(noise.status!='EXECUTED')),
        'current_source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},
        'SDP_revision':'See sdp_numerical_revision.json; no QAOA circuit/angle selection changed.'})
    print(out/'RELATORIO.md')


if __name__=='__main__':main()
