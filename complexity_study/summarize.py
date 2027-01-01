"""Create a readable synthesis and explicit-QUBO resource counts from saved runs."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from models import ROOT,generate,matrix_model
from run_study import write_csv,save


def read(path):
    with path.open(encoding='utf-8') as f:return list(csv.DictReader(f))


def main():
    pilot=ROOT/'results/pilot';packing=ROOT/'results/packing_frontier'
    article=read(pilot/'article_flow_validation.csv')
    difficulty=read(pilot/'difficulty_details.csv')
    binary=read(pilot/'coupled_details.csv')
    quantum=read(pilot/'coupled_qaoa/ideal_results.csv')
    frontier=read(packing/'packing_details.csv')
    resources=[]
    for row in difficulty:
        if row['method']!='MILP':continue
        n=int(row['tasks']);seed=int(row['seed'])
        t,f,c,cfg=generate(n,row['family'],row['contention'],seed)
        model=matrix_model(t,f,c,cfg)
        bits=[math.ceil(math.log2(cap+1)) for cap in model.capacities]
        assignment=len(model.options);slack=sum(bits)
        interactions=sum(len(f[task.id])*(len(f[task.id])-1)//2 for task in t)
        for k in range(len(bits)):
            count=model.resource.indptr[k+1]-model.resource.indptr[k]+bits[k]
            interactions+=count*(count-1)//2
        resources.append({'tasks':n,'family':row['family'],'contention':row['contention'],
                          'seed':seed,'assignment_bits':assignment,'active_cell_slack_bits':slack,
                          'explicit_qubo_logical_bits':assignment+slack,
                          'quadratic_terms_upper_bound':int(interactions),
                          'note':'one-hot + binary slack for active cells; terms may repeat; not physical error-corrected qubits'})
    write_csv(pilot/'resource_estimates.csv',resources)
    packed_resources=[]
    for row in frontier:
        n=int(row['tasks']);cap=int(row['edge_capacity'])
        slack=4*math.ceil(math.log2(cap+1))
        packed_resources.append({'tasks':n,'seed':row['seed'],'capacity_fraction':row['capacity_fraction'],
                                 'assignment_bits':5*n,'slack_bits':slack,
                                 'direct_one_hot_logical_qubits':5*n+slack})
    write_csv(packing/'resource_estimates.csv',packed_resources)
    lines=['# Resultados: estrutura classica, dificuldade e proximos testes quanticos','',
      'Este estudo foi executado localmente. Nenhum novo job IBM foi submetido.','',
      '## 1. A bateria principal admite solucao exata de rede','',
      f'Fluxo de custo minimo e MILP concordaram nas **{len(article)} instancias**.',
      'A formulacao de rede vale para duracao e demanda unitarias, capacidades inteiras',
      'e custos aditivos; o LP foi verificado inteiro e viavel. Nao foi arredondado.',
      'Portanto, a expansao QUBO nao deve ser usada para concluir dificuldade do',
      'problema original dessa bateria. Agora existe um baseline exato adicional.','',
      '| Cenario | Custo otimo medio por fluxo | Tempo mediano fluxo (ms) |',
      '|---|---:|---:|']
    for name in dict.fromkeys(r['scenario'] for r in article):
        g=[r for r in article if r['scenario']==name]
        lines.append(f'| {name} | {statistics.mean(float(r["flow_cost"]) for r in g):.3f} | '
                     f'{1000*statistics.median(float(r["flow_runtime_s"]) for r in g):.3f} |')
    mip=[r for r in difficulty if r['method']=='MILP']
    lines+=['','## 2. A heterogeneidade pequena ainda foi facil','',
      f'Nas {len(mip)} instancias com 8/24/64 tarefas, quatro familias e tres niveis de',
      f'contencao, {sum(r["status"]=="OPTIMAL" for r in mip)} tiveram otimo certificado.',
      f'O maior tempo total do MILP foi {max(float(r["runtime_s"]) for r in mip):.4f} s.',
      'Isso descreve este piloto; nao estabelece uma garantia geral.','',
      '## 3. Demandas maiores dificultaram a certificacao','',
      'Subfamilia sintetica: um slot, quatro servidores, demandas inteiras 10-100,',
      'beneficio dependente do servidor, nuvem de capacidade ilimitada. Dois niveis',
      'de capacidade e tres sementes por tamanho. Limite MILP: cinco segundos.','',
      '| Tarefas | Otimo certificado | Limite atingido | Maior gap final (%) |',
      '|---:|---:|---:|---:|']
    for n in [32,64,128,256]:
        g=[r for r in frontier if int(r['tasks'])==n]
        lines.append(f'| {n} | {sum(r["status"]=="OPTIMAL" for r in g)}/{len(g)} | '
                     f'{sum(r["status"]=="LIMIT" for r in g)} | {100*max(float(r["gap"]) for r in g):.4f} |')
    lines+=['','Todas as instancias tiveram incumbente viavel. Os gaps sao limites',
      'certificados da distancia ao otimo, nao distancias medidas a um otimo desconhecido.',
      '**A dificuldade observada e provar otimalidade exata; nao produzir respostas',
      'com erro certificado abaixo de 1%.** Nao existe limiar universal em 32 tarefas:',
      'sementes, capacidades, solver e orcamento mudam o resultado.','',
      '## 4. QUBOs novos com acoplamentos reais','',
      f'Foram gerados {len(binary)} modelos v2 de 8/12/16/24/32/64 bits. As interacoes vem de',
      'disputas reais pelas celulas de recurso, incluindo ocupacao multi-slot.',
      'Ate 16 bits, enumeracao direta do QUBO e MILP concordaram. Todos os modelos',
      f'foram resolvidos pelo MILP; maior tempo: {max(float(r["runtime_s"]) for r in binary):.4f} s.',
      'Logo, conectividade resolveu a separabilidade do modelo antigo, mas ainda nao',
      'produziu evidencia de dificuldade classica. Sao vizinhancas de duas alternativas',
      'por tarefa, nao equivalentes ao problema completo.',
      f'Maior componente observada: {max(int(r["largest_component"]) for r in binary)} variaveis.',
      f'Em {sum(float(r["improvement_vs_baseline_pct"])>1e-8 for r in binary)}/{len(binary)} instancias,',
      'o otimo melhorou o baseline por chegada. Componentes desconectadas ainda podem',
      'ser resolvidas separadamente: tamanho nominal nao equivale a dificuldade.',
      'A versao v1 foi preservada nos arquivos com sufixo `_v1`: produzia modelos',
      'conectados, mas alguns tinham apenas o baseline viavel. A v2 inclui movimentos',
      'de liberar uma celula para cloud para permitir trocas viaveis. Essa revisao',
      'usa viabilidade e estrutura, nunca o desempenho QAOA como criterio.','',
      '## 5. QAOA ideal nos modelos novos','',
      'Todos os seis modelos de 8/12 bits foram avaliados em p=1/2/3, com tres',
      'inicios COBYLA e ate 100 avaliacoes por inicio. Nao houve selecao por sucesso.',
      'Probabilidades exatas por statevector, sem ruido ou amostragem fisica.','',
      '| Bits | p | Sucesso medio por shot | Uniforme medio | Viabilidade media | Treinamento mediano (s) |',
      '|---:|---:|---:|---:|---:|---:|']
    for n in [8,12]:
        for p in [1,2,3]:
            g=[r for r in quantum if int(r['qubits'])==n and int(r['depth'])==p]
            lines.append(f'| {n} | {p} | {100*statistics.mean(float(r["ideal_success"]) for r in g):.3f}% | '
                         f'{100*statistics.mean(float(r["uniform_success"]) for r in g):.3f}% | '
                         f'{100*statistics.mean(float(r["ideal_feasible_probability"]) for r in g):.3f}% | '
                         f'{statistics.median(float(r["local_training_s"]) for r in g):.3f} |')
    lines+=['','Melhorar a probabilidade sobre uniforme nao estabelece vantagem sobre MILP.',
      'A simulacao e o treinamento aqui dependem de enumeracao classica dos custos;',
      'nao constituem um algoritmo escalavel para os tamanhos maiores. Os tempos',
      'medidos nao tiveram isolamento de carga. `ideal_shots99` e uma estimativa',
      'de amostras independentes com angulos fixos e exclui treinamento.','',
      '## 6. O que a contagem de qubits permite estimar','',
      '`resource_estimates.csv` conta variaveis one-hot e slack para o modelo completo',
      'das 108 instancias do piloto. As contagens sao qubits logicos de decisao para',
      'uma codificacao direta; nao incluem correcao de erros. Os termos quadraticos',
      'sao um limite superior porque uma interacao pode aparecer em varias restricoes.',
      'Nao sao uma previsao de vantagem ou de quantos qubits fisicos serao necessarios.','',
      'Na familia de demandas maiores, a codificacao direta usa 5N variaveis de',
      'atribuicao (quatro edges e cloud) mais slack. As contagens por instancia estao',
      'em `results/packing_frontier/resource_estimates.csv`. Isso nao e uma codificacao',
      'minima e nao e equivalente a contar apenas N variaveis da vizinhanca binaria.','',
      'Memoria de um statevector denso complex128: 16*2^n bytes; por exemplo,',
      '24 qubits: 256 MiB; 32: 64 GiB; 40: 16 TiB. Isso e custo de uma tecnica de',
      'simulacao, nao limite para resolver classicamente o problema de otimizacao.',
      'Decomposicao, redes tensoriais e solvers de otimizacao podem explorar estrutura.','',
      '## 7. Proxima campanha recomendada','',
      '1. Medir curvas de custo e gap por tempo (0,1 / 1 / 5 / 30 / 60 s),',
      '   separando encontrar boas solucoes de certificar o otimo.',
      '2. Adicionar CP-SAT e heuristicas especializadas de multiple knapsack.',
      '3. Testar os novos modelos acoplados pequenos na IBM, com protocolo',
      '   previamente fixado e mesmas instancias/angulos/budgets das simulacoes.',
      '4. Ampliar conflitos mantendo contencao, conectividade e diversidade de',
      '   alternativas; verificar se a dificuldade persiste com baselines fortes.',
      '5. Somente depois ajustar curvas e apresentar projecoes condicionais de',
      '   cruzamento. Os dados atuais nao sustentam um numero de qubits para vantagem.','',
      '## Reproducao e dados','',
      '- `README.md`: comandos e derivacao matematica.',
      '- `results/pilot/`: validacao, dificuldade, modelos, QAOA ideal e recursos.',
      '- `results/packing_frontier/`: subfamilia de demandas maiores.',
      '- `test_models.py`: nove testes, incluindo enumeracao e reproducibilidade entre processos.','',
      'Fontes metodologicas: [atribuicao por fluxo](https://developers.google.com/optimization/flow/assignment_min_cost_flow),',
      '[benchmarking justo](https://arxiv.org/abs/2405.07624) e',
      '[limiares de amostragem QAOA](https://www.nature.com/articles/s41534-023-00718-4).','']
    (ROOT/'RESULTADOS.md').write_text('\n'.join(lines),encoding='utf-8')
    print(ROOT/'RESULTADOS.md')


if __name__=='__main__':main()
