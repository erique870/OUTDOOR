# Projeto CloudWalk

Este projeto reúne materiais de apoio à candidatura de Erique Silva a duas vagas de estágio da CloudWalk em parceria com o IMPA Tech, com início previsto para janeiro de 2027. Seu propósito é centralizar as descrições das vagas, o currículo e os desafios técnicos recebidos, além de servir como base para análise, preparação e desenvolvimento dos desafios.

## Vagas

### Computer Vision Internship with Satellite Imagery

A vaga integra visão computacional, sensoriamento remoto, estatística e finanças. O trabalho envolve detectar construções e atividade comercial em imagens de satélite, acompanhar mudanças urbanas e avaliar se atributos geoespaciais podem contribuir para modelos de crédito. Também inclui processamento de imagens ópticas e multiespectrais, como correção, reprojeção, mosaicos e índices espectrais.

### Internship in HPC, MLOps and AI Research

A vaga combina pesquisa aplicada, desenvolvimento de ferramentas e experimentação em três frentes:

- **Explicabilidade:** avaliar métodos como SHAP, LIME e Integrated Gradients para modelos financeiros, considerando fidelidade, estabilidade e custo computacional.
- **Monitoramento:** detectar ou antecipar degradação de modelos em produção, mudanças de distribuição e concept drift, comparando métodos ao longo do tempo.
- **Computação de alto desempenho:** medir e melhorar o desempenho de treinamento, inferência e experimentos por meio de vetorização, multiprocessing, GPU e execução distribuída.

## Desafios técnicos

Os três desafios de HPC/MLOps usam dados sintéticos e podem ser executados em um computador com CPU. O desafio de visão computacional tem um enunciado próprio. Os arquivos aqui reunidos são material de preparação: ainda não contêm uma solução implementada nem resultados experimentais.

### Visão computacional

O desafio pede determinar a quantidade exata de quadras de tênis descobertas na cidade de São Paulo. A solução deve ser reproduzível e documentar código, configurações, evidências experimentais, metodologia, hipóteses e limitações para que as decisões possam ser defendidas em uma entrevista.

### HPC, MLOps e pesquisa em IA

É necessário escolher **exatamente um** dos três desafios:

1. **Explicabilidade de risco de crédito:** explicar previsões de um classificador CatBoost pré-treinado e avaliar fidelidade, estabilidade e tempo de execução.
2. **Monitoramento com resultados atrasados:** criar monitores para um modelo fixo cujos rótulos chegam 14 dias depois, simulando o que seria conhecido em cada instante e distinguindo mudança de perfil de perda de qualidade.
3. **Inferência em CPU e paralelização:** implementar inferência vetorizada e paralela com dois processos, verificar a precisão numérica e comparar latência, vazão e speedup em diferentes volumes de dados.

A orientação do desafio é priorizar o escopo essencial, manter os experimentos reproduzíveis e apresentar resultados medidos, limitações e escolhas metodológicas. O material geral estima de 4 a 6 horas por desafio, sem contar a configuração do ambiente; os pacotes individuais contêm requisitos e critérios mais específicos.

## Organização dos arquivos

A pasta `project_sources/` contém os materiais recebidos:

- `01-CV.pdf`: currículo.
- `02-Computer-Vision-Internship.txt`: descrição da vaga de visão computacional.
- `03-Internship-in-HPC-MLOps.txt`: descrição da vaga de HPC, MLOps e pesquisa em IA.
- `04-desafio-03-hpc.zip`, `05-desafio-02-monitoramento.zip` e `06-desafio-01-explicabilidade.zip`: pacotes de apoio dos três desafios de HPC/MLOps.
- `07-internship-hpc-mlops-ai-research-challenge.md`: visão geral e instruções comuns dos desafios de HPC/MLOps.
- `08-sao-paulo-tennis-courts.md`: enunciado do desafio de quadras de tênis.

## Preparação e entrega

As submissões devem incluir código e configurações, documentação técnica e evidências experimentais suficientes para reproduzir os resultados. Em uma eventual entrevista, é esperado explicar e defender metodologia, pressupostos, limitações, resultados e melhorias possíveis. Consulte os enunciados completos e as diretrizes globais indicadas neles antes de iniciar ou enviar qualquer desafio.
