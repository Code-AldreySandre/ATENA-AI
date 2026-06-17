#  Classificador de Questões POSCOMP com LLMs 

## Descrição do Projeto
Este projeto implementa um pipeline de **IA** para classificação das questões do exame POSCOMP (Exame Nacional para Ingresso na Pós-Graduação em Computação). 

O sistema utiliza **Large Language Models (LLMs)** multimodais de última geração para processar tanto texto quanto imagens (diagramas, gráficos UML, circuitos), garantindo alta precisão na análise.

## Arquitetura 

## Modelos aplicados


---

## Estrutura de Diretórios
A estrutura do projeto segue a arquitetura de MLOps, garantindo a rastreabilidade e a reprodutibilidade dos dados, códigos e modelos.

```bash
Poscomp-Classifier/
├── data/
|   ├── analysis/
|   ├── interim/            # Questões e imagens das provas extraídas pelo Braziliam Extractor
|         └── images        # Imagens das questões da prova
|         └── question_json # Json das provas 
|   ├── outputs/            # respostas das LLMs (Large Language Models)
│   ├── processed           # bases geradas pelo json_scraper
│   ├── raw                 # PDFs e Gabaritos originais das provas 
|
├── notebooks               # jupyter notebooks com análises; metadados salvos em dvc
├── reports                 # imagens, gráficos e tabelas gerados das análises
├── scrape/
|    └── json_scraper.py    # gera dataset do desemepnho dos modelos
├── src/
|   ├── loader/
|       └── json_loader.py
│   ├── models/   
|       └── llm_interface.py
|       └── llm_provider.py
|       └── question.py
|   ├── prompts/ 
|       └── prompt_builder.py      
│   ├── services/   
|       └── classifier_service.py
|   ├── utils/ 
|       └── paths.py
|       └── response_writer.py
|   ├── visualization/    
|       └── PoscompEvaluator.py # Módulo de métricas e análise estatística
│   └── main.py          # Ponto de entrada
├── dvc.yaml             # Definição do Pipeline
├── params.yaml          # Configuração dos experimentos
└── pyproject.toml       # Dependências
```

## Configuração e Instalação

### 1. Pré-requisitos
* Python 3.10+
* [Poetry](https://python-poetry.org/) (Gerenciador de dependências)
* Git

### 2. Instalação
```bash
# Clone o repositório
git clone [https://github.com/Code-AldreySandre/Poscomp-Classifier.git](https://github.com/Code-AldreySandre/Poscomp-Classifier.git)
cd Poscomp-Classifier

# Instale as dependências
poetry install
```
