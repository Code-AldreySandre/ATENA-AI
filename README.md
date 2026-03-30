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

## Configuração e Intalação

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

## Colaboradores

Agradecemos às seguintes pessoas que contribuíram para este projeto:

<table>
  <tr>
    <td align="center">
      <a href="https://lattes.cnpq.br/1659693816509187" title="defina o título do link">
        <img src="https://avatars.githubusercontent.com/u/73586340?v=4" width="100px;" alt="Foto do Jean Carlos no GitHub"/><br>
        <sub>
          <b>Jean Carlos</b>
        </sub>
      </a>
    </td>
    <td align="center">
      <a href="#" title="defina o título do link">
        <img src="https://avatars.githubusercontent.com/u/165036139?v=4" width="100px;" alt="Foto do Aldrey Sandre no GitHub"/><br>
        <sub>
          <b>Aldrey Sandre</b>
        </sub>
      </a>
    </td>
    <td align="center">
      <a href="https://lattes.cnpq.br/9157422386900321" title="defina o título do link">
        <img src="https://avatars.githubusercontent.com/u/7088562?v=4" width="100px;" alt="Foto do Reginaldo Santos no GitHub"/><br>
        <sub>
          <b>Reginaldo Santos</b>
        </sub>
      </a>
    </td>
  </tr>
</table>

## Contato
Para dúvidas ou colaborações, entre em contato:
- **Nome**: Aldrey Sandre
- **Email**: aldreycordeiro96@gmail.com
- **LinkedIn**: [Clique aqui!](www.linkedin.com/in/aldrey-sandre)