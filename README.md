# ATENA: classificador de questões POSCOMP com LLMs 

## Descrição do Projeto
Este projeto implementa um pipeline de **IA** para classificação das questões do exame POSCOMP (Exame Nacional para Ingresso na Pós-Graduação em Computação). 

O sistema utiliza **Large Language Models (LLMs)** multimodais para processar tanto texto quanto imagens (diagramas, gráficos UML, circuitos), garantindo precisão na análise.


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
git clone [https://github.com/Code-AldreySandre/ATENA-AI.git](https://github.com/Code-AldreySandre/ATENA-AI.git)
cd Poscomp-Classifier

# Instale as dependências
poetry install
```

### 3. Instanciando os modelos desejados
A partir do módulo llm_provider.py, instancie  a variável do modelo desejado, por exemplo, no main: 

```bash
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Classificação POSCOMP")
    parser.add_argument("--year", type=int, required=True,)
    parser.add_argument("--model", type=str, default="Insira o modelo desejado do llm_provider.py" , 
                        choices=[m.name for m in AvailableModels], 
                        help="Modelo a ser utilizado")

    args = parser.parse_args()
    
    run_experiment(args.year, args.model)
```

e no params.yaml:

```bash
model: "SABIAZINHO_4"

```

### 4. Instanciar as edições da prova desejadas
No 'params.yaml', insira as edições que deseja classificar da seguinte forma: 

```bash
years:
      - 2024
      - 2025
      - 2026
```

E também a temperatura desejada:

```bash
Temperature: 0.0
```
Salienta-se que as edições de 2002 a 2025 encontram-se disponíveis, tanto o arquivo bruto em si (data/raw) quanto a suas questões e imagens devidamente extraídas (data/interim)

#### 5. Variáveis de Ambiente
Certifique-se de haver o arquivo .env criado e contendo as chaves de acesso da API de determinado modelo selecionado. Por exemplo:

```bash
MARITALK_API_KEY  = abc384744647........

```
### 6. Rodando a solução:

6.1 Ative o ambiente virtual: 
```bash
meu_env/bin/activate
```

6.2 Reproduza o experimento a partir das instações dadas em params.yaml:
```bahs
dvc repro
```

Após as LLMs responderem as provas gerarão novos JSONs contendo as respostas para as dadas edições dadas. Para poder analisar as respostas foi criado  o módulo *scrape/json_scraper.py* para fazer a raspagem dos dados e construção de bases de dados (CSV). 

## `scrape/json_scraper.py`

O script `json_scraper.py` é uma ferramenta essencial para a avaliação do desempenho dos modelos de classificação do POSCOMP. Ele automatiza o processo de coleta e análise dos resultados gerados pelos LLMs, comparando suas predições com os gabaritos oficiais e consolidando os dados para análise posterior.

### Funcionalidades Principais

1.  **Processamento de Dados de Modelos**: Lê arquivos JSON contendo as predições dos LLMs para as questões do POSCOMP. Ele é flexível o suficiente para identificar o número da questão e a predição da área, mesmo que as chaves no JSON variem.
2.  **Integração com Gabaritos Oficiais**: Carrega os gabaritos oficiais das provas (arquivos CSV) e os padroniza para garantir comparações precisas. Isso inclui a normalização de nomes de colunas e a remoção de acentos para evitar inconsistências.
3.  **Cálculo de Acertos**: Compara as predições dos modelos com as respostas oficiais, determinando se cada questão foi classificada corretamente.
4.  **Categorização por Grande Área**: Classifica as questões em grandes áreas do conhecimento (e.g., Fundamentos de Matemática, Fundamentos de Computação, Tecnologia da Computação) com base no número da questão, seguindo a estrutura do POSCOMP.
5.  **Geração de Resumos Anuais**: Consolida os resultados de todos os modelos para um determinado ano em um único arquivo CSV, facilitando a análise comparativa e a visualização do desempenho.

### Como Funciona

O script `json_scraper.py` é executado a partir da linha de comando, recebendo como argumento o diretório de entrada (`--input_dir`) que contém os arquivos JSON de predição dos modelos e o gabarito oficial para um determinado ano. Ele realiza os seguintes passos:

1.  **Carregamento do Gabarito Oficial**: A função `get_labels_as_df` lê o arquivo `*_labels_official.csv` do diretório de entrada, normaliza seus dados e retorna um DataFrame com o número da questão, a área oficial e a fonte do gabarito.
2.  **Extração de Dados dos JSONs**: Para cada arquivo JSON de predição (`*_answers.json`) encontrado no diretório de entrada, a função `generate_df_from_json` extrai o número da questão e a predição da área usando a função `extract_data_from_item`. Esta função é robusta e busca por chaves comuns (`numero`, `question_number`, `predicted_area`, `area`, etc.) para garantir a compatibilidade com diferentes formatos de saída dos modelos.
3.  **Cruzamento e Análise**: Os dados extraídos dos JSONs são cruzados com o gabarito oficial. É adicionada uma coluna `acertou` que indica se a predição do modelo corresponde à área oficial, após a normalização das strings para remover acentos e duplicidades.
4.  **Consolidação e Saída**: Todos os DataFrames processados para o ano são concatenados. Uma nova coluna `grande_area` é adicionada, categorizando cada questão. O resultado final é salvo em um arquivo CSV (`RESUMO_ANUAL_YYYY.csv`) no diretório `data/analysis/YYYY`, onde `YYYY` é o ano processado.

### Uso

Para executar o `json_scraper.py`, utilize o seguinte comando:

```bash
poetry run python scrape/json_scraper.py --input_dir data/outputs/2022
```

Substitua `data/outputs/2022` pelo caminho do diretório que contém os arquivos JSON de predição e o gabarito oficial para o ano desejado.

### Exemplo de Estrutura de Entrada

```
data/outputs/2022/
├── 2022_labels_official.csv
├── modelo_A_answers.json
├── modelo_B_answers.json
└── ...
```

### Saída

O script gerará um arquivo CSV consolidado no diretório `data/analysis/YYYY`:

```
data/analysis/2022/
└── RESUMO_ANUAL_2022.csv
```

Este arquivo conterá o desempenho de todos os modelos para o ano especificado, com informações detalhadas sobre cada questão, predição do modelo, gabarito oficial, se acertou e a grande área do conhecimento.
