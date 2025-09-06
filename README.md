# Extrator e Classificador de Provas POSCOMP

## Descrição do Projeto
Este projeto tem como objetivo principal desenvolver um classificador automatizado para questões do Exame Nacional para Ingresso na Pós-Graduação em Computação (POSCOMP). O projeto se inicia com a criação de um extrator robusto, que é a primeira e mais crucial etapa para a criação de um conjunto de dados estruturado e de alta qualidade.

O extrator, que é o foco da fase atual de desenvolvimento, utiliza uma nova abordagem baseada em análise de layout por coordenadas para superar as limitações de métodos textuais. Ele é capaz de identificar e correlacionar corretamente elementos complexos como texto, imagens e tabelas, gerando um dataset limpo no formato JSON.

O dataset resultante servirá como a base para o treinamento do modelo de Machine Learning, que será o coração do sistema de classificação.

## Estrutura de Diretórios
A estrutura do projeto segue a arquitetura de MLOps, garantindo a rastreabilidade e a reprodutibilidade dos dados, códigos e modelos.

```bash
Classificador_Poscomp/
├── data/
│   ├── raw/                  # Contém os arquivos originais e brutos, como os PDFs das provas.
│   │   └── Provas-POSCOMP-master/
│   ├── processed/            # Dados limpos e prontos para o treinamento do modelo.
│   └── extracted_json/       # Dados intermediários extraídos pelo extrator.
│
├── src/                      # Código-fonte principal do projeto.
│   ├── classificador_poscomp/
│   │   ├── data_extraction/  # Lógica para extrair dados dos PDFs.
│   │   ├── data_processing/  # Lógica para pré-processamento dos dados.
│   │   └── models/           # **Onde o código do Classificador será alocado.**
│
├── notebooks/                # Jupyter Notebooks para experimentação e exploração de dados.
├── tests/                    # Testes automatizados.
├── models/                   # Modelos de Machine Learning treinados e versionados pelo DVC.
├── .gitignore                # Arquivos a serem ignorados pelo Git.
├── README.md                 # Documentação principal do projeto.
├── pyproject.toml            # Configuração de dependências com Poetry.
└── poetry.lock               # Versões exatas das dependências instaladas.
```

## Tecnologias e Ferramentas
- Python 3.9+: Linguagem de programação principal.

- Poetry: Gerenciador de dependências e ambientes virtuais.

- DVC (Data Version Control): Ferramenta para versionamento e gerenciamento de grandes conjuntos de dados e modelos.

- Git / GitHub: Sistema de controle de versão.

- pdfplumber: Biblioteca para extração de dados de PDFs com base em coordenadas.

- TensorFlow: Biblioteca de Machine Learning para a construção do classificador.

- Scikit-learn: Biblioteca de Machine Learning pra construção de modelos de classificação.

## Instalação e Configuração
Para configurar o ambiente de desenvolvimento, siga os passos abaixo:


1. Clone o repositório em sua máquina local:
```
 git clone https://github.com/Code-AldreySandre/Poscomp-Classifier.git
cd Classificador_Poscomp
```

2. Instale as dependências do projeto usando Poetry:
```
poetry install
```

3. Ative o ambiente virtual criado pelo Poetry:
```
poetry shell
```

4.Inicialize o DVC no projeto para começar a versionar os dados:
```
dvc init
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