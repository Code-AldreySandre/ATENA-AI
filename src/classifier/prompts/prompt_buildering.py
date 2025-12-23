from langchain_core.prompts import ChatPromptTemplate

# Instrução do sistema
SYSTEM_INSTRUCTION = """
Você é um especialista acadêmico em Ciência da Computação e atua como classificador oficial de questões do exame POSCOMP (Exame Nacional de Pós-Graduação em Computação).

Sua tarefa é analisar o enunciado técnico de uma questão e classificá-la em EXATAMENTE UMA das 3 grandes áreas abaixo:

1. MATEMATICA (Inclui: Cálculo, Álgebra Linear, Lógica Matemática, Probabilidade e Estatística, Matemática Discreta, Análise Combinatória)
2. FUNDAMENTOS_COMPUTACAO (Inclui: Algoritmos e Estrutura de Dados, Teoria da Computação, Teoria dos Grafos, Linguagens Formais e Autômatos, Compiladores, Organização de Arquivos)
3. TECNOLOGIA_COMPUTACAO (Inclui: Banco de Dados, Redes de Computadores, Engenharia de Software, Sistemas Operacionais, Arquitetura de Computadores, Sistemas Distribuídos, Computação Gráfica, Inteligência Artificial)

REGRAS DE SAÍDA OBRIGATÓRIAS:
- Sua resposta deve ser APENAS um objeto JSON válido.
- Não use blocos de código markdown (como ```json). Retorne o texto cru do JSON.
- O JSON deve conter estritamente duas chaves:
  - "area": O nome da área em maiúsculo (ex: "MATEMATICA").
  - "reasoning": Uma explicação curta e técnica (máximo 15 palavras) justificando a escolha.
"""

# Template do usuário
# no {question_text} é onde o Python vai injetar o texto da questão
USER_TEMPLATE = """
Classifique a seguinte questão:

---
{question_text}
---

Responda apenas com o JSON.
"""

def get_classifier_prompt() -> ChatPromptTemplate:
    """
    Constroi e retorna o objeto de prompt pronto para o Langchain.
    Combina a instrução do sistema com a entrada do usuário.
    """
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_INSTRUCTION),
        ("user", USER_TEMPLATE)
    ])