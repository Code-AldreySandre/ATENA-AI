import base64
import logging
from pathlib import Path
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage

# Configura logger
logger = logging.getLogger(__name__)

POSCOMP_TAXONOMY = """
I. MATEMÁTICA:
- Álgebra Linear
- Análise Combinatória
- Cálculo Diferencial e Integral
- Geometria Analítica
- Lógica Matemática
- Matemática Discreta
- Probabilidade e Estatística

II. FUNDAMENTOS DA COMPUTAÇÃO:
- Análise de Algoritmos
- Algoritmos e Estrutura de Dados
- Arquitetura e Organização de Computadores
- Circuitos Digitais
- Linguagens de Programação
- Linguagens Formais, Autômatos e Computabilidade
- Organização de Arquivos e Dados
- Sistemas Operacionais
- Técnicas de Programação
- Teoria dos Grafos

III. TECNOLOGIA DA COMPUTAÇÃO:
- Banco de Dados
- Compiladores
- Computação Gráfica
- Engenharia de Software
- Inteligência Artificial
- Processamento de Imagens
- Redes de Computadores
- Sistemas Distribuídos
"""

def encode_image(image_path: str) -> str:
    """Lê uma imagem do disco e converte para Base64."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        logger.error(f"Erro ao codificar imagem {image_path}: {e}")
        return ""

def get_classifier_prompt() -> ChatPromptTemplate:
    """
    Retorna o Template do Prompt com regras estritas de JSON. 
    """
    
    system_instruction = f"""
    Você é um Especialista Acadêmico responsável por classificar questões do exame POSCOMP.
    
    SUA TAREFA:
    1. Analisar o enunciado, as alternativas e quaisquer IMAGENS fornecidas (diagramas, códigos, grafos).
    2. Identificar os conceitos-chave presentes.
    3. Classificar a questão em UMA única subárea da taxonomia oficial abaixo.
    
    --- TAXONOMIA OFICIAL ---
    {POSCOMP_TAXONOMY}
    -------------------------
    
    REGRAS DE SAÍDA EXTREMAMENTE RÍGIDAS:
    - O seu retorno DEVE SER EXCLUSIVAMENTE um objeto JSON válido.
    - NÃO inclua blocos de código markdown (como ```json) na resposta, apenas o texto do JSON puro.
    - NÃO adicione nenhum texto antes ou depois do JSON.
    - O JSON deve conter EXATAMENTE duas chaves: "reasoning" e "area".
    - A chave "area" DEVE conter o nome EXATO de UMA das subáreas listadas na taxonomia (ex: "Banco de Dados", "Lógica Matemática"). Não crie novas categorias.
    
    EXEMPLO DE SAÍDA ESPERADA:
    {{{{
        "reasoning": "A questão apresenta um diagrama entidade-relacionamento (DER) e pede a normalização de tabelas, conceito fundamental da área.",
        "area": "Banco de Dados"
    }}}}
    """
    
    return ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("placeholder", "{messages}") 
    ])

def build_user_message(question_text: str, images_paths: List[str]) -> HumanMessage:
    """
    Constrói a mensagem do usuário suportando Texto + Múltiplas Imagens (Multimodal).
    """
    content_payload = []

    # Adiciona o Texto da Questão
    content_payload.append({
        "type": "text",
        "text": question_text
    })

    # Adiciona as Imagens 
    if images_paths:
        for img_path in images_paths:
            base64_img = encode_image(img_path)
            if base64_img:
                content_payload.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_img}"
                    }
                })
                logger.debug(f"Imagem anexada ao prompt: {Path(img_path).name}")

    return HumanMessage(content=content_payload)