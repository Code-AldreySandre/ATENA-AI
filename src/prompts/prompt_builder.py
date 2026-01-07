import base64
import logging
from pathlib import Path
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage

# Configura logger
logger = logging.getLogger(__name__)

# TAXONOMIA POSCOMP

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
    Retorna o Template do Prompt. 
    by: Para multimodalidade dinâmica no LangChain, usamos uma construção
    customizada dentro do 'invoke' no service, ou um template que aceita lista de mensagens.
    
    Aqui, retornamos a INSTRUÇÃO DO SISTEMA. A mensagem do usuário (texto+imagem)
    será construída dinamicamente pelo método 'build_user_message' abaixo.
    """
    
    system_instruction = f"""
    Você é um Especialista Acadêmico responsável por classificar questões do exame POSCOMP.
    
    SUA TAREFA:
    1. Analisar o enunciado, as alternativas e quaisquer IMAGENS fornecidas (diagramas, códigos, grafos).
    2. Identificar os conceitos-chave presentes (ex: SQL, autômatos, integrais, circuitos lógicos).
    3. Classificar a questão em UMA única subárea da taxonomia oficial abaixo.
    
    --- TAXONOMIA OFICIAL ---
    {POSCOMP_TAXONOMY}
    -------------------------
    
    REGRAS DE SAÍDA:
    - Retorne APENAS um JSON válido.
    - O campo 'reasoning' deve explicar quais elementos (texto ou visuais) definiram a classificação.
    - O campo 'area' deve ser EXATAMENTE um dos sub-tópicos listados acima (ex: "Banco de Dados", "Teoria dos Grafos").
    
    EXEMPLO DE SAÍDA JSON:
    {{
        "reasoning": "A questão apresenta um diagrama entidade-relacionamento (DER) e pede a normalização de tabelas. Estes são conceitos centrais de modelagem de dados.",
        "area": "Banco de Dados"
    }}
    """
    
    return ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        # O placeholder diz que o restante das mensagens virá dinamicamente
        ("placeholder", "{messages}") 
    ])

def build_user_message(question_text: str, images_paths: List[str]) -> HumanMessage:
    """
    Constrói a mensagem do usuário suportando Texto + Múltiplas Imagens (Multimodal).
    Compatível com GPT-4o e Llama 3.2 Vision.
    """
    content_payload = []

    #  Adiciona o Texto da Questão
    content_payload.append({
        "type": "text",
        "text": question_text
    })

    #  Adiciona as Imagens (se houver)
    for img_path in images_paths:
        base64_img = encode_image(img_path)
        if base64_img:
            # Formato padrão para OpenAI / LangChain
            content_payload.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_img}"
                }
            })
            logger.debug(f"Imagem anexada ao prompt: {Path(img_path).name}")

    return HumanMessage(content=content_payload)