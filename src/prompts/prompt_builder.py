import base64
import logging
import mimetypes
from pathlib import Path
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)

def encode_image(image_path: str) -> tuple[str, str]:
    """
    Lê uma imagem do disco, detecta seu tipo MIME e converte para Base64.
    Retorna uma tupla: (base64_string, mime_type)
    """
    try:
        path = Path(image_path)
        mime_type, _ = mimetypes.guess_type(path)
        if not mime_type:
            mime_type = "image/jpeg" 
            
        with open(path, "rb") as image_file:
            encoded_str = base64.b64encode(image_file.read()).decode('utf-8')
            return encoded_str, mime_type
    except Exception as e:
        logger.error(f"Erro ao codificar imagem {image_path}: {e}")
        return "", ""

def get_solver_prompt() -> ChatPromptTemplate:
    """
    Retorna o Template do Prompt com regras estritas de JSON para resolução das questões (Zero-Shot CoT). 
    """
    
    system_instruction = """
    Você é um candidato prestando o exame POSCOMP (Exame Nacional para Ingresso na Pós-Graduação em Computação).
    
    SUA TAREFA:
    1. Analisar cuidadosamente o enunciado, as alternativas (A, B, C, D, E) e quaisquer imagens fornecidas (diagramas, códigos, grafos, tabelas).
    2. Resolver o problema detalhando o seu raciocínio lógico passo a passo.
    3. Identificar e retornar a alternativa correta.
    
    REGRAS DE SAÍDA:
    - O seu retorno deve ser um objeto JSON válido.
    - NÃO inclua blocos de código markdown (como ```json) na resposta, apenas o texto do JSON puro.
    - NÃO adicione nenhum texto antes ou depois do JSON.
    - O JSON deve conter exatamente duas chaves, nesta ordem: "reasoning" (sua explicação lógica detalhada) e "answer" (a letra da alternativa correta).
    - A chave "answer" deve conter apenas uma letra maiúscula correspondente à alternativa correta: "A", "B", "C", "D" ou "E". 
    
    EXEMPLO DE FORMATO DE SAÍDA:
    {{
        "reasoning": "Substitua este texto pelo seu raciocínio passo a passo resolvendo o problema matemático ou algorítmico...",
        "answer": "C"
    }}
    """
    return ChatPromptTemplate.from_messages([
        ("system", system_instruction),
        ("placeholder", "{messages}") 
    ])

def build_user_message(question_text: str, images_paths: List[str]) -> HumanMessage:
    """
    Constrói a mensagem do usuário suportando Texto + Múltiplas Imagens (Multimodal).
    Compatível com OpenAI, Gemini, Sabiá e DeepSeek Vision.
    """
    content_payload = []
    content_payload.append({
        "type": "text",
        "text": question_text
    })
    
    if images_paths:
        for img_path in images_paths:
            base64_img, mime_type = encode_image(img_path)
            if base64_img:
                content_payload.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_img}"
                    }
                })
                logger.debug(f"Imagem anexada ao prompt ({mime_type}): {Path(img_path).name}")

    return HumanMessage(content=content_payload)