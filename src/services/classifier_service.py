import logging
import os
from typing import List, Dict, Any, Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableSerializable

from src.models.llm_provider import LLMProvider, AvailableModels
from src.prompts.prompt_builder import get_classifier_prompt, build_user_message

logger = logging.getLogger(__name__)

class ClassifierService:
    """
    Serviço de Orquestração de Classificação.
    Ajustado para o esquema de dados do POSCOMP e correção de caminhos de imagem.
    """

    # Defina aqui onde suas imagens estão salvas. 
    # Geralmente em projetos DVC: data/raw/images ou data/images
    BASE_IMG_DIR = "data/raw/images" 

    def __init__(self, model_enum: AvailableModels = AvailableModels.LLAMA_4_SCOUT_17B, temperature: float = 0.1):
        self.model_name = model_enum.value[1] 
        logger.info(f"Inicializando ClassifierService com modelo: {self.model_name}")

        self.llm = LLMProvider.get_model(model_enum, temperature=temperature)
        self.prompt_template = get_classifier_prompt()
        self.parser = JsonOutputParser()
        self.chain: RunnableSerializable = self.prompt_template | self.llm | self.parser

    def _format_question_text(self, question: dict) -> str:
        """
        Formata o enunciado e as alternativas para o prompt.
        """
        enunciado = question.get("enunciado", "")
        opcoes_raw = question.get("alternativas", {})
        
        lista_opcoes = []
        if isinstance(opcoes_raw, dict):
            for letra, texto in opcoes_raw.items():
                lista_opcoes.append(f"{letra}) {texto}")
        elif isinstance(opcoes_raw, list):
             lista_opcoes = [str(opt) for opt in opcoes_raw]
        
        texto_opcoes = "\n".join(lista_opcoes)

        return f"Enunciado: {enunciado}\n\nAlternativas:\n{texto_opcoes}"

    def classify_question(self, question: dict) -> dict:
        """
        Classifica uma única questão.
        """
        q_num = question.get("numero", "N/A")
        
        logger.debug(f"Processando questão {q_num}...")
        
        try:
            # 1. Formata texto
            text_input = self._format_question_text(question)
            
            # 2. Resolve caminhos das imagens (Correção do FileNotFoundError)
            raw_img_names = question.get("images", [])
            img_paths = []
            
            for img_name in raw_img_names:
                # Junta o diretório base com o nome do arquivo
                full_path = os.path.join(self.BASE_IMG_DIR, img_name)
                img_paths.append(full_path)

            # 3. Constrói mensagem
            user_message = build_user_message(
                question_text=text_input,
                images_paths=img_paths
            )

            # 4. Invoca a LLM
            response_dict = self.chain.invoke({
                "messages": [user_message]
            })
            
            # 5. Normaliza e Salva
            response_normalized = {k.lower(): v for k, v in response_dict.items()}

            question["predicted_area"] = response_normalized.get("area", "NAO_IDENTIFICADO")
            question["reasoning"] = response_normalized.get("reasoning", "Sem justificativa.")
            
            logger.info(f"Q{q_num}: {question['predicted_area']}")
            
        except Exception as e:
            error_msg = f"Erro ao classificar questão {q_num}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            
            question["predicted_area"] = "ERRO_PROCESSAMENTO"
            question["reasoning"] = error_msg
            
        return question

    def classify_batch(self, questions: List[dict]) -> List[dict]:
        total = len(questions)
        logger.info(f"--- Iniciando classificação em lote de {total} questões ---")
        
        processed_questions = []
        success_count = 0

        for i, q in enumerate(questions, 1):
            if i % 5 == 0:
                logger.info(f"Progresso: {i}/{total} questões...")

            q_processed = self.classify_question(q)
            processed_questions.append(q_processed)
            
            # Verificação segura com .get()
            if q_processed.get("predicted_area") != "ERRO_PROCESSAMENTO":
                success_count += 1

        logger.info(f"--- Lote finalizado ---")
        if total > 0:
            logger.info(f"Taxa de Sucesso Técnico: {success_count}/{total} ({success_count/total:.1%})")
        
        return processed_questions