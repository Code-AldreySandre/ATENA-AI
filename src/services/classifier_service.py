import logging
import os
from typing import List, Dict, Any, Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableSerializable

from src.models.llm_provider import LLMProvider, AvailableModels
#from src.prompts.prompt_builder import get_classifier_prompt, build_user_message ##pra serviço de classificação multi-label
from src.prompts.prompt_builder import get_solver_prompt, build_user_message

logger = logging.getLogger(__name__)

class ClassifierService:
    """
    Serviço de Orquestração de Classificação.
    Ajustado para o esquema de dados do POSCOMP e correção de caminhos de imagem.
    """

    def __init__(self, model_enum: AvailableModels = AvailableModels.GPT_4O, temperature: float = 0.1):
        self.model_name = model_enum.value[1] 
        logger.info(f"Inicializando ClassifierService com modelo: {self.model_name}")

        self.llm = LLMProvider.get_model(model_enum, temperature=temperature)
        self.prompt_template = get_solver_prompt()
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
    

    def classify_question(self, question: dict, num_iterations: int = 10) -> dict:
        """
        Resolve uma única questão MÚLTIPLAS VEZES (Self-Consistency).
        """
        q_num = question.get("numero", "N/A")
        logger.debug(f"Processando questão {q_num} com {num_iterations} iterações...")
        
        question["attempts"] = []
        
        text_input = self._format_question_text(question)
        img_paths = question.get("images_paths", [])

        user_message = build_user_message(
            question_text=text_input,
            images_paths=img_paths
        )

        # LOOP DE AUTOCONSISTÊNCIA
        for i in range(num_iterations):
            try:
                response_dict = self.chain.invoke({
                    "messages": [user_message]
                })
                
                response_normalized = {k.lower(): v for k, v in response_dict.items()}
                
                # Armazena cada tentativa
                attempt_data = {
                    "iteration": i + 1,
                    "answer": response_normalized.get("answer", "ERRO"),
                    "reasoning": response_normalized.get("reasoning", "Sem justificativa.")
                }
                question["attempts"].append(attempt_data)
                
            except Exception as e:
                error_msg = f"Erro na iteração {i+1} da questão {q_num}: {str(e)}"
                logger.error(error_msg, exc_info=True)
                question["attempts"].append({
                    "iteration": i + 1,
                    "answer": "ERRO_PROCESSAMENTO",
                    "reasoning": error_msg
                })
        
        logger.info(f"Q{q_num} finalizada. {num_iterations} tentativas registradas.")
        return question
    # def classify_question(self, question: dict) -> dict: ## Multi-label services
    #     """
    #     Classifica uma única questão.
    #     """
    #     q_num = question.get("numero", "N/A")
        
    #     logger.debug(f"Processando questão {q_num}...")
        
    #     try:
    #         # Formata texto
    #         text_input = self._format_question_text(question)
            
    #         img_paths = question.get("images_paths", [])

    #         user_message = build_user_message(
    #             question_text=text_input,
    #             images_paths=img_paths
    #         )

    #         response_dict = self.chain.invoke({
    #             "messages": [user_message]
    #         })
            
    #         response_normalized = {k.lower(): v for k, v in response_dict.items()}

    #         question["predicted_area"] = response_normalized.get("area", "NAO_IDENTIFICADO")
    #         question["reasoning"] = response_normalized.get("reasoning", "Sem justificativa.")
            
    #         logger.info(f"Q{q_num}: {question['predicted_area']}")
            
    #     except Exception as e:
    #         error_msg = f"Erro ao classificar questão {q_num}: {str(e)}"
    #         logger.error(error_msg, exc_info=True)
            
    #         question["predicted_area"] = "ERRO_PROCESSAMENTO"
    #         question["reasoning"] = error_msg
            
    #     return question

    def classify_batch(self, questions: List[dict]) -> List[dict]:
        total = len(questions)
        logger.info(f"#### Iniciando classificação em lote de {total} questões ####")
        
        processed_questions = []
        success_count = 0

        for i, q in enumerate(questions, 1):
            if i % 5 == 0:
                logger.info(f"Progresso: {i}/{total} questões...")

            q_processed = self.classify_question(q)
            processed_questions.append(q_processed)
            
            if q_processed.get("predicted_area") != "ERRO_PROCESSAMENTO":
                success_count += 1

        logger.info(f"### Lote finalizado ###")
        if total > 0:
            logger.info(f"Taxa de Sucesso Técnico: {success_count}/{total} ({success_count/total:.1%})")
        
        return processed_questions