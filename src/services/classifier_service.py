import logging
from typing import List, Dict, Any, Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableSerializable

from src.models.question import Question
from src.models.llm_provider import LLMProvider, AvailableModels
from src.prompts.prompt_builder import get_classifier_prompt, build_user_message

logger = logging.getLogger(__name__)

class ClassifierService:
    """
    Serviço de Orquestração de Classificação (O 'Diretor').
    
    Responsabilidades:
    1. Configurar o Modelo (LLM) e a Chain de processamento.
    2. Preparar os dados multimodais (Texto + Imagens em Base64).
    3. Invocar a Chain, parsear a resposta JSON e tratar erros.
    """

    def __init__(self, model_enum: AvailableModels = AvailableModels.LLAMA_3_70B, temperature: float = 0.0):
        """
        Inicializa o serviço e constrói a LCEL Chain.
        
        Args:
            model_enum: Enum do modelo escolhido (ex: GPT-4o, Llama 3).
            temperature: Criatividade do modelo (0.0 = determinístico/sério).
        """

        self.model_name = model_enum.value[1] 

        logger.info(f"Inicializando ClassifierService com modelo: {self.model_name}")

        self.llm = LLMProvider.get_model(model_enum, temperature=temperature)
        self.prompt_template = get_classifier_prompt()
        self.parser = JsonOutputParser()
        self.chain: RunnableSerializable = self.prompt_template | self.llm | self.parser

    def classify_question(self, question: Question) -> Question:
        """
        Classifica uma única questão.
        Detecta automaticamente se há imagens e monta o payload multimodal correto.
        """
        logger.debug(f"Processando questão {question.number} (Ano: {question.year})...")
        
        try:
            #Formata o texto (Enunciado + Alternativas)
            text_input = question.get_formatted_text(include_options=True)
            
            # Lê as imagens do disco, converte para Base64 e junta com o texto.
            user_message = build_user_message(
                question_text=text_input,
                images_paths=question.images_paths
            )

            # Injetamos a mensagem construída no placeholder "{messages}" do prompt
            response_dict = self.chain.invoke({
                "messages": [user_message]
            })
            
            # Normaliza chaves para minúsculo para evitar erros 
            response_normalized = {k.lower(): v for k, v in response_dict.items()}

            # Atualiza o objeto Question com os resultados
            question.predicted_area = response_normalized.get("area", "NAO_IDENTIFICADO")
            question.reasoning = response_normalized.get("reasoning", "Sem justificativa gerada.")
            
            logger.info(f"Q{question.number}: {question.predicted_area}")
            
        except Exception as e:
            # Em caso de erro, não quebra o pipeline, mas registra a falha no objeto
            error_msg = f"Erro ao classificar questão {question.number}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            
            question.predicted_area = "ERRO_PROCESSAMENTO"
            question.reasoning = error_msg
            
        return question

    def classify_batch(self, questions: List[Question]) -> List[Question]:
        """
        Processa uma lista de questões sequencialmente e gera estatísticas de log.
        """
        total = len(questions)
        logger.info(f"--- Iniciando classificação em lote de {total} questões ---")
        
        processed_questions = []
        success_count = 0

        for i, q in enumerate(questions, 1):
            # Log de progresso a cada 5 questões 
            if i % 5 == 0:
                logger.info(f"Progresso: {i}/{total} questões...")

            # Classifica a questão individual
            q_processed = self.classify_question(q)
            processed_questions.append(q_processed)
            
            # Contabiliza sucesso 
            if q_processed.predicted_area != "ERRO_PROCESSAMENTO":
                success_count += 1

        logger.info(f"--- Lote finalizado ---")
        logger.info(f"Taxa de Sucesso Técnico: {success_count}/{total} ({success_count/total:.1%})")
        
        return processed_questions