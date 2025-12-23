from typing import List
from langchain_core.output_parsers import JsonOutputParser
from src.classifier.models.question import Question
from src.classifier.models.llm_provider import LLMProvider, AvailableModels
from src.classifier.prompts.prompt_buildering import get_classifier_prompt

class ClassifierService:
    """
    Serviço responsável por orquestrar a classificação das questões.
    Atua como o 'Diretor', conectando o Roteiro (Prompt), o Ator (LLM) e os Dados (Question).
    """

    def __init__(self, model_enum: AvailableModels = AvailableModels.LLAMA_3_70B):
        """
        Inicializa o serviço configurando a 'Chain' (Corrente) de processamento.
        
        Args:
            model_enum: Qual modelo usar (padrão: Llama 3 via Groq por ser rápido/grátis).
        """
        # 1. Obtém o LLM configurado (Temperatura 0 para ser mais consistente/sério)
        self.llm = LLMProvider.get_model(model_enum, temperature=0.0)
        
        # 2. Carrega o template de Prompt (Instruções para o LLM)
        self.prompt_template = get_classifier_prompt()
        
        # 3. Configura o Parser (Obriga o LangChain a devolver um Dicionário Python, não string)
        self.parser = JsonOutputParser()
        
        # 4. Cria a Chain usando a sintaxe moderna do LangChain (LCEL)
        # Fluxo: Entra Dados -> Prompt -> LLM -> Parser -> Sai Dicionário
        self.chain = self.prompt_template | self.llm | self.parser

    def classify_question(self, question: Question) -> Question:
        """
        Processa uma única questão.
        Atualiza os campos 'predicted_area' e 'reasoning' do objeto original.
        """
        print(f"Classificando Questão {question.number}...", end=" ")
        
        try:
            # Prepara o texto formatado (Enunciado + Alternativas)
            input_text = question.get_formatted_text(include_options=True)
            
            # Invoca o LLM passando a variável esperada no prompt ({question_text})
            response_dict = self.chain.invoke({
                "question_text": input_text
            })
            
            # Atualiza o objeto Pydantic com a resposta do LLM
            # Usa .get() para evitar erro se o LLM alucinar e não mandar a chave
            question.predicted_area = response_dict.get("area", "NAO_IDENTIFICADO")
            question.reasoning = response_dict.get("reasoning", "Sem justificativa.")
            
            print(question.predicted_area)
            
        except Exception as e:
            print(f"Erro: {e}")
            question.predicted_area = "ERRO_PROCESSAMENTO"
            question.reasoning = str(e)
            
        return question

    def classify_batch(self, questions: List[Question]) -> List[Question]:
        """
        Processa uma lista de questões sequencialmente.
        """
        total = len(questions)
        processed_questions = []
        
        print(f"\nIniciando classificação de {total} questões com {self.llm.model_name}...\n")
        
        for i, q in enumerate(questions):
            # Processa a questão atual
            q_processed = self.classify_question(q)
            processed_questions.append(q_processed)
            
        print(f"\nProcessamento concluído: {len(processed_questions)}/{total} finalizadas.")
        return processed_questions