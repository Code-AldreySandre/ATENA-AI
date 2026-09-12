import pytest
from unittest.mock import patch
import pandas as pd
from collections import Counter

from src.models.question import Question
from src.services.classifier_service import ClassifierService
from src.models.llm_provider import AvailableModels
from scrape.json_scraper import extract_data_from_item, definir_grande_area


class TestPipelineIntegration:
    """
    Suíte de testes de integração ponta a ponta.
    Verifica se a Question, o ClassifierService e o JsonScraper conversam perfeitamente.
    """

    @patch('src.services.classifier_service.RunnableSerializable.invoke')
    def test_end_to_end_flow(self, mock_invoke):
        """
        Testa o fluxo completo:
        1. Criação da Questão
        2. Inferência com Self-Consistency (Mockada)
        3. Extração para o Scraper
        4. Cálculo das Métricas Finais
        """
        
        mock_invoke.return_value = {
            "reasoning": "Raciocínio simulado para teste de integração.",
            "answer": "C"
        }

        # ==========================================
        # 2. INSTANCIAÇÃO DA QUESTÃO (Módulo: question.py)
        # ==========================================
        q_data = {
            "year": 2025,
            "numero": 25,
            "enunciado": "Qual estrutura de dados utiliza LIFO?",
            "alternativas": {"A": "Fila", "B": "Árvore", "C": "Pilha", "D": "Grafo", "E": "Lista"}
        }
        question_obj = Question(**q_data)
        
        # Garante que o modelo de dados iniciou corretamente
        assert question_obj.number == 25

        # ==========================================
        # SERVIÇO DE CLASSIFICAÇÃO (Módulo: classifier_service.py)
        # ==========================================
        # Instanciamos o serviço (a LLM real não será chamada devido ao @patch)
        service = ClassifierService(model_enum=AvailableModels.GPT_4O_MINI, temperature=0.5)
        
        # Rodamos a classificação. Para acelerar o teste, vamos simular 5 iterações em vez de 10
        q_dict = question_obj.to_dict()
        processed_question = service.classify_question(q_dict, num_iterations=5)

        # Verifica a integração: O serviço injetou o array 'attempts' corretamente?
        assert "attempts" in processed_question
        assert len(processed_question["attempts"]) == 5
        assert processed_question["attempts"][0]["answer"] == "C"

        # ==========================================
        # EXTRAÇÃO DO SCRAPER (Módulo: json_scraper.py)
        # ==========================================
        # Simula a leitura do JSON salvo pela função do scraper
        num_extraido, respostas_extraidas = extract_data_from_item(processed_question)
        
        # Verifica se o scraper conseguiu ler a saída do serviço
        assert num_extraido == 25
        assert respostas_extraidas == ["C", "C", "C", "C", "C"]
        
        # Verifica se o mapeamento da grande área do scraper está alinhado
        grande_area = definir_grande_area(num_extraido)
        assert grande_area == "fundamentos_computacao"

        # ==========================================
        # 5. INTEGRAÇÃO MATEMÁTICA (As Métricas do Prof. Nabor)
        # ==========================================
        # Simulamos que o gabarito oficial também era "C"
        gabarito = "C"
        n_attempts = len(respostas_extraidas)
        
        # Acurácia Média
        acertos = sum(1 for r in respostas_extraidas if r == gabarito)
        mean_acc = acertos / n_attempts
        
        # Pass@N
        pass_n = 1 if gabarito in respostas_extraidas else 0
        
        # TAR@N
        tar_n = 1 if len(set(respostas_extraidas)) == 1 else 0
        
        # Cons@N
        counts = Counter(respostas_extraidas)
        consenso = counts.most_common(1)[0][0]
        cons_n = 1 if consenso == gabarito else 0

        # O modelo respondeu C todas as 5 vezes, e o gabarito é C.
        # Portanto, o pipeline integrado deve resultar em notas máximas.
        assert mean_acc == 1.0
        assert pass_n == 1
        assert tar_n == 1
        assert cons_n == 1


    @patch('src.services.classifier_service.RunnableSerializable.invoke')
    def test_integration_systematic_error(self, mock_invoke):
        """
        Testa se a integração identifica corretamente o fenômeno de 'Erro de Consenso'.
        """
        mock_invoke.return_value = {"reasoning": "Cai no distrator.", "answer": "E"}
        
        q_data = {"year": 2025, "numero": 10, "enunciado": "...", "alternativas": {}}
        question_obj = Question(**q_data)
        
        service = ClassifierService(model_enum=AvailableModels.GEMINI_3_FLASH, temperature=0.5)
        processed_question = service.classify_question(question_obj.to_dict(), num_iterations=3)
        
        _, respostas_extraidas = extract_data_from_item(processed_question)
        
    
        gabarito = "A"
        
        mean_acc = sum(1 for r in respostas_extraidas if r == gabarito) / len(respostas_extraidas)
        tar_n = 1 if len(set(respostas_extraidas)) == 1 else 0
        
        assert mean_acc == 0.0
        assert tar_n == 1      