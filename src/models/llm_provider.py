import logging
from enum import Enum 
from typing import Dict, Any

from src.models.llm_interface import LLMInterface
from langchain_core.language_models import BaseChatModel

logger = logging.getLogger(__name__)

class AvailableModels(Enum):
    """
    Catálogo central de modelos.
    Tupla: (provider_name, api_model_name)
    """


    GPT_4O = ("openai", "gpt-4o") 
    GPT_4O_MINI = ("openai", "gpt-4o-mini")
    GPT_5_4 = ("openai", "gpt-5.4")
    GPT_5_4_MINI = ("openai", "gpt-5.4-mini")

    LLAMA_4_SCOUT_17B = ("groq", "meta-llama/llama-4-scout-17b-16e-instruct")
    
    GEMINI_2_5_FLASH = ("google", "gemini-2.5-flash")
    GEMINI_2_5_PRO = ("google", "gemini-2.5-pro")
    GEMINI_3_FLASH = ("google", "gemini-3-flash-preview") 
    GEMINI_3_1_PRO = ("google", "gemini-3.1-pro-preview")
 
    SABIA_4 = ("maritalk", "sabia-4")
    SABIAZINHO_4 = ("maritalk", "sabiazinho-4")


class LLMProvider:
    """
    Factory estática que centraliza a criação dos modelos.
    Evita instanciar o cliente errado ou com parâmetros inconsistentes.
    """

    @staticmethod
    def get_model(
        model_enum: AvailableModels,
        temperature: float = 0.1, 
        max_tokens: int = 2000
    ) -> BaseChatModel:
        
        provider_type, model_name = model_enum.value

        logger.info(f"Instanciando Factory: {model_name} via {provider_type} (Temp: {temperature})")

        interface = LLMInterface(
            provider=provider_type,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # Devolve o objeto LangChain pronto --__(:>)__--
        return interface.get_llm()
    
    @staticmethod
    def get_benchmark_set() -> Dict[str, BaseChatModel]:
        """
        Retorna um dicionário com um 'Dream Team' de modelos para comparação.
        Incluindo o Sabiá-4 para o benchmark de LLMs brasileiras.
        """
        logger.info("Carregando conjunto de Benchmark...")
        try:
            return {
                "GPT-4o": LLMProvider.get_model(AvailableModels.GPT_4O),
                "Gemini-3-Flash": LLMProvider.get_model(AvailableModels.GEMINI_3_FLASH),
                "Sabia-4": LLMProvider.get_model(AvailableModels.SABIA_4),
                "Sabiazinho-4": LLMProvider.get_model(AvailableModels.SABIAZINHO_4)
            }
        except Exception as e:
            logger.error(f"Erro ao carregar benchmark set (verifique suas chaves de API): {e}")
            raise e