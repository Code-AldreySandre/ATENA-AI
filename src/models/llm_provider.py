import logging
from enum import Enum 
from typing import Dict, Any

# Ajuste do import para a nova estrutura de pastas
from src.models.llm_interface import LLMInterface
from langchain_core.language_models import BaseChatModel

# Configura logger local
logger = logging.getLogger(__name__)

class AvailableModels(Enum):
    """
    Catálogo central de modelos.
    Tupla: (provider_name, api_model_name)
    """

    # --- Open AI ---
    GPT_4O = ("openai", "gpt-4o") 
    GPT_4_TURBO = ("openai", "gpt-4-turbo")
    GPT_3_5_TURBO = ("openai", "gpt-3.5-turbo")

    # --- DeepSeek  ---
    DEEPSEEK_V3 = ("deepseek", "deepseek-chat")
    DEEPSEEK_CODER = ("deepseek", "deepseek-coder")

    # --- Meta Llama (Via Groq) ---
    LLAMA_3_2_11B_VISION = ("groq", "llama-3.2-11b-vision-preview")
    LLAMA_3_70B = ("groq", "llama-3.3-70b-versatile") 
    LLAMA_3_8B = ("groq", "llama-3.1-8b-instant")
    
    # --- Google Gemini ---
    GEMINI_1_5_FLASH = ("google", "gemini-1.5-flash")
    GEMINI_1_5_PRO = ("google", "gemini-1.5-pro")

class LLMProvider:
    """
    Factory estática que centraliza a criação dos modelos.
    Evita instanciar o cliente errado ou com parâmetros inconsistentes.
    """

    @staticmethod
    def get_model(
        model_enum: AvailableModels,
        temperature: float = 0.0, 
        max_tokens: int = 2000
    ) -> BaseChatModel:
        
        # Desempacota a tupla do Enum
        provider_type, model_name = model_enum.value

        logger.info(f"Instanciando Factory: {model_name} via {provider_type} (Temp: {temperature})")

        # Chama a interface de conexão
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
        Nota: Isso vai tentar conectar em todos. Se faltar alguma API KEY, vai dar erro.
        """
        logger.info("Carregando conjunto de Benchmark...")
        try:
            return {
                "GPT-4o": LLMProvider.get_model(AvailableModels.GPT_4O),
                "Llama-3-70B": LLMProvider.get_model(AvailableModels.LLAMA_3_70B),
                "DeepSeek-V3": LLMProvider.get_model(AvailableModels.DEEPSEEK_V3)
            }
        except Exception as e:
            logger.error(f"Erro ao carregar benchmark set (verifique suas chaves de API): {e}")
            raise e