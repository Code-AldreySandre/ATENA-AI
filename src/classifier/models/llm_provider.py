from enum import Enum 
from src.classifier.models.llm_interface import LLMInterface

class AvailableModels(Enum):
    """
    Registro de modelos disponíveis no projeto.
    Formato da Tupla: (nome_do_provedor, nome_do_modelo_na_api)
    """

    # --Open AI ---
    GPT_40 = ("openai", "gpt-40")
    GPT_4_TURBO = ("openai", "gpt-4-turbo")
    GPT_3_5_TURBO = ("openai", "gpt-3.5-turbo")

    # --- DeepSeek (Excelente Custo-Benefício) ---
    DEEPSEEK_V3 = ("deepseek", "deepseek-chat")
    DEEPSEEK_CODER = ("deepseek", "deepseek-coder")

    # --Meta Llama 3 (Via Groq)
    LLAMA_3_70B = ("groq", "llama3-70b-8192")
    LLAMA_3_8B = ("groq", "llama3-8b-8192")

    # ---Google Gemini---
    GEMINI_1_5_FLASH = ("google", "gemini-1.5-flash")
    GEMINI_1_5_PRO = ("google", "gemini-1.5-pro")

class LLMProvider:
    """
    Fctory estática que entrega instâncias  de LLMs configuradas
    """

    @staticmethod
    def get_model(
        model_enum: AvailableModels,
        temperature: float = 0.0, # determinístico pra classificação
        max_tokens: int = 2000
    ):
        #Desempacotando a tupla do Enum
        # Se vier LLAMA_3_70B, provider vira "groq" e model_name vira "llama3-70b-8192"
        provider_type, model_name = model_enum.value

        print(f"Inicializando o modelo: {model_name} via {provider_type}...")

        # Chamando interface para conexão
        interface = LLMInterface(
            provider=provider_type,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )

        # Devolve o objeto pronto para uso
        return interface.get_llm()
    
    @staticmethod
    def get_benchmark_set():
        """
        Retorna um dicionário com os principais modelos para rodar comparações em lote.
        Útil quando você quiser testar qual modelo acerta mais questões.
        """
        return {
            "GPT-4o": LLMProvider.get_model(AvailableModels.GPT_40),
            "Llama-3-70B": LLMProvider.get_model(AvailableModels.LLAMA_3_70B),
            "DeepSeek-V3": LLMProvider.get_model(AvailableModels.DEEPSEEK_V3)
        }