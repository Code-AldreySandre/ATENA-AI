import os
from typing import Optional, Literal
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

class LLMInterface:
    """
    Interface unificada para APIs de LLMs Pagas/Serverless.
    Suporta OpenAI, DeepSeek, Groq e Google.
    """

    def __init__(
            self,
            provider: Literal["openai", "deepseek", "groq", "google"],
            model_name: str,
            temperature: float = 0.5,
            max_tokens: int = 1000,
            api_key: Optional[str] = None    
    ):
        self.provider = provider
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self._llm = None

    def _get_openai(self) -> ChatOpenAI:
        """Conector para o GPT-4o / GPT-3.5"""
        api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY não encontrada.")
    
        return ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature, 
            max_tokens=self.max_tokens,
            api_key=api_key
        )
    
    def _get_deepseek(self) -> ChatOpenAI:
        """
        Conector para DeepSeek-V3 ou DeepSeek-Coder.
        """
        api_key = self.api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY não encontrada.")

        return ChatOpenAI(
            model=self.model_name,
            # A URL base termina em /v1. O modelo é passado no argumento 'model' acima.
            openai_api_base="https://api.deepseek.com/v1", 
            openai_api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
     
    def _get_groq(self) -> ChatGroq:
        """
        Conector para rodar Llama 3 com velocidade extrema via Groq.
        """
        api_key = self.api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY não encontrada.")

        return ChatGroq(
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            api_key=api_key
        )

    def _get_google(self) -> ChatGoogleGenerativeAI:
        """
        Conector para Google Gemini.
        """
        api_key = self.api_key or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY não encontrada.")
            
        return ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens, # Google usa nome diferente para tokens
            google_api_key=api_key,
            max_retries=2
        )

    def get_llm(self):
        """Retorna a instância do LangChain pronta para uso."""
        if self._llm:
            return self._llm

        print(f"Conectando ao provedor: {self.provider.upper()} -> {self.model_name}")

        if self.provider == "openai":
            self._llm = self._get_openai()
        elif self.provider == "deepseek":
            self._llm = self._get_deepseek()
        elif self.provider == "groq": # Corrigido para "groq"
            self._llm = self._get_groq()
        elif self.provider == "google":
            self._llm = self._get_google()
        else:
            raise ValueError(f"Provedor '{self.provider}' não suportado.")

        return self._llm