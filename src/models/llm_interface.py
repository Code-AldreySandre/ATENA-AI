import os
import logging
from typing import Optional, Literal, Any
from dotenv import load_dotenv

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.chat_models import ChatMaritalk
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
logger = logging.getLogger(__name__)

class LLMInterface:
    """
    Interface unificada para APIs de LLMs (Factory Pattern).
    Gerencia a conexão com OpenAI, DeepSeek, Groq, Google Gemini, Maritaca AI e Hugging Face.
    """

    def __init__(
            self,
            provider: Literal["openai", "deepseek", "groq", "google", "maritalk", "huggingface"],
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
        self._llm: Optional[BaseChatModel] = None

    def _get_openai(self) -> ChatOpenAI:
        """Conector para o GPT"""
        api_key = self.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("Tentativa de uso da OpenAI sem chave de API configurada.")
            raise ValueError("OPENAI_API_KEY não encontrada.")
    
        return ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature, 
            max_tokens=self.max_tokens,
            api_key=api_key
        )
    
    def _get_deepseek(self) -> ChatOpenAI:
        """
        Conector para DeepSeek (Compatível com OpenAI SDK).
        Ajustado com a base_url oficial para os modelos V4 / Vision.
        """
        api_key = self.api_key or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            logger.error("Tentativa de uso do DeepSeek sem chave de API configurada.")
            raise ValueError("DEEPSEEK_API_KEY não encontrada.")

        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

        return ChatOpenAI(
            model=self.model_name,
            base_url=base_url,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            max_retries=3
        )
     
    def _get_groq(self) -> ChatGroq:
        """
        Conector para rodar Llama 3 / Qwen via Groq (Alta velocidade).
        """
        api_key = self.api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            logger.error("Tentativa de uso da Groq sem chave de API configurada.")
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
            logger.error("Tentativa de uso do Google Gemini sem chave de API configurada.")
            raise ValueError("GOOGLE_API_KEY não encontrada.")
            
        return ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            google_api_key=api_key,
            max_retries=2
        )

    def _get_maritalk(self) -> ChatMaritalk:
        """
        Conector para Maritaca AI (Sabiá-4 / Sabiazinho-4).
        """
        api_key = self.api_key or os.getenv("MARITALK_API_KEY")
        if not api_key:
            logger.error("Tentativa de uso do Maritalk sem chave de API configurada.")
            raise ValueError("MARITALK_API_KEY não encontrada.")

        return ChatMaritalk(
            model=self.model_name,
            api_key=api_key,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

    def _get_huggingface(self) -> ChatHuggingFace:
        """
        Conector para rodar modelos open-weight via Hugging Face Serverless API.
        """
        api_key = self.api_key or os.getenv("HF_TOKEN")
        if not api_key:
            logger.error("Tentativa de uso do Hugging Face sem chave de API configurada.")
            raise ValueError("HF_TOKEN não encontrada.")

        llm = HuggingFaceEndpoint(
            repo_id=self.model_name,
            task="text-generation",
            max_new_tokens=self.max_tokens,
            temperature=self.temperature,
            huggingfacehub_api_token=api_key
        )
        return ChatHuggingFace(llm=llm)

    def get_llm(self) -> BaseChatModel:
        """
        Retorna a instância do LangChain pronta para uso (Singleton da instância).
        """
        if self._llm:
            return self._llm

        logger.info(f"Conectando ao provedor: {self.provider.upper()} -> Modelo: {self.model_name}")

        try:
            if self.provider == "openai":
                self._llm = self._get_openai()
            elif self.provider == "deepseek":
                self._llm = self._get_deepseek()
            elif self.provider == "groq":
                self._llm = self._get_groq()
            elif self.provider == "google":
                self._llm = self._get_google()
            elif self.provider == "maritalk":
                self._llm = self._get_maritalk()
            elif self.provider == "huggingface":
                self._llm = self._get_huggingface()
            else:
                raise ValueError(f"Provedor '{self.provider}' não suportado.")
        except Exception as e:
            logger.critical(f"Falha ao instanciar o modelo {self.model_name}: {e}")
            raise e

        return self._llm