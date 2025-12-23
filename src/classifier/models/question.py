from typing import Dict, Optional
from pydantic import BaseModel, Field

class Question(BaseModel):
    """
    Representa uma questão do POSCOMP
    Usa Pydantic para validação automática de tipos e facilitação de exportação
    """
    year: int = Field(..., description="Ano da prova")
    number: int = Field(..., description="Número da questão da prova")
    text: str = Field(..., description="O enunciado da questão")
    options: Dict[str, str] = Field(..., description="Dicionário de opções (ex: {'A': 'Texto A', 'B': 'Texto B'})")

    correct_answer: Optional[str] = Field(None, description="Gabarito oficial")
    image_path: Optional[str] = Field(None, description="Caminho relativo para a imagem")

    predicted_area: Optional[str] = Field(None, description="Área predita pelo modelo")
    reasoning: Optional[str] = Field(None, description="Justificativa dada pelo modelo")

    @property
    def has_image(self) -> bool:
        """ Propriedade auxiliar pra vistoriar se há imagem"""
        return self.image_path is not None

    def get_formatted_text(self, include_options: bool = True) -> str:
        """Cria uma string ajeitada pronta pra enviar ao Prompt do LLM."""
        output = f"[Questão {self.number}]\n{self.text}\n"

        if include_options:
            output += "\nAlternativas:\n"
            for key, value in self.options.items():
                output += f"{key}) {value}\n"

        return output
    
    def to_dict(self):
        """Converte para dicionário (útil para salvar JSON)"""
        return self.model_dump()