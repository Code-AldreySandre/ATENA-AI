from typing import Dict, Optional, List, Any
from pydantic import BaseModel, Field, ConfigDict

class Question(BaseModel):
    """
    Representa uma questão do POSCOMP direcionada a Resolução e Self-Consistency
    
    Compatível com o JSON original (via aliases).

    """

    model_config = ConfigDict(populate_by_name=True)
    year: int = Field(..., description="Ano da prova")
    number: int = Field(..., alias="numero", description="Número da questão")
    text: str = Field(..., alias="enunciado", description="O enunciado da questão")
    options: Dict[str, str] = Field(..., alias="alternativas", description="Dicionário de opções")
    correct_answer: Optional[str] = Field(None, description="Gabarito oficial (A, B, C, D, E)")
    images_paths: List[str] = Field(default_factory=list, description="Lista de caminhos completos das imagens")

    # self-consistency
    attempts: List[Dict[str, Any]] = Field(default_factory=list,description="Lista com as 10 tentativas do modelo")
    consensus_answer: Optional[str] = Field(None, description="Moda das alternativas nas tentativas")

    # Classification by micro-areas.
    #predicted_area: Optional[str] = Field(None, description="Área predita pelo modelo ")
    #reasoning: Optional[str] = Field(None, description="Cadeia de pensamento (CoT) gerada pelo modelo")

    @property
    def has_image(self) -> bool:
        """Retorna True se houver pelo menos uma imagem associada."""
        return len(self.images_paths) > 0

    def get_formatted_text(self, include_options: bool = True) -> str:
        """
        Gera o prompt textual limpo.
        Nota: Não inclui as imagens aqui, pois elas vão num canal separado (payload multimodal).
        """
        output = f"[Questão {self.number}]\n{self.text}\n"

        if include_options:
            output += "\nAlternativas:\n"
            for key, value in self.options.items():
                output += f"{key}) {value}\n"

        return output
    
    def to_dict(self):
        """Wrapper para serialização segura."""
        return self.model_dump()

    # Método extra para debug
    def __str__(self):
        img_info = f" [Com {len(self.images_paths)} imagens]" if self.has_image else ""
        return f"<Question {self.year} - #{self.number}{img_info}>"