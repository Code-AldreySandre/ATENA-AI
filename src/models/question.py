from typing import Dict, Optional, List
from pydantic import BaseModel, Field, ConfigDict

class Question(BaseModel):
    """
    Representa uma questão do POSCOMP.
    
    Compatível com o JSON original (via aliases) e preparado 
    para o pipeline de MLOps (Listas de imagens e metadados).
    """
    
   
    model_config = ConfigDict(populate_by_name=True)

    # Dados Identificadores
    year: int = Field(..., description="Ano da prova (ex: 2016)")
    number: int = Field(..., alias="numero", description="Número da questão")
    
    # Conteúdo da Questão
    text: str = Field(..., alias="enunciado", description="O enunciado da questão")
    options: Dict[str, str] = Field(..., alias="alternativas", description="Dicionário de opções")
    
    # Gabarito 
    correct_answer: Optional[str] = Field(None, description="Gabarito oficial (A, B, C, D, E)")
    
    # Multimodalidade 
    images_paths: List[str] = Field(default_factory=list, description="Lista de caminhos completos das imagens")

    # Campos de Predição 
    predicted_area: Optional[str] = Field(None, description="Área predita pelo modelo ")
    reasoning: Optional[str] = Field(None, description="Cadeia de pensamento (CoT) gerada pelo modelo")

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

    # Método extra útil para debug
    def __str__(self):
        img_info = f" [Com {len(self.images_paths)} imagens]" if self.has_image else ""
        return f"<Question {self.year} - #{self.number}{img_info}>"