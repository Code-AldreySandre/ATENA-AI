import json
import re
from pathlib import Path 
from typing import List, Union
from src.classifier.models.question import Question

class QuestionLoader:
    """"
    Responsável por carregar arquivos JSON brutos e convertê-los
    em objetos Question validados
    """

    @staticmethod
    def _extract_year_from_filename(file_path: Path) -> int:
        """"
        Tenta extrair o ano do nome do arquivo. Retorna 0 se não encontrar
        """

        match = re.search(r'(\d{4})', file_path.stem)
        if match:
            return int(match.group(1))
        return 0
    
    @staticmethod
    def _process_image_description(description_field: Union[dict, str, None]) -> str:
        """Trata o campo 'descricao_imagem' do JSON que às vezes é dict, às vezes string"""

        if not description_field:
            return ""
        
        if isinstance(description_field, str):
            return description_field
        if isinstance(description_field, dict):
            return " | ".join([f"{k}: {v}" for k, v in description_field.items()])
        
        return str(description_field)
    
    def load_from_file(self, file_path: str) -> List[Question]:
        """Lê um arquivo JSON e retorna uma lista de objetos Question"""

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
        
        # tenta descobrir o ano pelo nome do arquivo
        year_from_filename = self._extract_year_from_filename(path)

        with open(path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        questions = []
        errors = []

        print(f"Lendo arquivo: {path.name}...")

        for item in raw_data:
            try: # mapemanto  de JSON para Pydantic
                 
                 #Tratamento para descrições de imagem(anexo ao texto para o LLM ler)
                 desc_img = self._process_image_description(item.get("descricao_imagem"))
                 full_text = item.get("enunciado", "")
                 if desc_img:
                     full_text += f"\n[DESCRIÇÃO DA IMAGEM/FÓRMULA]: {desc_img}"

                 q = Question(
                     year = year_from_filename,
                     number = item.get("numero"),
                     text = full_text,
                     options=item.get("alternativas", {}),

                     #tenta pegar o caminho da imagem se a lista não for vazia
                     image_path = item.get("images")[0] if item.get("images") else None, 
                     correct_answer = None
                 )
                 questions.append(q)

            except Exception as e:
                num = item.get("numero", "Desconhecido")
                errors.append(f"Questão {num}: {str(e)}")

        # Relatório final
        if errors:
            print(f"{len(errors)} questões falharam ao carregar:")
            for err in errors[:3]:
                print(f"  - {err}")

        print(f"Sucesso: {len(questions)} questões carregadas de {year_from_filename}.")
        return questions