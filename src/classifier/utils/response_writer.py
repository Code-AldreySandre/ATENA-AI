import json
import os
from pathlib import Path
from typing import List, Union, Dict
from src.classifier.models.question import Question

def save_question_to_json(data:List[Union[Question, Dict]], file_path: Union[str, Path]):
    """
    Salva uma lista de objetos Question em um JSON.
    São criados diretórios pais se não existirem.
    """

    path_obj = Path(file_path)

    # Garante que a pasta de destino existe
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    # Converte objetos Pydantic para dicts
    serialized_data = []
    for item in data:
        if isinstance(item, Question):
            serialized_data.append(item.model_dump())
        else:
            serialized_data.append(item)

    # Salva no disco
    try:
        with open(path_obj, 'w', encoding='utf-8') as f:
            json.dump(serialized_data, f, ensure_ascii=False, indent=2)
        print(f"Resultados salvos com sucesso em: {path_obj}")
    except Exception as e:
        print(f"Erro ao salvar arquivo: {e}")
