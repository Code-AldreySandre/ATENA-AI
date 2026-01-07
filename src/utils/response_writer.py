import json
import logging
from pathlib import Path
from typing import List, Union, Dict, Any

# Ajuste do import baseado na sua estrutura de pastas (src/models)
# Se estiver usando Pydantic V2, model_dump() é o correto.
try:
    from src.models.question import Question
except ImportError:
    # Fallback ou aviso se a estrutura mudar
    pass 

# Configura logger local
logger = logging.getLogger(__name__)

def save_json(data: List[Union['Question', Dict[str, Any]]], file_path: Union[str, Path]) -> None:
    """
    Salva uma lista de objetos (Question ou Dict) em um arquivo JSON.
    Cria automaticamente os diretórios pais se não existirem.
    
    Args:
        data: Lista contendo objetos Question ou dicionários.
        file_path: Caminho completo onde o arquivo será salvo.
    """
    path_obj = Path(file_path)

    # 1. Garante que a pasta de destino existe (ex: data/outputs/2016)
    try:
        path_obj.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.error(f"Falha ao criar diretório {path_obj.parent}: {e}")
        raise e

    # 2. Serialização (Converte Pydantic -> Dict)
    serialized_data = []
    
    for item in data:
        # Verifica se é uma instância da classe Question 
        if hasattr(item, "model_dump"):
            # Pydantic V2
            serialized_data.append(item.model_dump())
        elif hasattr(item, "dict"):
            # Pydantic V1
            serialized_data.append(item.dict())
        elif isinstance(item, dict):
            serialized_data.append(item)
        else:
            logger.warning(f"Item de tipo desconhecido encontrado ao salvar: {type(item)}. Tentando conversão forçada.")
            serialized_data.append(str(item))

    # 3. Escrita no disco 
    try:
        with open(path_obj, 'w', encoding='utf-8') as f:
            json.dump(serialized_data, f, ensure_ascii=False, indent=4)
        
        logger.info(f"Arquivo salvo com sucesso: {path_obj} ({len(serialized_data)} itens)")
        
    except Exception as e:
        logger.error(f"ERRO CRÍTICO ao salvar arquivo em {path_obj}: {e}")
        # Relança o erro para que o orquestrador sinalize que  falhou
        raise e