import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.utils.paths import QUESTIONS_DIR, IMAGES_DIR

# Configura logger local para este módulo
logger = logging.getLogger(__name__)

class POSCOMPLoader:
    """
    Responsável por carregar as provas e resolver os caminhos
    dos arquivos de imagem dinamicamente.
    """

    def load_year(self, year: int, filename: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Carrega o JSON de um ano específico e resolve os caminhos das imagens.
        
        Args:
            year (int): O ano da prova (ex: 2016).
            filename (str, optional): Nome do arquivo. Se None, tenta achar o primeiro .json na pasta.
        """
        # 1. Define o diretório base do ano
        year_json_dir = QUESTIONS_DIR / str(year)
        year_images_dir = IMAGES_DIR / str(year)

        # 2. Encontra o arquivo JSON
        if filename:
            file_path = year_json_dir / filename
        else:
            try:
                # Pega o primeiro json que encontrar na pasta do ano
                file_path = next(year_json_dir.glob("*.json"))
            except StopIteration:
                logger.error(f"Nenhum arquivo .json encontrado em {year_json_dir}")
                return []

        if not file_path.exists():
            logger.error(f"Arquivo não encontrado: {file_path}")
            return []

        logger.info(f"Carregando prova de {year}: {file_path.name}")

        # 3. Carrega e processa
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        processed_data = self._process_image_paths(data, year_images_dir)
        return processed_data

    def _process_image_paths(self, questions: List[Dict[str, Any]], base_img_path: Path) -> List[Dict[str, Any]]:
        """
        Percorre as questões e transforma o nome da imagem no caminho absoluto.
        """
        for q in questions:
            # Se tiver imagens listadas
            if q.get("images") and len(q["images"]) > 0:
                resolved_images = []
                
                for img_name in q["images"]:
                    # Assume que  está apenas "nome_arquivo.png"
                    full_path = base_img_path / img_name
                    
                    # Checagem de segurança 
                    if not full_path.exists():
                        logger.warning(f"Questão {q.get('numero')}: Imagem não encontrada no disco: {full_path}")
                    
                    # Converte para string absoluta para passar pro modelo/LLM
                    resolved_images.append(str(full_path))
                
                # Atualiza a lista no dicionário para o caminho completo
                q["images_paths"] = resolved_images # Cria campo novo pra preservar o original se quiser
                q["images"] = resolved_images # Ou sobrescreve 
        
        return questions

# Exemplo de uso rápido (se rodar o script diretamente)
if __name__ == "__main__":
    loader = POSCOMPLoader()
    # Teste assumindo que você já moveu as pastas
    # questoes_2016 = loader.load_year(2016)
    # print(f"Carregadas {len(questoes_2016)} questões.")