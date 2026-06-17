import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.utils.paths import QUESTIONS_DIR, IMAGES_DIR 


logger = logging.getLogger(__name__)

class POSCOMPLoader:
    """
    Responsável por carregar as provas e resolver os caminhos
    dos arquivos de imagem dinamicamente.
    """

    def load_year(self, year: int, filename: Optional[str] = None) -> List[Dict[str, Any]]:
        # Define o diretório base do ano
        year_json_dir = QUESTIONS_DIR / str(year)
        year_images_dir = IMAGES_DIR / str(year)

        # Encontra o arquivo JSON
        if filename:
            file_path = year_json_dir / filename
        else:
            try:
                if not year_json_dir.exists():
                        logger.error(f"Pasta do ano não encontrada: {year_json_dir}")
                        return []
                file_path = next(year_json_dir.glob("*.json"))
            except StopIteration:
                logger.error(f"Nenhum arquivo .json encontrado em {year_json_dir}")
                return []

        if not file_path.exists():
            logger.error(f"Arquivo não encontrado: {file_path}") 
            return []

        logger.info(f"Carregando prova de {year}: {file_path.name}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return self._process_image_paths(data, year_images_dir)

    def _process_image_paths(self, questions: List[Dict[str, Any]], base_img_path: Path) -> List[Dict[str, Any]]:
        for q in questions:
            imgs = q.get("images", [])
            resolved_images = []
            
            if imgs:
                for img_name in imgs:
                    full_path = base_img_path / img_name
                    resolved_images.append(str(full_path))
            
            q["images_paths"] = resolved_images
            
        return questions