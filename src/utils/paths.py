from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
OUTPUTS_DIR = DATA_DIR / "outputs"

QUESTIONS_DIR = INTERIM_DIR / "question_json"
IMAGES_DIR = INTERIM_DIR / "images"

def make_dir(path: Path):
    """Cria o diretório se não existir."""
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)