import os
from pathlib import Path

def get_project_root() -> Path:
    """
    Sobe os diretórios até encontrar o arquivo 'pyproject.toml' ou a pasta '.git'.
    """

    current_path = Path(__file__).resolve()

    for parent in current_path.parents:
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent 
        
    #Fallback: não achado, pode estar 3 níveis acima deste arquivo
    return current_path.parent.parent.parent

def print_directory_tree(startpath: Union[str, Path], level=0):
    """
    Imprime a arvore de diretórios de forma visual
    """
    path = Path(startpath)
    if not path.exists():
        print(f"[Erro] Caminho não encontrado: {path}")
        return
    
    prefix = '|  ' * level + '├── '

    try: 
        
        items = sorted([x for x in path.iterdir() if not x.name.startswith('.')])
        
        for item in items:
            print(prefix + item.name)
            if item.is_dir():
                print_directory_tree(item, level + 1)
                
    except PermissionError:
        print(prefix + '[Acesso negado]')

