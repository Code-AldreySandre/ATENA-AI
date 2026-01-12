import sys
import argparse
import logging
import time
import mlflow
import dagshub
from pathlib import Path

# --- CORREÇÃO CRÍTICA ---
# O ajuste do path deve vir ANTES de importar qualquer módulo 'src'
sys.path.append(str(Path(__file__).parent.parent))

# Agora sim podemos importar do src sem erro
from src.utils.paths import OUTPUTS_DIR, QUESTIONS_DIR
from src.loader.json_loader import POSCOMPLoader
from src.services.classifier_service import ClassifierService
from src.models.llm_provider import AvailableModels
from src.utils.response_writer import save_json

# Configuração básica de log
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def run_experiment(year: int, model_key: str):
    """
    Executa o pipeline para um ano específico e registra tudo no MLflow.
    """
    
    # Inicializa DagsHub + MLflow (Garante que vai pra nuvem e não pra pasta local mlruns)
    # Se já tiver feito login no terminal, ele pega o token automático.
    dagshub.init(repo_owner="Code-AldreySandre", repo_name="Poscomp-Classifier", mlflow=True)
    
    mlflow.set_experiment("Classificacao_POSCOMP")

    with mlflow.start_run(run_name=f"Run_{year}_{model_key}"):
        
        # --- LOG DE PARÂMETROS ---
        mlflow.log_param("year", year)
        mlflow.log_param("model", model_key)
        mlflow.log_param("temperature", 0.0)
        
        logger.info(f"=== Iniciando Experimento: {year} com {model_key} ===")
        start_time = time.time()

        try:
            # Loader
            loader = POSCOMPLoader()
            questions = loader.load_year(year)
            
            if not questions:
                logger.error(f"Nenhuma questão carregada para {year}. Verifique a pasta.")
                return

            mlflow.log_param("num_questions_input", len(questions))

            # Classificação 
            model_enum = getattr(AvailableModels, model_key)
            service = ClassifierService(model_enum=model_enum)
            
            # Processamento em Batch
            processed_questions = service.classify_batch(questions)

            # Salva Resultado Local
            output_filename = f"{model_key}_answers.json"
            # Garante que a pasta do ano existe em outputs
            year_output_dir = OUTPUTS_DIR / str(year)
            if not year_output_dir.exists():
                year_output_dir.mkdir(parents=True, exist_ok=True)
                
            output_path = year_output_dir / output_filename
            
            save_json(processed_questions, output_path)
            
            # --- LOG DE MÉTRICAS E ARTEFATOS ---
            duration = time.time() - start_time
            success_count = sum(1 for q in processed_questions if q.get("predicted_area") != "ERRO_PROCESSAMENTO")
            
            mlflow.log_metric("execution_time_seconds", duration)
            mlflow.log_metric("success_count", success_count)
            mlflow.log_metric("success_rate", success_count / len(questions))

            # Upload do arquivo JSON para o DagsHub
            mlflow.log_artifact(str(output_path), artifact_path="predictions")
            
            logger.info(f"Experimento finalizado com sucesso em {duration:.2f}s")

        except Exception as e:
            logger.error(f"Falha no pipeline: {e}")
            mlflow.log_param("status", "FAILED")
            # Salva o erro num arquivo texto para debug
            with open("last_error.txt", "w") as f:
                f.write(str(e))
            mlflow.log_artifact("last_error.txt")
            raise e

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Classificação POSCOMP")
    parser.add_argument("--year", type=int, required=True, help="Ano da prova (ex: 2016)")
    parser.add_argument("--model", type=str, default="LLAMA_4_SCOUT_17B", 
                        choices=[m.name for m in AvailableModels], 
                        help="Modelo a ser utilizado")

    args = parser.parse_args()
    
    run_experiment(args.year, args.model)