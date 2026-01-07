import argparse
import logging
import time
import mlflow
import dagshub
from pathlib import Path

# Nossos módulos refatorados
from src.utils.paths import OUTPUTS_DIR, QUESTIONS_DIR
from src.loader.json_loader import POSCOMPLoader
from src.services.classifier_service import ClassifierService
from src.models.llm_provider import AvailableModels
from src.utils.response_writer import save_json

# Configuração básica de log para o console
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def run_experiment(year: int, model_key: str):
    """
    Executa o pipeline para um ano específico e registra tudo no MLflow.
    """
    
    # 1. Configura DagsHub + MLflow (Conexão Automática)
    # Substitua 'seu_usuario' e 'seu_repo' pelos seus dados reais do DagsHub
    # dagshub.init(repo_owner='seu_usuario', repo_name='poscomp-classifier', mlflow=True)
    
    # Se já tiver as variáveis de ambiente MLFLOW_TRACKING_URI configuradas, o init acima é opcional.
    mlflow.set_experiment("Classificacao_POSCOMP")

    with mlflow.start_run(run_name=f"Run_{year}_{model_key}"):
        
        # --- LOG DE PARÂMETROS (O que configuramos) ---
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
                logger.error("Nenhuma questão carregada. Abortando.")
                return

            mlflow.log_param("num_questions_input", len(questions))

            # Classificação 
            model_enum = getattr(AvailableModels, model_key)
            service = ClassifierService(model_enum=model_enum)
            
            processed_questions = service.classify_batch(questions)

            output_filename = f"{model_key}_answers.json"
            output_path = OUTPUTS_DIR / str(year) / output_filename
            
            save_json(processed_questions, output_path)
            
            # --- LOG DE MÉTRICAS E ARTEFATOS (O que resultou) ---
            duration = time.time() - start_time
            
           
            success_count = sum(1 for q in processed_questions if q.predicted_area != "ERRO_PROCESSAMENTO")
            
            mlflow.log_metric("execution_time_seconds", duration)
            mlflow.log_metric("success_count", success_count)
            mlflow.log_metric("success_rate", success_count / len(questions))

            # Salva o arquivo JSON gerado lá no painel do MLflow também 
            mlflow.log_artifact(str(output_path), artifact_path="predictions")
            
            logger.info(f"Experimento finalizado com sucesso em {duration:.2f}s")

        except Exception as e:
            logger.error(f"Falha no pipeline: {e}")
            mlflow.log_param("status", "FAILED")
            mlflow.log_text(str(e), "error_log.txt")
            raise e

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de Classificação POSCOMP")
    parser.add_argument("--year", type=int, required=True, help="Ano da prova (ex: 2016)")
    parser.add_argument("--model", type=str, default="LLAMA_3_70B", 
                        choices=[m.name for m in AvailableModels], 
                        help="Modelo a ser utilizado")

    args = parser.parse_args()
    
    run_experiment(args.year, args.model)