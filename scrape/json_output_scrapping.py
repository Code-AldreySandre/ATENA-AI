import json
import re
import argparse
import pandas as pd
import logging

# Configuração simples de log
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def parse_gabarito_txt(gabarito_path):
    """
    Lê o arquivo de texto do gabarito (formato CSV-like extraído do PDF).
    Ex esperado: "1","A","Algebra Linear"
    Retorna: DataFrame com [Questão, Gabarito, Area]
    """
    data = []
    # Regex para capturar: "Numero", "Letra", "Texto da Area"
    regex = re.compile(r'"?(\d+)"?\s*,\s*"?([A-Z\*])"?\s*,\s*"?([^"\n]+)"?')

    try:
        with open(gabarito_path, 'r', encoding='utf-8') as f:
            for line in f:
                match = regex.search(line)
                if match:
                    data.append({
                        "numero": int(match.group(1)),
                        "gabarito_oficial": match.group(2),
                        "area_componente": match.group(3).strip()
                    })
    except FileNotFoundError:
        logger.error(f"Erro: Arquivo de gabarito não encontrado em {gabarito_path}")
        return pd.DataFrame()

    return pd.DataFrame(data)

def generate_csv(model_json_path, gabarito_txt_path, output_csv_path):
    #Carrega as Previsões do Modelo (JSON)
    try:
        with open(model_json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        # Converte JSON para DataFrame simplificado
        df_model = pd.DataFrame(json_data)
        
        # Ajuste 'predicted_answer' conforme a chave real que seu modelo gera
        cols_to_keep = {'numero': 'numero', 'predicted_answer': 'modelo_resposta'} 
        
        # Se o modelo salvou o enunciado, podemos tirar pra não poluir o CSV, 
        # ou manter se você quiser ler. Vou manter só o essencial.
        df_model = df_model.rename(columns=cols_to_keep)[['numero', 'modelo_resposta']]
        
    except Exception as e:
        logger.error(f"Erro ao ler JSON do modelo: {e}")
        return

    #  Carrega o Gabarito Oficial (TXT)
    df_gabarito = parse_gabarito_txt(gabarito_txt_path)
    
    if df_gabarito.empty:
        logger.error("Falha ao processar gabarito. CSV não será gerado.")
        return

    # Faz o Merge (Cruzamento) dos dados baseados no Numero da Questão
    df_final = pd.merge(df_model, df_gabarito, on='numero', how='left')

    # Cria uma coluna de verificação rápida (True/False)
    # Isso ajuda você a filtrar erros rapidamente no Excel
    df_final['acertou'] = df_final['modelo_resposta'] == df_final['gabarito_oficial']

    # 5. Salva em CSV
    df_final.to_csv(output_csv_path, index=False, encoding='utf-8-sig', sep=';')
    
    logger.info(f"Arquivo CSV gerado com sucesso: {output_csv_path}")
    logger.info(f"Total de questões processadas: {len(df_final)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera CSV comparativo para um ano específico.")
    
    
    parser.add_argument("--year", required=True, help="Ano da prova (ex: 2016)")
    parser.add_argument("--model", default="GPT_4O_MINI", help="Nome do modelo usado (padrão: GPT_4O_MINI)")
    
    args = parser.parse_args()
    
    # O script monta os caminhos automaticamente
   
    model_json_path = f"data/outputs/{args.year}/{args.model}_answers.json"

    #Caminho onde está o gabarito 
    gabarito_txt_path = f"data/raw/gabarito_{args.year}.pdf"
    
    # Caminho onde salvar o csv
    output_csv_path = f"data/analysis/comparativo_{args.year}_{args.model}.csv"
    
    print(f"Processando ano {args.year} com modelo {args.model}...")
    generate_csv(model_json_path, gabarito_txt_path, output_csv_path)