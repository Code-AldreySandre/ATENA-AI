import json
import pandas as pd
import os
import argparse
import unicodedata
import glob

def remover_acentos(txt):
    """Remove acentos para garantir que a comparação seja justa."""
    if pd.isna(txt):
        return ""
    txt = str(txt)
    return ''.join(c for c in unicodedata.normalize('NFD', txt) if unicodedata.category(c) != 'Mn')

def definir_grande_area(numero):
    """Categoriza a questão conforme a estrutura oficial do POSCOMP."""
    try:
        n = int(numero)
        if 1 <= n <= 20:
            return "fundamentos_matematica"
        elif 21 <= n <= 50:
            return "fundamentos_computacao"
        elif 51 <= n <= 70:
            return "tecnologia_computacao"
        else:
            return "outros"
    except:
        return "nao_identificado"

def generate_csv(json_path, labels_path, output_path):
    """Gera o CSV individual comparando predição da LLM com o gabarito."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            dados_json = json.load(f)
        
        registros_llm = []
        for item in dados_json:
            registros_llm.append({
                'numero': item.get('numero'),
                'modelo_output': item.get('predicted_area', '') 
            })
        df_modelo = pd.DataFrame(registros_llm)
    except Exception as e:
        print(f"Erro ao ler JSON: {e}")
        return

    try:
        df_labels = pd.read_csv(labels_path)
        renomeios = {'numero_questao': 'numero', 'area_predita': 'area_oficial'}
        df_labels = df_labels.rename(columns=lambda c: renomeios.get(c, c))
    except Exception as e:
        print(f"Erro ao ler CSV de labels: {e}")
        return

    df_final = pd.merge(df_modelo, df_labels, on='numero', how='left')
    df_final['modelo_output'] = df_final['modelo_output'].astype(str).str.strip().str.upper()
    df_final['area_oficial'] = df_final['area_oficial'].astype(str).str.strip().str.upper()

    def checar_acerto(row):
        mod_limpo = remover_acentos(row['modelo_output'])
        ofc_limpo = remover_acentos(row['area_oficial'])
        return mod_limpo and ofc_limpo and (mod_limpo in ofc_limpo or ofc_limpo in mod_limpo)

    df_final['acertou'] = df_final.apply(checar_acerto, axis=1)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_final.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')
    print(f"Sucesso: {output_path}")

def generate_year_summary(year, analysis_dir):
    """Consolida todos os comparativos de um ano específico em um único arquivo de análise."""
    year_dir = os.path.join(analysis_dir, year)
    csv_files = glob.glob(os.path.join(year_dir, f"comparativo_{year}_*.csv"))
    
    if not csv_files:
        return

    all_models_df = []
    for file_path in csv_files:
        if "RESUMO_ANUAL" in file_path: continue
            
        model_name = os.path.basename(file_path).replace(f"comparativo_{year}_", "").replace(".csv", "")
        df = pd.read_csv(file_path, sep=';')
        df['modelo'] = model_name
        df['grande_area'] = df['numero'].apply(definir_grande_area)
        all_models_df.append(df)

    if all_models_df:
        summary_df = pd.concat(all_models_df, ignore_index=True)
        output_path = os.path.join(year_dir, f"RESUMO_ANUAL_{year}.csv")
        summary_df.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')
        print(f"--> Unificado do ano {year} gerado em: {output_path}")

def process_entire_directory(input_dir, analysis_dir):
    """Lê todos os JSONs de uma pasta de ano e gera os comparativos individuais."""
    year = os.path.basename(input_dir.rstrip(os.sep))
    labels_path = os.path.join(input_dir, f"{year}_labels.csv")
    
    if not os.path.exists(labels_path):
        print(f"Erro: Gabarito {labels_path} não encontrado.")
        return

    json_files = glob.glob(os.path.join(input_dir, "*_answers.json"))
    for json_path in json_files:
        model_name = os.path.basename(json_path).replace("_answers.json", "")
        output_path = os.path.join(analysis_dir, year, f"comparativo_{year}_{model_name}.csv")
        generate_csv(json_path, labels_path, output_path)

def generate_master_dataset(base_analysis_dir, output_file):
    """Consolida os resultados de todos os anos disponíveis no diretório de análise."""
    all_dfs = []
    csv_files = glob.glob(os.path.join(base_analysis_dir, "**", "comparativo_*.csv"), recursive=True)
    
    for file_path in csv_files:
        if "RESUMO_ANUAL" in file_path: continue
        try:
            df = pd.read_csv(file_path, sep=';')
            filename = os.path.basename(file_path).replace("comparativo_", "").replace(".csv", "")
            df['ano'], df['modelo'] = filename.split("_", 1)
            df['grande_area'] = df['numero'].apply(definir_grande_area)
            all_dfs.append(df)
        except: continue

    if all_dfs:
        pd.concat(all_dfs, ignore_index=True).to_csv(output_file, index=False, sep=';', encoding='utf-8-sig')
        print(f"Master dataset salvo em: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "master", "dir"], default="single")
    parser.add_argument("--year", help="Ano da prova")
    parser.add_argument("--model", help="Nome do modelo")
    parser.add_argument("--input_dir", help="Diretório de entrada para o modo 'dir'")
    args = parser.parse_args()
    
    analysis_dir = os.path.join("data", "analysis")

    if args.mode == "single":
        base_dir = os.path.join("data", "outputs", args.year)
        generate_csv(
            os.path.join(base_dir, f"{args.model}_answers.json"),
            os.path.join(base_dir, f"{args.year}_labels.csv"),
            os.path.join(analysis_dir, args.year, f"comparativo_{args.year}_{args.model}.csv")
        )
    elif args.mode == "dir":
        process_entire_directory(args.input_dir, analysis_dir)
        year_name = os.path.basename(args.input_dir.rstrip(os.sep))
        generate_year_summary(year_name, analysis_dir)
    elif args.mode == "master":
        generate_master_dataset(analysis_dir, os.path.join(analysis_dir, "master_poscomp_dataset.csv"))