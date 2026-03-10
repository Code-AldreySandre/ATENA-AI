import json
import pandas as pd
import os
import argparse
import unicodedata
import glob

def remover_acentos(txt):
    """Remove acentos para garantir que a comparação seja justa (ex: CÁLCULO == CALCULO)."""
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

def generate_master_dataset(base_analysis_dir, output_file):
    """Varre as pastas de anos e consolida os resultados em um único dataset analítico."""
    valid_years = ["2016", "2017", "2018", "2019", "2022", "2023", "2024", "2025"]
    all_dfs = []
    
    print("\n--- Gerando Dataset Mestre Consolidado ---")
    
    for year in valid_years:
        year_dir = os.path.join(base_analysis_dir, year)
        if not os.path.exists(year_dir):
            continue
            
        csv_files = glob.glob(os.path.join(year_dir, "comparativo_*.csv"))
        
        for file_path in csv_files:
            filename = os.path.basename(file_path)
            content_name = filename.replace("comparativo_", "").replace(".csv", "")
            
            parts = content_name.split("_", 1)
            file_year = parts[0]
            model_name = parts[1]
            
            # Ignora o modelo juiz (GPT_4O), mantém o competidor (GPT_4O_MINI)
            if model_name == "GPT_4O":
                continue
                
            try:
                df = pd.read_csv(file_path, sep=';')
                df['ano'] = file_year
                df['modelo'] = model_name
                df['grande_area'] = df['numero'].apply(definir_grande_area)
                df['gabarito_letra'] = df['acertou'] # 
                
                cols = ["ano", "modelo", "grande_area", "numero", "modelo_output", "area_oficial", "gabarito_letra"]
                all_dfs.append(df[cols])
            except Exception as e:
                print(f"Erro em {filename}: {e}")

    if all_dfs:
        master_df = pd.concat(all_dfs, ignore_index=True)
        master_df.to_csv(output_file, index=False, sep=';', encoding='utf-8-sig')
        print(f"Feito! Dataset final com {len(master_df)} linhas salvo em: {output_file}\n")
    else:
        print("Nenhum dado encontrado para consolidar.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "master"], default="single", help="Modo de operação")
    parser.add_argument("--year", help="Ano da prova (ex: 2016)")
    parser.add_argument("--model", help="Nome do modelo (ex: SABIA_4)")
    args = parser.parse_args()
    
    analysis_dir = os.path.join("data", "analysis")

    if args.mode == "single":
        if not args.year or not args.model:
            print("Erro: Modo 'single' exige --year e --model.")
        else:
            base_dir = os.path.join("data", "outputs", args.year) 
            json_path = os.path.join(base_dir, f"{args.model}_answers.json")
            labels_path = os.path.join(base_dir, f"{args.year}_labels.csv")
            output_path = os.path.join(analysis_dir, args.year, f"comparativo_{args.year}_{args.model}.csv")
            generate_csv(json_path, labels_path, output_path)
            
    elif args.mode == "master":
        output_master = os.path.join(analysis_dir, "master_poscomp_dataset.csv")
        generate_master_dataset(analysis_dir, output_master)