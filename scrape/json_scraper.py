import json
import pandas as pd
import os
import argparse
import unicodedata
import glob

def remover_acentos(txt):
    """Normaliza strings para comparação (remove acentos e converte para caixa alta)."""
    if pd.isna(txt): return ""
    return ''.join(c for c in unicodedata.normalize('NFD', str(txt)) if unicodedata.category(c) != 'Mn').upper().strip()

def definir_grande_area(numero):
    """Categoriza a questão conforme a estrutura oficial do POSCOMP."""
    try:
        n = int(numero)
        if 1 <= n <= 20: return "fundamentos_matematica"
        elif 21 <= n <= 50: return "fundamentos_computacao"
        elif 51 <= n <= 70: return "tecnologia_computacao"
        return "outros"
    except: return "nao_identificado"

def get_labels_as_df(year_output_dir):
    """Localiza o gabarito e limpa nomes de colunas de forma agressiva."""
    year = os.path.basename(year_output_dir.rstrip(os.sep))
    path_oficial = os.path.join(year_output_dir, f"{year}_labels_official.csv")
    path_juiz = os.path.join(year_output_dir, f"{year}_labels.csv")
    
    path_final = path_oficial if os.path.exists(path_oficial) else path_juiz
    
    if not os.path.exists(path_final):
        return None

    try:
        # Tenta ler com vírgula primeiro, que é o padrão 
        df = pd.read_csv(path_final, sep=None, engine='python', encoding='utf-8-sig')
        
        #  Remove espaços extras e caracteres invisíveis dos nomes das colunas
        df.columns = [str(c).strip().lower() for c in df.columns]
        
        # Mapeamento flexível
        col_map = {}
        for col in df.columns:
            if 'numero' in col or 'questao' in col:
                col_map[col] = 'numero'
            elif 'area' in col or 'predita' in col:
                col_map[col] = 'area_oficial'
        
        df = df.rename(columns=col_map)
        
        if 'numero' not in df.columns:
            raise KeyError(f"Coluna de número não encontrada. Colunas lidas: {list(df.columns)}")

        df['numero'] = df['numero'].astype(int)
        df['fonte_gabarito'] = 'OFICIAL' if 'official' in path_final else 'GPT_4O_JUDGE'
        
        print(f" Gabarito carregado: {os.path.basename(path_final)} ({len(df)} questões)")
        return df[['numero', 'area_oficial', 'fonte_gabarito']]
        
    except Exception as e:
        print(f" ;-; Erro ao ler gabarito {path_final}: {e}")
        return None

def generate_csv(json_path, labels_df, output_path):
    """Compara predição da LLM com o gabarito e salva resultado."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            dados_json = json.load(f)
        
        registros = []
        for item in dados_json:
            num = item.get('numero')
            pred = item.get('predicted_area')
            if num is not None:
                registros.append({'numero': int(num), 'modelo_output': pred})

        df_modelo = pd.DataFrame(registros)
        df_final = pd.merge(df_modelo, labels_df, on='numero', how='left')
        
        # Checagem de acerto normalizada
        df_final['acertou'] = df_final.apply(
            lambda r: remover_acentos(r['modelo_output']) != "" and 
                      (remover_acentos(r['modelo_output']) in remover_acentos(r['area_oficial']) or 
                       remover_acentos(r['area_oficial']) in remover_acentos(r['modelo_output'])), 
            axis=1
        )
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_final.to_csv(output_path, index=False, sep=';', encoding='utf-8-sig')
        print(f"\(^ > ^)/ Sucesso: {os.path.basename(output_path)}")
    except Exception as e:
        print(f" ;-; Erro ao processar {os.path.basename(json_path)}: {e}")

def process_entire_directory(input_dir, analysis_dir):
    """Processa todos os competidores de um ano específico."""
    year = os.path.basename(input_dir.rstrip(os.sep))
    df_gabarito = get_labels_as_df(input_dir)
    
    if df_gabarito is None:
        print(f";-; Abortando: Nenhum gabarito encontrado em {input_dir}")
        return

    json_files = glob.glob(os.path.join(input_dir, "*_answers.json"))
    for j in json_files:
        model_name = os.path.basename(j).replace("_answers.json", "")
        # O GPT-4O é o Juiz, não entra como competidor
        if model_name == "GPT_4O": continue
        
        out = os.path.join(analysis_dir, year, f"comparativo_{year}_{model_name}.csv")
        generate_csv(j, df_gabarito, out)
    
    # Gera o Resumo Anual consolidado
    generate_year_summary(year, analysis_dir)

def generate_year_summary(year, analysis_dir):
    year_dir = os.path.join(analysis_dir, year)
    csv_files = glob.glob(os.path.join(year_dir, f"comparativo_{year}_*.csv"))
    all_dfs = []
    for f in csv_files:
        if "RESUMO_ANUAL" in f: continue
        df = pd.read_csv(f, sep=';')
        df['modelo'] = os.path.basename(f).replace(f"comparativo_{year}_", "").replace(".csv", "")
        all_dfs.append(df)
    
    if all_dfs:
        resumo = pd.concat(all_dfs, ignore_index=True)
        resumo['grande_area'] = resumo['numero'].apply(definir_grande_area)
        resumo.to_csv(os.path.join(year_dir, f"RESUMO_ANUAL_{year}.csv"), index=False, sep=';', encoding='utf-8-sig')
        print(f"Resumo Anual {year} gerado.")

def generate_master_dataset(analysis_dir, output_file):
    """Une todos os comparativos de todos os anos em um único CSV."""
    all_dfs = []
    # Busca recursiva por comparativos individuais
    files = glob.glob(os.path.join(analysis_dir, "**", "comparativo_*.csv"), recursive=True)
    for f in files:
        if "RESUMO_ANUAL" in f: continue
        df = pd.read_csv(f, sep=';')
        # Extrai Ano e Modelo do nome do arquivo
        parts = os.path.basename(f).replace("comparativo_", "").replace(".csv", "").split("_", 1)
        df['ano'] = parts[0]
        df['modelo'] = parts[1]
        df['grande_area'] = df['numero'].apply(definir_grande_area)
        all_dfs.append(df)
    
    if all_dfs:
        pd.concat(all_dfs, ignore_index=True).to_csv(output_file, index=False, sep=';', encoding='utf-8-sig')
        print(f"✨ Master Dataset gerado com sucesso em: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dir", "master"], default="dir")
    parser.add_argument("--input_dir", help="Pasta com os JSONs (ex: data/outputs/2019)")
    args = parser.parse_args()
    
    analysis_dir = os.path.join("data", "analysis")

    if args.mode == "dir":
        if not args.input_dir:
            print("Erro: Modo 'dir' exige --input_dir")
        else:
            process_entire_directory(args.input_dir, analysis_dir)
    elif args.mode == "master":
        generate_master_dataset(analysis_dir, os.path.join(analysis_dir, "master_poscomp_dataset.csv"))