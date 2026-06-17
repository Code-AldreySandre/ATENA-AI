import json
import pandas as pd
import os
import argparse
import unicodedata
import glob

def remover_acentos(txt):
    """Normaliza strings para comparação (ASCII puro, sem acentos, caixa alta)."""
    if pd.isna(txt) or str(txt).strip() == "": return ""
    nfkd = unicodedata.normalize('NFD', str(txt))
    txt = ''.join(c for c in nfkd if unicodedata.category(c) != 'Mn').upper().strip()
    
    # Remove repetição de palavras (gagueira)
    words = txt.split()
    new_words = []
    for w in words:
        if not new_words or w != new_words[-1]:
            new_words.append(w)
    return " ".join(new_words)

def definir_grande_area(numero):
    """Categoriza conforme estrutura fixa do POSCOMP."""
    try:
        n = int(numero)
        if 1 <= n <= 20: return "fundamentos_matematica"
        elif 21 <= n <= 50: return "fundamentos_computacao"
        elif 51 <= n <= 70: return "tecnologia_computacao"
        return "outros"
    except: return "nao_identificado"

def get_labels_as_df(year_input_dir):
    """Carrega estritamente o arquivo labels_official.csv."""
    year = os.path.basename(year_input_dir.rstrip(os.sep))
    path_oficial = os.path.join(year_input_dir, f"{year}_labels_official.csv")
    
    if not os.path.exists(path_oficial):
        print(f" ;-; Erro: Arquivo oficial não encontrado: {path_oficial}")
        return None

    try:
        # Detecta separador automaticamente (sep=None)
        df = pd.read_csv(path_oficial, sep=None, engine='python', encoding='utf-8-sig')
        
        # Normalização de colunas
        df.columns = [remover_acentos(c).lower() for c in df.columns]
        
        col_map = {}
        for col in df.columns:
            if 'NUMERO' in col.upper() or 'QUESTAO' in col.upper():
                col_map[col] = 'numero'
            elif 'AREA' in col.upper() or 'GABARITO' in col.upper() or 'OFICIAL' in col.upper():
                col_map[col] = 'area_oficial'
        
        df = df.rename(columns=col_map)
        
        # Limpa possíveis tabs (\t) nas strings de área
        df['area_oficial'] = df['area_oficial'].apply(lambda x: str(x).split('\t')[0].strip())
        
        # Garante que numero seja numérico para evitar erros no merge
        df['numero'] = pd.to_numeric(df['numero'], errors='coerce').fillna(0).astype(int)
        df['fonte_gabarito'] = 'OFICIAL'
        
        return df[['numero', 'area_oficial', 'fonte_gabarito']]
    except Exception as e:
        print(f" ;-; Falha ao ler {path_oficial}: {e}")
        return None

def extract_data_from_item(item):
    """
    Busca de forma genérica o número e a predição dentro do objeto JSON.
    Isso generaliza a extração independente de como o modelo nomeou as chaves.
    """
    # Possíveis chaves para o número da questão
    chaves_numero = ['numero', 'question_number', 'id', 'questao', 'q']
    # Possíveis chaves para a área prevista
    chaves_predicao = ['predicted_area', 'area', 'resposta', 'prediction', 'modelo_output', 'subject']
    
    numero = None
    predicao = ""

    # Varre as chaves possíveis para encontrar o número
    for chave in chaves_numero:
        if chave in item and item[chave] is not None:
            numero = item[chave]
            break
            
    # Varre as chaves possíveis para encontrar a predição
    for chave in chaves_predicao:
        if chave in item and item[chave] is not None:
            predicao = item[chave]
            break
            
    return numero, predicao

def generate_df_from_json(json_path, labels_df):
    """Processa o JSON de um modelo e cruza com o gabarito oficial."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            dados_json = json.load(f)
        
        registros = []
        for item in dados_json:
            num, pred = extract_data_from_item(item)
            
            # Só adiciona se encontrou um número de questão válido
            if num is not None:
                registros.append({'numero': int(num), 'modelo_output': str(pred)})

        if not registros:
            print(f" ;-; Aviso: Nenhum dado de questão/predição encontrado em {os.path.basename(json_path)}")
            return None

        df_modelo = pd.DataFrame(registros)
        df_final = pd.merge(df_modelo, labels_df, on='numero', how='left')
        
        # Lógica de acerto (compara as strings normalizadas)
        df_final['acertou'] = df_final.apply(
            lambda r: remover_acentos(r['modelo_output']) != "" and 
                      (remover_acentos(r['modelo_output']) == remover_acentos(r['area_oficial'])), 
            axis=1
        )
        return df_final
    except Exception as e:
        print(f" ;-; Erro no JSON {os.path.basename(json_path)}: {e}")
        return None

def process_entire_directory(input_dir, analysis_dir):
    """Lê todos os JSONs da pasta e gera o resumo anual."""
    year = os.path.basename(input_dir.rstrip(os.sep))
    df_gabarito = get_labels_as_df(input_dir)
    
    if df_gabarito is None: 
        return

    json_files = glob.glob(os.path.join(input_dir, "*_answers.json"))
    all_year_data = []

    for j in json_files:
        model_name = os.path.basename(j).replace("_answers.json", "")
        
        df_modelo = generate_df_from_json(j, df_gabarito)
        if df_modelo is not None:
            df_modelo['modelo'] = model_name
            df_modelo['grande_area'] = df_modelo['numero'].apply(definir_grande_area)
            all_year_data.append(df_modelo)
            print(f" -> Processado: {model_name}")

    if all_year_data:
        resumo_anual = pd.concat(all_year_data, ignore_index=True)
        out_dir = os.path.join(analysis_dir, year)
        os.makedirs(out_dir, exist_ok=True)
        
        path_save = os.path.join(out_dir, f"RESUMO_ANUAL_{year}.csv")
        resumo_anual.to_csv(path_save, index=False, sep=';', encoding='utf-8-sig')
        print(f"\n SUCESSO: {path_save} gerado.")
    else:
        print(f"\n ;-; Nenhum dado para gerar resumo no diretório {input_dir}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True, help="Ex: data/outputs/2022")
    args = parser.parse_args()
    
    analysis_path = os.path.join("data", "analysis")
    process_entire_directory(args.input_dir, analysis_path)