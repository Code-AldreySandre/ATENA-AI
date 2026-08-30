import json
import pandas as pd
import os
import argparse
import unicodedata
import glob
import re
from collections import Counter

import fitz  

class GabaritoPDFExtractor:
    """Classe para localizar e extrair automaticamente o gabarito do PDF oficial."""
    
    @staticmethod
    def extract_csv(year, raw_base_dir, output_dir):
        pdf_path = os.path.join(raw_base_dir, str(year), f"gabarito{year}.pdf")
        csv_path = os.path.join(output_dir, f"{year}_labels_official.csv")
        
        if os.path.exists(csv_path):
            print(f" -> Gabarito CSV já existe em: {csv_path}")
            return True
            
        if not os.path.exists(pdf_path):
            print(f" ;-; Aviso: PDF do gabarito não encontrado em {pdf_path}. Verifique se o caminho existe.")
            return False
            
        try:
            print(f" -> Iniciando extração de gabarito do PDF: {pdf_path}")
            doc = fitz.open(pdf_path)
            texto_completo = ""
            for pagina in doc:
                texto_completo += pagina.get_text("text") + "\n"
            doc.close()
            
            padrao = re.compile(r'\b(\d{2})\s*-\s*([A-E]?)\b')
            resultados = padrao.findall(texto_completo)
            
            gabarito_dict = {}
            for num_str, resposta in resultados:
                num = int(num_str)
                resp = resposta.strip().upper()
                
                if not resp:
                    resp = '*'
                    
                gabarito_dict[num] = resp
            
            if not gabarito_dict:
                print(" ;-; Falha: Nenhuma questão encontrada no PDF utilizando as regras de Regex.")
                return False
                
            registros = []
            for i in range(1, 71):
                resposta = gabarito_dict.get(i, '*')
                registros.append({"numero": i, "area_oficial": resposta})
                
            df_gabarito = pd.DataFrame(registros)
            
            df_gabarito.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f" -> Sucesso! Gabarito extraído do PDF e salvo em: {csv_path}")
            return True
            
        except Exception as e:
            print(f" ;-; Erro crítico ao extrair gabarito do PDF: {e}")
            return False


def remover_acentos(txt):
    """Normaliza strings para comparação."""
    if pd.isna(txt) or str(txt).strip() == "": return ""
    nfkd = unicodedata.normalize('NFD', str(txt))
    txt = ''.join(c for c in nfkd if unicodedata.category(c) != 'Mn').upper().strip()
    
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
        df = pd.read_csv(path_oficial, sep=None, engine='python', encoding='utf-8-sig')
        df.columns = [remover_acentos(c).lower() for c in df.columns]
        
        col_map = {}
        for col in df.columns:
            if 'NUMERO' in col.upper() or 'QUESTAO' in col.upper():
                col_map[col] = 'numero'
            elif 'AREA' in col.upper() or 'GABARITO' in col.upper() or 'OFICIAL' in col.upper():
                col_map[col] = 'area_oficial' 
        
        df = df.rename(columns=col_map)
        df['area_oficial'] = df['area_oficial'].apply(lambda x: str(x).split('\t')[0].strip().upper())
        df['numero'] = pd.to_numeric(df['numero'], errors='coerce').fillna(0).astype(int)
        df['fonte_gabarito'] = 'OFICIAL'
        
        return df[['numero', 'area_oficial', 'fonte_gabarito']]
    except Exception as e:
        print(f" ;-; Falha ao ler {path_oficial}: {e}")
        return None

def extract_data_from_item(item):
    """
    Busca o número da questão e a lista de respostas geradas nas 10 tentativas.
    """
    chaves_numero = ['numero', 'question_number', 'id', 'questao', 'q']
    numero = None
    respostas = []

    for chave in chaves_numero:
        if chave in item and item[chave] is not None:
            numero = item[chave]
            break
            
    for attempt in item.get("attempts", []):
        ans = attempt.get("answer", "")
        if ans:
            respostas.append(str(ans).strip().upper())
            
    return numero, respostas

def generate_df_from_json(json_path, labels_df):
    """Processa o JSON de um modelo, cruza com o gabarito e calcula métricas Self-Consistency."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            dados_json = json.load(f)
        
        registros = []
        for item in dados_json:
            num, respostas = extract_data_from_item(item)
            
            if num is not None and respostas:
                registros.append({
                    'numero': int(num), 
                    'respostas_lista': respostas
                })

        if not registros:
            print(f" ;-; Aviso: Nenhum dado válido encontrado em {os.path.basename(json_path)}")
            return None

        df_modelo = pd.DataFrame(registros)
        df_final = pd.merge(df_modelo, labels_df, on='numero', how='left')
        
        def calc_metrics(row):
            gabarito = str(row['area_oficial']).strip().upper()
            respostas = row['respostas_lista']
            n_attempts = len(respostas)
            
            if n_attempts == 0:
                return pd.Series([0.0, 0, 0, 0, "N/A"])
            
            acertos = sum(1 for r in respostas if r == gabarito)
            mean_acc = acertos / n_attempts
            pass_n = 1 if gabarito in respostas else 0
            tar_n = 1 if len(set(respostas)) == 1 else 0
            
            counts = Counter(respostas)
            consenso = counts.most_common(1)[0][0]
            cons_n = 1 if consenso == gabarito else 0
            
            return pd.Series([mean_acc, pass_n, tar_n, cons_n, consenso])

        df_final[['mean_accuracy', 'pass_10', 'tar_10', 'cons_10', 'resposta_consenso']] = df_final.apply(calc_metrics, axis=1)
        df_final['todas_respostas'] = df_final['respostas_lista'].apply(lambda x: ','.join(x))
        df_final.drop(columns=['respostas_lista'], inplace=True)
        
        return df_final
    except Exception as e:
        print(f" ;-; Erro no JSON {os.path.basename(json_path)}: {e}")
        return None

def process_entire_directory(input_dir, analysis_dir, raw_base_dir):
    """Lê todos os JSONs da pasta e gera o resumo analítico consolidado."""
    year = os.path.basename(input_dir.rstrip(os.sep))
    
    # -------------------------------------------------------------
    # NOVA ETAPA: Tenta extrair o CSV do PDF Oficial automaticamente
    # -------------------------------------------------------------
    GabaritoPDFExtractor.extract_csv(year, raw_base_dir, input_dir)
    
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
            print(f" -> Processado e métricas calculadas: {model_name}")

    if all_year_data:
        resumo_anual = pd.concat(all_year_data, ignore_index=True)
        out_dir = os.path.join(analysis_dir, year)
        os.makedirs(out_dir, exist_ok=True)
        
        colunas_ordem = [
            'modelo', 'numero', 'grande_area', 'area_oficial', 'resposta_consenso', 
            'mean_accuracy', 'pass_10', 'tar_10', 'cons_10', 'todas_respostas', 'fonte_gabarito'
        ]
        resumo_anual = resumo_anual[[c for c in colunas_ordem if c in resumo_anual.columns]]
        
        path_save = os.path.join(out_dir, f"RESUMO_ANUAL_{year}.csv")
        resumo_anual.to_csv(path_save, index=False, sep=';', encoding='utf-8-sig')
        print(f"\n Pai d'égua: gerado em -> {path_save}")
    else:
        print(f"\n ;-; Nenhum dado para gerar resumo no diretório {input_dir}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Ex: data/outputs/2025")
    args = parser.parse_args()
    analysis_path = os.path.join("data", "analysis")
    raw_path = os.path.join("data", "raw", "Provas-POSCOMP")
    
    process_entire_directory(args.input_dir, analysis_path, raw_path)