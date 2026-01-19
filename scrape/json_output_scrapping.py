import json
import re
import argparse
import pandas as pd
import logging
import os
import pypdf

# Configuração de log profissional
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

def extract_text_from_pdf(pdf_path):
    logger.info(f"Extraindo texto de: {pdf_path}")
    full_text = ""
    try:
        reader = pypdf.PdfReader(pdf_path)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                full_text += text + "\n"
    except Exception as e:
        logger.error(f"Erro ao ler PDF: {e}")
        return ""
    return full_text

def parse_gabarito_content(text_content):
    data = []
    
    # ESTRATEGIA DUPLA DE REGEX
    
    # Padrao 1: Formato CSV com Aspas (Especifico do seu PDF 2019)
    # Ex: "1","A","Algebra Linear"
    regex_csv = re.compile(r'"(\d+)"\s*,\s*"([A-Z\*]?)"\s*,\s*"([^"]+)"')
    
    # Padrao 2: Formato Texto Simples (Padrao de outros anos)
    # Ex: 01 A Algebra Linear
    regex_std = re.compile(r'(\d+)\s+([A-Z\*])\s+(.{3,})')

    # Limpeza previa: remove quebras de linha excessivas que quebram o CSV
    # Mas mantemos linhas separadas para o processamento padrao
    lines = text_content.splitlines()
    
    match_count = 0
    
    for line in lines:
        clean_line = line.strip()
        
        # Tenta primeiro o CSV (mais restrito e preciso para 2019)
        match = regex_csv.search(clean_line)
        if match:
            area_limpa = match.group(3).strip().replace('"', '')
            data.append({
                "numero": int(match.group(1)),
                "gabarito_letra": match.group(2),
                "area_oficial": area_limpa
            })
            match_count += 1
            continue # Se achou CSV, nao tenta o padrao normal

        # Se falhar, tenta o padrao normal
        match_std = regex_std.search(clean_line)
        if match_std:
            # Filtra falsos positivos (ex: numeros de pagina "1 de 10")
            texto_area = match_std.group(3).strip()
            if len(texto_area) > 3 and not texto_area.lower().startswith("página"):
                data.append({
                    "numero": int(match_std.group(1)),
                    "gabarito_letra": match_std.group(2),
                    "area_oficial": texto_area
                })
                match_count += 1

    return pd.DataFrame(data)

def generate_csv(model_json_path, gabarito_path, output_csv_path):
    # 1. Valida Arquivo do Modelo
    if not os.path.exists(model_json_path):
        logger.error(f"ARQUIVO NAO ENCONTRADO: {model_json_path}")
        return

    # 2. Processa o JSON (IA)
    try:
        with open(model_json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        df_model = pd.DataFrame(json_data)
        
        # Identificacao da Coluna de Resposta
        coluna_modelo = None
        tipo_tarefa = 'classificacao' # Default para area

        if 'predicted_area' in df_model.columns:
            coluna_modelo = 'predicted_area'
            logger.info("Coluna detectada: 'predicted_area' (Classificacao)")
        elif 'predicted_answer' in df_model.columns:
            coluna_modelo = 'predicted_answer'
            tipo_tarefa = 'resolucao'
            logger.info("Coluna detectada: 'predicted_answer' (Resolucao)")
        elif 'answer' in df_model.columns:
            coluna_modelo = 'answer'
            tipo_tarefa = 'resolucao'
        
        if not coluna_modelo:
            logger.error("Nenhuma coluna valida (predicted_area/predicted_answer) encontrada.")
            return

        df_model = df_model.rename(columns={'numero': 'numero', coluna_modelo: 'modelo_output'})
        df_model = df_model[['numero', 'modelo_output']]
        
    except Exception as e:
        logger.error(f"Erro ao ler JSON: {e}")
        return

    # 3. Processa o Gabarito
    if gabarito_path.lower().endswith('.pdf'):
        raw_text = extract_text_from_pdf(gabarito_path)
    else:
        try:
            with open(gabarito_path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
        except FileNotFoundError:
            logger.error(f"Arquivo nao encontrado: {gabarito_path}")
            return

    df_gabarito = parse_gabarito_content(raw_text)
    
    if df_gabarito.empty:
        logger.error("FALHA DE EXTRACAO: Nenhuma questao encontrada no gabarito.")
        return

    # 4. Cruzamento
    df_final = pd.merge(df_model, df_gabarito, on='numero', how='left')
    
    # Normalização
    df_final['modelo_output'] = df_final['modelo_output'].astype(str).str.strip().str.upper()
    df_final['area_oficial'] = df_final['area_oficial'].astype(str).str.strip().str.upper()
    df_final['gabarito_letra'] = df_final['gabarito_letra'].astype(str).str.strip().str.upper()

    # Logica de Acerto (Area ou Letra)
    if tipo_tarefa == 'classificacao':
        # Verifica se a string da IA esta contida na oficial ou vice-versa
        df_final['acertou'] = df_final.apply(
            lambda row: row['modelo_output'] in row['area_oficial'] or row['area_oficial'] in row['modelo_output'], 
            axis=1
        )
    else:
        df_final['acertou'] = (df_final['modelo_output'] == df_final['gabarito_letra']) | (df_final['gabarito_letra'] == '*')

    # Salva
    try:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        cols = ['numero', 'modelo_output', 'area_oficial', 'gabarito_letra', 'acertou']
        df_final = df_final[cols]
        
        df_final.to_csv(output_csv_path, index=False, encoding='utf-8-sig', sep=';')
        
        acertos = df_final['acertou'].sum()
        total = len(df_final)
        logger.info(f"SUCESSO! CSV salvo em: {output_csv_path}")
        logger.info(f"Metrica: {tipo_tarefa.upper()} | Acertos: {acertos}/{total} ({acertos/total:.2%})")
            
    except Exception as e:
        logger.error(f"Erro ao salvar arquivo: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", required=True, help="Ano da prova")
    parser.add_argument("--model", default="GPT_4O_MINI", help="Nome do modelo")
    
    args = parser.parse_args()
    
    model_json = f"data/outputs/{args.year}/{args.model}_answers.json"
    
    # Busca recursiva pelo gabarito
    base_poscomp = "data/raw/Provas-POSCOMP"
    possible_paths = [
        f"{base_poscomp}/{args.year}/gabarito-{args.year}.pdf", 
        f"{base_poscomp}/{args.year}/gabarito_{args.year}.pdf",
        f"{base_poscomp}/{args.year}/gabarito_{args.year}.txt",
        f"data/raw/gabarito_{args.year}.pdf"
    ]
    
    gabarito_file = None
    logger.info(f"Buscando gabarito para {args.year}...")
    for path in possible_paths:
        if os.path.exists(path):
            gabarito_file = path
            logger.info(f"   -> Encontrado: {path}")
            break
    
    if not gabarito_file:
        logger.error(f"GABARITO NAO ENCONTRADO.")
        exit(1)
        
    output_csv = f"data/analysis/comparativo_{args.year}_{args.model}.csv"
    
    generate_csv(model_json, gabarito_file, output_csv)