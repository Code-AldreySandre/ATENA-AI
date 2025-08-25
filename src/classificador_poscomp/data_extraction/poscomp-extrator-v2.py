# -*- coding: utf-8 -*-
import pdfplumber
import os
import re
import json
import fitz
import io
from typing import List, Dict, Union, Any, Tuple, Optional

# Supondo que você já tenha o nougat instalado:
# pip install nougat-ocr

# Importa as classes do nougat.
# A desativação da verificação de tipo é necessária
# devido a incompatibilidade de anotação de tipo entre as bibliotecas.
from nougat import Nougat  # type: ignore

class Questao:
    """
    Representa uma questão do exame, contendo todos os seus elementos
    associados (texto, imagens e tabelas).
    """
    def __init__(self, numero: int, page_num: int):
        self.numero = numero
        self.enunciado: str = ""
        self.alternativas: Dict[str, str] = {}
        self.page_num = page_num
        self.elementos: List[Dict[str, Any]] = []
        self.subject: Optional[str] = None
        self.formulas: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        """
        Converte o objeto da questão em um dicionário para serialização JSON.
        """
        return {
            'numero': self.numero,
            'enunciado': self.enunciado,
            'alternativas': self.alternativas,
            'page_num': self.page_num,
            'elementos': self.elementos,
            'subject': self.subject,
            'formulas': self.formulas
        }

class PoscompExtractor:
    """
    Classe principal para extrair e processar dados de provas POSCOMP em PDF.
    """
    def __init__(self, pdf_path: str, prova_nome: str, output_img_folder: str = 'imgs'):
        self.pdf_path = pdf_path
        self.prova_nome = prova_nome
        self.output_img_folder = output_img_folder
        os.makedirs(self.output_img_folder, exist_ok=True)
        self.doc = fitz.open(pdf_path)
        # Inicializa o modelo do nougat.
        # Carregar o modelo pode levar tempo e consumir recursos.
        self.nougat_model = Nougat()

    def _define_nicho(self, numero_questao: int) -> Optional[str]:
        """
        Define o nicho (assunto) da questão com base no seu número.
        """
        if 1 <= numero_questao <= 20:
            return 'MAT'
        elif 21 <= numero_questao <= 50:
            return 'FumComp'
        elif 51 <= numero_questao <= 70:
            return 'TecComp'
        else:
            return None

    def _extrair_elementos_da_pagina(self, page: pdfplumber.page.Page, fitz_page: fitz.Page) -> List[Dict[str, Any]]: # type: ignore
        """
        Extrai todos os elementos (texto, tabelas, imagens) de uma página
        com suas respectivas coordenadas.
        """
        elementos = []
        
        # 1. Extração de blocos de texto
        text_blocks = fitz_page.get_text("blocks") # type: ignore
        for block in text_blocks:
            bbox = block[:4]
            text_content = block[4]
            elementos.append({
                "tipo": "texto",
                "conteudo": text_content,
                "bbox": bbox,
                "bbox_type": "text"
            })
            
        # 2. Extração de tabelas
        tabelas = page.extract_tables()
        table_bboxes = [tbl.bbox for tbl in page.find_tables({})]
        for i, tabela in enumerate(tabelas):
            elementos.append({
                "tipo": "tabela",
                "conteudo": tabela,
                "bbox": table_bboxes[i],
                "bbox_type": "table"
            })
            
        # 3. Extração de imagens
        imagens = fitz_page.get_images(full=True)
        for img_index, img in enumerate(imagens, start=1):
            xref = img[0]
            bbox = fitz_page.get_image_info(xref)[0]['bbox'] # type: ignore
            elementos.append({
                "tipo": "imagem",
                "conteudo": img,
                "bbox": bbox,
                "bbox_type": "image"
            })
            
        # Ordena todos os elementos pela posição vertical (topo)
        elementos.sort(key=lambda x: x['bbox'][1])
        
        return elementos

    def extrair_e_agrupar_questoes(self) -> List[Questao]:
        """
        Itera sobre todas as páginas do PDF, extrai elementos por coordenadas
        e agrupa-os em objetos de Questao.
        """
        todas_questoes = []
        
        with pdfplumber.open(self.pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                pagina_num = i + 1
                fitz_page = self.doc.load_page(i)
                elementos_ordenados = self._extrair_elementos_da_pagina(page, fitz_page)
                
                questao_atual: Optional[Questao] = None
                
                for elemento in elementos_ordenados:
                    if elemento["tipo"] == "texto" and re.match(r'QUESTÃO\s(\d{2})', elemento["conteudo"]):
                        if questao_atual:
                            todas_questoes.append(questao_atual)
                        
                        numero = int(re.search(r'(\d{2})', elemento["conteudo"]).group(1)) # type: ignore
                        questao_atual = Questao(numero, pagina_num)
                        questao_atual.elementos.append(elemento)
                        
                    elif questao_atual:
                        questao_atual.elementos.append(elemento)

                if questao_atual:
                    todas_questoes.append(questao_atual)

        for questao in todas_questoes:
            self._processar_questao(questao)
            
        return todas_questoes

    def _processar_questao(self, questao: Questao):
        """
        Processa os elementos de uma questão para extrair enunciado, alternativas,
        tabelas, imagens e fórmulas.
        """
        enunciado_parts = []
        alternativas_map = {}
        
        for elemento in questao.elementos:
            if elemento["tipo"] == "texto":
                texto = elemento["conteudo"].strip()
                if re.match(r'^[A-E]\)', texto):
                    letra = texto[0]
                    alternativas_map[letra] = texto[2:].strip()
                else:
                    enunciado_parts.append(texto)
            
            elif elemento["tipo"] == "imagem":
                if self._is_formula(elemento):
                    self._processar_formula(questao, elemento)
                else:
                    self._salvar_imagem(questao, elemento)
            
            elif elemento["tipo"] == "tabela":
                tabela_formatada = self._formatar_tabela(elemento["conteudo"])
                elemento["conteudo_formatado"] = tabela_formatada
        
        questao.enunciado = "\n".join(enunciado_parts)
        questao.alternativas = alternativas_map
        questao.subject = self._define_nicho(questao.numero)
        
    def _is_formula(self, elemento: Dict[str, Any]) -> bool:
        """
        Usa heurísticas para determinar se a imagem é uma fórmula.
        A lógica de detecção pode ser aprimorada aqui.
        """
        bbox = elemento['bbox']
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]

        # Heurística: Fórmulas geralmente são mais largas do que altas,
        # e não são muito grandes.
        if 0.5 < width / height < 5 and width * height < 10000:
            return True
        return False
        
    def _processar_formula(self, questao: Questao, elemento: Dict[str, Any]):
        """
        Extrai a imagem da fórmula, executa o OCR e adiciona o LaTeX à questão.
        """
        xref = elemento["conteudo"][0]
        base_im = self.doc.extract_image(xref)
        image_bytes = base_im["image"]
        
        image_stream = io.BytesIO(image_bytes)
        
        try:
            latex_formula = self.nougat_model.predict(image_stream)
            questao.formulas.append(latex_formula)
            print(f"[+] Fórmula extraída para a questão {questao.numero}: {latex_formula}")
        except Exception as e:
            print(f"[-] Erro ao processar fórmula da questão {questao.numero}: {e}")

        
    def _salvar_imagem(self, questao: Questao, elemento: Dict[str, Any]):
        """
        Salva a imagem em um arquivo e atualiza o elemento da questão
        com o caminho do arquivo.
        """
        xref = elemento["conteudo"][0]
        base_im = self.doc.extract_image(xref)
        image_bytes = base_im["image"]
        image_ext = base_im["ext"]

        img_name = f"{self.prova_nome}_questao_{questao.numero:02d}_img_{xref}.{image_ext}"
        img_path = os.path.join(self.output_img_folder, img_name)
        
        with open(img_path, "wb") as img_file:
            img_file.write(image_bytes)
        
        elemento["caminho_arquivo"] = img_path
        
    def _formatar_tabela(self, tabela_data: List[List[str]]) -> str:
        """
        Formata os dados de uma tabela para o formato | célula | célula |
        """
        formatted_rows = []
        for row in tabela_data:
            formatted_cells = [f" {cell.strip()} " for cell in row]
            formatted_rows.append(f"|{'|'.join(formatted_cells)}|")
        return "\n".join(formatted_rows)
        
    def salvar_questoes_json(self, questoes: List[Questao], output_json: str):
        """
        Salva a lista de questões em um arquivo JSON.
        """
        questoes_dict = [q.to_dict() for q in questoes]
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(questoes_dict, f, indent=4, ensure_ascii=False)
        print(f"[+] Questões salvas no arquivo {output_json}")

if __name__== "__main__":
    # Exemplo de uso
    prova_nome = "2019"
    pdf_file = f"data/raw/Provas-POSCOMP-master/{prova_nome}/caderno_{prova_nome}.pdf"
    output_img_dir = f"data/processed/{prova_nome}/imgs"

    if not os.path.exists(pdf_file):
        print(f"[-] Erro: Arquivo '{pdf_file}' não encontrado. Certifique-se de que a estrutura de diretórios está correta.")
    else:
        extrator = PoscompExtractor(pdf_file, prova_nome, output_img_dir)
        questoes_extraidas = extrator.extrair_e_agrupar_questoes()
        extrator.salvar_questoes_json(questoes_extraidas, f"data/extracted_json/questoes_{prova_nome}.json")
