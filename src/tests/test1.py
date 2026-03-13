from src.classifier.loader.json_loader import QuestionLoader
import os
import sys

#sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))


def main():

    arquivo = "/home/aldrey-sandre/Documents/GitHub/Poscomp-Classifier/data/processed/Provas/2016/questoes_2016.json" 
    
    loader = QuestionLoader()
    
    try:
        questoes = loader.load_from_file(arquivo)
        
        #  primeira questão carregada
        if questoes:
            q1 = questoes[0]
            print("\n--- Exemplo de Objeto Carregado ---")
            print(f"Ano: {q1.year}")
            print(f"Texto Formatado:\n{q1.get_formatted_text()}")
            
            # Teste da Questão 5 que possui fórmula em latex
            q5 = next((q for q in questoes if q.number == 5), None)
            if q5:
                print("\n--- Teste de Tratamento de Fórmula (Q5) ---")
                print(q5.text)
                
    except FileNotFoundError:
        print("Arquivo JSON não encontrado. Verifique o caminho.")

if __name__ == "__main__":
    main()