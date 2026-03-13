import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class PoscompEvaluator:
    def __init__(self, dataframe, model_columns, df_tfe=None):
        self.model_columns = model_columns
        self.df_tfe = df_tfe 
        self.df = self.clean_poscomp_data(dataframe, model_columns)
        self.y_true = self.df['area_oficial'].values
        self.labels = sorted(self.df['area_oficial'].unique())
        self.all_metrics = {} 

    @staticmethod
    def clean_poscomp_data(dataframe, columns):
        temp_df = dataframe.copy()
        mapping = {
            "CALCULO DIFERENCIAL E INTEGRAL": "CÁLCULO DIFERENCIAL E INTEGRAL",
            "ESTRUTURAS DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "ESTRUTURA DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "ALGORITMO E ESTRUTURAS DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "ALGORITMOS E ESTRUTURA DE DATOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "LINGUAGENS FORMAIS E AUTÔMATOS": "LINGUAGENS FORMAIS, AUTÔMATOS E COMPUTABILIDADE",
            "LINGUAGENS FORMAIS E AUTOMATOS": "LINGUAGENS FORMAIS, AUTÔMATOS E COMPUTABILIDADE",
            "ARQUITETURA DE COMPUTADORES": "ARQUITETURA E ORGANIZAÇÃO DE COMPUTADORES",
            "ORGANIZACAO DE COMPUTADORES": "ARQUITETURA E ORGANIZAÇÃO DE COMPUTADORES",
            "SISTEMAS DE INFORMAÇÃO - GESTÃO DE REGISTROS, MAIS ESPECIFICAMENTE RELACIONADO A SISTEMAS DE GESTÃO DE REGISTROS, O QUE PODE SER RELACIONADO A ARQUIVÍSTICA E GESTÃO DE DOCUMENTOS, ÁREAS QUE SE ENQUADRAM EM ORGANIZAÇÃO DE ARQUIVOS E DADOS.": "ORGANIZAÇÃO DE ARQUIVOS E DADOS"
        }
        for col in (['area_oficial'] + columns):
            if col in temp_df.columns:
                temp_df[col] = temp_df[col].astype(str).str.strip().str.upper().replace(mapping)
                temp_df = temp_df[temp_df[col] != 'ERRO_PROCESSAMENTO']
        return temp_df

    def calculate_all(self):
        """Calcula métricas e tabelas de apoio para todos os modelos."""
        summary = []
        for model in self.model_columns:
            y_pred = self.df[model].values
            res = {}
            for label in self.labels:
                tp = np.sum((self.y_true == label) & (y_pred == label))
                tn = np.sum((self.y_true != label) & (y_pred != label))
                fp = np.sum((self.y_true != label) & (y_pred == label))
                fn = np.sum((self.y_true == label) & (y_pred != label))
                
                p = tp / (tp + fp) if (tp + fp) > 0 else 0
                r = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                res[label] = {
                    'Precision': p, 'Recall': r, 'F1-Score': f1, 
                    'Specificity': spec, 'Support': int(tp + fn)
                }
            
            m_df = pd.DataFrame(res).T
            self.all_metrics[model] = m_df
            summary.append({
                'Modelo': model, 
                'Accuracy': np.sum(self.y_true == y_pred) / len(self.y_true), 
                'Macro-F1': m_df['F1-Score'].mean()
            })
        return pd.DataFrame(summary).set_index('Modelo')


    def get_success_table(self, model_name):
        """Retorna as linhas onde o modelo acertou."""
        return self.df[self.df['area_oficial'] == self.df[model_name]].copy()

    def get_error_table(self, model_name):
        """Retorna as linhas onde o modelo errou, facilitando a análise qualitativa."""
        return self.df[self.df['area_oficial'] != self.df[model_name]].copy()

    def plot_error_heatmap(self, model_name):
        """Gera um Heatmap focado APENAS nos erros (ignora a diagonal principal)."""
        matrix = pd.crosstab(self.df['area_oficial'], self.df[model_name]).reindex(index=self.labels, columns=self.labels, fill_value=0)
        
        # 'Zerar' a diagonal para destacar apenas as confusões
        error_matrix = matrix.copy()
        np.fill_diagonal(error_matrix.values, 0)
        
        plt.figure(figsize=(14, 10))
        sns.heatmap(error_matrix, annot=True, fmt='d', cmap='Reds')
        plt.title(f'Heatmap de Erros (Confusões): {model_name}', fontsize=15)
        plt.ylabel('Classe Real')
        plt.xlabel('Classe Predita (Erro)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()

    def plot_confusion_matrix(self, model_name):
        matrix = pd.crosstab(self.df['area_oficial'], self.df[model_name]).reindex(index=self.labels, columns=self.labels, fill_value=0)
        plt.figure(figsize=(14, 10)); sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Matriz de Confusão Completa: {model_name}'); plt.show()

    def plot_tfe_gap(self, model_name):
        if self.df_tfe is None: return print("Forneça o df_tfe para usar esta função.")
        metrics = self.all_metrics[model_name].join(self.df_tfe.set_index('Tópico')[['Score_TFE']])
        plt.figure(figsize=(12, 7))
        plt.scatter(metrics['Score_TFE'], metrics['F1-Score'], s=metrics['Support']*20, alpha=0.5, c=metrics['F1-Score'], cmap='RdYlGn')
        for i, txt in enumerate(metrics.index):
            plt.annotate(txt, (metrics['Score_TFE'].iloc[i], metrics['F1-Score'].iloc[i]), fontsize=9)
        plt.axhline(0.7, color='grey', linestyle='--', alpha=0.5)
        plt.title(f'Análise de Prioridade (TFE) vs Performance (F1): {model_name}')
        plt.xlabel('Prioridade 2026 (TFE)'); plt.ylabel('F1-Score'); plt.colorbar(label='F1-Score'); plt.show()