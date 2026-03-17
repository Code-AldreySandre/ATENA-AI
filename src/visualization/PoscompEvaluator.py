import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import unicodedata
import os

class PoscompEvaluator:
    # Taxonomia Oficial
    TAXONOMY = {
        'MATEMÁTICA': [
            'ÁLGEBRA LINEAR', 'ANÁLISE COMBINATÓRIA', 'CÁLCULO DIFERENCIAL E INTEGRAL', 
            'GEOMETRIA ANALÍTICA', 'LÓGICA MATEMÁTICA', 'MATEMÁTICA DISCRETA', 'PROBABILIDADE E ESTATÍSTICA'
        ],
        'FUNDAMENTOS': [
            'ANÁLISE DE ALGORITMOS', 'ALGORITMOS E ESTRUTURA DE DADOS', 'ARQUITETURA E ORGANIZAÇÃO DE COMPUTADORES', 
            'CIRCUITOS DIGITAIS', 'LINGUAGENS DE PROGRAMAÇÃO', 'LINGUAGENS FORMAIS, AUTÔMATOS E COMPUTABILIDADE', 
            'ORGANIZAÇÃO DE ARQUIVOS E DADOS', 'SISTEMAS OPERACIONAIS', 'TÉCNICAS DE PROGRAMAÇÃO', 'TEORIA DOS GRAFOS'
        ],
        'TECNOLOGIA': [
            'BANCO DE DADOS', 'COMPILADORES', 'COMPUTAÇÃO GRÁFICA', 'ENGENHARIA DE SOFTWARE', 
            'INTELIGÊNCIA ARTIFICIAL', 'PROCESSAMENTO DE IMAGENS', 'REDES DE COMPUTADORES', 'SISTEMAS DISTRIBUÍDOS'
        ]
    }

    def __init__(self, dataframe):
        possible_indices = ['ano', 'numero', 'area_oficial', 'grande_area', 'fonte_gabarito']
        self.metadata_cols = [c for c in possible_indices if c in dataframe.columns]
        
        if 'modelo' in dataframe.columns and 'modelo_output' in dataframe.columns:
            self.df = dataframe.pivot(index=self.metadata_cols, columns='modelo', values='modelo_output').reset_index()
            self.model_columns = [c for c in self.df.columns if c not in self.metadata_cols]
        else:
            self.df = dataframe.copy()
            self.model_columns = [c for c in dataframe.columns if c not in self.metadata_cols]
            
        self.df = self.clean_poscomp_data(self.df, self.model_columns)
        self.y_true = self.df['area_oficial'].values
        self.labels = sorted(self.df['area_oficial'].unique())
        self.all_metrics = {}

    @staticmethod
    def calculate_cohen_kappa(y_true, y_pred):
        """
        Implementação Manual do Cohen's Kappa para Multiclasse.
        Calcula a concordância entre o modelo e o gabarito descontando o acaso.
        """
        labels = np.unique(np.concatenate([y_true, y_pred]))
        n = len(y_true)
        
        # Concordância Observada / Acurácia
        po = np.sum(y_true == y_pred) / n
        
        # Concordância Esperada por Acaso (Pe)
        pe = 0
        for label in labels:
            count_true = np.sum(y_true == label)
            count_pred = np.sum(y_pred == label)
            pe += (count_true / n) * (count_pred / n)
            
        if pe == 1: return 1.0 # Caso extremo de concordância total absoluta
        return (po - pe) / (1 - pe)

    @staticmethod
    def clean_poscomp_data(dataframe, columns):
        temp_df = dataframe.copy()

        mapping = {
            # Matemática
            "ALGEBRA LINEAR": "ÁLGEBRA LINEAR",
            "CALCULO DIFERENCIAL E INTEGRAL": "CÁLCULO DIFERENCIAL E INTEGRAL",
            "ANALISE COMBINATORIA": 'ANÁLISE COMBINATÓRIA',
            "GEOMETRIA ANALITICA": "GEOMETRIA ANALÍTICA",
            "LOGICA MATEMATICA": "LÓGICA MATEMÁTICA",
            "MATEMATICA DISCRETA": "MATEMÁTICA DISCRETA",
            "PROBABILIDADE E ESTATISTICA": "PROBABILIDADE E ESTATÍSTICA",
            
            # Fundamentos
            "ESTRUTURAS DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "ESTRUTURA DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "ALGORITMO E ESTRUTURAS DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS",
            "LINGUAGENS FORMAIS, AUTOMATOS E COMPUTABILIDADE": "LINGUAGENS FORMAIS, AUTÔMATOS E COMPUTABILIDADE",
            "LINGUAGENS FORMAIS E AUTOMATOS": "LINGUAGENS FORMAIS, AUTÔMATOS E COMPUTABILIDADE",
            "ARQUITETURA E ORGANIZACAO DE COMPUTADORES": "ARQUITETURA E ORGANIZAÇÃO DE COMPUTADORES",
            "ORGANIZACAO DE COMPUTADORES": "ARQUITETURA E ORGANIZAÇÃO DE COMPUTADORES",
            "CIRCUITOS": "CIRCUITOS DIGITAIS",
            "TECNICAS DE PROGRAMACAO": "TÉCNICAS DE PROGRAMAÇÃO",
            "ANALISE DE ALGORITMOS": "ANÁLISE DE ALGORITMOS",
            "LINGUAGENS DE PROGRAMACAO": "LINGUAGENS DE PROGRAMAÇÃO",
            "ORGANIZACAO DE ARQUIVOS E DADOS": "ORGANIZAÇÃO DE ARQUIVOS E DADOS",

            # Tecnologia
            "REDES": "REDES DE COMPUTADORES",
            "COMPUTACAO GRAFICA": "COMPUTAÇÃO GRÁFICA",
            "ENGENHARIA DE SOFTWARE": "ENGENHARIA DE SOFTWARE",
            "SISTEMAS DISTRIBUIDOS": "SISTEMAS DISTRIBUÍDOS",
            "INTELIGENCIA ARTIFICIAL": "INTELIGÊNCIA ARTIFICIAL",

        }

        def normalize(txt):
            if pd.isna(txt): return ""
            txt = ''.join(c for c in unicodedata.normalize('NFD', str(txt)) if unicodedata.category(c) != 'Mn')
            return txt.strip().upper()

        for col in (['area_oficial'] + columns):
            if col in temp_df.columns:
                temp_df[col] = temp_df[col].apply(normalize).replace(mapping, regex=True)
        return temp_df

    def calculate_all(self):
        """Retorna o quadro com 5 métricas básicas + Hamming Loss + Cohen's Kappa."""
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
                res[label] = {'Precision': p, 'Recall': r, 'F1-Score': f1, 'Specificity': spec}
            
            m_df = pd.DataFrame(res).T
            self.all_metrics[model] = m_df
            
            acc = np.sum(self.y_true == y_pred) / len(self.y_true)
            hamming = 1 - acc # Para single-label multiclass
            kappa = self.calculate_cohen_kappa(self.y_true, y_pred)

            summary.append({
                'Modelo': model, 
                'Accuracy': acc,
                'Hamming Loss': hamming,
                'Cohen Kappa': kappa,
                'Precision': m_df['Precision'].mean(),
                'Recall': m_df['Recall'].mean(),
                'F1-Score': m_df['F1-Score'].mean(),
                'Specificity': m_df['Specificity'].mean()
            })
        return pd.DataFrame(summary).set_index('Modelo')

    def bootstrap_accuracy(self, model_name, n_iterations=1000, ci=0.95):
        """Gera o Intervalo de Confiança da Acurácia via Bootstrapping."""
        y_pred = self.df[model_name].values
        scores = []
        for _ in range(n_iterations):
            indices = np.random.randint(0, len(self.y_true), len(self.y_true))
            acc = np.sum(self.y_true[indices] == y_pred[indices]) / len(self.y_true)
            scores.append(acc)
        
        lower = np.percentile(scores, (1-ci)/2 * 100)
        upper = np.percentile(scores, (1 - (1-ci)/2) * 100)
        return np.mean(scores), (lower, upper)

    def get_frequency_analysis(self):
        mapa_macro = {t: m for m, ts in self.TAXONOMY.items() for t in ts}
        freq = self.df['area_oficial'].value_counts().reset_index()
        freq.columns = ['Tópico', 'Qtd_Questões']
        freq['Grande_Área'] = freq['Tópico'].map(mapa_macro)
        total = freq['Qtd_Questões'].sum()
        freq['Distribuição (%)'] = ((freq['Qtd_Questões'] / total) * 100).round(2)
        return freq[['Grande_Área', 'Tópico', 'Qtd_Questões', 'Distribuição (%)']].sort_values(['Grande_Área', 'Qtd_Questões'], ascending=[True, False])
    
    def plot_comparacao_acuracia_modelos(self, save_path=False, output_dir=None):
        accuracies = {m.replace('_', ' ').upper(): (self.df[m] == self.df['area_oficial']).mean() for m in self.model_columns}
        df_plot = pd.DataFrame(list(accuracies.items()), columns=['Modelo', 'Acurácia']).sort_values('Acurácia', ascending=False)
        plt.figure(figsize=(12, 6))
        sns.set_style("whitegrid")
        ax = sns.barplot(x='Acurácia', y='Modelo', data=df_plot, palette='magma')
        for p in ax.patches:
            ax.text(p.get_width() + 0.01, p.get_y() + p.get_height()/2, f'{p.get_width():.1%}', va='center', fontweight='bold')
        plt.title('Comparativo de Acurácia entre Modelos', fontsize=14, fontweight='bold')
        if save_path and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(os.path.join(output_dir, "comparativo_acuracia.png"), bbox_inches='tight', dpi=300)
        plt.show()

    def plot_evolution(self):
        if 'ano' not in self.df.columns: return print("Coluna 'ano' ausente.")
        fluxo = self.df.groupby(['ano', 'grande_area']).size().unstack(fill_value=0)
        plt.figure(figsize=(10, 5))
        fluxo.plot(kind='line', marker='o', ax=plt.gca())
        plt.title('Evolução das Grandes Áreas no POSCOMP')
        plt.legend(bbox_to_anchor=(1.05, 1))
        plt.show()

    def plot_frequency_distribution(self, model_name):
        real = self.df['area_oficial'].value_counts().reset_index()
        real.columns = ['Área', 'Count']; real['Tipo'] = 'Gabarito'
        pred = self.df[model_name].value_counts().reset_index()
        pred.columns = ['Área', 'Count']; pred['Tipo'] = f'IA ({model_name})'
        data = pd.concat([real, pred])
        plt.figure(figsize=(12, 6))
        sns.barplot(data=data, y='Área', x='Count', hue='Tipo')
        plt.title(f'Distribuição de Frequências: {model_name}')
        plt.show()

    def plot_error_heatmap(self, model_name):
        matrix = pd.crosstab(self.df['area_oficial'], self.df[model_name]).reindex(index=self.labels, columns=self.labels, fill_value=0)
        np.fill_diagonal(matrix.values, 0)
        plt.figure(figsize=(12, 10))
        sns.heatmap(matrix, annot=True, fmt='d', cmap='Reds')
        plt.title(f'Mapa de Erros/Confusões: {model_name}')
        plt.show()

    def get_tfe_ranking(self):
        id_vars = [c for c in ['numero', 'area_oficial'] if c in self.df.columns]
        long_df = self.df.melt(id_vars=id_vars, value_vars=self.model_columns)
        long_df['acertou'] = long_df['area_oficial'] == long_df['value']
        tfe = long_df.groupby('area_oficial')['acertou'].apply(lambda x: (x == False).sum() / len(x)).reset_index()
        tfe.columns = ['Tópico', 'Score_TFE']
        tfe['Prioridade'] = pd.qcut(tfe['Score_TFE'], 3, labels=["Baixa", "Média", "Alta"], duplicates='drop')
        return tfe.sort_values(by='Score_TFE', ascending=False)