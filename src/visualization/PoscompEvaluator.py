import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import unicodedata
import os
from scipy.stats import chi2

class PoscompDataProcessor:
    TAXONOMY = {
        'MATHEMATICS': ['ALGEBRA LINEAR', 'ANALISE COMBINATORIA', 'CALCULO DIFERENCIAL E INTEGRAL', 'GEOMETRIA ANALITICA', 'LOGICA MATEMATICA', 'MATEMATICA DISCRETA', 'PROBABILIDADE E ESTATISTICA'],
        'FUNDAMENTALS_COMP': ['ANALISE DE ALGORITMOS', 'ALGORITMOS E ESTRUTURA DE DADOS', 'ARQUITETURA E ORGANIZACAO DE COMPUTADORES', 'CIRCUITOS DIGITAIS', 'LINGUAGENS DE PROGRAMACAO', 'LINGUAGENS FORMAIS, AUTOMATOS E COMPUTABILIDADE', 'ORGANIZACAO DE ARQUIVOS E DADOS', 'SISTEMAS OPERACIONAIS', 'TECNICAS DE PROGRAMACAO', 'TEORIA DOS GRAFOS'],
        'TECHNOLOGY_COMP': ['BANCO DE DADOS', 'COMPILADORES', 'COMPUTACAO GRAFICA', 'ENGENHARIA DE SOFTWARE', 'INTELIGENCIA ARTIFICIAL', 'PROCESSAMENTO DE IMAGENS', 'REDES DE COMPUTADORES', 'SISTEMAS DISTRIBUIDOS']
    }

    MICRO_AREA_MAPPING = {
        'ALGEBRA LINEAR': 'algebra_linear', 'ANALISE COMBINATORIA': 'analise_combinatoria', 'CALCULO DIFERENCIAL E INTEGRAL': 'calculo_diferencial_e_integral', 'GEOMETRIA ANALITICA': 'geometria_analitica', 'LOGICA MATEMATICA': 'logica_matematica', 'MATEMATICA DISCRETA': 'matematica_discreta', 'PROBABILIDADE E ESTATISTICA': 'probabilidade_e_estatistica',
        'ANALISE DE ALGORITMOS': 'analise_de_algoritmos', 'ALGORITMOS E ESTRUTURA DE DADOS': 'algoritmos_e_estruturas_de_dados', 'ARQUITETURA E ORGANIZACAO DE COMPUTADORES': 'arquitetura_e_organizacao_de_computadores', 'CIRCUITOS DIGITAIS': 'circuitos_digitais', 'LINGUAGENS DE PROGRAMACAO': 'linguagens_de_programacao', 'LINGUAGENS FORMAIS, AUTOMATOS E COMPUTABILIDADE': 'linguagens_formais_automatos_e_computabilidade', 'ORGANIZACAO DE ARQUIVOS E DADOS': 'organizacao_de_arquivos_e_dados', 'SISTEMAS OPERACIONAIS': 'sistemas_operacionais', 'TECNICAS DE PROGRAMACAO': 'tecnicas_de_programacao', 'TEORIA DOS GRAFOS': 'teoria_dos_grafos',
        'BANCO DE DADOS': 'banco_de_dados', 'COMPILADORES': 'compiladores', 'COMPUTACAO GRAFICA': 'computacao_grafica', 'ENGENHARIA DE SOFTWARE': 'engenharia_de_software', 'INTELIGENCIA ARTIFICIAL': 'inteligencia_artificial', 'PROCESSAMENTO DE IMAGENS': 'processamento_de_imagens', 'REDES DE COMPUTADORES': 'redes_de_computadores', 'SISTEMAS DISTRIBUIDOS': 'sistemas_distribuidos'
    }

    @staticmethod
    def _normalize_and_deduplicate(txt):
        if pd.isna(txt) or str(txt).strip() == "": return "NULL"
        txt = ''.join(c for c in unicodedata.normalize('NFD', str(txt)) if unicodedata.category(c) != 'Mn').strip().upper()
        words = txt.split()
        new_words = []
        for word in words:
            if not new_words or word != new_words[-1]: new_words.append(word)
        cleaned = " ".join(new_words)
        cleaned = cleaned.replace("REDES DE COMPUTADORES DE COMPUTADORES", "REDES DE COMPUTADORES")
        cleaned = cleaned.replace("CIRCUITOS DIGITAIS DIGITAIS", "CIRCUITOS DIGITAIS")
        return cleaned

    @classmethod
    def clean_data(cls, dataframe, columns):
        temp_df = dataframe.copy()
        mapping = {
            "ALGORITMOS E ALGORITMOS E ESTRUTURA DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS", "CIRCUITOS DIGITAIS DIGITAIS": "CIRCUITOS DIGITAIS", "REDES DE COMPUTADORES DE COMPUTADORES": "REDES DE COMPUTADORES", "ESTRUTURAS DE DADOS": "ALGORITMOS E ESTRUTURA DE DADOS", "LINGUAGENS FORMAIS E AUTOMATOS": "LINGUAGENS FORMAIS, AUTOMATOS E COMPUTABILIDADE", "ARQUITETURA DE COMPUTADORES": "ARQUITETURA E ORGANIZACAO DE COMPUTADORES"
        }
        cols_to_clean = [c for c in (['area_oficial'] + columns) if c in temp_df.columns]
        for col in cols_to_clean:
            temp_df[col] = temp_df[col].apply(cls._normalize_and_deduplicate)
            temp_df[col] = temp_df[col].replace(mapping, regex=True)
            temp_df[col] = temp_df[col].apply(cls._normalize_and_deduplicate)
        return temp_df

    @classmethod
    def process(cls, dataframe):
        possible_indices = ['ano', 'numero', 'area_oficial', 'grande_area', 'fonte_gabarito']
        metadata_cols = [c for c in possible_indices if c in dataframe.columns]
        if 'modelo' in dataframe.columns and 'modelo_output' in dataframe.columns:
            df = dataframe.pivot(index=metadata_cols, columns='modelo', values='modelo_output').reset_index()
            model_columns = [c for c in df.columns if c not in metadata_cols]
        else:
            df = dataframe.copy()
            model_columns = [c for c in dataframe.columns if c not in metadata_cols]
        df = cls.clean_data(df, model_columns)
        return df, model_columns


class PoscompMetrics:
    @staticmethod
    def calculate_cohen_kappa(y_true, y_pred):
        labels = np.unique(np.concatenate([y_true, y_pred]))
        n = len(y_true)
        po = np.sum(y_true == y_pred) / n
        pe = sum((np.sum(y_true == label) / n) * (np.sum(y_pred == label) / n) for label in labels)
        return 1.0 if pe == 1 else (po - pe) / (1 - pe)

    @staticmethod
    def calculate_metrics_per_class(y_true, y_pred, labels):
        res = {}
        for label in labels:
            tp = np.sum((y_true == label) & (y_pred == label))
            tn = np.sum((y_true != label) & (y_pred != label))
            fp = np.sum((y_true != label) & (y_pred == label))
            fn = np.sum((y_true == label) & (y_pred != label))
            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (p * r) / (p + r) if (p + r) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            res[label] = {'Precision': p, 'Recall': r, 'F1-Score': f1, 'Specificity': spec}
        return pd.DataFrame(res).T

class PoscompStatisticalAnalyzer:
    def __init__(self, df, model_columns, taxonomy):
        self.df = df
        self.model_columns = model_columns
        self.y_true = df['area_oficial'].values
        self.taxonomy = taxonomy
        self.human_micro_errors = None

    def extract_dynamic_human_errors(self, df_human, year):
        df_work = df_human[df_human['presença'].str.lower() == 's'].copy()
        if year is not None and 'ano' in df_work.columns: df_work = df_work[df_work['ano'] == year]
        q_counts = self.df['area_oficial'].value_counts()
        micro_errors = []
        mapping = PoscompDataProcessor.MICRO_AREA_MAPPING
        for topic, total_q in q_counts.items():
            if topic in mapping:
                human_col = mapping[topic]
                if human_col in df_work.columns:
                    mean_acertos = df_work[human_col].mean()
                    acc = mean_acertos / total_q if total_q > 0 else 0
                    micro_errors.append({'Topic': topic, 'Human_Error_Rate': 1.0 - acc})
        self.human_micro_errors = pd.DataFrame(micro_errors)

    def bootstrap_accuracy(self, model_name, n_iterations=1000, ci=0.95):
        y_pred = self.df[model_name].values
        scores = []
        n_samples = len(self.y_true)
        for _ in range(n_iterations):
            indices = np.random.randint(0, n_samples, n_samples)
            scores.append(np.sum(self.y_true[indices] == y_pred[indices]) / n_samples)
        lower, upper = np.percentile(scores, (1 - ci) / 2 * 100), np.percentile(scores, (1 - (1 - ci) / 2) * 100)
        return np.mean(scores), (lower, upper)

    def bootstrap_human_performance(self, df_human, year=None, area='Global', n_iterations=1000, ci=0.95):
        df_work = df_human[df_human['presença'].str.lower() == 's'].copy()
        if year is not None and 'ano' in df_work.columns: df_work = df_work[df_work['ano'] == year]
        mapping = {'MATHEMATICS': (['matematica'], 20.0), 'FUNDAMENTALS_COMP': (['fund_computacao'], 30.0), 'TECHNOLOGY_COMP': (['tec_computacao'], 20.0), 'Global': (['matematica', 'fund_computacao', 'tec_computacao'], 70.0)}
        if area not in mapping: raise ValueError(f"Área inválida. Escolha entre: {list(mapping.keys())}")
        cols, total_questions = mapping[area]
        accuracies = df_work[cols].sum(axis=1) / total_questions
        boot_means = []
        n_samples = len(accuracies)
        if n_samples == 0: return 0.0, (0.0, 0.0)
        for _ in range(n_iterations): boot_means.append(np.mean(np.random.choice(accuracies, size=n_samples, replace=True)))
        return np.mean(boot_means), (np.percentile(boot_means, (1 - ci) / 2 * 100), np.percentile(boot_means, (1 - (1 - ci) / 2) * 100))

    def get_frequency_analysis(self):
        mapa_macro = {t: m for m, ts in self.taxonomy.items() for t in ts}
        freq = self.df['area_oficial'].value_counts().reset_index()
        freq.columns = ['Topic', 'Question_Count']
        freq['Macro_Area'] = freq['Topic'].map(mapa_macro)
        total = freq['Question_Count'].sum()
        freq['Distribution (%)'] = ((freq['Question_Count'] / total) * 100).round(2)
        return freq[['Macro_Area', 'Topic', 'Question_Count', 'Distribution (%)']].sort_values(['Macro_Area', 'Question_Count'], ascending=[True, False])

    def get_tfe_ranking(self, model_name=None):
        """Calcula o erro para um modelo específico ou a média de todos."""
        cols_to_use = [model_name] if model_name else self.model_columns
        id_vars = [c for c in ['numero', 'area_oficial'] if c in self.df.columns]
        long_df = self.df.melt(id_vars=id_vars, value_vars=cols_to_use)
        long_df['correct'] = long_df['area_oficial'] == long_df['value']
        tfe = long_df.groupby('area_oficial')['correct'].apply(lambda x: (x == False).sum() / len(x)).reset_index()
        tfe.columns = ['Topic', 'TFE_Score']
        return tfe.sort_values(by='TFE_Score', ascending=False)

    def get_all_models_error_matrix(self):
        """Gera uma matriz cruzando Microárea (linhas) com cada Modelo e Humanos (colunas)."""
        long_df = self.df.melt(id_vars=['numero', 'area_oficial'], value_vars=self.model_columns, var_name='Model', value_name='Prediction')
        long_df['Error'] = long_df['area_oficial'] != long_df['Prediction']
        
        matrix = long_df.groupby(['area_oficial', 'Model'])['Error'].mean().unstack()
        matrix.index.name = 'Topic'
        
    
        if self.human_micro_errors is not None and not self.human_micro_errors.empty:
            human_series = self.human_micro_errors.set_index('Topic')['Human_Error_Rate']
            matrix['HUMANOS (Real)'] = human_series
            
        return matrix.fillna(0) 

    def get_difficulty_alignment(self, model_name):
        if self.human_micro_errors is None or self.human_micro_errors.empty:
            raise ValueError("Erro: Os dados humanos não foram carregados. Chame evaluator.load_human_baseline() primeiro.")
        tfe_modelos = self.get_tfe_ranking(model_name)
        erro_ia = tfe_modelos[['Topic', 'TFE_Score']].copy()
        alinhamento = pd.merge(erro_ia, self.human_micro_errors, on='Topic')
        alinhamento.rename(columns={'TFE_Score': 'AI_Error'}, inplace=True)
        correlacao = alinhamento['AI_Error'].corr(alinhamento['Human_Error_Rate'], method='spearman') if len(alinhamento) > 1 else 0.0
        return alinhamento, correlacao

    def get_performance_por_grande_area(self):
        mapa_macro = {t: m for m, ts in self.taxonomy.items() for t in ts}
        df_analise = self.df.copy()
        df_analise['Macro_Area'] = df_analise['area_oficial'].map(mapa_macro)
        resultados = {}
        for model in self.model_columns:
            acertos = (df_analise[model] == df_analise['area_oficial'])
            resultados[model.replace('_', ' ').upper()] = acertos.groupby(df_analise['Macro_Area']).mean()
        return pd.DataFrame(resultados).T

    def mcnemar_test(self, model_a, model_b):
        pred_a, pred_b = self.df[model_a], self.df[model_b]
        correct_a, correct_b = (pred_a == self.y_true), (pred_b == self.y_true)
        b, c = np.sum(correct_a & ~correct_b), np.sum(~correct_a & correct_b)
        if b + c == 0: return 0.0, 1.0
        stat = ((abs(b - c) - 1)**2) / (b + c)
        return stat, 1 - chi2.cdf(stat, 1)

class PoscompVisualizer:
    def __init__(self, df, model_columns, labels, human_stats=None):
        self.df = df; self.model_columns = model_columns; self.labels = labels; self.human_stats = human_stats

    def plot_all_models_error_heatmap(self, matrix, year_label=""):
        plt.figure(figsize=(16, 12))
        sns.heatmap(matrix, annot=True, fmt=".1%", cmap="Reds", cbar_kws={'label': 'Taxa de Erro'}, linewidths=.5)
        
        titulo = f'Mapa Panorâmico de Erros por Microárea ({year_label})' if year_label else 'Mapa Panorâmico de Erros por Microárea'
        plt.title(titulo, fontsize=18, fontweight='bold', pad=20)
        plt.ylabel('Microárea (Taxonomia Oficial)', fontsize=14)
        plt.xlabel('Inteligências Artificiais e Humanos', fontsize=14)
        plt.xticks(rotation=45, ha='right', fontsize=11)
        plt.yticks(fontsize=11)
        plt.tight_layout()
        plt.show()

    def plot_difficulty_alignment(self, df_alinhamento, model_name, correlacao):
        plt.figure(figsize=(12, 9))
        sns.scatterplot(data=df_alinhamento, x='Human_Error_Rate', y='AI_Error', s=120, color='#3498db', edgecolor='black')
        for i in range(df_alinhamento.shape[0]):
            plt.text(df_alinhamento['Human_Error_Rate'].iloc[i] + 0.01, df_alinhamento['AI_Error'].iloc[i], df_alinhamento['Topic'].iloc[i], fontsize=8, alpha=0.8)
        max_val = max(df_alinhamento['Human_Error_Rate'].max(), df_alinhamento['AI_Error'].max()) + 0.05
        plt.plot([0, max_val], [0, max_val], color='red', linestyle='--', alpha=0.5, label='Identidade (Humano = IA)')
        plt.title(f'Alinhamento de Dificuldade: Humanos vs {model_name}\nCorrelação Spearman: {correlacao:.3f}', fontsize=14, fontweight='bold')
        plt.xlabel('Taxa de Erro Humana', fontsize=12); plt.ylabel(f'Taxa de Erro do Modelo ({model_name})', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6); plt.legend(loc='upper left'); plt.tight_layout(); plt.show()

    def plot_micro_errors_bar(self, df_errors, x_col, y_col, title, color):
        df_sorted = df_errors.sort_values(by=y_col, ascending=False)
        plt.figure(figsize=(14, 10)); sns.set_style("whitegrid")
        ax = sns.barplot(data=df_sorted, x=y_col, y=x_col, color=color)
        plt.title(title, fontsize=16, fontweight='bold'); plt.xlabel('Taxa de Erro (%)', fontsize=12); plt.ylabel('Microárea', fontsize=12)
        for p in ax.patches:
            w = p.get_width()
            if pd.notna(w) and w > 0: ax.annotate(f'{w:.1%}', (w, p.get_y() + p.get_height() / 2.), ha='left', va='center', fontsize=10, xytext=(5, 0), textcoords='offset points')
        plt.xlim(0, df_sorted[y_col].max() * 1.15 if df_sorted[y_col].max() > 0 else 1.0); plt.tight_layout(); plt.show()

    def plot_comparacao_acuracia(self, save_path=False, output_dir=None):
        accuracies = {m.replace('_', ' ').upper(): (self.df[m] == self.df['area_oficial']).mean() for m in self.model_columns}
        df_plot = pd.DataFrame(list(accuracies.items()), columns=['modelo', 'Acurácia']).sort_values('Acurácia', ascending=False)
        plt.figure(figsize=(12, 6)); ax = sns.barplot(x='Acurácia', y='modelo', data=df_plot, palette='magma')
        for p in ax.patches: ax.text(p.get_width() + 0.01, p.get_y() + p.get_height()/2, f'{p.get_width():.1%}', va='center', fontweight='bold')
        plt.title('Accuracy Comparison between Models', fontsize=14, fontweight='bold')
        if save_path and output_dir: os.makedirs(output_dir, exist_ok=True); plt.savefig(os.path.join(output_dir, "comparativo_acuracia.png"), bbox_inches='tight', dpi=300)
        plt.show()

    def plot_confusion_matrix(self, model_name, normalize=False):
        matrix = pd.crosstab(self.df['area_oficial'], self.df[model_name]).reindex(index=self.labels, columns=self.labels, fill_value=0)
        if normalize: matrix = matrix.div(matrix.sum(axis=1), axis=0).fillna(0)
        plt.figure(figsize=(14, 12)); sns.heatmap(matrix, annot=True, fmt='.2f' if normalize else 'd', cmap='Blues', cbar=True)
        plt.title(f'Confusion Matrix: {model_name}', fontsize=16); plt.ylabel('True Class', fontsize=12); plt.xlabel('Predicted Class', fontsize=12); plt.xticks(rotation=90); plt.tight_layout(); plt.show()

    def plot_bar_performance_por_grande_area(self, tabela_frequencia):
        df_plot = tabela_frequencia.reset_index().melt(id_vars='index', var_name='Macro Area', value_name='Accuracy')
        df_plot.rename(columns={'index': 'Model'}, inplace=True)
        unique_models = df_plot['Model'].unique()
        custom_palette = {m: '#e74c3c' if m == 'HUMAN' else sns.color_palette("Paired", len(unique_models))[i] for i, m in enumerate(unique_models)}
        plt.figure(figsize=(14, 7)); ax = sns.barplot(data=df_plot, x='Macro Area', y='Accuracy', hue='Model', palette=custom_palette)
        plt.title('Comparative Accuracy of AI Models and Real Candidates by Macro Area', fontsize=16, fontweight='bold')
        plt.ylim(0, 1.1); plt.legend(title='Model', bbox_to_anchor=(1.05, 1), loc='upper left')
        for p in ax.patches:
            h = p.get_height()
            if pd.notna(h) and h > 0: ax.annotate(f'{h:.1%}', (p.get_x() + p.get_width() / 2., h), ha='center', va='bottom', fontsize=10, xytext=(0, 5), textcoords='offset points', rotation=90)
        plt.tight_layout(); plt.show()


class PoscompEvaluator:
    def __init__(self, dataframe):
        self.df, self.model_columns = PoscompDataProcessor.process(dataframe)
        self.y_true = self.df['area_oficial'].values
        self.labels = sorted(self.df['area_oficial'].unique())
        self.human_stats = None
        self.stats = PoscompStatisticalAnalyzer(self.df, self.model_columns, PoscompDataProcessor.TAXONOMY)
        self.viz = PoscompVisualizer(self.df, self.model_columns, self.labels)

    def load_human_baseline(self, df_human, year=None):
        if year is not None and 'ano' in df_human.columns: df_human = df_human[df_human['ano'] == year]
        df_present = df_human[df_human['presença'].str.lower() == 's'].copy() if 'presença' in df_human.columns else df_human.copy()
        
        acc_math = df_present['matematica'].mean() / 20.0
        acc_fund = df_present['fund_computacao'].mean() / 30.0
        acc_tech = df_present['tec_computacao'].mean() / 20.0
        self.human_stats = {'Global': (df_present['matematica'] + df_present['fund_computacao'] + df_present['tec_computacao']).mean() / 70.0, 'MATHEMATICS': acc_math, 'FUNDAMENTALS_COMP': acc_fund, 'TECHNOLOGY_COMP': acc_tech}
        self.viz.human_stats = self.human_stats
        
        self.stats.extract_dynamic_human_errors(df_present, year)
        return self.human_stats

    def calculate_all(self):
        summary = []
        for model in self.model_columns:
            y_pred = self.df[model].values
            m_df = PoscompMetrics.calculate_metrics_per_class(self.y_true, y_pred, self.labels)
            acc = np.sum(self.y_true == y_pred) / len(self.y_true)
            summary.append({
                'Model': model, 'Accuracy': acc, 'Hamming Loss': 1 - acc, 'Cohen Kappa': PoscompMetrics.calculate_cohen_kappa(self.y_true, y_pred),
                'Precision': m_df['Precision'].mean(), 'Recall': m_df['Recall'].mean(), 'F1-Score': m_df['F1-Score'].mean(), 'Specificity': m_df['Specificity'].mean()
            })
        return pd.DataFrame(summary).set_index('Model')

    def bootstrap_accuracy(self, model_name, n_iterations=1000, ci=0.95): return self.stats.bootstrap_accuracy(model_name, n_iterations, ci)
    def bootstrap_human_performance(self, df_human, year=None, area='Global', n_iterations=1000, ci=0.95): return self.stats.bootstrap_human_performance(df_human, year, area, n_iterations, ci)
    def get_frequency_analysis(self): return self.stats.get_frequency_analysis()
    def get_tfe_ranking(self, model_name=None): return self.stats.get_tfe_ranking(model_name)
    def compare_models_mcnemar(self, model_a, model_b): return self.stats.mcnemar_test(model_a, model_b)
    
    def get_performance_por_grande_area(self):
        tabela = self.stats.get_performance_por_grande_area()
        if self.human_stats: tabela.loc['HUMAN'] = pd.Series({k: self.human_stats.get(k, 0) for k in ['MATHEMATICS', 'FUNDAMENTALS_COMP', 'TECHNOLOGY_COMP']})
        return tabela

    def plot_human_micro_errors(self):
        if self.stats.human_micro_errors is None or self.stats.human_micro_errors.empty: raise ValueError("Erro: Chame load_human_baseline() primeiro!")
        self.viz.plot_micro_errors_bar(df_errors=self.stats.human_micro_errors, x_col='Topic', y_col='Human_Error_Rate', title='Taxa de Erro dos Humanos por Microárea (Calculado Dinamicamente)', color='#e74c3c')

    def plot_model_micro_errors(self, model_name):
        self.viz.plot_micro_errors_bar(df_errors=self.get_tfe_ranking(model_name), x_col='Topic', y_col='TFE_Score', title=f'Taxa de Erro do Modelo ({model_name}) por Microárea', color='#3498db')

    def plot_all_models_micro_errors(self, year_label=""):
        """Gera o mapa de calor cruzando todas as IAs e Humanos no ano analisado."""
        matrix = self.stats.get_all_models_error_matrix()
        self.viz.plot_all_models_error_heatmap(matrix, year_label)
        return matrix

    def plot_difficulty_alignment(self, model_name):
        alinhamento, correlacao = self.stats.get_difficulty_alignment(model_name)
        self.viz.plot_difficulty_alignment(alinhamento, model_name, correlacao)
        return alinhamento, correlacao
    
    def plot_comparacao_acuracia_modelos(self, save_path=False, output_dir=None): self.viz.plot_comparacao_acuracia(save_path, output_dir)
    def plot_confusion_matrix(self, model_name, normalize=False): self.viz.plot_confusion_matrix(model_name, normalize)
    def plot_bar_performance_por_grande_area(self):
        tabela = self.get_performance_por_grande_area()
        self.viz.plot_bar_performance_por_grande_area(tabela)
        return tabela