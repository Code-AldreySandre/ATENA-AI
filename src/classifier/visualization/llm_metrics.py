import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from math import pi
import os
from typing import List, Dict, Optional

# Configuração global de estilo 
sns.set_theme(style="whitegrid")
DEFAULT_PATH_FIGURE = "Results/figures/"

def _save_plot(save_path: bool, filename: str, output_dir: str):
    """Função auxiliar para salvar o gráfico se solicitado."""
    if save_path and filename:
        try:
            os.makedirs(output_dir, exist_ok=True)
            full_path = os.path.join(output_dir, filename)
            plt.savefig(full_path, bbox_inches='tight')
            print(f"Gráfico salvo em: {full_path}")
        except Exception as e:
            print(f"Erro ao salvar gráfico: {e}")

# Heatmap da Matriz de Confusão
def plot_heatmap_matriz_confusao(
    df: pd.DataFrame, 
    y_true_col: str, 
    y_pred_col: str, 
    title: Optional[str] = None,
    save_path: bool = False,
    output_dir: str = DEFAULT_PATH_FIGURE
):
    """Gera a matriz de confusão para um modelo específico."""
    
    
    df_validos = df.dropna(subset=[y_true_col, y_pred_col])
    
    
    labels = sorted(df_validos[y_true_col].unique())
    
    matriz_conf = confusion_matrix(
        df_validos[y_true_col], 
        df_validos[y_pred_col], 
        labels=labels
    )

   
    if not title:
        model_name = y_pred_col.split('_')[1].upper() if '_' in y_pred_col else y_pred_col.upper()
        title = f'Matriz de Confusão - {model_name}'

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        matriz_conf, 
        annot=True, 
        fmt='d', 
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(title)
    plt.xlabel('Resposta Predita')
    plt.ylabel('Resposta Correta')
    plt.tight_layout()

 
    filename = f"conf_matrix_{y_pred_col}.png"
    _save_plot(save_path, filename, output_dir)
    plt.show()


#  Gráfico de Barras: Comparação de Modelos 
def plot_comparacao_acuracia_modelos(
    df: pd.DataFrame, 
    model_cols: Dict[str, str], 
    save_path: bool = False,
    output_dir: str = DEFAULT_PATH_FIGURE
):
    """
    Plota a acurácia média de múltiplos modelos.
    
    Args:
        model_cols: Dicionário onde a chave é o nome da coluna no DF e o valor é o Label do gráfico.
                    Ex: {'correto_gpt': 'GPT-4', 'correto_llama': 'Llama 3'}
    """
    # Calcula médias 
    data = {}
    for col, label in model_cols.items():
        if col in df.columns:
            data[label] = df[col].mean()
        else:
            print(f"Aviso: Coluna '{col}' não encontrada no DataFrame.")

    plt.figure(figsize=(10, 6))
    barplot = sns.barplot(x=list(data.keys()), y=list(data.values()), hue=list(data.keys()), legend=False, palette="viridis")
    
    # Adiciona valores acima das barras
    for i, v in enumerate(data.values()):
        barplot.text(i, v + 0.01, f"{v:.2f}", ha='center', va='bottom')

    plt.title('Comparativo de Acurácia por Modelo')
    plt.ylim(0, 1.1) # 1.1 para dar espaço ao texto
    plt.ylabel('Acurácia Média')
    plt.tight_layout()

    _save_plot(save_path, "comparativo_acuracia_modelos.png", output_dir)
    plt.show()


# Gráfico de Barras Agrupado (Componente/Categoria) 
def plot_acuracia_por_componente(
    df: pd.DataFrame, 
    x_col: str, 
    y_col: str, 
    title: str = "Acurácia por Componente", 
    ylabel: str = "Acurácia", 
    xlabel: str = "Componente", 
    hue: Optional[str] = None, 
    save_path: bool = False,
    filename: str = "acuracia_componente.png",
    output_dir: str = DEFAULT_PATH_FIGURE
):
    plt.figure(figsize=(12, 6))
    
  
    sns.barplot(
        data=df,
        x=x_col,
        y=y_col,
        hue=hue if hue else x_col, 
        palette="magma"
    )
    
    plt.title(title, fontsize=16)
    plt.ylabel(ylabel, fontsize=12)
    plt.xlabel(xlabel, fontsize=12)
    plt.ylim(0, 1)
    
    if hue:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
    plt.tight_layout()
    _save_plot(save_path, filename, output_dir)
    plt.show()


# Distribuição de acertos por questão 
def plot_distribuicao_acertos_questao(
    df: pd.DataFrame, 
    cols_acertos: List[str], 
    col_questao_id: str = 'questao',
    save_path: bool = False,
    output_dir: str = DEFAULT_PATH_FIGURE
):
    """Mostra quantos modelos acertaram cada questão."""
    
    # Calcula soma de acertos por linha
    df_temp = df.copy()
    df_temp['total_acertos'] = df_temp[cols_acertos].sum(axis=1)
    
    max_acertos = len(cols_acertos)

    plt.figure(figsize=(14, 5))
    sns.lineplot(data=df_temp, x=col_questao_id, y='total_acertos', marker='o', color='purple')
    
    plt.title('Consistência dos Modelos por Questão')
    plt.xlabel('ID da Questão')
    plt.ylabel('Qtd. Modelos que Acertaram')
    plt.yticks(range(max_acertos + 1)) 
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    
    _save_plot(save_path, "distribuicao_acertos_questao.png", output_dir)
    plt.show()


# Radar Plot
def plot_radar_comparativo(
    df_agregado: pd.DataFrame, 
    cols_modelos: List[str], 
    labels_categorias: List[str], 
    title: str = "Comparativo Radar", 
    save_path: bool = False,
    filename: str = "radar_chart.png",
    output_dir: str = DEFAULT_PATH_FIGURE
):
    """
    Plota Gráfico Radar.
    OBS: 'df_agregado' deve ter o mesmo número de linhas que 'labels_categorias'.
    """
    N = len(labels_categorias)
    
    # Configuração dos ângulos
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1] # Fechar o círculo

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, polar=True)

    # Configura Eixos
    plt.xticks(angles[:-1], labels_categorias, color='grey', size=10)
    
    # Configura labels Y 
    ax.set_rlabel_position(0)
    plt.yticks([0.2, 0.4, 0.6, 0.8], ["0.2", "0.4", "0.6", "0.8"], color="grey", size=7)
    plt.ylim(0, 1)

    # Plotar cada modelo
    colors = sns.color_palette("bright", len(cols_modelos))
    
    for idx, modelo in enumerate(cols_modelos):
        if modelo not in df_agregado.columns:
            continue
            
        valores = df_agregado[modelo].tolist()
        valores += valores[:1] # Fechar o ciclo
        
        # Limpar nome para legenda
        label_limpo = modelo.split('_')[1].upper() if '_' in modelo else modelo.upper()
        
        ax.plot(angles, valores, linewidth=1, linestyle='solid', label=label_limpo, color=colors[idx])
        ax.fill(angles, valores, color=colors[idx], alpha=0.1)

    plt.title(title, size=16, y=1.1)
    plt.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
    
    _save_plot(save_path, filename, output_dir)
    plt.show()