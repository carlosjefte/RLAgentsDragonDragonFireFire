
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURAÇÕES
# ==========================================

METRICS_FILE = "training_metrics.csv"
LOSS_FILE = "loss_metrics.csv"

OUTPUT_DIR = "training_plots"

ROLLING_WINDOW = 50

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# CARREGAR DADOS
# ==========================================

if not os.path.exists(METRICS_FILE):
    raise FileNotFoundError(
        f"Arquivo não encontrado: {METRICS_FILE}"
    )

df = pd.read_csv(METRICS_FILE)

if df.empty:
    raise ValueError("O arquivo CSV não possui dados.")

# Remove linhas sem identificação de episódio.
df = df.dropna(subset=["episode"])

# Converte as colunas numéricas explicitamente.
numeric_columns = [
    "episode",
    "global_step",
    "steps",
    "duration",
    "reward_total",
    "start_stage",
    "end_stage",
    "levels_passed",
    "score_gained",
    "shots",
    "deaths",
    "enemy_hits",
    "enemy_kills",
    "items_collected",
    "stuck_seconds",
    "consecutive_levels",
    "best_consecutive_levels",
    "movement_distance"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# Verifica se a recompensa foi interpretada corretamente.
if df["reward_total"].isna().any():
    print("Atenção: existem valores inválidos em reward_total:")
    print(df.loc[df["reward_total"].isna()].head())

    raise ValueError(
        "A coluna reward_total contém valores não numéricos. "
        "Verifique o cabeçalho e a quantidade de campos do CSV."
    )

# Mantém os registros na ordem em que foram gravados.
df = df.reset_index(drop=True)

# Validação das colunas.
required_columns = [
    "episode",
    "global_step",
    "steps",
    "duration",
    "reward_total",
    "end_reason",
    "start_stage",
    "end_stage",
    "levels_passed",
    "score_gained",
    "shots",
    "deaths",
    "enemy_hits",
    "enemy_kills",
    "items_collected",
    "stuck_seconds",
    "consecutive_levels",
    "best_consecutive_levels"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colunas ausentes no CSV: {missing_columns}"
    )

# ==========================================
# RESUMO DO TREINAMENTO
# ==========================================

print("\nRESUMO DO TREINAMENTO")
print("=====================")

print(f"Episódios registrados: {len(df)}")
print(f"Total de steps: {df['steps'].sum()}")
print(f"Global step final: {df['global_step'].max()}")

print(
    f"Maior recompensa por episódio: "
    f"{df['reward_total'].max():.3f}"
)

print(
    f"Recompensa média por episódio: "
    f"{df['reward_total'].mean():.3f}"
)

print(
    f"Maior sequência de níveis: "
    f"{df['best_consecutive_levels'].max()}"
)

print(
    f"Total de níveis concluídos: "
    f"{df['levels_passed'].sum()}"
)

print(
    f"Total de inimigos atingidos: "
    f"{df['enemy_hits'].sum()}"
)

print(
    f"Total de inimigos eliminados: "
    f"{df['enemy_kills'].sum()}"
)

print(
    f"Total de itens coletados: "
    f"{df['items_collected'].sum()}"
)

if "movement_distance" in df.columns:
    print(
        f"Distância total percorrida: "
        f"{df['movement_distance'].sum():.2f}"
    )
else:
    print("Distância total percorrida: não disponível")

print(
    f"Tempo total preso: "
    f"{df['stuck_seconds'].sum():.2f} segundos"
)

print("\nMOTIVOS DE FINALIZAÇÃO")
print(df["end_reason"].value_counts().to_string())

# ==========================================
# FUNÇÕES AUXILIARES
# ==========================================

episodes = range(1, len(df) + 1)

def save_plot(title, xlabel, ylabel, filename):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=150
    )

    plt.close()


def plot_metric(
    column,
    title,
    ylabel,
    filename,
    rolling=False
):
    plt.figure(figsize=(12, 5))

    plt.plot(
        episodes,
        df[column],
        alpha=0.35,
        label=column
    )

    if rolling:
        plt.plot(
            episodes,
            df[column].rolling(
                ROLLING_WINDOW,
                min_periods=1
            ).mean(),
            linewidth=2,
            label=f"Média móvel ({ROLLING_WINDOW} episódios)"
        )

    save_plot(
        title,
        "Episódio",
        ylabel,
        filename
    )


# ==========================================
# 1. RECOMPENSA TOTAL POR EPISÓDIO
# ==========================================

plot_metric(
    "reward_total",
    "Evolução da recompensa por episódio",
    "Recompensa",
    "reward.png",
    rolling=True
)

# ==========================================
# 2. DURAÇÃO DOS EPISÓDIOS
# ==========================================

plot_metric(
    "duration",
    "Duração dos episódios",
    "Tempo (segundos)",
    "duration.png",
    rolling=True
)

# ==========================================
# 3. QUANTIDADE DE STEPS
# ==========================================

plot_metric(
    "steps",
    "Quantidade de steps por episódio",
    "Steps",
    "steps.png",
    rolling=True
)

# ==========================================
# 4. PONTUAÇÃO
# ==========================================

plot_metric(
    "score_gained",
    "Pontuação obtida por episódio",
    "Pontuação",
    "score.png",
    rolling=True
)

# ==========================================
# 5. NÍVEIS CONCLUÍDOS
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    episodes,
    df["levels_passed"],
    alpha=0.4,
    label="Níveis concluídos"
)

plt.plot(
    episodes,
    df["consecutive_levels"],
    alpha=0.6,
    label="Sequência de níveis"
)

plt.plot(
    episodes,
    df["best_consecutive_levels"],
    linewidth=2,
    label="Melhor sequência histórica"
)

save_plot(
    "Progressão nos níveis",
    "Episódio",
    "Quantidade de níveis",
    "levels.png"
)

# ==========================================
# 6. MORTES
# ==========================================

plot_metric(
    "deaths",
    "Mortes por episódio",
    "Mortes",
    "deaths.png",
    rolling=True
)

# ==========================================
# 7. DISPAROS
# ==========================================

plot_metric(
    "shots",
    "Disparos por episódio",
    "Quantidade de disparos",
    "shots.png",
    rolling=True
)

# ==========================================
# 8. INIMIGOS ATINGIDOS E ELIMINADOS
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    episodes,
    df["enemy_hits"],
    alpha=0.5,
    label="Inimigos atingidos"
)

plt.plot(
    episodes,
    df["enemy_kills"],
    alpha=0.7,
    label="Inimigos eliminados"
)

save_plot(
    "Desempenho contra inimigos",
    "Episódio",
    "Quantidade",
    "enemies.png"
)

# ==========================================
# 9. ITENS COLETADOS
# ==========================================

plot_metric(
    "items_collected",
    "Itens coletados por episódio",
    "Itens",
    "items.png",
    rolling=True
)

# ==========================================
# 10. TEMPO PRESO
# ==========================================

plot_metric(
    "stuck_seconds",
    "Tempo em que o agente ficou preso",
    "Tempo (segundos)",
    "stuck.png",
    rolling=True
)

# ==========================================
# 11. DISTÂNCIA PERCORRIDA
# ==========================================


if "movement_distance" in df.columns:

    plot_metric(
        "movement_distance",
        "Distância percorrida por episódio",
        "Distância (pixels)",
        "movement_distance.png",
        rolling=True
    )

else:
    print(
        "Coluna movement_distance não encontrada. "
        "Gráfico de distância não gerado."
    )

# ==========================================
# 12. EFICIÊNCIA DOS DISPAROS
# ==========================================

plt.figure(figsize=(12, 5))

hit_rate = (
    df["enemy_hits"] / df["shots"].replace(0, float("nan"))
) * 100

kill_rate = (
    df["enemy_kills"] / df["shots"].replace(0, float("nan"))
) * 100

plt.plot(
    episodes,
    hit_rate,
    alpha=0.4,
    label="Taxa de acerto (%)"
)

plt.plot(
    episodes,
    kill_rate,
    alpha=0.6,
    label="Eliminações por disparo (%)"
)

save_plot(
    "Eficiência dos disparos",
    "Episódio",
    "Percentual (%)",
    "shooting_efficiency.png"
)

# ==========================================
# 13. MOTIVO DE FINALIZAÇÃO
# ==========================================

plt.figure(figsize=(9, 5))

end_reasons = df["end_reason"].value_counts()

plt.bar(
    end_reasons.index.astype(str),
    end_reasons.values,
    label="Episódios"
)

save_plot(
    "Motivos de finalização dos episódios",
    "Motivo",
    "Quantidade",
    "end_reasons.png"
)

# ==========================================
# 14. LOSS DO TREINAMENTO PPO
# ==========================================

if os.path.exists(LOSS_FILE):

    loss_df = pd.read_csv(LOSS_FILE)

    if "timestep" in loss_df.columns:

        loss_df = loss_df.sort_values("timestep")

        loss_columns = [
            col for col in [
                "policy_loss",
                "value_loss",
                "entropy_loss",
                "total_loss"
            ]
            if col in loss_df.columns
        ]

        if loss_columns:

            plt.figure(figsize=(12, 5))

            for column in loss_columns:
                plt.plot(
                    loss_df["timestep"],
                    loss_df[column],
                    label=column
                )

            save_plot(
                "Evolução das perdas do treinamento",
                "Timesteps",
                "Loss",
                "loss.png"
            )

        else:
            print("Nenhuma coluna de loss reconhecida.")

    else:
        print(
            "O arquivo de loss não possui a coluna timestep."
        )

else:
    print(
        "Arquivo loss_metrics.csv não encontrado. "
        "Gráfico de loss não gerado."
    )

# ==========================================
# FINALIZAÇÃO
# ==========================================

print("\nGRÁFICOS GERADOS COM SUCESSO!")
print("Episódios analisados:", len(df))
print("Pasta:", OUTPUT_DIR)
