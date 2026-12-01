
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURAÇÕES
# ==========================================

METRICS_FILE = "training_metrics.csv"
LOSS_FILE = "loss_metrics.csv"

OUTPUT_DIR = "training_plots"

ROLLING_WINDOW = 100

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

# Ordena pelas atualizações globais
df = df.sort_values("global_step").reset_index(drop=True)

# Remove possíveis linhas duplicadas
df = df.drop_duplicates(
    subset=["global_step"],
    keep="last"
)

# Verifica colunas necessárias
required_columns = [
    "global_step",
    "episode",
    "episode_step",
    "time",
    "reward_step",
    "reward_total",
    "score",
    "shots",
    "deaths",
    "levels_passed",
    "consecutive_levels",
    "best_streak",
    "stuck_seconds"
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

episode_summary = (
    df.groupby("episode", as_index=False)
    .last()
)

print("\nRESUMO DO TREINAMENTO")
print("=====================")

print(f"Atualizações registradas: {len(df)}")
print(f"Episódios registrados: {df['episode'].nunique()}")

print(
    f"Maior recompensa por atualização: "
    f"{df['reward_step'].max():.3f}"
)

print(
    f"Recompensa média por atualização: "
    f"{df['reward_step'].mean():.3f}"
)

print(
    f"Maior recompensa acumulada em episódio: "
    f"{episode_summary['reward_total'].max():.3f}"
)

print(
    f"Maior sequência de níveis: "
    f"{df['best_streak'].max()}"
)

print(
    f"Total de níveis concluídos: "
    f"{episode_summary['levels_passed'].sum()}"
)

# ==========================================
# FUNÇÃO PARA SALVAR GRÁFICOS
# ==========================================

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


# Eixo X comum
steps = df["global_step"]

# ==========================================
# 1. RECOMPENSA POR ATUALIZAÇÃO
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["reward_step"],
    alpha=0.25,
    label="Recompensa por atualização"
)

plt.plot(
    steps,
    df["reward_step"].rolling(
        ROLLING_WINDOW,
        min_periods=1
    ).mean(),
    linewidth=2,
    label=f"Média móvel ({ROLLING_WINDOW} atualizações)"
)

save_plot(
    "Evolução da recompensa por atualização",
    "Global Step",
    "Recompensa",
    "reward.png"
)

# ==========================================
# 2. RECOMPENSA ACUMULADA POR EPISÓDIO
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["reward_total"],
    alpha=0.6,
    label="Recompensa acumulada no episódio"
)

save_plot(
    "Recompensa acumulada durante os episódios",
    "Global Step",
    "Recompensa acumulada",
    "reward_total.png"
)

# ==========================================
# 3. PONTUAÇÃO
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["score"],
    alpha=0.5,
    label="Pontuação acumulada no episódio"
)

save_plot(
    "Evolução da pontuação",
    "Global Step",
    "Pontuação",
    "score.png"
)

# ==========================================
# 4. NÍVEIS CONCLUÍDOS
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["levels_passed"],
    alpha=0.5,
    label="Níveis concluídos no episódio"
)

plt.plot(
    steps,
    df["best_streak"],
    linewidth=2,
    label="Melhor sequência histórica"
)

save_plot(
    "Progressão nos níveis",
    "Global Step",
    "Quantidade de níveis",
    "levels.png"
)

# ==========================================
# 5. TEMPO DE SOBREVIVÊNCIA
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["time"],
    alpha=0.5,
    label="Tempo decorrido no episódio"
)

save_plot(
    "Tempo de sobrevivência",
    "Global Step",
    "Tempo (segundos)",
    "survival_time.png"
)

# ==========================================
# 6. MORTES
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["deaths"],
    alpha=0.5,
    label="Mortes no episódio"
)

save_plot(
    "Quantidade de mortes",
    "Global Step",
    "Mortes",
    "deaths.png"
)

# ==========================================
# 7. DISPAROS
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["shots"],
    alpha=0.5,
    label="Disparos no episódio"
)

save_plot(
    "Atividade de disparos",
    "Global Step",
    "Quantidade de disparos",
    "shots.png"
)

# ==========================================
# 8. TEMPO PRESO
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    steps,
    df["stuck_seconds"],
    alpha=0.5,
    label="Tempo preso no episódio"
)

save_plot(
    "Tempo em que o agente ficou preso",
    "Global Step",
    "Tempo (segundos)",
    "stuck.png"
)

# ==========================================
# 9. PERDA DO TREINAMENTO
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
print("Atualizações analisadas:", len(df))
print("Episódios analisados:", df["episode"].nunique())
print("Pasta:", OUTPUT_DIR)
