
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURAÇÕES
# ============================================================

EPISODE_FILE = "logs/sb3/episode_metrics.csv"
TRAINING_FILE = "logs/sb3/comparison_metrics.csv"

OUTPUT_DIR = "logs/sb3/training_plots"
ROLLING_WINDOW = 50

EXPERIMENT_NAMES = {
    1: "Padrão SB3",
    2: "3 camadas (256-128-64)",
    3: "4 camadas (512-256-128-64)",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CARREGAMENTO E PREPARAÇÃO
# ============================================================

def load_csv(path, required_columns, name):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} não encontrado: {path}")

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError(f"{name} está vazio: {path}")

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Colunas ausentes em {name}: {missing}"
        )

    return data


def convert_numeric(data, columns):
    for column in columns:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    return data


def experiment_label(index):
    return EXPERIMENT_NAMES.get(
        int(index),
        f"Experimento {index}"
    )


# ============================================================
# CARREGAR CSV DE EPISÓDIOS
# ============================================================

EPISODE_REQUIRED = [
    "experiment_index",
    "episode",
    "reward_total",
]

df = load_csv(
    EPISODE_FILE,
    EPISODE_REQUIRED,
    "CSV de episódios"
)

episode_numeric = [
    "experiment_index",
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
    "movement_distance",
]

df = convert_numeric(df, episode_numeric)

df = df.dropna(
    subset=["experiment_index", "episode", "reward_total"]
)

df["experiment_index"] = df["experiment_index"].astype(int)

df = df[
    df["experiment_index"].isin(EXPERIMENT_NAMES)
].copy()

df = df.sort_values(
    ["experiment_index", "global_step", "episode"],
    na_position="last"
).reset_index(drop=True)

if df.empty:
    raise ValueError(
        "Nenhum episódio válido dos experimentos 1, 2 ou 3."
    )

df["episode_order"] = (
    df.groupby("experiment_index").cumcount() + 1
)

print(
    f"[OK] Episódios carregados: {len(df)}"
)


# ============================================================
# CARREGAR CSV DE TREINAMENTO PPO
# ============================================================

TRAINING_REQUIRED = [
    "experiment_index",
    "timesteps",
    "total_updates",
]

training_df = None

if os.path.exists(TRAINING_FILE):

    training_df = pd.read_csv(TRAINING_FILE)

    if training_df.empty:
        print("[AVISO] CSV de treinamento está vazio.")
        training_df = None

    else:
        missing = [
            col for col in TRAINING_REQUIRED
            if col not in training_df.columns
        ]

        if missing:
            print(
                f"[AVISO] Colunas ausentes no CSV PPO: {missing}"
            )
            training_df = None

        else:
            training_numeric = [
                "experiment_index",
                "training_epoch",
                "timesteps",
                "total_updates",
                "ep_rew_mean",
                "ep_len_mean",
                "approx_kl",
                "entropy_loss",
                "policy_gradient_loss",
                "value_loss",
                "explained_variance",
                "clip_fraction",
                "loss",
            ]

            training_df = convert_numeric(
                training_df,
                training_numeric
            )

            training_df = training_df.dropna(
                subset=["experiment_index", "timesteps"]
            )

            training_df["experiment_index"] = (
                training_df["experiment_index"].astype(int)
            )

            training_df = training_df[
                training_df["experiment_index"].isin(
                    EXPERIMENT_NAMES
                )
            ].copy()

            training_df = training_df.sort_values(
                ["experiment_index", "timesteps"]
            )

            if training_df.empty:
                training_df = None

else:
    print(
        f"[AVISO] CSV PPO não encontrado: {TRAINING_FILE}"
    )


# ============================================================
# FUNÇÕES DE GRÁFICOS
# ============================================================

def save_plot(title, xlabel, ylabel, filename):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()
    print(f"[PLOT] {path}")


def plot_comparison(
    data,
    column,
    title,
    ylabel,
    filename,
    rolling=True,
    x_column="episode_order",
    xlabel="Episódio",
):
    if column not in data.columns:
        print(f"[IGNORADO] Coluna ausente: {column}")
        return

    valid = data.dropna(
        subset=[column, x_column, "experiment_index"]
    )

    if valid.empty:
        print(f"[IGNORADO] Sem dados para: {column}")
        return

    plt.figure(figsize=(13, 6))

    for index, group in valid.groupby("experiment_index"):
        group = group.sort_values(x_column)

        label = experiment_label(index)

        if rolling:
            plt.plot(
                group[x_column],
                group[column],
                alpha=0.18,
                linewidth=1,
                label=f"{label} - original"
            )

            mean = group[column].rolling(
                ROLLING_WINDOW,
                min_periods=1
            ).mean()

            plt.plot(
                group[x_column],
                mean,
                linewidth=2.5,
                label=f"{label} - média móvel"
            )
        else:
            plt.plot(
                group[x_column],
                group[column],
                linewidth=2,
                label=label
            )

    save_plot(title, xlabel, ylabel, filename)


# ============================================================
# RESUMO DOS EPISÓDIOS
# ============================================================

print("\nRESUMO COMPARATIVO")
print("=" * 70)

summary_rows = []

for index, group in df.groupby("experiment_index"):

    def total(column):
        return group[column].sum() if column in group else np.nan

    def average(column):
        return group[column].mean() if column in group else np.nan

    row = {
        "experiment_index": index,
        "experiment_name": experiment_label(index),
        "episodes": len(group),
        "total_steps": total("steps"),
        "final_global_step": group["global_step"].max()
        if "global_step" in group else np.nan,
        "mean_reward": average("reward_total"),
        "max_reward": group["reward_total"].max(),
        "mean_duration": average("duration"),
        "mean_score": average("score_gained"),
        "total_levels_passed": total("levels_passed"),
        "total_enemy_hits": total("enemy_hits"),
        "total_enemy_kills": total("enemy_kills"),
        "total_items": total("items_collected"),
        "total_deaths": total("deaths"),
        "total_shots": total("shots"),
        "total_stuck_seconds": total("stuck_seconds"),
        "total_movement_distance": total("movement_distance"),
    }

    summary_rows.append(row)

    print(f"\n{experiment_label(index)}")
    print("-" * 45)

    print(f"Episódios: {row['episodes']}")
    print(f"Steps: {row['total_steps']}")
    print(f"Recompensa média: {row['mean_reward']:.3f}")
    print(f"Maior recompensa: {row['max_reward']:.3f}")
    print(f"Duração média: {row['mean_duration']:.2f}s")
    print(f"Níveis concluídos: {row['total_levels_passed']}")
    print(f"Inimigos eliminados: {row['total_enemy_kills']}")
    print(f"Mortes: {row['total_deaths']}")

summary_df = pd.DataFrame(summary_rows)

summary_path = os.path.join(
    OUTPUT_DIR,
    "experiment_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

print(f"\n[CSV] Resumo: {summary_path}")


# ============================================================
# GRÁFICOS DOS EPISÓDIOS
# ============================================================

episode_plots = [
    ("reward_total", "Recompensa por episódio",
     "Recompensa", "01_reward.png"),

    ("duration", "Duração dos episódios",
     "Tempo (segundos)", "02_duration.png"),

    ("steps", "Steps por episódio",
     "Steps", "03_steps.png"),

    ("score_gained", "Pontuação por episódio",
     "Pontuação", "04_score.png"),

    ("levels_passed", "Níveis concluídos",
     "Níveis", "05_levels_passed.png"),

    ("consecutive_levels", "Níveis consecutivos",
     "Níveis", "06_consecutive_levels.png"),

    ("deaths", "Mortes por episódio",
     "Mortes", "07_deaths.png"),

    ("shots", "Disparos por episódio",
     "Disparos", "08_shots.png"),

    ("enemy_hits", "Inimigos atingidos",
     "Inimigos", "09_enemy_hits.png"),

    ("enemy_kills", "Inimigos eliminados",
     "Inimigos", "10_enemy_kills.png"),

    ("items_collected", "Itens coletados",
     "Itens", "11_items.png"),

    ("stuck_seconds", "Tempo preso",
     "Tempo (segundos)", "12_stuck.png"),

    ("movement_distance", "Distância percorrida",
     "Distância (pixels)", "13_movement_distance.png"),
]

for column, title, ylabel, filename in episode_plots:
    plot_comparison(
        df,
        column,
        title,
        ylabel,
        filename,
        rolling=True
    )


# ============================================================
# EFICIÊNCIA DOS DISPAROS
# ============================================================

if {"shots", "enemy_hits", "enemy_kills"}.issubset(df.columns):

    df["hit_rate"] = np.where(
        df["shots"] > 0,
        df["enemy_hits"] / df["shots"] * 100,
        np.nan
    )

    df["kill_rate"] = np.where(
        df["shots"] > 0,
        df["enemy_kills"] / df["shots"] * 100,
        np.nan
    )

    plt.figure(figsize=(13, 6))

    for index, group in df.groupby("experiment_index"):
        group = group.sort_values("episode_order")

        label = experiment_label(index)

        for column, suffix, style in [
            ("hit_rate", "acertos", "-"),
            ("kill_rate", "eliminações", "--"),
        ]:
            plt.plot(
                group["episode_order"],
                group[column].rolling(
                    ROLLING_WINDOW,
                    min_periods=1
                ).mean(),
                linestyle=style,
                linewidth=2,
                label=f"{label} - {suffix}"
            )

    save_plot(
        "Eficiência dos disparos",
        "Episódio",
        "Percentual (%)",
        "14_shooting_efficiency.png"
    )


# ============================================================
# MOTIVOS DE FINALIZAÇÃO
# ============================================================

if "end_reason" in df.columns:

    reasons = df.dropna(subset=["end_reason"])

    if not reasons.empty:
        counts = (
            reasons.groupby(["experiment_index", "end_reason"])
            .size()
            .unstack(fill_value=0)
        )

        counts.index = [
            experiment_label(index)
            for index in counts.index
        ]

        counts.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.8
        )

        plt.title("Motivos de finalização")
        plt.xlabel("Experimento")
        plt.ylabel("Episódios")
        plt.xticks(rotation=0)
        plt.grid(axis="y", alpha=0.3)
        plt.legend(title="Motivo")
        plt.tight_layout()

        path = os.path.join(
            OUTPUT_DIR,
            "15_end_reasons.png"
        )

        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[PLOT] {path}")


# ============================================================
# COMPARAÇÃO DE MÉDIAS
# ============================================================

mean_plots = [
    ("mean_reward", "Recompensa média", "16_mean_reward.png"),
    ("mean_duration", "Duração média", "17_mean_duration.png"),
    ("mean_score", "Pontuação média", "18_mean_score.png"),
]

for column, title, filename in mean_plots:
    if column not in summary_df.columns:
        continue

    values = summary_df.dropna(subset=[column])

    if values.empty:
        continue

    plt.figure(figsize=(10, 5))

    plt.bar(
        values["experiment_name"],
        values[column]
    )

    save_plot(
        title,
        "Experimento",
        title,
        filename
    )


# ============================================================
# MÉTRICAS DO PPO - CSV DE TREINAMENTO
# ============================================================

if training_df is not None:

    ppo_plots = [
        ("ep_rew_mean", "Recompensa média PPO",
         "19_ppo_reward.png"),

        ("ep_len_mean", "Comprimento médio PPO",
         "20_ppo_episode_length.png"),

        ("approx_kl", "Approximate KL",
         "21_approx_kl.png"),

        ("entropy_loss", "Entropy loss",
         "22_entropy_loss.png"),

        ("policy_gradient_loss", "Policy gradient loss",
         "23_policy_loss.png"),

        ("value_loss", "Value loss",
         "24_value_loss.png"),

        ("explained_variance", "Explained variance",
         "25_explained_variance.png"),

        ("clip_fraction", "Clip fraction",
         "26_clip_fraction.png"),

        ("loss", "Loss total",
         "27_total_loss.png"),
    ]

    for column, title, filename in ppo_plots:
        plot_comparison(
            training_df,
            column,
            f"PPO: {title}",
            title,
            filename,
            rolling=True,
            x_column="timesteps",
            xlabel="Timesteps de treinamento",
        )

else:
    print(
        "[AVISO] Gráficos PPO ignorados: "
        "não há dados válidos no CSV de treinamento."
    )


# ============================================================
# RESUMO DO TREINAMENTO PPO
# ============================================================

if training_df is not None:

    print("\nRESUMO DO TREINAMENTO PPO")
    print("=" * 70)

    for index, group in training_df.groupby("experiment_index"):
        print(f"\n{experiment_label(index)}")
        print(f"Atualizações: {group['total_updates'].max()}")
        print(f"Timesteps: {group['timesteps'].max()}")

        for column in [
            "approx_kl",
            "entropy_loss",
            "policy_gradient_loss",
            "value_loss",
            "explained_variance",
            "clip_fraction",
        ]:
            if column in group.columns:
                value = group[column].dropna()

                if not value.empty:
                    print(f"{column}: {value.iloc[-1]:.5f}")


# ============================================================
# FINALIZAÇÃO
# ============================================================

print("\n" + "=" * 65)
print("ANÁLISE FINALIZADA")
print("=" * 65)

print(f"Experimentos: {df['experiment_index'].nunique()}")
print(f"Episódios analisados: {len(df)}")
print(f"Gráficos e resumo: {OUTPUT_DIR}")

if training_df is not None:
    print(
        f"Registros de treinamento PPO: {len(training_df)}"
    )

print("\nArquivos gerados:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  {filename}")
