
import argparse
import csv
import json
import math
import os
import pathlib
import sys

import numpy as np
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor

from godot_rl.core.utils import can_import
from godot_rl.wrappers.onnx.stable_baselines_export import export_model_as_onnx
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv


if can_import("ray"):
    print("WARNING: stable-baselines3 and ray[rllib] are not compatible")


# ============================================================
# ARGUMENTOS
# ============================================================

parser = argparse.ArgumentParser(allow_abbrev=False)

parser.add_argument("--env_path", default=None)
parser.add_argument("--experiment_dir", default="logs/sb3")
parser.add_argument("--experiment_name", default="dragon_experiment")

parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--resume_model_path", default=None)
parser.add_argument("--save_model_path", default=None)

parser.add_argument("--save_checkpoint_frequency", default=None, type=int)
parser.add_argument("--onnx_export_path", default=None)

parser.add_argument("--inference", action="store_true")
parser.add_argument("--viz", action="store_true")

parser.add_argument("--speedup", default=1, type=int)
parser.add_argument("--n_parallel", default=1, type=int)

parser.add_argument("--max_episodes_per_experiment", default=None, type=int)
parser.add_argument("--max_epochs_per_experiment", default=None, type=int)

parser.add_argument("--n_steps", default=1024, type=int)
parser.add_argument("--n_epochs", default=10, type=int)
parser.add_argument("--batch_size", default=256, type=int)

parser.add_argument(
    "--stop_signal_path",
    default="logs/stop_training.flag"
)

parser.add_argument(
    "--csv_path",
    default="logs/sb3/comparison_metrics.csv",
    help="CSV das métricas de treinamento do PPO."
)

parser.add_argument(
    "--episode_csv_path",
    default="logs/sb3/episode_metrics.csv",
    help="CSV das métricas individuais dos episódios."
)

parser.add_argument("--target_level", default=None, type=int)
parser.add_argument("--export_level_interval", default=None, type=int)

args, extras = parser.parse_known_args()

STOP_REQUESTED = False


# ============================================================
# EXPERIMENTOS
# ============================================================

EXPERIMENTS = [
    {
        "index": 1,
        "name": "default",
        "description": "Rede padrão SB3",
        "policy_kwargs": None,
    },
    {
        "index": 2,
        "name": "three_layers",
        "description": "256-128-64",
        "policy_kwargs": {
            "net_arch": {
                "pi": [256, 128, 64],
                "vf": [256, 128, 64],
            }
        },
    },
    {
        "index": 3,
        "name": "four_layers",
        "description": "512-256-128-64",
        "policy_kwargs": {
            "net_arch": {
                "pi": [512, 256, 128, 64],
                "vf": [512, 256, 128, 64],
            }
        },
    },
]


# ============================================================
# COLUNAS DOS CSVs
# ============================================================

TRAINING_COLUMNS = [
    "experiment_index",
    "experiment_name",
    "architecture",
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

TRAINING_METRICS = [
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

EPISODE_COLUMNS = [
    "experiment_index",
    "experiment_name",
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
    "best_consecutive_levels",
    "movement_distance",
]


# ============================================================
# FUNÇÕES CSV
# ============================================================

def create_csv(path, columns):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        csv.DictWriter(file, fieldnames=columns).writeheader()

    print(f"[CSV] Criado: {path}")


def save_training_row(path, row):
    clean = dict(row)
    has_metrics = False

    for column in TRAINING_METRICS:
        try:
            value = float(clean.get(column, ""))

            if math.isfinite(value):
                clean[column] = value
                has_metrics = True
            else:
                clean[column] = ""

        except (TypeError, ValueError):
            clean[column] = ""

    if not has_metrics:
        return

    with open(path, "a", newline="", encoding="utf-8-sig") as file:
        csv.DictWriter(
            file,
            fieldnames=TRAINING_COLUMNS
        ).writerow(clean)


def save_episode_row(path, row):
    clean = dict(row)

    for column in EPISODE_COLUMNS:
        value = clean.get(column)

        if isinstance(value, (int, float)):
            if not math.isfinite(value):
                clean[column] = ""

    data_columns = [
        column for column in EPISODE_COLUMNS
        if column not in (
            "experiment_index",
            "experiment_name",
            "episode",
        )
    ]

    if not any(
        clean.get(column) not in (None, "")
        for column in data_columns
    ):
        return False

    with open(path, "a", newline="", encoding="utf-8-sig") as file:
        csv.DictWriter(
            file,
            fieldnames=EPISODE_COLUMNS
        ).writerow(clean)

    return True


# ============================================================
# PPO COM CAPTURA DAS MÉTRICAS
# ============================================================

class MetricsPPO(PPO):

    def train(self):
        super().train()

        # Não armazenamos callbacks ou ambientes dentro do modelo.
        # Apenas dados simples, que podem ser serializados.
        metrics_path = getattr(
            self,
            "metrics_csv_path",
            None
        )

        experiment = getattr(
            self,
            "metrics_experiment",
            None
        )

        if metrics_path is None or experiment is None:
            return

        updates = int(self._n_updates)

        values = self.logger.name_to_value

        logger_keys = {
            "ep_rew_mean": "rollout/ep_rew_mean",
            "ep_len_mean": "rollout/ep_len_mean",
            "approx_kl": "train/approx_kl",
            "entropy_loss": "train/entropy_loss",
            "policy_gradient_loss": "train/policy_gradient_loss",
            "value_loss": "train/value_loss",
            "explained_variance": "train/explained_variance",
            "clip_fraction": "train/clip_fraction",
            "loss": "train/loss",
        }

        row = {
            "experiment_index": experiment["index"],
            "experiment_name": experiment["name"],
            "architecture": experiment["description"],
            "training_epoch": updates // self.n_epochs,
            "timesteps": self.num_timesteps,
            "total_updates": updates,
        }

        for column, key in logger_keys.items():
            row[column] = values.get(key, "")

        save_training_row(metrics_path, row)


# ============================================================
# MÉTRICAS DOS EPISÓDIOS
# ============================================================

class EpisodeMetricsCallback(BaseCallback):
    def __init__(self, csv_path, experiment_index, experiment_name, verbose=0):
        super().__init__(verbose)

        self.csv_path = csv_path
        self.experiment_index = experiment_index
        self.experiment_name = experiment_name

        self.episode_count = 0
        self.processed_episodes = set()

    def _init_callback(self):
        directory = os.path.dirname(self.csv_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        print(f"[CSV] Episódios registrados em: {self.csv_path}")

    def _extract_metrics(self, info):
        if not isinstance(info, dict):
            return None

        # Procura os dados em diferentes estruturas do VecEnv.
        candidates = [
            info,
            info.get("final_info"),
            info.get("terminal_info"),
        ]

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue

            metrics = candidate.get("episode_metrics")

            if isinstance(metrics, dict):
                return metrics

            # Algumas versões podem entregar as métricas diretamente.
            if "reward_total" in candidate and "end_reason" in candidate:
                return candidate

        return None

    def _episode_fingerprint(self, metrics, env_index):
        """
        Identifica um episódio usando os dados efetivamente recebidos.
        Não depende apenas do contador interno do Godot.
        """
        return (
            env_index,
            metrics.get("global_step"),
            metrics.get("steps"),
            metrics.get("duration"),
            metrics.get("reward_total"),
            metrics.get("end_reason"),
        )

    def _on_step(self):
        dones = self.locals.get("dones")

        if dones is None:
            return True

        infos = self.locals.get("infos", [])

        for i, done in enumerate(dones):
            if not bool(done):
                continue

            if i >= len(infos):
                continue

            metrics = self._extract_metrics(infos[i])

            if metrics is None:
                print(
                    f"[WARN] Episódio concluído no ambiente {i}, "
                    "mas episode_metrics não foi encontrado."
                )
                continue

            fingerprint = self._episode_fingerprint(metrics, i)

            if fingerprint in self.processed_episodes:
                continue

            self.processed_episodes.add(fingerprint)
            self.episode_count += 1

            row = {
                "experiment_index": self.experiment_index,
                "experiment_name": self.experiment_name,
                "episode": self.episode_count,
                "global_step": metrics.get("global_step"),
                "steps": metrics.get("steps"),
                "duration": metrics.get("duration"),
                "reward_total": metrics.get("reward_total"),
                "end_reason": metrics.get("end_reason"),
                "start_stage": metrics.get("start_stage"),
                "end_stage": metrics.get("end_stage", metrics.get("stage")),
                "levels_passed": metrics.get("levels_passed"),
                "score_gained": metrics.get("score_gained", metrics.get("score")),
                "shots": metrics.get("shots"),
                "deaths": metrics.get("deaths"),
                "enemy_hits": metrics.get("enemy_hits"),
                "enemy_kills": metrics.get("enemy_kills"),
                "items_collected": metrics.get("items_collected", metrics.get("items")),
                "stuck_seconds": metrics.get("stuck_seconds"),
                "consecutive_levels": metrics.get("consecutive_levels"),
                "best_consecutive_levels": metrics.get("best_consecutive_levels"),
                "movement_distance": metrics.get("movement_distance"),
            }

            file_exists = os.path.isfile(self.csv_path)

            with open(
                self.csv_path,
                "a",
                newline="",
                encoding="utf-8-sig"
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=EPISODE_COLUMNS
                )

                if not file_exists or os.path.getsize(self.csv_path) == 0:
                    writer.writeheader()

                writer.writerow(row)

            print(
                f"[EPISÓDIO] {self.experiment_name} | "
                f"Nº {self.episode_count} | "
                f"Passos: {metrics.get('steps')} | "
                f"Recompensa: {metrics.get('reward_total')}"
            )

        return True


# ============================================================
# PARADA PELO GODOT
# ============================================================

class StopTrainingCallback(BaseCallback):

    def __init__(self, signal_path, verbose=1):
        super().__init__(verbose)

        self.signal_path = os.path.abspath(signal_path)

    def _on_step(self):
        global STOP_REQUESTED

        if os.path.isfile(self.signal_path):
            print("[PARADA] Sinal recebido do Godot.")

            STOP_REQUESTED = True

            try:
                os.remove(self.signal_path)
            except OSError as error:
                print(
                    f"[WARN] Não foi possível remover o sinal: {error}"
                )

            return False

        return True


# ============================================================
# LIMITE DE EPISÓDIOS
# ============================================================

class EpisodeLimitCallback(BaseCallback):

    def __init__(
        self,
        max_episodes,
        export_dir,
        experiment_name,
        verbose=1,
    ):
        super().__init__(verbose)

        self.max_episodes = max_episodes
        self.export_dir = export_dir
        self.experiment_name = experiment_name

        self.completed_episodes = 0
        self.exported = False

        # Estado anterior de cada ambiente.
        self.previous_dones = None

        os.makedirs(export_dir, exist_ok=True)

    def _on_step(self):
        dones = self.locals.get("dones")

        if dones is None:
            return True

        dones = np.asarray(dones, dtype=bool).reshape(-1)

        # Inicializa o estado dos ambientes.
        if self.previous_dones is None:
            self.previous_dones = np.zeros_like(dones, dtype=bool)

        # Proteção caso a quantidade de ambientes mude.
        if len(self.previous_dones) != len(dones):
            self.previous_dones = np.zeros_like(dones, dtype=bool)

        # Conta somente a transição False -> True.
        newly_completed = np.logical_and(
            dones,
            np.logical_not(self.previous_dones)
        )

        new_count = int(np.sum(newly_completed))

        if new_count > 0:
            self.completed_episodes += new_count

            print(
                f"[CONTADOR] {self.experiment_name}: "
                f"{self.completed_episodes}/{self.max_episodes} "
                f"episódios concluídos."
            )

        # Atualiza o estado para a próxima chamada.
        self.previous_dones = dones.copy()

        if self.completed_episodes >= self.max_episodes:

            print(
                f"[LIMITE] {self.experiment_name}: "
                f"{self.completed_episodes} episódios concluídos."
            )

            if not self.exported:
                self._export_onnx()
                self.exported = True

            return False

        return True

    def _export_onnx(self):
        filename = os.path.join(
            self.export_dir,
            f"model_{self.experiment_name}_"
            f"{self.completed_episodes}_episodes.onnx"
        )

        print(f"[ONNX] Exportando: {filename}")

        export_model_as_onnx(
            self.model,
            filename
        )


# ============================================================
# EXPORTAÇÃO POR NÍVEL
# ============================================================

class LevelExportCallback(BaseCallback):

    def __init__(
        self,
        export_dir,
        target_level=None,
        export_level_interval=None,
        verbose=0,
    ):
        super().__init__(verbose)

        self.export_dir = export_dir
        self.target_level = target_level
        self.export_level_interval = export_level_interval

        self.max_level_reached = 0
        self.last_exported_milestone = 0

        os.makedirs(export_dir, exist_ok=True)

    def _on_step(self):
        for info in self.locals.get("infos", []):

            if not isinstance(info, dict):
                continue

            level = info.get(
                "level",
                info.get("current_level", 0)
            )

            if (
                level == 0
                and isinstance(info.get("diagnostic_data"), dict)
            ):
                level = info["diagnostic_data"].get("level", 0)

            try:
                level = int(level)
            except (TypeError, ValueError):
                continue

            if level <= 0:
                continue

            self.max_level_reached = max(
                self.max_level_reached,
                level
            )

            if self.export_level_interval:
                milestone = (
                    level // self.export_level_interval
                ) * self.export_level_interval

                if (
                    milestone > self.last_exported_milestone
                    and milestone > 0
                ):
                    self.last_exported_milestone = milestone
                    self._export(milestone)

            if (
                self.target_level is not None
                and level >= self.target_level
            ):
                print(
                    f"[NÍVEL] Alvo {self.target_level} alcançado."
                )

                self._export(level)
                return False

        return True

    def _export(self, level):
        filename = os.path.join(
            self.export_dir,
            f"model_level_{level}.onnx"
        )

        print(f"[ONNX] Exportando: {filename}")

        export_model_as_onnx(
            self.model,
            filename
        )

        metrics = {
            "best_level_reached": self.max_level_reached,
            "exported_level": level,
            "timesteps": self.num_timesteps,
            "n_updates": self.model._n_updates,
        }

        for key, value in self.model.logger.name_to_value.items():
            try:
                metrics[key] = float(value)
            except (TypeError, ValueError):
                pass

        metrics_path = os.path.join(
            self.export_dir,
            f"metrics_level_{level}.json"
        )

        with open(metrics_path, "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=4)

        print(f"[JSON] Métricas salvas: {metrics_path}")


# ============================================================
# AMBIENTE GODOT
# ============================================================

env = StableBaselinesGodotEnv(
    env_path=args.env_path,
    show_window=args.viz,
    n_parallel=args.n_parallel,
    speedup=args.speedup,
)

# Compatibilidade com versões do wrapper sem seed().
env.seed = lambda seed=None: [None] * env.num_envs

env = VecMonitor(env)

POLICY_NAME = (
    "MultiInputPolicy"
    if isinstance(env.observation_space, spaces.Dict)
    else "MlpPolicy"
)

print(f"[INFO] Política: {POLICY_NAME}")
print(f"[INFO] Observações: {env.observation_space}")


# ============================================================
# DIRETÓRIOS
# ============================================================

experiment_dir = pathlib.Path(args.experiment_dir)
experiment_dir.mkdir(parents=True, exist_ok=True)

stop_signal_path = os.path.abspath(args.stop_signal_path)

os.makedirs(
    os.path.dirname(stop_signal_path) or ".",
    exist_ok=True
)

if os.path.isfile(stop_signal_path):
    os.remove(stop_signal_path)

export_root = pathlib.Path(
    args.onnx_export_path or experiment_dir / "onnx_exports"
)


# ============================================================
# CALLBACKS
# ============================================================

def make_callbacks(experiment):

    callbacks = [
        EpisodeMetricsCallback(
            csv_path=args.episode_csv_path,
            experiment_index=experiment["index"],
            experiment_name=experiment["name"],
        ),

        StopTrainingCallback(
            stop_signal_path
        ),
    ]

    export_dir = export_root / experiment["name"]

    if args.max_episodes_per_experiment is not None:
        callbacks.append(
            EpisodeLimitCallback(
                args.max_episodes_per_experiment,
                str(export_dir),
                experiment["name"],
            )
        )

    if args.save_checkpoint_frequency:
        checkpoint_dir = (
            experiment_dir
            / f"{args.experiment_name}_{experiment['name']}_checkpoints"
        )

        checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        callbacks.append(
            CheckpointCallback(
                save_freq=max(
                    args.save_checkpoint_frequency // env.num_envs,
                    1
                ),
                save_path=str(checkpoint_dir),
                name_prefix=experiment["name"],
            )
        )

    if (
        args.target_level is not None
        or args.export_level_interval is not None
    ):
        callbacks.append(
            LevelExportCallback(
                str(export_dir),
                target_level=args.target_level,
                export_level_interval=args.export_level_interval,
            )
        )

    return CallbackList(callbacks)


# ============================================================
# SALVAMENTO DO MODELO
# ============================================================

def save_experiment_model(model, experiment):

    if args.save_model_path:
        base_path = pathlib.Path(args.save_model_path)

        if len(EXPERIMENTS) > 1:
            model_path = (
                base_path.parent
                / f"{base_path.stem}_{experiment['name']}"
                .replace("\\", "/")
            )
        else:
            model_path = base_path

    else:
        model_path = (
            pathlib.Path(args.experiment_dir)
            / "models"
            / experiment["name"]
            / f"model_{experiment['name']}"
        )

    model_path = pathlib.Path(model_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # SB3 exclui o ambiente da serialização automaticamente.
    # Não chamar model.set_env(None).
    model.save(str(model_path))

    print(f"[MODEL] Modelo salvo: {model_path}.zip")


# ============================================================
# TREINAMENTO
# ============================================================

def train_experiment(experiment):

    print("\n" + "=" * 60)

    print(
        f"EXPERIMENTO {experiment['index']}/{len(EXPERIMENTS)}: "
        f"{experiment['name']}"
    )

    print(f"Arquitetura: {experiment['description']}")

    print("=" * 60)

    marker_path = experiment_dir / "current_experiment.txt"

    marker_path.write_text(
        f"{experiment['index']}:{experiment['name']}",
        encoding="utf-8"
    )

    model_kwargs = {
        "policy": POLICY_NAME,
        "env": env,
        "learning_rate": 0.0001,
        "ent_coef": 0.005,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.n_epochs,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "max_grad_norm": 0.5,
        "verbose": 2,
        "tensorboard_log": str(experiment_dir / "tensorboard"),
        "seed": args.seed,
    }

    if experiment["policy_kwargs"] is not None:
        model_kwargs["policy_kwargs"] = experiment["policy_kwargs"]

    model = MetricsPPO(**model_kwargs)

    # São apenas strings e dicionários simples.
    # Não armazenar callback ou ambiente no modelo.
    model.metrics_csv_path = args.csv_path

    model.metrics_experiment = {
        "index": experiment["index"],
        "name": experiment["name"],
        "description": experiment["description"],
    }

    callbacks = make_callbacks(experiment)

    if args.max_epochs_per_experiment is not None:
        total_timesteps = (
            args.max_epochs_per_experiment
            * args.n_steps
            * env.num_envs
        )
    else:
        total_timesteps = sys.maxsize

    print(f"[INFO] Timesteps: {total_timesteps}")
    print(f"[INFO] n_steps: {args.n_steps}")
    print(f"[INFO] n_epochs: {args.n_epochs}")
    print(f"[INFO] batch_size: {args.batch_size}")

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            tb_log_name=(
                f"{args.experiment_name}_{experiment['name']}"
            ),
            reset_num_timesteps=True,
        )

    except KeyboardInterrupt:
        global STOP_REQUESTED

        STOP_REQUESTED = True

        print("[INFO] Treinamento interrompido pelo teclado.")

    except (ConnectionError, ConnectionResetError) as error:
        STOP_REQUESTED = True

        print(
            f"[ERRO] Conexão com Godot interrompida: {error}"
        )

    finally:
        try:
            save_experiment_model(
                model,
                experiment
            )
        except Exception as error:
            print(
                f"[ERRO] Não foi possível salvar o modelo: {error}"
            )

    return model


# ============================================================
# INFERÊNCIA
# ============================================================

def run_inference():

    if not args.resume_model_path:
        raise ValueError(
            "O modo inference exige --resume_model_path."
        )

    model = PPO.load(
        args.resume_model_path,
        env=env
    )

    obs = env.reset()

    print(
        "[INFO] Inferência iniciada. Use Ctrl+C para parar."
    )

    try:
        while True:
            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, rewards, dones, infos = env.step(action)

    except KeyboardInterrupt:
        print("[INFO] Inferência interrompida.")


# ============================================================
# EXECUÇÃO PRINCIPAL
# ============================================================

def main():

    global STOP_REQUESTED

    try:

        if args.inference:
            run_inference()
            return

        if args.resume_model_path:
            raise ValueError(
                "Para comparar arquiteturas, inicie modelos novos. "
                "Use --resume_model_path apenas com --inference."
            )

        if args.max_episodes_per_experiment is not None:
            if args.max_episodes_per_experiment <= 0:
                raise ValueError(
                    "O limite de episódios deve ser positivo."
                )

        if args.max_epochs_per_experiment is not None:
            if args.max_epochs_per_experiment <= 0:
                raise ValueError(
                    "O limite de épocas deve ser positivo."
                )

        if min(
            args.n_steps,
            args.n_epochs,
            args.batch_size
        ) <= 0:
            raise ValueError(
                "n_steps, n_epochs e batch_size devem ser positivos."
            )

        if (
            args.n_steps * env.num_envs
        ) % args.batch_size != 0:
            raise ValueError(
                "n_steps * n_parallel deve ser divisível por batch_size."
            )

        if args.save_checkpoint_frequency is not None:
            if args.save_checkpoint_frequency <= 0:
                raise ValueError(
                    "A frequência de checkpoint deve ser positiva."
                )

        # Cria os dois arquivos independentes.
        create_csv(
            args.csv_path,
            TRAINING_COLUMNS
        )

        create_csv(
            args.episode_csv_path,
            EPISODE_COLUMNS
        )

        for experiment in EXPERIMENTS:

            if STOP_REQUESTED:
                break

            model = train_experiment(experiment)

            del model

            if STOP_REQUESTED:
                print(
                    "[INFO] Experimentos restantes cancelados."
                )
                break

        print("\n" + "=" * 60)
        print("TREINAMENTO FINALIZADO")
        print(f"Treinamento: {args.csv_path}")
        print(f"Episódios:   {args.episode_csv_path}")
        print("=" * 60)

    finally:

        print("[INFO] Fechando ambiente.")

        try:
            env.close()

        except Exception as error:
            print(
                f"[WARN] Erro ao fechar ambiente: {error}"
            )


if __name__ == "__main__":
    main()
