# Dragon Dragon Fire Fire — Projeto Integrador II

Análise comparativa de arquiteturas neurais para controle de um agente em um jogo 2D, utilizando **Proximal Policy Optimization (PPO)** e Godot RL Agents.

O repositório reúne o ambiente de jogo, scripts de treinamento, modelos exportados e registros experimentais. O estudo compara a rede padrão do Stable-Baselines3 com duas arquiteturas mais profundas de política e valor.

> **Relatório executável:** [Relatorio_Dragon_Dragon_Fire_Fire.ipynb](Relatorio_Dragon_Dragon_Fire_Fire.ipynb) — documentação técnica, código de análise, gráficos e interpretações próximas aos respectivos resultados.

## 1. Objetivos

- Integrar um agente de aprendizado por reforço ao ambiente de jogo.
- Comparar três arquiteturas de redes neurais com PPO.
- Analisar recompensa, pontuação, progressão, sobrevivência, combate e diagnósticos de otimização.
- Permitir a reprodução da análise a partir dos registros originais.

## 2. Tecnologias

| Tecnologia | Papel |
|---|---|
| Godot 4.7 (GL Compatibility) | Engine declarada em `project.godot`; versão do jogo 1.1.0 |
| GDScript | Cenas, lógica de jogo, controlador de IA e integração |
| C# / ONNX | Componentes de inferência do plugin |
| Python | Treinamento e análise |
| Godot RL Agents 0.8.2 | Comunicação Godot–Python (versão em `requirements.txt`) |
| Stable-Baselines3 2.4.0 | Implementação de PPO |
| Gymnasium, PyTorch | Interface de ambiente e redes neurais |
| Pandas, NumPy, Matplotlib, Jupyter | Análise reprodutível dos resultados |

## 3. Estrutura do repositório

A árvore representa os caminhos reais do ZIP original, resumindo os diretórios e acrescentando o notebook e este README na raiz. Ambientes virtuais e caches foram omitidos da representação.

```text
.
├── README.md                                      # Este documento (novo)
├── Relatorio_Dragon_Dragon_Fire_Fire.ipynb           # Relatório executável (novo)
├── .gitignore
├── DragonDragonFireFire/
│   ├── README.md                                  # README original e créditos
│   ├── LICENSE
│   ├── get_butler.sh
│   └── src/
│       ├── project.godot                          # Projeto Godot
│       ├── default_bus_layout.tres
│       ├── export_presets.cfg
│       ├── addons/godot_rl_agents/                 # Integração RL e ONNX
│       ├── autoloads/                            # Estado e serviços globais
│       ├── game_root/                            # Inicialização e cenas
│       ├── title_screen/                         # Tela inicial
│       ├── game_scene/                           # Partida e tempo
│       ├── player/                               # Personagem e controlador IA
│       ├── enemies/                              # Inimigos
│       ├── stages/                               # Fases
│       ├── geometry/                             # Plataformas e blocos
│       ├── burn/                                 # Combustão
│       ├── projectiles/                          # Projéteis
│       ├── collectibles/                         # Itens coletáveis
│       ├── effects/                              # Efeitos visuais
│       ├── physics_behaviors/                    # Comportamentos físicos
│       ├── ui/                                   # Menus e HUD
│       ├── end_screen/                           # Encerramento e recordes
│       ├── static_config/, types/                 # Constantes e tipos
│       ├── shaders/, themes/                      # Apresentação visual
│       └── assets/                               # Recursos gráficos e áudio
└── python/
    ├── requirements.txt                           # Dependências registradas
    ├── stable_baselines3_example.py                # Treinamento PPO
    ├── plot_training.py                           # Gráficos originais
    ├── group_plots.py                             # Agrupamento de gráficos
    ├── merge_onnx.py                              # Consolidação ONNX
    └── logs/sb3/
        ├── episode_metrics.csv                    # Métricas por episódio
        ├── comparison_metrics.csv                 # Diagnósticos PPO
        ├── current_experiment.txt                 # Marcador de experimento
        ├── models/                               # Checkpoints finais SB3 (.zip)
        ├── onnx_exports/                          # Exportações ONNX e dados externos
        └── training_plots/                        # Gráficos e resumo originais
```

### 3.1 Principais módulos do jogo

| Arquivo ou pasta em `DragonDragonFireFire/src/` | Responsabilidade |
|---|---|
| `game_root/game_root.gd`, `initialization.gd`, `scene_definitions.gd` | Inicialização e organização das cenas |
| `autoloads/game_state.gd`, `signals.gd` | Estado da partida e comunicação por sinais |
| `autoloads/highscores.gd`, `settings.gd`, `music_player.gd`, `sound_pool.gd`, `debug.gd` | Serviços globais |
| `game_scene/game_scene.gd`, `time_controller.gd` | Gerenciamento da partida e tempo |
| `player/player.gd`, `player_actor.gd`, `player_utils.gd`, `player_cutscene.gd` | Movimento, comportamento e utilidades do jogador |
| `player/player_ai_controller.gd` | Interface de IA, observações, ações, recompensas, currículo, recuperação e métricas |
| `enemies/enemy.gd`, `enemy_controller.gd`, `enemy_walker.gd`, `enemy_flyer.gd`, `enemy_shooter.gd`, `enemy_sweeper.gd` | Comportamentos de inimigos |
| `stages/stage.gd`, `stage_definitions.gd` | Organização de fases |
| `burn/burn_component.gd`, `burn_parameters.gd` | Mecânica de fogo e combustão |
| `geometry/`, `projectiles/`, `collectibles/` | Interações com cenários, projéteis e itens |
| `ui/`, `end_screen/` | HUD, menus, pontuação, configurações e recordes |
| `addons/godot_rl_agents/sync.gd` | Sincronização entre agente e ambiente |

### 3.2 Scripts Python

| Script | Função |
|---|---|
| `stable_baselines3_example.py` | Configura PPO e três arquiteturas, controla experimentos, callbacks, métricas e salvamento de modelos. |
| `plot_training.py` | Lê os CSVs e produz gráficos em `logs/sb3/training_plots/`. |
| `group_plots.py` | Agrupa gráficos para apresentação. |
| `merge_onnx.py` | Consolida exportações ONNX, incluindo dados externos quando aplicável. |

## 4. Funcionamento do agente

```mermaid
flowchart LR
    G[Ambiente Godot] --> O[28 observações]
    O --> S[Godot RL Agents]
    S --> P[Política PPO]
    P --> A[5 ações de controle]
    A --> G
    G --> R[Recompensa e fim de episódio]
    R --> T[Coleta e atualização PPO]
    T --> P
    T --> M[Modelos SB3 e ONNX]
```

O controlador usa 28 observações: 4 atributos do jogador, 2 de tempo/vidas, 5 do inimigo, 8 do projétil, 3 do item e 6 das duas plataformas. O espaço de ações contém movimento horizontal contínuo, pulo, disparo e mira para cima/baixo (quatro ações discretas).

A função de recompensa considera fases concluídas (+5), acertos (+0,50), eliminações (+1), itens (+0,75), objetivo do currículo (+1), morte (−1), tempo (−0,01/s), bloqueio (−0,35/s) e inatividade (−0,20/s), além de termos de direção/custo dos disparos e aproximação. Os valores são bases sujeitos a condições e multiplicadores. A constante de timeout −2 não é efetivamente utilizada no controlador inspecionado, e o encerramento por timeout tem regras condicionadas ao currículo.

O currículo possui quatro etapas: sobrevivência até timeout; sobrevivência e aproximação de 100 unidades; eliminar pelo menos um inimigo; combinar sobrevivência, aproximação e duas eliminações. A progressão exige 7 sucessos em uma janela de 10 episódios. A lógica de recuperação automática pode interferir nas ações da política quando o agente fica preso.

## 5. Experimentos

| Experimento | Camadas de política e valor |
|---|---|
| `default` | Padrão SB3 (64–64 conforme relatório técnico) |
| `three_layers` | 256–128–64 |
| `four_layers` | 512–256–128–64 |

Configuração declarada: learning rate 0,0001; gamma 0,99; GAE lambda 0,95; clip range 0,2; ent_coef 0,005; max_grad_norm 0,5. Valores padrão de CLI: n_steps 1024, batch_size 256, n_epochs 10, seed 0. Os argumentos usados na execução histórica não foram integralmente registrados.

### 5.1 Resultados dos CSVs originais

| Indicador | Padrão SB3 | 3 camadas | 4 camadas |
|---|---:|---:|---:|
| Episódios registrados | 150 | 145 | 141 |
| Timesteps (último registro PPO) | 23.552 | 22.528 | 19.456 |
| Recompensa média | 10,224 | 9,160 | 9,597 |
| Pontuação média | 3.321,3 | 2.738,6 | 3.001,4 |
| Níveis médios | 2,180 | 1,979 | 2,078 |
| Duração média registrada (s) | 1,063 | 1,035 | 0,673 |
| Eliminações médias | 0,733 | 0,628 | 0,638 |
| Explained variance média | 0,27045 | 0,35335 | 0,41829 |
| Approximate KL média | 0,00242 | 0,00384 | 0,00477 |
| Clip fraction média | 0,00350 | 0,01055 | 0,01753 |
| Value loss médio | 10,361 | 8,471 | 9,462 |

A rede padrão alcançou melhor desempenho agregado no jogo; a rede de quatro camadas apresentou a maior variância explicada média. Os 436 episódios e 64 registros PPO têm horizontes distintos por arquitetura, de modo que os resultados não estabelecem superioridade absoluta. Na janela final de 20 episódios, a recompensa média da rede de três camadas (10,79) se aproxima da padrão (10,84).

O notebook corrige a ordenação cronológica dos gráficos por `episode` e usa `timesteps` nos diagnósticos PPO; o script original ordena por `global_step`, que não é monotônico nos dados. As médias móveis recalculadas usam janela de 20, em vez da janela 50 do script original.

## 6. Reprodução da análise no Jupyter

A análise não exige rodar o Godot ou treinar novamente. Coloque o notebook na raiz do repositório, mantendo os CSVs originais em `python/logs/sb3/`. Alternativamente, coloque o notebook ao lado de `DragonDragonFireFire.zip` para leitura direta do arquivo compactado.

No terminal Windows, a partir da raiz:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install jupyter pandas numpy matplotlib
.\.venv\Scripts\python.exe -m jupyter notebook
```

No Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install jupyter pandas numpy matplotlib
.venv/bin/python -m jupyter notebook
```

Abra `Relatorio_Dragon_Dragon_Fire_Fire.ipynb` e selecione **Run All** (Executar todas as células). Os resultados também estão salvos no notebook para leitura direta no GitHub. O treinamento do agente não é disparado pelas células.

## 7. Execução do jogo e treinamento (orientação)

### Jogo

1. Abra uma versão do Godot compatível com o `project.godot` (4.7 declarada). Se for necessário executar componentes C#, verifique a edição .NET e o SDK compatível.
2. Importe `DragonDragonFireFire/src/project.godot`.
3. Aguarde a importação dos recursos e execute a cena principal pelo editor.

### Treinamento

A partir da pasta `python/`, prepare um ambiente Python separado e instale as dependências registradas em `requirements.txt` (a instalação integral não foi testada). O script aceita `--env_path`, `--viz`, `--max_episodes_per_experiment`, `--max_epochs_per_experiment`, `--seed` e outras opções.

Antes de iniciar, confira o modo de controle e a comunicação do Godot RL Agents na cena, os caminhos de `TRAINING_STOP_SIGNAL_PATH` e `EXPERIMENT_MARKER_PATH` no controlador, e a correspondência com o diretório de execução Python. O código contém caminhos absolutos de uma máquina Windows original. Preserve os CSVs originais: `create_csv()` abre os arquivos de saída em modo de escrita e pode sobrescrevê-los.

Exemplo de comando **a adaptar e testar** após configurar o ambiente Godot e a comunicação (substitua `CAMINHO_DO_EXECUTAVEL` por uma exportação compatível do jogo; mantenha os caminhos separados do experimento original):

```bash
python stable_baselines3_example.py --env_path CAMINHO_DO_EXECUTAVEL --max_episodes_per_experiment 150 --experiment_dir logs/reproducao --csv_path logs/reproducao/comparison_metrics.csv --episode_csv_path logs/reproducao/episode_metrics.csv --stop_signal_path logs/reproducao/stop_training.flag
```

O marcador de experimento e o sinal de parada do Godot devem apontar para os mesmos caminhos dessa execução. O exemplo não constitui reprodução exata da execução histórica nem teste de treinamento.

Para recriar os gráficos originais a partir de `python/`, use `python plot_training.py`; para análise cronológica corrigida, prefira o notebook.

## 8. O que versionar no GitHub

Mantenha os códigos e recursos necessários do Godot, scripts Python, dependências, README, notebook e os dois CSVs. Preserve o README e LICENSE originais do jogo.

O ZIP contém um ambiente `python/venv/` com milhares de arquivos e cache `DragonDragonFireFire/src/.godot/`. Não os adicione ao Git. O `.gitignore` original já contempla `venv/`, `.venv/`, `.godot/`, `__pycache__/`, checkpoints e `*.zip`. Se quiser distribuir os modelos SB3, observe que os ZIPs de modelos estão ignorados; publique-os seletivamente após verificar tamanho e licença. Para modelos ONNX com arquivo `.onnx.data` externo, mantenha ambos ou utilize a exportação consolidada correspondente. Não remova arquivos de recursos `.import` individuais necessários ao projeto indiscriminadamente.

## 9. Limitações e próximos passos

- Comparar as arquiteturas com mesmo orçamento de timesteps e múltiplas sementes.
- Separar episódios de avaliação dos episódios de treinamento.
- Registrar etapa do currículo, hiperparâmetros efetivamente utilizados e condições de parada.
- Tornar caminhos de logs configuráveis e portáveis.
- Validar o ambiente Godot, a instalação integral de dependências e a inferência ONNX em outra máquina.

A análise e os gráficos foram recalculados a partir dos dados fornecidos. O treinamento e a execução do jogo não foram repetidos neste trabalho de documentação.

## 10. Créditos e licença

O jogo original foi desenvolvido no desafio da comunidade 100Devs. Créditos do README original: Zephyrix (liderança, design e programação), Astenra (pixel art e ilustrações), Tyler Stone (música e som). [Jogo original no itch.io](https://100devs.itch.io/dragon-dragon-fire-fire).

Segundo o README original, código sob MIT, exceto código e recursos de terceiros; recursos próprios em `src/assets/` sob CC BY-NC-SA 4.0. Consulte `DragonDragonFireFire/LICENSE` e as licenças dos componentes antes de redistribuir. Não se atribui a autoria do jogo original à equipe acadêmica.

## 11. Referências

- `Projeto_Integrador_II___DragonDragonFireFire.pdf` — relatório técnico fornecido, *Análise Comparativa de Arquiteturas de Rede em Treinamento PPO*.
- [PPO — Schulman et al., 2017](https://arxiv.org/abs/1707.06347).
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
- [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents).
- Código e dados originais preservados nas pastas `DragonDragonFireFire/` e `python/`.
