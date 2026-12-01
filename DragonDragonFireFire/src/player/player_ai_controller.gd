
class_name PlayerAIController
extends AIController2D

@onready var player: Player = _get_player_safely()

# ==================================================
# CONFIGURAÇÕES GERAIS
# ==================================================

const OBSERVATION_SIZE: int = 23

const MAX_LEVEL_TIME: float = 25.0
const MAX_OBS_DISTANCE: float = 1000.0
const MAX_PLAYER_LIVES: float = 3.0
const ENEMY_DIRECTION_DEADZONE: float = 12.0

# ==================================================
# RECOMPENSAS
# ==================================================

const LEVEL_COMPLETE_REWARD: float = 5.0
const ENEMY_HIT_REWARD: float = 0.50
const ENEMY_KILL_REWARD: float = 1.00
const ITEM_COLLECT_REWARD: float = 0.75

const SHOT_REWARD_CORRECT: float = 0.10
const SHOT_TARGET_MAX_DISTANCE: float = 500.0
const SHOT_LANE_TOLERANCE: float = 32.0

const DEATH_PENALTY: float = 1.0
const TIMEOUT_PENALTY: float = 2.0

const TIME_PENALTY_PER_SECOND: float = 0.01

# ==================================================
# DETECÇÃO E RECUPERAÇÃO DE AGENTE PRESO
# ==================================================

const STUCK_MIN_DISTANCE: float = 35.0
const STUCK_GRACE_TIME: float = 1.5

const STUCK_PENALTY_PER_SECOND: float = 0.35
const IDLE_PENALTY_PER_SECOND: float = 0.20

const RECOVERY_DIRECTION_INTERVAL: float = 0.8
const RECOVERY_JUMP_INTERVAL: float = 1.2
const RECOVERY_JUMP_DURATION: float = 0.25

var idle_timer: float = 0.0

var stuck_timer: float = 0.0
var stuck_anchor_position: Vector2 = Vector2.ZERO
var is_stuck: bool = false

var recovery_elapsed: float = 0.0

# ==================================================
# DETECÇÃO DE INATIVIDADE
# ==================================================

const IDLE_GRACE_TIME: float = 1.5

# ==================================================
# AÇÕES DO AGENTE
# ==================================================

var ai_input_direction: float = 0.0
var ai_input_jump: bool = false
var ai_input_fire: bool = false
var ai_input_up: bool = false
var ai_input_down: bool = false

# ==================================================
# RECOMPENSAS DE EVENTOS
# ==================================================

var pending_event_reward: float = 0.0

func register_enemy_hit() -> void:
	if episode_finished:
		return

	pending_event_reward += ENEMY_HIT_REWARD
	episode_enemy_hits += 1


func register_enemy_killed() -> void:
	if episode_finished:
		return

	pending_event_reward += ENEMY_KILL_REWARD
	episode_enemy_kills += 1


func register_item_collected() -> void:
	if episode_finished:
		return

	pending_event_reward += ITEM_COLLECT_REWARD
	episode_items_collected += 1


# ==================================================
# CONTROLE DE ESTADO
# ==================================================

var last_score: int = 0
var last_shots_fired: int = 0

var stuck_anchor_x: float = 0.0

var death_recorded: bool = false
var timeout_recorded: bool = false

var episode_movement_distance: float = 0.0
var last_player_position: Vector2 = Vector2.ZERO

# ==================================================
# MÉTRICAS DO TREINAMENTO
# ==================================================

var global_step: int = 0
var metrics_path: String = ""

var episode_index: int = 0
var episode_steps: int = 0
var episode_elapsed: float = 0.0
var episode_reward_sum: float = 0.0

var episode_score_gained: int = 0
var episode_shots: int = 0
var episode_deaths: int = 0
var episode_stuck_seconds: float = 0.0

var episode_levels_passed: int = 0
var episode_start_stage: int = 0
var last_observed_stage: int = 0

var consecutive_levels_passed: int = 0
var best_consecutive_levels: int = 0
# Estado do episódio
var episode_finished: bool = false
var episode_end_reason: String = ""

var episode_enemy_hits: int = 0
var episode_enemy_kills: int = 0
var episode_items_collected: int = 0

func finish_episode(reason: String = "unknown") -> void:
	if episode_finished:
		print("[PlayerAIController] Episódio já finalizado, não salvando no csv.")
		return

	episode_finished = true
	episode_end_reason = reason

	# Inclui eventos que ainda não foram consumidos pelo get_reward().
	episode_reward_sum += pending_event_reward
	pending_event_reward = 0.0

	match reason:
		"death":
			episode_reward_sum -= DEATH_PENALTY

			if episode_deaths == 0:
				episode_deaths += 1

		"timeout":
			episode_reward_sum -= TIMEOUT_PENALTY

	_save_episode_metrics()

	print("[PlayerAIController] Episódio finalizado: ", reason)


func get_done() -> bool:
	return episode_finished

# ==================================================
# CSV
# ==================================================

func _get_metrics_path() -> String:
	if not metrics_path.is_empty():
		return metrics_path

	var project_dir := ProjectSettings.globalize_path("res://")
	var metrics_dir := project_dir.path_join("../../python").simplify_path()

	var error := DirAccess.make_dir_recursive_absolute(metrics_dir)

	if error != OK and error != ERR_ALREADY_EXISTS:
		push_error("Não foi possível criar a pasta: " + metrics_dir)
		return ""

	metrics_path = metrics_dir.path_join("training_metrics.csv")
	print("[TRAINING] CSV: ", metrics_path)

	return metrics_path


func _save_episode_metrics() -> void:
	var path := _get_metrics_path()

	if path.is_empty():
		return

	var file: FileAccess

	if FileAccess.file_exists(path):
		file = FileAccess.open(path, FileAccess.READ_WRITE)

		if file != null:
			file.seek_end()
	else:
		file = FileAccess.open(path, FileAccess.WRITE)

	if file == null:
		push_error("Erro ao abrir CSV: " + path)
		return

	if file.get_length() == 0:
		file.store_line(
			"episode,global_step,steps,duration,reward_total," +
			"end_reason,start_stage,end_stage,levels_passed," +
			"score_gained,shots,deaths,enemy_hits,enemy_kills," +
			"items_collected,stuck_seconds,consecutive_levels," +
			"best_consecutive_levels"
		)

	var line := "%d,%d,%d,%.4f,%.6f,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%d,%d,%.2f" % [
		episode_index,
		global_step,
		episode_steps,
		episode_elapsed,
		episode_reward_sum,
		episode_end_reason,
		episode_start_stage,
		GameState.current_stage,
		episode_levels_passed,
		episode_score_gained,
		episode_shots,
		episode_deaths,
		episode_enemy_hits,
		episode_enemy_kills,
		episode_items_collected,
		episode_stuck_seconds,
		consecutive_levels_passed,
		best_consecutive_levels,
		episode_movement_distance
	]

	file.store_line(line)
	file.flush()
	file.close()

	print(
		"[TRAINING] Episódio %d salvo no CSV. Recompensa: %.3f | Motivo: %s"
		% [episode_index, episode_reward_sum, episode_end_reason]
	)


# ==================================================
# JOGADOR
# ==================================================

func _get_player_safely() -> Player:

	var root = get_tree().current_scene

	if not root:
		return null

	var players := _find_all_players(root)

	if players.size() > 0:
		return players[players.size() - 1] as Player

	var p = get_parent()

	while p and not p is Player:
		p = p.get_parent()

	return p as Player


func _find_all_players(node: Node) -> Array:

	var results := []

	if node is Player:
		results.append(node)

	for child in node.get_children():
		results.append_array(_find_all_players(child))

	return results


# ==================================================
# LEITURA DAS VIDAS
# ==================================================

func _get_lives_value() -> float:

	var property_names := [
		"lives",
		"player_lives",
		"remaining_lives",
        "life_count"
	]

	for property_name in property_names:

		for property in GameState.get_property_list():

			if property.name == property_name:
				return float(GameState.get(property_name))

	push_warning(
		"[AI] Variável de vidas não encontrada no GameState. " +
        "Configure _get_lives_value()."
	)

	return 0.0


# ==================================================
# ESPAÇO DE AÇÕES
# ==================================================

func get_action_space() -> Dictionary:

	return {
		"move_action": {
			"size": 1,
			"action_type": "continuous"
		},
		"jump_action": {
			"size": 1,
			"action_type": "discrete"
		},
		"fire_action": {
			"size": 1,
			"action_type": "discrete"
		},
		"up_action": {
			"size": 1,
			"action_type": "discrete"
		},
		"down_action": {
			"size": 1,
			"action_type": "discrete"
		}
	}


func set_action(action) -> void:

	player = _get_player_safely()

	if not is_instance_valid(player):
		return

	var get_val = func(act_key, default = 0.0):

		if not action.has(act_key):
			return default

		var val = action[act_key]

		if typeof(val) == TYPE_ARRAY \
		or typeof(val) == TYPE_PACKED_FLOAT32_ARRAY \
		or typeof(val) == TYPE_PACKED_INT32_ARRAY:

			if val.size() > 0:
				return val[0]

			return default

		return val

	ai_input_direction = get_val.call("move_action", 0.0)
	ai_input_jump = get_val.call("jump_action", 0.0) > 0.5
	ai_input_fire = get_val.call("fire_action", 0.0) > 0.5
	ai_input_up = get_val.call("up_action", 0.0) > 0.5
	ai_input_down = get_val.call("down_action", 0.0) > 0.5

	# ----------------------------------------------
	# RECUPERAÇÃO AUTOMÁTICA
	# ----------------------------------------------

	if is_stuck:
		_apply_stuck_recovery()

	player.ai_input_direction = ai_input_direction
	player.ai_input_jump = ai_input_jump
	player.ai_input_fire = ai_input_fire
	player.ai_input_up = ai_input_up
	player.ai_input_down = ai_input_down


func _apply_stuck_recovery() -> void:

	if not is_instance_valid(player):
		return

	# Alterna entre esquerda e direita.
	var direction_phase := int(
		floor(recovery_elapsed / RECOVERY_DIRECTION_INTERVAL)
	)

	if direction_phase % 2 == 0:
		ai_input_direction = 1.0
	else:
		ai_input_direction = -1.0

	# Tenta pular periodicamente.
	var jump_phase := fposmod(
		recovery_elapsed,
		RECOVERY_JUMP_INTERVAL
	)

	ai_input_jump = (
		player.is_on_floor()
		and jump_phase < RECOVERY_JUMP_DURATION
	)

	# Evita continuar atirando enquanto tenta sair do local.
	ai_input_fire = false

	ai_input_up = false
	ai_input_down = false


# ==================================================
# OBSERVAÇÕES
# ==================================================

func get_obs() -> Dictionary:

	player = _get_player_safely()

	if not is_instance_valid(player) or player.is_queued_for_deletion():
		return {"obs": []}

	var obs: Array = []

	# 1. JOGADOR (4)

	obs.append(clampf(player.velocity.x / 500.0, -1.0, 1.0))
	obs.append(clampf(player.velocity.y / 1000.0, -1.0, 1.0))
	obs.append(1.0 if player.is_on_floor() else 0.0)

	obs.append(
		-1.0 if player._cur_dir == Types.Direction.LEFT else 1.0
	)

	# 2. TEMPO E VIDAS (2)

	obs.append(
		clampf(GameState.time_left / MAX_LEVEL_TIME, 0.0, 1.0)
	)

	obs.append(
		clampf(_get_lives_value() / MAX_PLAYER_LIVES, 0.0, 1.0)
	)

	var root_scene := get_tree().current_scene

	if not is_instance_valid(root_scene):
		while obs.size() < OBSERVATION_SIZE:
			obs.append(0.0)

		return {"obs": obs}

	# 3. INIMIGO MAIS PRÓXIMO (5)

	var enemies := _find_nodes_of_class(root_scene, "Enemy")

	enemies = enemies.filter(func(e):
		return is_instance_valid(e) and e is Node2D
	)

	enemies.sort_custom(func(a, b):
		return player.global_position.distance_squared_to(a.global_position) \
			< player.global_position.distance_squared_to(b.global_position)
	)

	if not enemies.is_empty():

		var enemy: Node2D = enemies[0]

		# Diferença entre a posição do inimigo e do jogador.
		var rel: Vector2 = enemy.global_position - player.global_position

		# Distância horizontal e vertical.
		var horizontal_distance := rel.x
		var vertical_distance := rel.y

		# Direção horizontal:
		# -1 = inimigo à esquerda
		#  0 = aproximadamente na mesma posição horizontal
		# +1 = inimigo à direita

		var horizontal_direction := 0.0

		if horizontal_distance < -ENEMY_DIRECTION_DEADZONE:
			horizontal_direction = -1.0
		elif horizontal_distance > ENEMY_DIRECTION_DEADZONE:
			horizontal_direction = 1.0

		# Direção vertical:
		# -1 = inimigo acima
		#  0 = aproximadamente na mesma altura
		# +1 = inimigo abaixo

		var vertical_direction := 0.0

		if vertical_distance < -ENEMY_DIRECTION_DEADZONE:
			vertical_direction = -1.0
		elif vertical_distance > ENEMY_DIRECTION_DEADZONE:
			vertical_direction = 1.0

		obs.append(clampf(horizontal_distance / MAX_OBS_DISTANCE, -1.0, 1.0))
		obs.append(clampf(vertical_distance / MAX_OBS_DISTANCE, -1.0, 1.0))

		obs.append(horizontal_direction)
		obs.append(vertical_direction)

		obs.append(1.0)

	else:
		obs.append_array([0.0, 0.0, 0.0, 0.0, 0.0])

	# 4. PROJÉTIL MAIS PRÓXIMO (3)

	var projectiles := _find_nodes_in_group_or_name(
		root_scene,
        "projectiles"
	)

	projectiles = projectiles.filter(func(p):
		return is_instance_valid(p) and p is Node2D
	)

	projectiles.sort_custom(func(a, b):
		return player.global_position.distance_squared_to(a.global_position) \
			< player.global_position.distance_squared_to(b.global_position)
	)

	if not projectiles.is_empty():

		var projectile: Node2D = projectiles[0]
		var rel: Vector2 = projectile.global_position - player.global_position

		obs.append(clampf(rel.x / MAX_OBS_DISTANCE, -1.0, 1.0))
		obs.append(clampf(rel.y / MAX_OBS_DISTANCE, -1.0, 1.0))
		obs.append(1.0)

	else:
		obs.append_array([0.0, 0.0, 0.0])

	# 5. ITEM MAIS PRÓXIMO (3)

	var items := _find_nodes_in_group_or_name(root_scene, "items")

	items = items.filter(func(item):
		return is_instance_valid(item) and item is Node2D
	)

	items.sort_custom(func(a, b):
		return player.global_position.distance_squared_to(a.global_position) \
			< player.global_position.distance_squared_to(b.global_position)
	)

	if not items.is_empty():

		var item: Node2D = items[0]
		var rel: Vector2 = item.global_position - player.global_position

		obs.append(clampf(rel.x / MAX_OBS_DISTANCE, -1.0, 1.0))
		obs.append(clampf(rel.y / MAX_OBS_DISTANCE, -1.0, 1.0))
		obs.append(1.0)

	else:
		obs.append_array([0.0, 0.0, 0.0])

	# 6. DUAS PLATAFORMAS MAIS PRÓXIMAS (6)

	var platforms := _find_platforms(root_scene)

	platforms.sort_custom(func(a, b):

		var pos_a := Vector2(a.center_x, a.top_y)
		var pos_b := Vector2(b.center_x, b.top_y)

		return player.global_position.distance_squared_to(pos_a) \
			< player.global_position.distance_squared_to(pos_b)
	)

	for i in range(2):

		if i < platforms.size():

			var plat = platforms[i]

			var rel_x = plat.center_x - player.global_position.x
			var rel_y = plat.top_y - player.global_position.y

			obs.append(clampf(rel_x / MAX_OBS_DISTANCE, -1.0, 1.0))
			obs.append(clampf(rel_y / MAX_OBS_DISTANCE, -1.0, 1.0))
			obs.append(clampf(plat.width / 500.0, 0.0, 1.0))

		else:
			obs.append_array([0.0, 0.0, 0.0])

	return {"obs": obs}


func get_obs_space() -> Dictionary:

	return {
		"obs": {
			"size": [OBSERVATION_SIZE],
			"space": "box"
		}
	}


# ==================================================
# LOCALIZAÇÃO DE NÓS
# ==================================================

func _find_nodes_of_class(node: Node, class_name_str: String) -> Array:

	var results := []

	if node.is_class(class_name_str):
		results.append(node)

	elif node.get_script() != null \
	and node.get_script().get_global_name() == class_name_str:
		results.append(node)

	elif class_name_str == "Enemy" and node is Enemy:
		results.append(node)

	for child in node.get_children():
		results.append_array(_find_nodes_of_class(child, class_name_str))

	return results


func _find_nodes_in_group_or_name(node: Node, keyword: String) -> Array:

	var results := []

	if node.name.to_lower().contains(keyword) or node.is_in_group(keyword):
		results.append(node)

	for child in node.get_children():
		results.append_array(
			_find_nodes_in_group_or_name(child, keyword)
		)

	return results


# ==================================================
# RECOMPENSA POR DIREÇÃO DO DISPARO
# ==================================================

func _is_burnable_target(node: Node) -> bool:

	if not node is Node2D:
		return false

	return node.get_node_or_null("BurnComponent") != null


func _collect_burnable_targets(node: Node, targets: Array) -> void:

	if _is_burnable_target(node):
		targets.append(node)

	for child in node.get_children():
		_collect_burnable_targets(child, targets)


func _get_shot_direction_reward() -> float:

	if not is_instance_valid(player):
		return 0.0

	var root_scene := get_tree().current_scene

	if not is_instance_valid(root_scene):
		return 0.0

	var shot_direction: Vector2 = player.ai_last_shot_direction

	var valid_directions := [
		Vector2.UP,
		Vector2.DOWN,
		Vector2.LEFT,
		Vector2.RIGHT
	]

	if not valid_directions.has(shot_direction):
		return 0.0

	var targets: Array = []

	var enemies := _find_nodes_of_class(root_scene, "Enemy")

	for enemy in enemies:
		if is_instance_valid(enemy) and enemy is Node2D:
			targets.append(enemy)

	_collect_burnable_targets(root_scene, targets)

	for target in targets:

		if not is_instance_valid(target) or not target is Node2D:
			continue

		var difference: Vector2 = (
			target.global_position - player.global_position
		)

		var forward_distance := difference.dot(shot_direction)

		if forward_distance <= 0.0:
			continue

		if forward_distance > SHOT_TARGET_MAX_DISTANCE:
			continue

		var perpendicular_distance := absf(
			shot_direction.x * difference.y -
			shot_direction.y * difference.x
		)

		if perpendicular_distance <= SHOT_LANE_TOLERANCE:
			return SHOT_REWARD_CORRECT

	return 0.0


func _update_shot_reward() -> float:

	if not is_instance_valid(player):
		return 0.0

	var current_shots: int = player.ai_shots_fired_total

	if current_shots < last_shots_fired:
		last_shots_fired = current_shots
		return 0.0

	var new_shots: int = current_shots - last_shots_fired

	if new_shots <= 0:
		return 0.0

	last_shots_fired = current_shots

	var reward := 0.0

	for i in range(new_shots):
		reward += _get_shot_direction_reward()

	return reward


# ==================================================
# RECOMPENSA POR CONCLUSÃO DE FASE
# ==================================================

func _update_level_metrics() -> float:

	var current_stage: int = GameState.current_stage

	if current_stage > last_observed_stage:

		var passed := current_stage - last_observed_stage

		episode_levels_passed += passed
		consecutive_levels_passed += passed

		best_consecutive_levels = maxi(
			best_consecutive_levels,
			consecutive_levels_passed
		)

		last_observed_stage = current_stage

		print(
			"[TRAINING] Fases concluídas: ",
			consecutive_levels_passed
		)

		return LEVEL_COMPLETE_REWARD * float(passed)

	return 0.0


# ==================================================
# DETECÇÃO DE AGENTE PRESO
# ==================================================

func _update_stuck_detection(delta: float) -> float:

	if not is_instance_valid(player):
		return 0.0

	if player._cur_state == player.State.DEAD:
		stuck_timer = 0.0
		is_stuck = false
		recovery_elapsed = 0.0
		return 0.0

	var current_position := player.global_position

	var distance := current_position.distance_to(
		stuck_anchor_position
	)

	# O jogador conseguiu se deslocar.
	if distance >= STUCK_MIN_DISTANCE:

		stuck_anchor_position = current_position
		stuck_timer = 0.0

		if is_stuck:
			print("[AI] Recuperação concluída.")

		is_stuck = false
		recovery_elapsed = 0.0

		return 0.0

	# Não houve deslocamento suficiente.
	stuck_timer += delta

	if stuck_timer >= STUCK_GRACE_TIME:

		if not is_stuck:
			print("[AI] Agente preso. Iniciando recuperação.")
			is_stuck = true
			recovery_elapsed = 0.0

		recovery_elapsed += delta

		return -STUCK_PENALTY_PER_SECOND * delta

	return 0.0


# ==================================================
# PENALIDADE POR INATIVIDADE
# ==================================================

func _update_idle_penalty(delta: float) -> float:

	if not is_instance_valid(player):
		idle_timer = 0.0
		return 0.0

	if player._cur_state == player.State.DEAD:
		idle_timer = 0.0
		return 0.0

	var moving := (
		absf(player.velocity.x) > 15.0
		or absf(player.velocity.y) > 15.0
	)

	# Atirar sozinho não conta como atividade.
	if moving:
		idle_timer = 0.0
		return 0.0

	idle_timer += delta

	if idle_timer <= STUCK_GRACE_TIME:
		return 0.0

	return -IDLE_PENALTY_PER_SECOND * delta


# ==================================================
# RECOMPENSA PRINCIPAL
# ==================================================

func get_reward() -> float:
	
	var should_emit_timeout := false
	player = _get_player_safely()

	if not is_instance_valid(player):
		return 0.0

	var reward: float = 0.0

	var delta := (
		1.0 / float(Engine.physics_ticks_per_second)
	)

	# ----------------------------------------------
	# 1. EVENTOS
	# ----------------------------------------------

	reward += pending_event_reward
	pending_event_reward = 0.0

	# ----------------------------------------------
	# 2. CONCLUSÃO DE FASE
	# ----------------------------------------------

	reward += _update_level_metrics()

	# ----------------------------------------------
	# 3. PONTUAÇÃO
	# ----------------------------------------------

	if GameState.score > last_score:

		var score_diff := GameState.score - last_score

		episode_score_gained += score_diff
		last_score = GameState.score

	# ----------------------------------------------
	# 4. DISPAROS
	# ----------------------------------------------

	var shots_before := player.ai_shots_fired_total

	reward += _update_shot_reward()

	episode_shots += maxi(
		0,
		player.ai_shots_fired_total - shots_before
	)

	# ----------------------------------------------
	# 5. DETECÇÃO DE AGENTE PRESO
	# ----------------------------------------------

	reward += _update_stuck_detection(delta)

	if is_stuck:
		episode_stuck_seconds += delta

	# ----------------------------------------------
	# 6. PENALIDADE POR INATIVIDADE
	# ----------------------------------------------

	reward += _update_idle_penalty(delta)

	# ----------------------------------------------
	# 7. DISTÂNCIA PERCORRIDA
	# ----------------------------------------------

	var current_position := player.global_position

	if last_player_position != Vector2.ZERO:

		var distance_moved := current_position.distance_to(
			last_player_position
		)

		episode_movement_distance += distance_moved

	last_player_position = current_position

	# ----------------------------------------------
	# 8. TEMPO
	# ----------------------------------------------

	if GameState.time_left > 0.0:
		reward -= TIME_PENALTY_PER_SECOND * delta

	# ----------------------------------------------
	# 9. MORTE
	# ----------------------------------------------

	if player._cur_state == player.State.DEAD:

		if not death_recorded:

			reward -= DEATH_PENALTY

			episode_deaths += 1
			consecutive_levels_passed = 0

			death_recorded = true

	# ----------------------------------------------
	# 10. TEMPO ESGOTADO
	# ----------------------------------------------

	if GameState.time_left <= 0.0 and not timeout_recorded:
		timeout_recorded = true
		should_emit_timeout = true

	# ----------------------------------------------
	# 11. MÉTRICAS
	# ----------------------------------------------

	episode_steps += 1
	episode_elapsed += delta
	episode_reward_sum += reward

	global_step += 1
	
	if should_emit_timeout:
		Signals.time_over.emit()

	return reward


# ==================================================
# RESET
# ==================================================

func reset() -> void:

	player = _get_player_safely()

	episode_index += 1
	stuck_timer = 0.0
	stuck_anchor_position = Vector2.ZERO
	is_stuck = false

	recovery_elapsed = 0.0
	idle_timer = 0.0

	episode_movement_distance = 0.0

	if is_instance_valid(player):
		last_player_position = player.global_position
		stuck_anchor_position = player.global_position
	else:
		last_player_position = Vector2.ZERO

	# ----------------------------------------------
	# MÉTRICAS
	# ----------------------------------------------

	episode_steps = 0
	episode_elapsed = 0.0
	episode_reward_sum = 0.0
	episode_finished = false
	episode_end_reason = ""
	episode_enemy_hits = 0
	episode_enemy_kills = 0
	episode_items_collected = 0

	episode_score_gained = 0
	episode_shots = 0
	episode_deaths = 0
	episode_stuck_seconds = 0.0

	episode_levels_passed = 0

	# ----------------------------------------------
	# RECOMPENSAS E ESTADOS
	# ----------------------------------------------

	pending_event_reward = 0.0

	death_recorded = false
	timeout_recorded = false

	idle_timer = 0.0

	stuck_timer = 0.0
	stuck_anchor_x = 0.0
	is_stuck = false

	# ----------------------------------------------
	# REFERÊNCIAS
	# ----------------------------------------------

	last_score = GameState.score

	episode_start_stage = GameState.current_stage
	last_observed_stage = GameState.current_stage

	if is_instance_valid(player):

		stuck_anchor_x = player.global_position.x
		last_shots_fired = player.ai_shots_fired_total

	else:

		last_shots_fired = 0

	print("[AI] Reset das métricas do episódio.")


# ==================================================
# PLATAFORMAS E TILEMAP
# ==================================================

func _get_tile_set(node: Node) -> TileSet:

	if node is TileMapLayer:
		return node.tile_set

	if node is TileMap:
		return node.tile_set

	return null


func _find_platforms(root: Node) -> Array:

	var segments: Array = []

	_collect_platform_segments(root, segments)

	return segments


func _collect_platform_segments(node: Node, segments: Array) -> void:

	if node is TileMapLayer or node is TileMap:

		var tilemap := node as Node2D

		var is_dynamic := (
			node.name.to_lower().contains("dynamic")
			or node.name.to_lower().contains("dinam")
			or node.is_in_group("dynamic_platforms")
		)

		var layer_count := 1

		if node is TileMap:
			layer_count = node.get_layers_count()

		var current_tile_set := _get_tile_set(node)

		if current_tile_set != null:

			for layer_index in range(layer_count):

				var cells: Array[Vector2i] = []

				if node is TileMapLayer:
					cells = node.get_used_cells()
				else:
					cells = node.get_used_cells(layer_index)

				var rows: Dictionary = {}

				for cell in cells:

					var tile_data: TileData

					if node is TileMapLayer:
						tile_data = node.get_cell_tile_data(cell)
					else:
						tile_data = node.get_cell_tile_data(layer_index, cell)

					if tile_data == null:
						continue

					if not _tile_has_collision(tile_data, current_tile_set):
						continue

					if not rows.has(cell.y):
						rows[cell.y] = []

					rows[cell.y].append(cell.x)

				for row_y in rows.keys():

					var row: Array = rows[row_y]
					row.sort()

					var run: Array = []

					for x in row:

						if run.is_empty():
							run.append(x)
							continue

						if x == run[-1] + 1:
							run.append(x)
						else:
							_create_platform_segment(
								tilemap,
								Vector2i(run[0], row_y),
								Vector2i(run[-1], row_y),
								is_dynamic,
								segments
							)

							run.clear()
							run.append(x)

					if not run.is_empty():
						_create_platform_segment(
							tilemap,
							Vector2i(run[0], row_y),
							Vector2i(run[-1], row_y),
							is_dynamic,
							segments
						)

	for child in node.get_children():
		_collect_platform_segments(child, segments)


func _create_platform_segment(
	tilemap: Node2D,
	first_cell: Vector2i,
	last_cell: Vector2i,
	is_dynamic: bool,
	output: Array
) -> void:

	var tile_set := _get_tile_set(tilemap)

	if tile_set == null:
		return

	var tile_size: Vector2 = tile_set.tile_size

	var min_x := INF
	var min_y := INF
	var max_x := -INF
	var max_y := -INF

	for x in range(first_cell.x, last_cell.x + 1):

		var cell := Vector2i(x, first_cell.y)
		var center: Vector2 = tilemap.map_to_local(cell)

		var half_size := tile_size * 0.5

		var corners := [
			center + Vector2(-half_size.x, -half_size.y),
			center + Vector2(half_size.x, -half_size.y),
			center + Vector2(-half_size.x, half_size.y),
			center + Vector2(half_size.x, half_size.y)
		]

		for corner in corners:

			var world_point := tilemap.to_global(corner)

			min_x = minf(min_x, world_point.x)
			min_y = minf(min_y, world_point.y)

			max_x = maxf(max_x, world_point.x)
			max_y = maxf(max_y, world_point.y)

	output.append({
		"center_x": (min_x + max_x) * 0.5,
		"top_y": min_y,
		"width": max_x - min_x,
		"dynamic": 1.0 if is_dynamic else 0.0
	})


func _tile_has_collision(
	tile_data: TileData,
	tile_set: TileSet
) -> bool:

	if tile_set == null:
		return false

	var physics_layers := tile_set.get_physics_layers_count()

	for layer_index in range(physics_layers):

		if tile_data.get_collision_polygons_count(layer_index) > 0:
			return true

	return false


# ==================================================
# INFORMAÇÕES PARA O GODOT RL
# ==================================================

func get_info() -> Dictionary:

	return {
		"level": GameState.current_stage
	}
