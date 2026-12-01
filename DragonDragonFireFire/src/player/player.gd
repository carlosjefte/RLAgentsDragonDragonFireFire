
class_name Player
extends CharacterBody2D

enum State {
	UNDEFINED,
	MOVE,
	DEAD,
}

# ==================================================
# CENAS E CONFIGURAÇÕES
# ==================================================

const FIRE_BALL_SCENE: PackedScene = preload("res://projectiles/fire_ball.tscn")

const FIRE_BALL_OFFSETS := {
	"left": Vector2(-8.0, -8.0),
	"right": Vector2(8.0, -8.0),
	"up_left": Vector2(-3.0, -16.0),
	"up_right": Vector2(3.0, -16.0),
	"down": Vector2(0.0, 8.0),
}

const SPEED: float = 80.0
const JUMP_VELOCITY: float = -166.0
const MAX_FALL_SPEED: float = 130.0

const FIRE_BALL_CADENCE: float = 1.0 / 5.5
const FIRE_SPIT_ANIMATION_TIME: float = 0.15

const JUMP_BUFFER_TIME: float = 0.1
const FIRE_BALL_BUFFER_TIME: float = 0.1
const COYOTE_TIME: float = 0.075

const INVINCIBILITY_TIME: float = 2.0
const INVINCIBILITY_FLASH_SPEED: float = 20.0

# Detecção de agente preso.
const STUCK_MIN_HORIZONTAL_RANGE: float = 24.0
const STUCK_GRACE_TIME: float = 2.0
const STUCK_PENALTY_PER_SECOND: float = 0.25
const STUCK_INPUT_THRESHOLD: float = 0.1

# ==================================================
# ESTADO DO JOGADOR
# ==================================================

var _cur_state: State = State.MOVE
var _cur_dir: Types.Direction = Types.Direction.RIGHT

var _touched_by_enemy: bool = false

var _has_invincibility_frames: bool = false
var _invincibility_frames: float = 0.0

var _looking_up: bool = false
var _looking_down: bool = false

var _jump_buffer_timer: float = JUMP_BUFFER_TIME + 0.01
var _fire_ball_buffer_timer: float = FIRE_BALL_BUFFER_TIME + 0.01

var _time_since_last_ground_contact: float = 0.0
var _time_since_last_fire_spit: float = FIRE_SPIT_ANIMATION_TIME + 0.01

# ==================================================
# CONTROLE DA IA / REINFORCEMENT LEARNING
# ==================================================

var ai_input_direction: float = 0.0
var ai_input_jump: bool = false
var ai_input_fire: bool = false
var ai_input_up: bool = false
var ai_input_down: bool = false

var ai_shots_fired_total: int = 0
var ai_deaths_total: int = 0
var ai_last_shot_direction: Vector2 = Vector2.RIGHT

# Detecção de agente preso.
var stuck_timer: float = 0.0
var stuck_anchor_x: float = 0.0
var is_stuck: bool = false

# ==================================================
# REFERÊNCIAS
# ==================================================

@onready var _visuals: Node2D = $Visuals
@onready var _sprite_head: AnimatedSprite2D = $Visuals/AnimatedSprite2DHead
@onready var _sprite_body: AnimatedSprite2D = $Visuals/AnimatedSprite2DBody

@onready var _head_check_component: HeadCheckComponent = $HeadCheckComponent
@onready var _stuck_inside_geometry_component: StuckInsideGeometryComponent = $StuckInsideGeometryComponent
@onready var _one_way_platform_detector: ShapeCast2D = %OneWayPlatformDetector

@onready var initial_position: Vector2 = global_position
@onready var controller = $AIController2D


# ==================================================
# CICLO DE VIDA
# ==================================================

func _ready() -> void:
	_sprite_head.play("normal")
	_sprite_body.play("idle")
	Signals.hit_enemy.connect(_hit_enemy)
	Signals.kill_enemy.connect(_kill_enemy)


func _hit_enemy():
	controller.register_enemy_hit()
	

func _kill_enemy():
	controller.register_enemy_killed()
	

func _process(delta: float) -> void:
	_update_input_buffers(delta)


func _physics_process(delta: float) -> void:
	if GameState.is_halted():
		_update_animation()
		return

	_update_invincibility_timer(delta)
	_update_fire_timer(delta)
	_update_invincibility_visuals()

	match _cur_state:
		State.MOVE:
			_process_movement(delta)

		State.DEAD:
			_process_dead(delta)

		State.UNDEFINED:
			pass

	_update_animation()

	Teleport.handle_teleport(self)
	_check_environmental_death()


# ==================================================
# ENTRADAS E BUFFER DE COMANDOS
# ==================================================

func _update_input_buffers(delta: float) -> void:
	_jump_buffer_timer += delta

	if _is_jump_pressed():
		_jump_buffer_timer = 0.0

	_fire_ball_buffer_timer += delta

	if _is_fire_pressed():
		_fire_ball_buffer_timer = 0.0


func _is_jump_pressed() -> bool:
	return Input.is_action_just_pressed("jump") or ai_input_jump


func _is_fire_pressed() -> bool:
	return Input.is_action_just_pressed("fire") or ai_input_fire


func _is_up_pressed() -> bool:
	return Input.is_action_pressed("up") or ai_input_up


func _is_down_pressed() -> bool:
	return Input.is_action_pressed("down") or ai_input_down


func _get_horizontal_input() -> float:
	if absf(ai_input_direction) > 0.01:
		return clampf(ai_input_direction, -1.0, 1.0)

	return Input.get_axis("left", "right")


# ==================================================
# MOVIMENTAÇÃO
# ==================================================

func _process_movement(delta: float) -> void:
	if _touched_by_enemy and not Debug.player_invincible:
		_handle_death()
		return

	_apply_gravity(delta)
	_update_ground_contact(delta)
	_handle_jump()
	_update_aim_direction()
	_handle_shooting()
	_handle_horizontal_movement()

	velocity.y = minf(velocity.y, MAX_FALL_SPEED)

	move_and_slide()


func _apply_gravity(delta: float) -> void:
	if not is_on_floor():
		velocity += get_gravity() * delta


func _update_ground_contact(delta: float) -> void:
	if is_on_floor():
		_time_since_last_ground_contact = 0.0
	else:
		_time_since_last_ground_contact += delta


func _handle_jump() -> void:
	if _jump_buffer_timer > JUMP_BUFFER_TIME:
		return

	if _time_since_last_ground_contact > COYOTE_TIME:
		return

	_consume_jump_buffer()

	if _is_down_pressed() and _is_over_one_way_platform():
		_drop_through_platform()
		return

	velocity.y = JUMP_VELOCITY
	_time_since_last_ground_contact = COYOTE_TIME + 0.01

	SoundPool.play_sound(SoundPool.SOUND_PLAYER_JUMP)


func _consume_jump_buffer() -> void:
	_jump_buffer_timer = JUMP_BUFFER_TIME + 0.01


func _is_over_one_way_platform() -> bool:
	_one_way_platform_detector.force_shapecast_update()
	return _one_way_platform_detector.is_colliding()


func _drop_through_platform() -> void:
	position.y += 2.0
	SoundPool.play_sound(SoundPool.SOUND_PLAYER_DROP_PLATFORM)


func _handle_horizontal_movement() -> void:
	var direction := _get_horizontal_input()

	if absf(direction) > 0.01:
		velocity.x = direction * SPEED
		_update_facing_direction(direction)
	else:
		velocity.x = move_toward(velocity.x, 0.0, SPEED)


func _update_facing_direction(direction: float) -> void:
	if direction < 0.0:
		_cur_dir = Types.Direction.LEFT
	else:
		_cur_dir = Types.Direction.RIGHT


# ==================================================
# MIRA E DISPARO
# ==================================================

func _update_aim_direction() -> void:
	_looking_up = _is_up_pressed()
	_looking_down = _is_down_pressed()


func _handle_shooting() -> void:
	var shot_is_buffered := _fire_ball_buffer_timer <= FIRE_BALL_BUFFER_TIME
	var cadence_is_ready := _time_since_last_fire_spit >= FIRE_BALL_CADENCE

	if not shot_is_buffered or not cadence_is_ready:
		return

	_consume_fire_buffer()
	_shoot_fire_ball()


func _consume_fire_buffer() -> void:
	_fire_ball_buffer_timer = FIRE_BALL_BUFFER_TIME + 0.01


func _shoot_fire_ball() -> void:
	var fire_ball: FireBall = FIRE_BALL_SCENE.instantiate()

	var shot_offset: Vector2
	var shot_direction: Vector2

	if _looking_up and not _looking_down:
		fire_ball.set_up()

		shot_offset = (
			FIRE_BALL_OFFSETS.up_left
			if _cur_dir == Types.Direction.LEFT
			else FIRE_BALL_OFFSETS.up_right
		)

		shot_direction = Vector2.UP

	elif _looking_down and not _looking_up:
		fire_ball.set_down()
		shot_offset = FIRE_BALL_OFFSETS.down
		shot_direction = Vector2.DOWN

	elif _cur_dir == Types.Direction.LEFT:
		fire_ball.set_left()
		shot_offset = FIRE_BALL_OFFSETS.left
		shot_direction = Vector2.LEFT

	else:
		fire_ball.set_right()
		shot_offset = FIRE_BALL_OFFSETS.right
		shot_direction = Vector2.RIGHT

	get_parent().add_child(fire_ball)
	fire_ball.global_position = global_position + shot_offset

	_register_shot(shot_direction)


func _register_shot(direction: Vector2) -> void:
	ai_last_shot_direction = direction
	ai_shots_fired_total += 1
	controller.register_shot()

	_time_since_last_fire_spit = 0.0

	SoundPool.play_sound(SoundPool.SOUND_FIRE_SHOT)


# ==================================================
# INVENCIBILIDADE
# ==================================================

func grant_invincibility() -> void:
	_has_invincibility_frames = true
	_invincibility_frames = INVINCIBILITY_TIME


func _update_invincibility_timer(delta: float) -> void:
	if not _has_invincibility_frames:
		return

	_invincibility_frames -= delta

	if _invincibility_frames <= 0.0:
		_has_invincibility_frames = false
		_invincibility_frames = 0.0


func _update_invincibility_visuals() -> void:
	if not _has_invincibility_frames:
		_visuals.modulate.a = 1.0
		return

	var flash := int(_invincibility_frames * INVINCIBILITY_FLASH_SPEED) % 2 == 0
	_visuals.modulate.a = 1.0 if flash else 0.5


# ==================================================
# MORTE E RESET DE TREINAMENTO
# ==================================================

func _handle_death() -> void:
	if _cur_state == State.DEAD:
		return

	ai_deaths_total += 1

	Signals.player_died.emit()
	_cur_state = State.DEAD

	if _is_training_mode():
		_reset_after_training_death()


func _is_training_mode() -> bool:
	var sync_node := get_tree().current_scene.find_child("Sync", true, false)

	if sync_node == null:
		return false

	if not "control_mode" in sync_node:
		return false

	return sync_node.control_mode == 1


func _reset_after_training_death() -> void:
	global_position = initial_position
	velocity = Vector2.ZERO

	_touched_by_enemy = false

	grant_invincibility()
	_cur_state = State.MOVE


func _process_dead(_delta: float) -> void:
	pass


func _check_environmental_death() -> void:
	if _head_check_component.is_hit():
		_handle_death()

	if _stuck_inside_geometry_component.has_been_stuck():
		_handle_death()


# ==================================================
# ANIMAÇÕES
# ==================================================

func _update_animation() -> void:
	if GameState.is_halted():
		_sprite_head.pause()
		_sprite_body.pause()
		return

	_visuals.scale.x = (
		1.0
		if _cur_dir == Types.Direction.RIGHT
		else -1.0
	)

	_update_body_animation()
	_update_head_animation()


func _update_body_animation() -> void:
	match _cur_state:
		State.UNDEFINED:
			assert(false)
			_sprite_body.play("idle")

		State.MOVE:
			if not is_on_floor():
				_sprite_body.play(
					"jump_up" if velocity.y < 0.0 else "jump_down"
				)
			elif absf(velocity.x) > 0.1:
				_sprite_body.play("walk")
			else:
				_sprite_body.play("idle")

		State.DEAD:
			_sprite_body.play("hurt")


func _update_head_animation() -> void:
	if _cur_state != State.MOVE:
		_sprite_head.play("invisible")
		return

	var is_firing := _time_since_last_fire_spit < FIRE_SPIT_ANIMATION_TIME
	var is_jumping_up := not is_on_floor() and velocity.y < 0.0

	if is_firing:
		if _looking_up:
			_sprite_head.play(
				"jump_fire_up" if is_jumping_up else "fire_up"
			)
		else:
			_sprite_head.play(
				"jump_fire" if is_jumping_up else "fire"
			)
	else:
		if _looking_up:
			_sprite_head.play(
				"jump_up" if is_jumping_up else "normal_up"
			)
		else:
			_sprite_head.play(
				"jump" if is_jumping_up else "normal"
			)


# ==================================================
# EVENTOS
# ==================================================

func _on_enemy_detection_hitbox_body_entered(_body: Node2D) -> void:
	if _has_invincibility_frames:
		return

	_touched_by_enemy = true


func _update_fire_timer(delta: float) -> void:
	_time_since_last_fire_spit += delta
