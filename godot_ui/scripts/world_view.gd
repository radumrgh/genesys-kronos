extends Control

var snapshot: Dictionary = {}
var selected_agent_id: String = ""


func set_snapshot(data: Dictionary, agent_id: String = "") -> void:
    snapshot = data.duplicate(true)
    selected_agent_id = agent_id
    queue_redraw()


func _draw() -> void:
    if snapshot.is_empty():
        _draw_placeholder()
        return

    var world: Dictionary = snapshot.get("world", {})
    var world_width := int(world.get("width", 40))
    var world_height := int(world.get("height", 40))

    var margin := 20.0
    var usable_size := get_size() - Vector2.ONE * margin * 2.0
    var cell_size := min(usable_size.x / float(world_width), usable_size.y / float(world_height))
    var board_size := Vector2(cell_size * world_width, cell_size * world_height)
    var origin := Vector2((get_size().x - board_size.x) * 0.5, (get_size().y - board_size.y) * 0.5)

    draw_rect(Rect2(origin, board_size), Color(0.13, 0.17, 0.19, 1.0), true)
    _draw_grid(origin, world_width, world_height, cell_size)
    _draw_locations(origin, cell_size, world.get("locations", {}))
    _draw_stimuli(origin, cell_size, world.get("active_stimuli", []))
    _draw_agents(origin, cell_size, snapshot.get("agents", []))

    if bool(snapshot.get("is_night", false)):
        draw_rect(Rect2(origin, board_size), Color(0.03, 0.05, 0.11, 0.20), true)


func _draw_placeholder() -> void:
    draw_rect(Rect2(Vector2.ZERO, get_size()), Color(0.10, 0.12, 0.14, 1.0), true)
    var font := ThemeDB.fallback_font
    if font != null:
        draw_string(font, Vector2(24, 42), "No snapshot loaded yet. Press Reset or Step.", HORIZONTAL_ALIGNMENT_LEFT, -1, 20, Color.WHITE)


func _draw_grid(origin: Vector2, world_width: int, world_height: int, cell_size: float) -> void:
    var line_color := Color(1, 1, 1, 0.06)
    for x in range(world_width + 1):
        var x_pos := origin.x + float(x) * cell_size
        draw_line(Vector2(x_pos, origin.y), Vector2(x_pos, origin.y + float(world_height) * cell_size), line_color, 1.0)
    for y in range(world_height + 1):
        var y_pos := origin.y + float(y) * cell_size
        draw_line(Vector2(origin.x, y_pos), Vector2(origin.x + float(world_width) * cell_size, y_pos), line_color, 1.0)


func _draw_locations(origin: Vector2, cell_size: float, locations: Dictionary) -> void:
    var font := ThemeDB.fallback_font
    for location_key in locations.keys():
        var location: Dictionary = locations[location_key]
        var kind := String(location.get("kind", ""))
        var cells: Array = location.get("cells", [])
        var color := _location_color(kind)

        var average := Vector2.ZERO
        for cell_data in cells:
            var cell: Dictionary = cell_data
            var x := int(cell.get("x", 0))
            var y := int(cell.get("y", 0))
            average += Vector2(x + 0.5, y + 0.5)
            var rect := Rect2(origin + Vector2(x, y) * cell_size, Vector2.ONE * cell_size).grow(-1.0)
            draw_rect(rect, color, true)

        if font != null and cells.size() > 0:
            average /= float(cells.size())
            var label := _location_abbreviation(String(location_key), kind)
            var label_pos := origin + average * cell_size + Vector2(-9, 5)
            draw_string(font, label_pos, label, HORIZONTAL_ALIGNMENT_LEFT, -1, 14, Color(0.05, 0.08, 0.10, 0.95))


func _draw_stimuli(origin: Vector2, cell_size: float, stimuli: Array) -> void:
    for stimulus_data in stimuli:
        var stimulus: Dictionary = stimulus_data
        var position: Dictionary = stimulus.get("position", {})
        var x := int(position.get("x", 0))
        var y := int(position.get("y", 0))
        var intensity := float(stimulus.get("intensity", 0.5))
        var event_type := String(stimulus.get("event_type", ""))
        var center := origin + Vector2(x + 0.5, y + 0.5) * cell_size
        var radius := max(4.0, cell_size * (0.20 + intensity * 0.25))
        draw_circle(center, radius, _stimulus_color(event_type))


func _draw_agents(origin: Vector2, cell_size: float, agents: Array) -> void:
    var font := ThemeDB.fallback_font
    for agent_data in agents:
        var agent: Dictionary = agent_data
        var position: Dictionary = agent.get("position", {})
        var x := int(position.get("x", 0))
        var y := int(position.get("y", 0))
        var center := origin + Vector2(x + 0.5, y + 0.5) * cell_size
        var agent_id := String(agent.get("agent_id", ""))
        var hunger := float(agent.get("hunger", 0.0))
        var fear := float(agent.get("fear", 0.0))
        var calm := float(agent.get("calm", 0.0))
        var fill := Color(0.27 + calm * 0.25, 0.35 + (1.0 - hunger) * 0.35, 0.30 + fear * 0.35, 1.0)
        var radius := max(5.0, cell_size * 0.28)

        if agent_id == selected_agent_id:
            draw_circle(center, radius + 4.0, Color(1.0, 0.95, 0.70, 0.95))
        draw_circle(center, radius, fill)

        if font != null:
            var initial := String(agent.get("name", "?")).substr(0, 1)
            draw_string(font, center + Vector2(-4, 5), initial, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color(0, 0, 0, 0.9))


func _location_color(kind: String) -> Color:
    match kind:
        "house":
            return Color(0.82, 0.63, 0.46, 0.95)
        "well":
            return Color(0.39, 0.68, 0.86, 0.95)
        "tavern":
            return Color(0.70, 0.50, 0.31, 0.95)
        "field":
            return Color(0.48, 0.69, 0.41, 0.95)
        "forest":
            return Color(0.22, 0.49, 0.28, 0.95)
        _:
            return Color(0.55, 0.55, 0.55, 0.90)


func _stimulus_color(event_type: String) -> Color:
    match event_type:
        "noise_in_forest":
            return Color(1.0, 0.85, 0.35, 0.85)
        "resource_shortage":
            return Color(0.93, 0.58, 0.23, 0.85)
        "agent_conflict":
            return Color(0.89, 0.27, 0.27, 0.90)
        _:
            return Color(0.90, 0.90, 0.90, 0.70)


func _location_abbreviation(location_key: String, kind: String) -> String:
    if kind == "house":
        return location_key.replace("house_", "H")
    if kind == "well":
        return "W"
    if kind == "tavern":
        return "T"
    if kind == "field":
        return "F"
    if kind == "forest":
        return "Fo"
    return "?"
