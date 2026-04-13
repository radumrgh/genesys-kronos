extends Control

const WORLD_VIEW_SCRIPT := preload("res://scripts/world_view.gd")

var snapshot_data: Dictionary = {}
var selected_agent_id: String = ""
var autoplay_enabled := false

var world_view: Control
var timer: Timer
var tick_label: Label
var summary_label: Label
var metrics_label: Label
var agent_list: ItemList
var details_view: RichTextLabel
var events_view: RichTextLabel
var output_view: RichTextLabel
var python_edit: LineEdit
var snapshot_edit: LineEdit
var db_edit: LineEdit
var auto_button: Button


func _ready() -> void:
    _build_ui()
    _load_snapshot()


func _build_ui() -> void:
    anchor_right = 1.0
    anchor_bottom = 1.0

    timer = Timer.new()
    timer.wait_time = 0.75
    timer.timeout.connect(_on_timer_timeout)
    add_child(timer)

    var root := HSplitContainer.new()
    root.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
    root.split_offset = 1080
    add_child(root)

    var left_column := VBoxContainer.new()
    left_column.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    left_column.size_flags_vertical = Control.SIZE_EXPAND_FILL
    root.add_child(left_column)

    tick_label = Label.new()
    tick_label.text = "Genesys World UI"
    tick_label.add_theme_font_size_override("font_size", 26)
    left_column.add_child(tick_label)

    summary_label = Label.new()
    summary_label.text = "Python sim + Godot view"
    summary_label.modulate = Color(0.80, 0.84, 0.88, 1.0)
    left_column.add_child(summary_label)

    metrics_label = Label.new()
    metrics_label.text = "Metrics will appear after loading a snapshot."
    metrics_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
    metrics_label.modulate = Color(0.89, 0.83, 0.65, 1.0)
    left_column.add_child(metrics_label)

    world_view = WORLD_VIEW_SCRIPT.new()
    world_view.custom_minimum_size = Vector2(960, 860)
    world_view.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    world_view.size_flags_vertical = Control.SIZE_EXPAND_FILL
    left_column.add_child(world_view)

    var footer := Label.new()
    footer.text = "Legend: houses, well, tavern, field, forest, live stimuli, and selected agent highlight."
    footer.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
    footer.modulate = Color(0.77, 0.81, 0.84, 1.0)
    left_column.add_child(footer)

    var sidebar := ScrollContainer.new()
    sidebar.custom_minimum_size = Vector2(420, 900)
    sidebar.size_flags_vertical = Control.SIZE_EXPAND_FILL
    root.add_child(sidebar)

    var sidebar_content := VBoxContainer.new()
    sidebar_content.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    sidebar_content.size_flags_vertical = Control.SIZE_EXPAND_FILL
    sidebar.add_child(sidebar_content)

    sidebar_content.add_child(_section_title("Control"))
    python_edit = _make_line_edit("python")
    snapshot_edit = _make_line_edit(ProjectSettings.globalize_path("res://../data/ui_snapshot.json"))
    db_edit = _make_line_edit(ProjectSettings.globalize_path("res://../data/village.db"))
    sidebar_content.add_child(_labeled_field("Python executable", python_edit))
    sidebar_content.add_child(_labeled_field("Snapshot JSON", snapshot_edit))
    sidebar_content.add_child(_labeled_field("SQLite DB", db_edit))

    var button_row := HBoxContainer.new()
    button_row.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    sidebar_content.add_child(button_row)

    var reset_button := Button.new()
    reset_button.text = "Reset"
    reset_button.pressed.connect(_on_reset_pressed)
    button_row.add_child(reset_button)

    var step_button := Button.new()
    step_button.text = "Step"
    step_button.pressed.connect(_on_step_pressed)
    button_row.add_child(step_button)

    auto_button = Button.new()
    auto_button.text = "Auto: Off"
    auto_button.toggle_mode = true
    auto_button.toggled.connect(_on_auto_toggled)
    button_row.add_child(auto_button)

    var refresh_button := Button.new()
    refresh_button.text = "Refresh"
    refresh_button.pressed.connect(_load_snapshot)
    button_row.add_child(refresh_button)

    sidebar_content.add_child(_section_title("Agents"))
    agent_list = ItemList.new()
    agent_list.custom_minimum_size = Vector2(380, 240)
    agent_list.item_selected.connect(_on_agent_selected)
    sidebar_content.add_child(agent_list)

    sidebar_content.add_child(_section_title("Selected Agent"))
    details_view = _make_text_panel(220)
    sidebar_content.add_child(details_view)

    sidebar_content.add_child(_section_title("Recent Events"))
    events_view = _make_text_panel(240)
    sidebar_content.add_child(events_view)

    sidebar_content.add_child(_section_title("Command Output"))
    output_view = _make_text_panel(150)
    sidebar_content.add_child(output_view)


func _section_title(text: String) -> Label:
    var label := Label.new()
    label.text = text
    label.add_theme_font_size_override("font_size", 18)
    label.modulate = Color(0.96, 0.91, 0.72, 1.0)
    return label


func _labeled_field(title: String, field: LineEdit) -> VBoxContainer:
    var box := VBoxContainer.new()
    var label := Label.new()
    label.text = title
    label.modulate = Color(0.78, 0.82, 0.86, 1.0)
    box.add_child(label)
    box.add_child(field)
    return box


func _make_line_edit(value: String) -> LineEdit:
    var line_edit := LineEdit.new()
    line_edit.text = value
    line_edit.size_flags_horizontal = Control.SIZE_EXPAND_FILL
    return line_edit


func _make_text_panel(min_height: float) -> RichTextLabel:
    var panel := RichTextLabel.new()
    panel.bbcode_enabled = false
    panel.scroll_active = true
    panel.fit_content = false
    panel.custom_minimum_size = Vector2(380, min_height)
    return panel


func _on_reset_pressed() -> void:
    _run_python_command(0, true)


func _on_step_pressed() -> void:
    _run_python_command(1, false)


func _on_auto_toggled(enabled: bool) -> void:
    autoplay_enabled = enabled
    auto_button.text = "Auto: On" if enabled else "Auto: Off"
    if autoplay_enabled:
        timer.start()
    else:
        timer.stop()


func _on_timer_timeout() -> void:
    if autoplay_enabled:
        _run_python_command(1, false)


func _on_agent_selected(index: int) -> void:
    selected_agent_id = String(agent_list.get_item_metadata(index))
    _update_selected_agent_panel()
    world_view.call("set_snapshot", snapshot_data, selected_agent_id)


func _run_python_command(ticks: int, reset: bool) -> void:
    var python_bin := python_edit.text.strip_edges()
    var main_script := ProjectSettings.globalize_path("res://../main.py")
    var args := PackedStringArray([
        main_script,
        "--ticks",
        str(ticks),
        "--db",
        db_edit.text.strip_edges(),
        "--snapshot",
        snapshot_edit.text.strip_edges(),
        "--quiet",
    ])
    if reset:
        args.append("--reset")

    var output: Array = []
    var exit_code := OS.execute(python_bin, args, output, true, false)
    _set_output_text("Exit code: %d\n%s" % [exit_code, "\n".join(output)])
    if exit_code == 0:
        _load_snapshot()


func _load_snapshot() -> void:
    var snapshot_path := snapshot_edit.text.strip_edges()
    if snapshot_path.is_empty():
        _set_output_text("Snapshot path is empty.")
        return
    if not FileAccess.file_exists(snapshot_path):
        tick_label.text = "No snapshot loaded"
        summary_label.text = "Press Reset to create the initial village snapshot."
        world_view.call("set_snapshot", {}, "")
        agent_list.clear()
        _set_text(details_view, "No agent selected.")
        _set_text(events_view, "No events yet.")
        metrics_label.text = "Metrics unavailable."
        return

    var file := FileAccess.open(snapshot_path, FileAccess.READ)
    if file == null:
        _set_output_text("Could not open snapshot file:\n%s" % snapshot_path)
        return

    var parsed := JSON.parse_string(file.get_as_text())
    if typeof(parsed) != TYPE_DICTIONARY:
        _set_output_text("Snapshot JSON is invalid.")
        return

    snapshot_data = parsed
    if selected_agent_id.is_empty():
        var agents: Array = snapshot_data.get("agents", [])
        if not agents.is_empty():
            selected_agent_id = String((agents[0] as Dictionary).get("agent_id", ""))

    _update_header()
    _update_agent_list()
    _update_selected_agent_panel()
    _update_events_panel()
    world_view.call("set_snapshot", snapshot_data, selected_agent_id)


func _update_header() -> void:
    tick_label.text = "Tick %s | Hour %s | %s" % [
        str(snapshot_data.get("tick", 0)),
        str(snapshot_data.get("hour_of_day", 0)).pad_zeros(2),
        "Night" if bool(snapshot_data.get("is_night", false)) else "Day",
    ]

    var world: Dictionary = snapshot_data.get("world", {})
    var agent_count := (snapshot_data.get("agents", []) as Array).size()
    var stimuli_count := (world.get("active_stimuli", []) as Array).size()
    var metrics: Dictionary = snapshot_data.get("metrics", {})
    summary_label.text = "%d agents | %d active stimuli | DB: %s" % [
        agent_count,
        stimuli_count,
        db_edit.text.get_file(),
    ]
    metrics_label.text = "Confirmed investigations: %s | False alarms: %s | Goal changes: %s | Belief-influenced actions: %s | Stability: %.2f" % [
        str(metrics.get("investigations_confirmed", 0)),
        str(metrics.get("false_alarms", 0)),
        str(metrics.get("goal_changes", 0)),
        str(metrics.get("belief_influenced_actions", 0)),
        float(metrics.get("stability_score", 0.0)),
    ]


func _update_agent_list() -> void:
    agent_list.clear()
    var agents: Array = snapshot_data.get("agents", [])
    for agent_data in agents:
        var agent: Dictionary = agent_data
        var text := "%s | %s | H %.2f | E %.2f | Fear %.2f" % [
            String(agent.get("name", "?")),
            String(agent.get("goal", "idle")),
            float(agent.get("hunger", 0.0)),
            float(agent.get("energy", 0.0)),
            float(agent.get("fear", 0.0)),
        ]
        agent_list.add_item(text)
        var item_index := agent_list.get_item_count() - 1
        var agent_id := String(agent.get("agent_id", ""))
        agent_list.set_item_metadata(item_index, agent_id)
        if agent_id == selected_agent_id:
            agent_list.select(item_index)


func _update_selected_agent_panel() -> void:
    var agent := _agent_by_id(selected_agent_id)
    if agent.is_empty():
        _set_text(details_view, "No agent selected.")
        return

    var belief_lines: Array[String] = []
    for belief_data in agent.get("beliefs", []):
        var belief: Dictionary = belief_data
        belief_lines.append(
            "%s %s %s (%.2f, %s)" % [
                String(belief.get("subject", "")),
                String(belief.get("predicate", "")),
                String(belief.get("object", "")),
                float(belief.get("confidence", 0.0)),
                String(belief.get("source_type", "")),
            ]
        )
        if belief_lines.size() >= 5:
            break

    var rule_lines: Array[String] = []
    for rule_data in agent.get("rules", []):
        var rule: Dictionary = rule_data
        rule_lines.append(
            "%s (%.2f, used %s)" % [
                String(rule.get("rule_text", "")),
                float(rule.get("confidence", 0.0)),
                str(rule.get("usage_count", 0)),
            ]
        )
        if rule_lines.size() >= 4:
            break

    var trust_lines: Array[String] = []
    for trust_data in agent.get("top_trust", []):
        var trust_pair: Dictionary = trust_data
        trust_lines.append(
            "%s: T %.2f | F %.2f | R %.2f | A %.2f" % [
                String(trust_pair.get("target_id", "")),
                float(trust_pair.get("trust", 0.0)),
                float(trust_pair.get("familiarity", 0.0)),
                float(trust_pair.get("resentment", 0.0)),
                float(trust_pair.get("attachment", 0.0)),
            ]
        )

    var details := [
        "Name: %s" % String(agent.get("name", "?")),
        "Agent ID: %s" % String(agent.get("agent_id", "")),
        "Location: %s" % String(agent.get("current_location", "unknown")),
        "Goal: %s" % String(agent.get("goal", "")),
        "Last action: %s" % String(agent.get("last_action", "")),
        "Position: (%d, %d)" % [int((agent.get("position", {}) as Dictionary).get("x", 0)), int((agent.get("position", {}) as Dictionary).get("y", 0))],
        "Needs -> hunger %.2f | energy %.2f | fatigue %.2f" % [
            float(agent.get("hunger", 0.0)),
            float(agent.get("energy", 0.0)),
            float(agent.get("fatigue", 0.0)),
        ],
        "Emotions -> fear %.2f | curiosity %.2f | calm %.2f" % [
            float(agent.get("fear", 0.0)),
            float(agent.get("curiosity", 0.0)),
            float(agent.get("calm", 0.0)),
        ],
        "",
        "Beliefs:",
        "  %s" % ("\n  ".join(belief_lines) if not belief_lines.is_empty() else "none"),
        "",
        "Top trust:",
        "  %s" % ("\n  ".join(trust_lines) if not trust_lines.is_empty() else "none"),
        "",
        "Rules:",
        "  %s" % ("\n  ".join(rule_lines) if not rule_lines.is_empty() else "none"),
    ]
    _set_text(details_view, "\n".join(details))


func _update_events_panel() -> void:
    var lines: Array[String] = []
    for event_data in snapshot_data.get("recent_events", []):
        var event: Dictionary = event_data
        lines.append(
            "[T%s] %s @ %s | %s" % [
                str(event.get("tick", 0)),
                String(event.get("event_type", "")),
                String(event.get("location", "")),
                String(event.get("summary", "")),
            ]
        )
    _set_text(events_view, "\n".join(lines) if not lines.is_empty() else "No recent events.")


func _agent_by_id(agent_id: String) -> Dictionary:
    for agent_data in snapshot_data.get("agents", []):
        var agent: Dictionary = agent_data
        if String(agent.get("agent_id", "")) == agent_id:
            return agent
    return {}


func _set_text(view: RichTextLabel, text: String) -> void:
    view.clear()
    view.append_text(text)


func _set_output_text(text: String) -> void:
    _set_text(output_view, text)
