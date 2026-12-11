"""One module per printed part. Each module defines

    META      name, material, print settings, quantity, mirrored, notes
    make()    the part in ASSEMBLY coordinates (body frame, mm; the LEFT
              instance for mirrored parts, the first instance otherwise)
    placements() (optional) -> list of functions shape -> shape that put
              every further instance in place (default: identity, plus the
              y-mirror for mirrored parts)
    PRINT_ROT (optional) (rx, ry, rz) degrees applied before laying the
              part on the bed (default: none; the build lays the part's
              lowest face on z = 0 and centres it)

The list below is the build order (and the print order in BUILD.md).
"""

PART_MODULES = [
    "gearbox_rear_plate",
    "gearbox_front_plate",
    "gear_stage1",
    "stub_boss_rear",
    "gear_output",
    "conrod",
    "yoke",
    "cartridge_cap",
    "spar_horn",
    "shoulder_front_frame",
    "stub_boss_front",
    "spar_splice",
    "spar_end_fitting",
    "blade_clip_arm",
    "blade_clip_hand",
    "le_panel_arm",
    "le_panel_hand",
    "avionics_deck",
    "tail_node",
    "tail_carriage",
    "tail_fan_slider",
    "tail_blade_root",
    "fin_root",
    "shell_nose",
    "shell_mid_upper",
    "shell_mid_lower",
    "shell_tail_upper",
    "shell_tail_lower",
]
