"""Small control helpers for frontend (terminal command handling).

This keeps parsing and command dispatch out of UI classes.
"""

from typing import Optional, Sequence

from PyQt6.QtWidgets import QMainWindow


def handle_terminal_command(main_window: QMainWindow, cmd: str) -> str:
    """Parse a terminal command string and dispatch it against
    the `main_window` API. Returns a textual response for the terminal.

    The function intentionally keeps minimal UI assumptions and returns
    friendly status strings.
    """
    if not cmd:
        return ""

    cmd = cmd.strip()

    # Direct commands -> mapping to main_window methods
    cmds_map = {
        "cfg open": main_window.terminal_cfg_open,
        "cfg close": main_window.close_current_yaml,
    }

    # find matching command key (prefix match)
    matched = None
    for key in cmds_map:
        if cmd.startswith(key):
            matched = key
            break

    if matched is None:
        return f"Unknown command: {cmd}"

    # Extract args (rest after command key)
    rest = cmd[len(matched) :].strip()
    args: Optional[Sequence[str]] = None
    if rest:
        args = rest.split()

    try:
        result = cmds_map[matched](args)
        return result if result is not None else ""
    except Exception as e:
        return f"[ERROR] {e}"
