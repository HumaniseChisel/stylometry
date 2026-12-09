"""Legacy key identifiers -> KeyboardEvent.code (spec 1), US QWERTY layout.

Older datasets carry a JavaScript `keyCode` (Aalto 136M, KVC) or only the
produced character (CMU, BKSD, site v1). The integer vocabulary that models
embed lives in `keystroke.features` (`code_id`).
"""
from __future__ import annotations

import string

# --- legacy JavaScript keyCode -> code (US layout) ------------------------
KEYCODE_TO_CODE: dict[int, str] = {
    8: "Backspace", 9: "Tab", 13: "Enter", 16: "ShiftLeft", 17: "ControlLeft",
    18: "AltLeft", 19: "Pause", 20: "CapsLock", 27: "Escape", 32: "Space",
    33: "PageUp", 34: "PageDown", 35: "End", 36: "Home", 37: "ArrowLeft",
    38: "ArrowUp", 39: "ArrowRight", 40: "ArrowDown", 44: "PrintScreen",
    45: "Insert", 46: "Delete", 91: "MetaLeft", 92: "MetaRight", 93: "ContextMenu",
    96: "Numpad0", 97: "Numpad1", 98: "Numpad2", 99: "Numpad3", 100: "Numpad4",
    101: "Numpad5", 102: "Numpad6", 103: "Numpad7", 104: "Numpad8", 105: "Numpad9",
    106: "NumpadMultiply", 107: "NumpadAdd", 109: "NumpadSubtract",
    110: "NumpadDecimal", 111: "NumpadDivide", 144: "NumLock", 145: "ScrollLock",
    173: "Minus", 181: "AudioVolumeMute", 182: "AudioVolumeDown", 183: "AudioVolumeUp",
    186: "Semicolon", 187: "Equal", 188: "Comma", 189: "Minus", 190: "Period",
    191: "Slash", 192: "Backquote", 219: "BracketLeft", 220: "Backslash",
    221: "BracketRight", 222: "Quote", 226: "IntlBackslash",
    59: "Semicolon", 61: "Equal",  # Firefox variants
}
for _i, _c in enumerate(string.ascii_uppercase):
    KEYCODE_TO_CODE[65 + _i] = f"Key{_c}"
for _d in range(10):
    KEYCODE_TO_CODE[48 + _d] = f"Digit{_d}"
for _i in range(1, 25):
    KEYCODE_TO_CODE[111 + _i] = f"F{_i}"


def keycode_to_code(keycode: int) -> str:
    return KEYCODE_TO_CODE.get(int(keycode), "Unidentified")


# --- character -> (code, needs_shift) on a US layout ----------------------
_SHIFTED_DIGITS = ")!@#$%^&*("
_PUNCT_PAIRS = {
    "`": ("Backquote", False), "~": ("Backquote", True),
    "-": ("Minus", False), "_": ("Minus", True),
    "=": ("Equal", False), "+": ("Equal", True),
    "[": ("BracketLeft", False), "{": ("BracketLeft", True),
    "]": ("BracketRight", False), "}": ("BracketRight", True),
    "\\": ("Backslash", False), "|": ("Backslash", True),
    ";": ("Semicolon", False), ":": ("Semicolon", True),
    "'": ("Quote", False), '"': ("Quote", True),
    ",": ("Comma", False), "<": ("Comma", True),
    ".": ("Period", False), ">": ("Period", True),
    "/": ("Slash", False), "?": ("Slash", True),
    " ": ("Space", False), "\n": ("Enter", False), "\t": ("Tab", False),
}
_NAMED_KEYS = {
    "Enter": "Enter", "Backspace": "Backspace", "Tab": "Tab", "Escape": "Escape",
    "Shift": "ShiftLeft", "Control": "ControlLeft", "Alt": "AltLeft", "Meta": "MetaLeft",
    "CapsLock": "CapsLock", "Delete": "Delete", "ArrowLeft": "ArrowLeft",
    "ArrowRight": "ArrowRight", "ArrowUp": "ArrowUp", "ArrowDown": "ArrowDown",
    "Home": "Home", "End": "End", "PageUp": "PageUp", "PageDown": "PageDown",
}


def char_to_code(ch: str) -> tuple[str, bool]:
    """Map a produced character (KeyboardEvent.key) to (code, shift_needed)."""
    if ch in _NAMED_KEYS:
        return _NAMED_KEYS[ch], False
    if len(ch) != 1:
        return "Unidentified", False
    if ch.isascii() and ch.isalpha():
        return f"Key{ch.upper()}", ch.isupper()
    if ch.isdigit() and ch.isascii():
        return f"Digit{ch}", False
    if ch in _SHIFTED_DIGITS:
        return f"Digit{_SHIFTED_DIGITS.index(ch)}", True
    if ch in _PUNCT_PAIRS:
        return _PUNCT_PAIRS[ch]
    return "Unidentified", False
