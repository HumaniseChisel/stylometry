"""KeyboardEvent.code vocabulary and conversions from legacy key identifiers.

The shared schema stores `code` (physical key, layout independent) and `key`
(produced character). Models embed `code`. Older datasets only carry a legacy
JavaScript `keyCode` (Aalto 136M, KVC) or a character (CMU, the v1 app), so
this module maps those onto `code` assuming a US QWERTY layout.
"""
from __future__ import annotations

import string

PAD = "<pad>"
UNK = "<unk>"

_LETTERS = [f"Key{c}" for c in string.ascii_uppercase]
_DIGITS = [f"Digit{d}" for d in range(10)]
_FKEYS = [f"F{i}" for i in range(1, 25)]
_NUMPAD = [f"Numpad{d}" for d in range(10)] + [
    "NumpadAdd", "NumpadSubtract", "NumpadMultiply", "NumpadDivide",
    "NumpadDecimal", "NumpadEnter", "NumpadEqual", "NumpadComma", "NumLock",
]
_PUNCT = [
    "Backquote", "Minus", "Equal", "BracketLeft", "BracketRight", "Backslash",
    "Semicolon", "Quote", "Comma", "Period", "Slash", "IntlBackslash",
    "IntlRo", "IntlYen",
]
_CONTROL = [
    "Space", "Enter", "Backspace", "Tab", "Escape", "CapsLock", "Delete", "Insert",
    "ShiftLeft", "ShiftRight", "ControlLeft", "ControlRight", "AltLeft", "AltRight",
    "MetaLeft", "MetaRight", "ContextMenu",
    "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
    "Home", "End", "PageUp", "PageDown", "PrintScreen", "ScrollLock", "Pause",
    "Lang1", "Lang2", "Convert", "NonConvert", "KanaMode",
    "AudioVolumeMute", "AudioVolumeDown", "AudioVolumeUp",
    "MediaPlayPause", "MediaTrackNext", "MediaTrackPrevious", "MediaStop",
    "Unidentified",
]

#: Fixed vocabulary. Index 0 is padding, 1 is unknown. Append only, never
#: reorder: trained embedding tables depend on these indices.
VOCAB: list[str] = [PAD, UNK] + _LETTERS + _DIGITS + _PUNCT + _CONTROL + _FKEYS + _NUMPAD
CODE_TO_ID: dict[str, int] = {c: i for i, c in enumerate(VOCAB)}
PAD_ID = 0
UNK_ID = 1


def code_id(code: str | None) -> int:
    return CODE_TO_ID.get(code or "", UNK_ID)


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
