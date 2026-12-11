"""Per-user app settings (theme mode, colour overrides, panel sizes and visibility, window
geometry, recent cases). Stored in the user's app-config folder
(%APPDATA%\\coronary1d_gui\\settings.json on Windows), never inside a case folder."""
import json
import os

from PySide6.QtCore import QStandardPaths


def settings_path():
    if os.environ.get("COR1D_GUI_SETTINGS"):          # tests: keep the user's file untouched
        return os.environ["COR1D_GUI_SETTINGS"]
    base = (os.environ.get("APPDATA")
            or QStandardPaths.writableLocation(QStandardPaths.GenericConfigLocation))
    return os.path.join(base, "coronary1d_gui", "settings.json")


class Settings:
    def __init__(self, path=None):
        self.path = path or settings_path()
        self.data = {}
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                self.data = d
        except (OSError, ValueError):
            self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)
