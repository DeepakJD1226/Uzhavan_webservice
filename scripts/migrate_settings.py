"""Preserve existing settings and back up before changing legacy defaults."""
import shutil
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / ".env"
if not path.exists():
    shutil.copyfile(root / ".env.example", path)
else:
    text = path.read_text(encoding="utf-8-sig")
    lines, keys = [], set()
    for line in text.splitlines():
        name, sep, value = line.partition("=")
        name = name.strip()
        if sep and not name.startswith("#"):
            keys.add(name)
        if name == "AIR_TTS_PROVIDER" and value.strip().strip(chr(34)+chr(39)) == "espeak":
            line = "AIR_TTS_PROVIDER=mms"
        lines.append(line)
    if "AIR_TTS_PROVIDER" not in keys:
        lines.append("AIR_TTS_PROVIDER=mms")
    if "AIR_LOW_MEMORY" not in keys:
        lines.append("AIR_LOW_MEMORY=true")
    updated = chr(10).join(lines) + chr(10)
    if updated != text:
        stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
        shutil.copy2(path, root / (".env.backup-" + stamp))
        path.write_text(updated, encoding="utf-8")
print("Settings migrated; original values and secrets preserved.")
