set -eu
python3 - "${MEMCACHE_CONFIG_DIR}"/mmc-local-standalone.conf <<'PY'
import re, sys
from pathlib import Path
key = "ubsio.standalone.force_new_disk"
setting = re.compile(r"\s*" + re.escape(key) + r"(?=[\s:=]|$)", re.IGNORECASE)
safe = re.compile(r"\s*" + re.escape(key) + r"\s*=\s*false\s*")
for filename in dict.fromkeys(sys.argv[1:]):
    path = Path(filename)
    with path.open() as config:
        entries = [line for line in config if setting.match(line)]
    if len(entries) != 1 or not safe.fullmatch(entries[0]):
        sys.exit(f"{path}: existing pool requires exactly one explicit '{key} = false'")
PY
