# -*- coding: utf-8 -*-
# KV_NAVIGATOR_1 · 分步向导（端口 18761）
import os, sys
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ.setdefault("KV_NAVIGATOR_HOME", os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "_data"))
from kv_navigator.ui.server import serve
try:
    serve(scheme="a", port=18761)
except Exception as exc:  # --noconsole：出错没有控制台可看 → 落盘日志 + 原生弹窗
    import traceback
    from pathlib import Path
    log = Path(os.environ["KV_NAVIGATOR_HOME"]) / "启动错误.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(traceback.format_exc(), encoding="utf-8")
    except OSError:
        pass
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(0, f"启动失败：{exc}\n详情：{log}", "KV Navigator", 0x10)
    except Exception:
        pass
