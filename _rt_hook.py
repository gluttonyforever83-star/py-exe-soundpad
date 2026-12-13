import os, sys, shutil
try:
    if getattr(sys, "frozen", False):
        src = sys._MEIPASS
        dst = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.dirname(sys.executable), "soundpad")
        os.makedirs(dst, exist_ok=True)
        for n in []:
            s = os.path.join(src, n)
            d = os.path.join(dst, n)
            if os.path.exists(s) and not os.path.exists(d):
                if os.path.isdir(s):
                    shutil.copytree(s, d)
                else:
                    shutil.copy2(s, d)
        os.chdir(dst)
        os.environ["APP_DIR"] = dst
except Exception:
    pass
