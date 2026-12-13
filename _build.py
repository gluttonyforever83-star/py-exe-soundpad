import PyInstaller.__main__
PyInstaller.__main__.run(["--noconfirm","--onefile","--noconsole","--name","soundpad","--runtime-hook","_rt_hook.py","--collect-all","customtkinter","soundpad.py"])
