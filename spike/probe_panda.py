import sys
from panda3d.core import loadPrcFileData
loadPrcFileData("", "notify-level-display debug\nnotify-level-glgsg debug\nnotify-level-cocoadisplay debug")
for a in sys.argv[1:]:
    loadPrcFileData("", a)
from direct.showbase.ShowBase import ShowBase
b = ShowBase(windowType=sys.argv[0] and "offscreen" if "off" in sys.argv[1:2] else "onscreen")
print("OK", b.win, b.win.getGsg().getDriverRenderer() if b.win else None)
