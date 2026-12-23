"""Draw the small portraits of the characters (static/cast) with the page's own stage.

usage: portraits.py [url file] [character ...]   (the server has to run)
"""

import base64
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = Path(sys.argv[1] if len(sys.argv) > 1 else ".url").read_text().strip()
GPU = ["--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"]
DRAW = """async id=>{
  const a=window.avatar,r=roles.find(x=>x.id===id)
  a.visible=false
  await a.show(r)
  a.renderer.setPixelRatio(1);a.renderer.setSize(360,360,false)
  const c=a.camera;c.fov=17;c.aspect=1
  c.position.set(0,a.head-a.size*.25,a.size*8);c.lookAt(0,a.head-a.size*.16,0);c.updateProjectionMatrix()
  for(let i=0;i<40;i++)a.step(1/30)
  a.vrm.expressionManager.setValue('blink',0);a.vrm.update(0)
  a.renderer.render(a.scene,c)
  return a.canvas.toDataURL('image/png')
}"""

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", args=GPU)
    page = browser.new_page(viewport={"width": 1450, "height": 933})
    page.on("pageerror", lambda e: print("error", e))
    page.goto(URL)
    page.wait_for_function("()=>window.avatar?.vrm&&roles.length", timeout=90000)
    for role in sys.argv[2:] or page.evaluate("roles.map(r=>r.id)"):
        picture = page.evaluate(DRAW, role).split(",")[1]
        Path("static/cast", role + ".png").write_bytes(base64.b64decode(picture))
        print(role)
    browser.close()
