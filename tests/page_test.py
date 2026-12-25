"""Opens the board's page in a hidden browser and reads NUMBERS only from it: the page's FPS counters, status texts, size of
the picture received, exposure state and script errors. No picture is saved. Close the page first: the board serves one
page at a time. Needs `pip install playwright`, then `python -m playwright install firefox webkit`.

    python tests/page_test.py [step ...] [--browser firefox|webkit] [--url http://192.168.3.1:8100/]
a step is a number of seconds to watch, or a mode chosen like a click:
    python tests/page_test.py mode:1280x720@30 20 mode:1920x1080@30 15"""
import argparse
import json
import time

from playwright.sync_api import sync_playwright

STATE = """JSON.stringify((()=>{const r=R,t=i=>document.getElementById(i);return{
 welcome:t('welcome').hidden?'':t('wTitle').textContent+' / '+t('wText').textContent,
 status:t('status').lastChild.textContent, cam:t('camName').textContent, camFPS:t('mCam').textContent, shownFPS:t('mRate').textContent,
 camTitle:t('mCam').parentNode.title, live:!t('live').hidden, signsSeen:t('log').children.length,
 run:r?{ready:!!r.ready,fps:r.fps,maxE:r.maxE,light:r.light&&Math.round(r.light),why:r.ae&&r.ae.why,
  delay:Math.round(r.D*1000),buffer:r.buf.length,board:r.m&&r.m.board,usb:r.m&&r.m.usb,decode:r.m&&r.m.decode,skipped:r.m&&r.m.skipped,damaged:r.m&&r.m.damaged}:null,
 picture:shown&&shown.b.width+'x'+shown.b.height, canvas:t('view').width+'x'+t('view').height}})())"""


def main():
    a = argparse.ArgumentParser()
    a.add_argument("steps", nargs="*", default=["20"])
    a.add_argument("--browser", default="firefox", help="a browser engine installed by Playwright")
    a.add_argument("--url", default="http://192.168.3.1:8100/")
    a = a.parse_args()
    errors = []
    with sync_playwright() as p:
        browser = getattr(p, a.browser).launch()
        page = browser.new_page(viewport=dict(width=1400, height=900))
        page.on("pageerror", lambda e: errors.append(f"exception: {str(e)[:200]}"))
        page.on("console", lambda m: m.type in ("error", "warning") and errors.append(f"console: {m.text[:200]}"))
        page.goto(a.url)
        t0 = time.time()
        for step in a.steps:
            if step.startswith("mode:"):  # like a click on that mode
                size, fps = step[5:].split("@")
                page.evaluate(f"document.querySelector('input[name=size][value=\"{size}\"]').click();"
                              f"document.querySelector('input[name=fps][value=\"{fps}\"]').click()")
                print(f"{time.time() - t0:5.1f} s  chose {size} at {fps} FPS on the page", flush=True)
                continue
            end = time.time() + float(step)
            while time.time() < end:
                page.wait_for_timeout(1000 * max(0, min(5, end - time.time())))
                print(f"{time.time() - t0:5.1f} s  {json.dumps(json.loads(page.evaluate(STATE)), ensure_ascii=False)}", flush=True)
                while errors:
                    print("        ", errors.pop(0), flush=True)
        page.evaluate("R&&stop()")  # the page stops the camera
        page.wait_for_timeout(500)
        browser.close()


if __name__ == "__main__":
    main()
