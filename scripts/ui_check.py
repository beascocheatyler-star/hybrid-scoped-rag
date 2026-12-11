"""Headless UI check: load the notebook UI against a running server, record
console/page errors, check the AI chip, How to use, examples, drag-and-drop
upload, and that web answers show non-empty Sources links. Screenshots go to
/workspace/hsr-scratch/ui-*.png."""
import json, sys, time, urllib.request
from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"
OUT = "/workspace/hsr-scratch/"
Q = sys.argv[2] if len(sys.argv) > 2 else "what's the capital of France"

def api(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read() or b"null")

nb = api("POST", "/api/v2/notebooks", {"title": "UI check"})["id"]
errors, logs = [], []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1400, "height": 900})
    pg.on("console", lambda m: (errors if m.type == "error" else logs).append("{}: {}".format(m.type, m.text)))
    pg.on("pageerror", lambda e: errors.append("pageerror: {}".format(e)))
    pg.goto(BASE + "/#/nb/" + nb)
    pg.wait_for_timeout(2500)
    chip = pg.locator("#ai-chip").inner_text()
    print("chip:", chip)
    ex = pg.locator("#examples button").all_inner_texts()
    print("examples:", ex)
    pg.screenshot(path=OUT + "ui-1-empty-chat.png", full_page=True)
    pg.click("#howto-btn")
    pg.wait_for_timeout(300)
    print("howto visible:", pg.locator("#howto").is_visible(), "| items:", pg.locator("#howto li").count())
    pg.screenshot(path=OUT + "ui-2-howto.png", full_page=True)
    pg.click("#howto-btn")
    # drag-and-drop a file onto the chat panel
    dt = pg.evaluate_handle("""() => { const dt = new DataTransfer();
        dt.items.add(new File(["Paris hosts the Louvre museum, the most visited museum in the world. The Seine flows through the city."], "paris-notes.txt", {type: "text/plain"}));
        return dt; }""")
    pg.dispatch_event("#panel-chat", "dragenter", {"dataTransfer": dt})
    pg.wait_for_timeout(200)
    print("drop hint shown while dragging:", pg.locator("#drop-hint").is_visible())
    pg.dispatch_event("#panel-chat", "drop", {"dataTransfer": dt})
    pg.wait_for_timeout(4000)
    srcs = pg.locator("#src-list li").all_inner_texts()
    print("sources after drop:", srcs)
    pg.screenshot(path=OUT + "ui-3-after-drop.png", full_page=True)
    # ask a general question through the real streaming UI
    pg.fill("#input", Q)
    pg.press("#input", "Enter")
    statuses = []
    for _ in range(240):
        pg.wait_for_timeout(500)
        st = pg.locator(".msg-status").all_inner_texts()
        if st and st[-1] and (not statuses or statuses[-1] != st[-1]):
            statuses.append(st[-1])
        if pg.locator("article.msg.assistant:not(.pending)").count() and not pg.locator(".pending").count():
            break
    print("status texts seen:", statuses)
    body = pg.locator("article.msg.assistant .msg-body").last
    print("answer text:", body.inner_text()[:600])
    links = body.locator("a").evaluate_all("els => els.map(a => [a.textContent, a.href])")
    print("answer links:", links)
    pg.screenshot(path=OUT + "ui-4-answer.png", full_page=True)
    b.close()
print("console errors:", errors)
