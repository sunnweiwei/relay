"""A back-office desktop app the agent sees only through screenshots (OSWorld-like, no VM): customers, orders and
support tickets in list and detail screens. The app runs as root in the background (serve); the agent drives it with
the `gui` client (./gui shot | click N | type N TEXT | key enter|esc|next|prev|back), where N is one of the numbered
marks drawn on the screenshot next to every clickable element. The state is never printed: only screenshots show it.

python3 app.py serve --work W --state S        (root; socket W/.gui.sock, screenshots W/screens/NNNN.png)
python3 app.py dump --state S                  (grading: the final records)"""
from __future__ import annotations

import argparse, json, os, socket, threading
from pathlib import Path

W, H = 1280, 800
ROWS = 12
COLS = {"customers": [("id", 90), ("name", 260), ("email", 300), ("phone", 170), ("tier", 110), ("city", 160)],
        "orders": [("id", 100), ("customer", 260), ("date", 130), ("total", 120), ("status", 140), ("items", 80)],
        "tickets": [("id", 90), ("subject", 420), ("customer", 230), ("assignee", 140), ("status", 120)]}
EDITABLE = {"customers": ["email", "phone", "tier", "city"], "orders": ["status"], "tickets": ["assignee", "status"]}
CHOICES = {("customers", "tier"): ["Bronze", "Silver", "Gold", "Platinum"],
           ("orders", "status"): ["Pending", "Paid", "Shipped", "Delivered", "Cancelled"],
           ("tickets", "status"): ["Open", "Waiting", "Resolved"]}


class App:
    def __init__(self, state: Path, work: Path):
        self.state, self.work = state, work
        self.db = json.loads((state / "db.json").read_text())
        self.screen = {"view": "home"}
        self.stack = []
        self.tags = {}
        self.shots = 0
        self.toast = ""
        self.lock = threading.Lock()

    def save(self):
        (self.state / "db.json").write_text(json.dumps(self.db))

    # ---- views
    def rows(self, ent):
        q = (self.screen.get("query") or "").lower()
        rs = self.db[ent]
        if q:
            rs = [r for r in rs if any(q in str(v).lower() for v in r.values())]
        return rs

    def render(self):
        from PIL import Image, ImageDraw, ImageFont
        img = Image.new("RGB", (W, H), (244, 246, 249))
        d = ImageDraw.Draw(img)
        f = ImageFont.load_default(size=15)
        fb = ImageFont.load_default(size=20)
        fs = ImageFont.load_default(size=12)
        self.tags = {}
        n = [0]

        def tag(x, y, action):
            n[0] += 1
            self.tags[n[0]] = action
            d.rectangle([x, y, x + 24, y + 17], fill=(255, 214, 0), outline=(120, 90, 0))
            d.text((x + 4, y + 2), str(n[0]), fill=(0, 0, 0), font=fs)

        def button(x, y, label, action, w=None):
            w = w or int(d.textlength(label, font=f)) + 24
            d.rounded_rectangle([x, y, x + w, y + 30], 6, fill=(52, 104, 196))
            d.text((x + 12, y + 7), label, fill=(255, 255, 255), font=f)
            tag(x + w - 10, y - 9, action)
            return x + w + 22

        d.rectangle([0, 0, W, 54], fill=(32, 41, 64))
        d.text((20, 15), "Brightline Back Office", fill=(255, 255, 255), font=fb)
        x = 330
        for ent in ("customers", "orders", "tickets"):
            x = button(x, 12, ent.capitalize(), {"go": ent})
        v = self.screen["view"]
        if v == "home":
            d.text((40, 90), "Overview", fill=(30, 30, 30), font=fb)
            tiles = [("Customers", len(self.db["customers"])),
                     ("Open tickets", sum(t["status"] == "Open" for t in self.db["tickets"])),
                     ("Orders pending", sum(o["status"] == "Pending" for o in self.db["orders"]))]
            for i, (k, val) in enumerate(tiles):
                d.rounded_rectangle([40 + i * 300, 140, 300 + i * 300, 250], 10, fill=(255, 255, 255), outline=(210, 214, 222))
                d.text((60 + i * 300, 160), k, fill=(90, 90, 90), font=f)
                d.text((60 + i * 300, 195), str(val), fill=(20, 20, 20), font=fb)
        elif v == "list":
            ent = self.screen["ent"]
            rs = self.rows(ent)
            page = self.screen.get("page", 0)
            pages = max(1, (len(rs) + ROWS - 1) // ROWS)
            d.text((40, 72), f"{ent.capitalize()}  ({len(rs)} records)", fill=(30, 30, 30), font=fb)
            d.rectangle([520, 70, 860, 100], fill=(255, 255, 255), outline=(170, 175, 185))
            d.text((530, 78), self.screen.get("query") or "Search...", fill=(40, 40, 40) if self.screen.get("query") else (150, 150, 150), font=f)
            tag(838, 61, {"field": "query"})
            button(880, 70, "Search", {"search": True})
            y = 120
            x = 40
            d.rectangle([30, y, W - 30, y + 30], fill=(226, 230, 238))
            for col, w in COLS[ent]:
                d.text((x, y + 7), col.capitalize(), fill=(60, 60, 60), font=f)
                x += w
            for i, r in enumerate(rs[page * ROWS:(page + 1) * ROWS]):
                y = 155 + i * 44
                d.rectangle([30, y, W - 30, y + 40], fill=(255, 255, 255) if i % 2 == 0 else (249, 250, 252))
                x = 40
                for col, w in COLS[ent]:
                    val = str(r.get(col, ""))
                    while d.textlength(val, font=f) > w - 12 and len(val) > 3:
                        val = val[:-2]
                    d.text((x, y + 12), val, fill=(25, 25, 25), font=f)
                    x += w
                tag(W - 70, y + 11, {"open": r["id"]})
            d.text((40, H - 50), f"Page {page + 1} of {pages}", fill=(60, 60, 60), font=f)
            if page > 0:
                button(220, H - 58, "Prev", {"page": -1})
            if page < pages - 1:
                button(330, H - 58, "Next", {"page": 1})
        elif v == "detail":
            ent, rid = self.screen["ent"], self.screen["id"]
            r = next(x for x in self.db[ent] if x["id"] == rid)
            draft = self.screen.setdefault("draft", {})
            d.text((40, 72), f"{ent[:-1].capitalize()} {rid}", fill=(30, 30, 30), font=fb)
            y = 120
            for k, val in r.items():
                if k == "id":
                    continue
                d.text((60, y + 6), k.capitalize(), fill=(90, 90, 90), font=f)
                shown = draft.get(k, val)
                if k in EDITABLE[ent]:
                    d.rectangle([260, y, 760, y + 32], fill=(255, 255, 255), outline=(170, 175, 185))
                    d.text((270, y + 8), str(shown) + ("  v" if (ent, k) in CHOICES else ""), fill=(20, 20, 20), font=f)
                    tag(738, y - 9, {"choose": k} if (ent, k) in CHOICES else {"field": k})
                else:
                    d.text((270, y + 6), str(shown), fill=(20, 20, 20), font=f)
                y += 46
            if "menu" in self.screen:
                k = self.screen["menu"]
                my = 120 + 46 * [x for x in r if x != "id"].index(k) + 34
                opts = CHOICES[(ent, k)]
                d.rectangle([260, my, 520, my + 34 * len(opts)], fill=(255, 255, 255), outline=(120, 120, 120))
                for j, o in enumerate(opts):
                    d.text((272, my + 8 + 34 * j), o, fill=(20, 20, 20), font=f)
                    tag(490, my + 6 + 34 * j, {"pick": (k, o)})
            nx = button(60, y + 20, "Save", {"save": True})
            button(nx, y + 20, "Back", {"back": True})
        if self.toast:
            d.rounded_rectangle([W - 330, H - 70, W - 30, H - 25], 8, fill=(40, 160, 90))
            d.text((W - 310, H - 57), self.toast, fill=(255, 255, 255), font=f)
        self.shots += 1
        out = self.work / "screens" / f"{self.shots:04d}.png"
        img.save(out)
        os.chmod(out, 0o644)
        return out

    # ---- actions
    def act(self, req):
        op = req.get("op")
        if op == "shot":
            return f"screenshot saved: {self.render()}  (open it with your image viewing tool)"
        self.toast = ""
        if op == "key":
            k = req.get("key")
            if k in ("next", "prev") and self.screen["view"] == "list":
                return self.act({"op": "click", "action": {"page": 1 if k == "next" else -1}})
            if k in ("back", "esc"):
                return self.act({"op": "click", "action": {"back": True}})
            if k == "enter" and self.screen["view"] == "list":
                return self.act({"op": "click", "action": {"search": True}})
            return "nothing happened"
        if op == "type":
            a = self.tags.get(req.get("tag"))
            if not a or "field" not in a:
                return "that mark is not a text field (take a fresh screenshot: marks change with the screen)"
            if a["field"] == "query":
                self.screen["query"] = req.get("text", "")
            else:
                self.screen.setdefault("draft", {})[a["field"]] = req.get("text", "")
            return "typed"
        a = req.get("action") or self.tags.get(req.get("tag"))
        if not a:
            return "no such mark on the current screen (take a fresh screenshot: marks change with the screen)"
        if "go" in a:
            self.stack, self.screen = [], {"view": "list", "ent": a["go"], "page": 0}
        elif "search" in a:
            self.screen["page"] = 0
        elif "page" in a:
            pages = max(1, (len(self.rows(self.screen["ent"])) + ROWS - 1) // ROWS)
            self.screen["page"] = min(max(0, self.screen.get("page", 0) + a["page"]), pages - 1)
        elif "open" in a:
            self.stack.append(self.screen)
            self.screen = {"view": "detail", "ent": self.screen["ent"], "id": a["open"]}
        elif "choose" in a:
            self.screen["menu"] = a["choose"]
        elif "pick" in a:
            k, o = a["pick"]
            self.screen.setdefault("draft", {})[k] = o
            self.screen.pop("menu", None)
        elif "field" in a:
            return "use `gui type N TEXT` to fill this field"
        elif "save" in a:
            ent, rid = self.screen["ent"], self.screen["id"]
            r = next(x for x in self.db[ent] if x["id"] == rid)
            r.update(self.screen.get("draft", {}))
            self.screen["draft"] = {}
            self.save()
            self.toast = "Saved."
        elif "back" in a:
            self.screen = self.stack.pop() if self.stack else {"view": "home"}
        return "done"


def serve(work: Path, state: Path):
    (work / "screens").mkdir(exist_ok=True)
    os.chmod(work / "screens", 0o777)
    app = App(state, work)
    path = work / ".gui.sock"
    if path.exists():
        path.unlink()
    s = socket.socket(socket.AF_UNIX)
    s.bind(str(path))
    os.chmod(path, 0o666)
    s.listen(8)
    while True:
        c, _ = s.accept()
        with c:
            data = b""
            while not data.endswith(b"\n"):
                chunk = c.recv(65536)
                if not chunk:
                    break
                data += chunk
            try:
                with app.lock:
                    out = app.act(json.loads(data))
            except Exception as e:  # noqa: BLE001
                out = f"error: {e}"
            c.sendall(out.encode() + b"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("--work", type=Path)
    p.add_argument("--state", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "serve":
        serve(a.work, a.state)
    else:
        print((a.state / "db.json").read_text())
