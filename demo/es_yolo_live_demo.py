"""
ES-YOLO live demo (one file, no extra installs).

Loads already-trained weights from weights/ and runs CPU detection on sample images.
Nothing is trained again.

Run:
    python demo/es_yolo_live_demo.py
Then the browser opens at http://127.0.0.1:8000 . Press Start.
"""
import base64
import datetime
import json
import statistics
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import eca_modules  # noqa: F401, E402  (needed if loading pruned+ECA checkpoints)

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
PROJECT_DIR = REPO_ROOT

MODELS = [
    # name on screen           path relative to repository root
    ("YOLOv8n (baseline)",     "weights/baseline_yolov8n.pt"),
    ("YOLOv8n pruned 0.7",     "weights/pruned_0.7.pt"),
    ("ES-YOLO (final)",        "weights/es_yolo_final.pt"),
]

IMAGE_DIR = "demo_images"  # optional; falls back to searching data/NEU-DET-yolo/images/test
CLASSES   = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

IMGSZ, CONF, THREADS = 640, 0.25, 4
RUNS, WARMUP, PORT = 10, 10, 8000
# ----------------------------------------------------------------------------


def P(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def list_pt_files():
    root = P(PROJECT_DIR)
    print(f"\nWeight files (.pt) found under {root}:\n")
    found = sorted(root.rglob("*.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
    for f in found[:80]:
        st = f.stat()
        print(f"  {st.st_size/1e6:6.1f} MB  {datetime.datetime.fromtimestamp(st.st_mtime):%d-%b-%Y %H:%M}  {f}")
    if not found:
        print("  none. Download the release weights into weights/ first.")
    print("\nCopy the right paths into MODELS at the top of this file, then run again.")


def jpg64(arr):
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ES-YOLO live demo</title>
<style>
:root{--bg:#f4f5f7;--card:#fff;--ink:#1c2430;--mute:#5d6878;--line:#dfe3e8;--acc:#0b6e4f;--base:#7f8a9a;--slow:#b4532a}
*{box-sizing:border-box}body{margin:0;font-family:"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:#16202c;color:#fff;padding:14px 26px;display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px}
header h1{margin:0;font-size:20px;font-weight:600}header span{font-size:13px;color:#b9c2cf}
main{max-width:1250px;margin:0 auto;padding:16px 26px 30px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.07em;color:var(--mute);margin:20px 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.top{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:10px 24px;font-size:16px;font-weight:600;cursor:pointer}
button:disabled{background:#9fb5ac;cursor:default}#status{color:var(--mute);font-size:15px}
.sum{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;margin-top:14px}
.sum .card h3{margin:0;font-size:15px}.sum small{color:var(--mute);font-size:12.5px}
.big{font-size:32px;font-weight:700;margin:6px 0 0;font-variant-numeric:tabular-nums}.big span{font-size:15px;font-weight:400;color:var(--mute)}
.bar{height:9px;background:#e8ebef;border-radius:5px;overflow:hidden;margin:8px 0}.bar i{display:block;height:100%;width:0;background:var(--acc);transition:width .3s}
.bar.b i{background:var(--base)}.good{color:var(--acc);font-weight:600}.bad{color:var(--slow);font-weight:600}
table{border-collapse:collapse;width:100%}th,td{padding:8px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left;font-size:14px}
th{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--mute)}tr:last-child td{border-bottom:0}
td img{width:100%;max-width:230px;display:block;border:1px solid var(--line);border-radius:4px}
td .ms{font-size:18px;font-weight:700;margin-top:5px;font-variant-numeric:tabular-nums}td .d{color:var(--mute);font-size:12.5px}
td.c{font-weight:600;width:130px}td.c small{display:block;font-weight:400;color:var(--mute);font-size:12px}
footer{font-size:12.5px;color:var(--mute);margin-top:14px;line-height:1.5}
</style></head><body>
<header><h1>ES-YOLO live demo: steel surface defect detection</h1><span id="meta"></span></header>
<main>
<div class="card"><div class="top"><button id="go">Start</button><span id="status">Models are loaded. Press Start to run detection on one image per defect class.</span></div>
<div class="sum" id="sum"></div></div>
<h2>Detections and time per image</h2>
<div class="card"><table id="tbl"></table></div>
<footer id="foot"></footer>
</main>
<script>
const INFO=__INFO__;const $=id=>document.getElementById(id);
$("meta").textContent=`Running live on this laptop | CPU only, ${INFO.threads} threads | ${INFO.imgsz}x${INFO.imgsz} input`;
$("foot").textContent=`Each time is the median of ${INFO.runs} runs on this machine, including pre-processing and post-processing. Boxes shown at confidence >= ${INFO.conf}.`;
const pct=(v,b)=>{const p=(v-b)/b*100;return (p>0?"+":"−")+Math.abs(p).toFixed(1)+"%"};
function head(){ $("tbl").innerHTML="<tr><th>Class</th>"+INFO.models.map(m=>`<th>${m.name}</th>`).join("")+"</tr>";
 $("sum").innerHTML=INFO.models.map((m,k)=>`<div class="card"><h3>${m.name}</h3><small>${m.params.toFixed(2)} M parameters | ${m.size.toFixed(1)} MB</small>
 <div class="big" id="b${k}">– <span>ms / image</span></div><div class="bar ${k?"":"b"}"><i id="i${k}"></i></div><div id="p${k}">&nbsp;</div></div>`).join("");}
head();
$("go").onclick=async()=>{ $("go").disabled=true; head(); const tot=INFO.models.map(()=>[]);
 for(let i=0;i<INFO.images.length;i++){ $("status").textContent=`Running ${INFO.images[i]} (${i+1} of ${INFO.images.length}) ...`;
  let r; try{ r=await (await fetch("/run?i="+i)).json(); }catch(e){ $("status").textContent="Could not reach the demo program. Is the terminal window still open?"; $("go").disabled=false; return; }
  const base=r.results[0].ms;
  $("tbl").insertAdjacentHTML("beforeend",`<tr><td class="c">${r.cls}<small>${r.file}</small></td>`+r.results.map((x,k)=>
   `<td><img src="${x.img}"><div class="ms">${x.ms.toFixed(1)} ms ${k?`<span class="${x.ms<base?"good":"bad"}" style="font-size:13px">${pct(x.ms,base)}</span>`:""}</div><div class="d">${x.dets.length?x.dets.join(", "):"no detection"}</div></td>`).join("")+"</tr>");
  r.results.forEach((x,k)=>tot[k].push(x.ms));
  const mean=tot.map(a=>a.reduce((s,v)=>s+v,0)/a.length), mx=Math.max(...mean);
  mean.forEach((v,k)=>{ $("b"+k).innerHTML=v.toFixed(1)+' <span>ms / image</span>'; $("i"+k).style.width=(v/mx*100)+"%";
   $("p"+k).innerHTML=k?`<span class="${v<mean[0]?"good":"bad"}">${pct(v,mean[0])} vs baseline</span> | ${(1000/v).toFixed(1)} images/s`:`reference | ${(1000/v).toFixed(1)} images/s`; });
 }
 $("status").textContent="Done. Mean time per image is shown above."; $("go").disabled=false; $("go").textContent="Run again"; };
</script></body></html>"""


def main():
    missing = [w for _, w in MODELS if not P(w).exists()]
    if missing or "--find" in sys.argv:
        for w in missing:
            print("Not found:", P(w))
        list_pt_files()
        sys.exit(1 if missing else 0)

    img_dir = P(IMAGE_DIR)
    EXT = (".jpg", ".jpeg", ".png", ".bmp")
    if img_dir.exists():
        all_imgs = sorted(f for f in img_dir.rglob("*") if f.suffix.lower() in EXT)
    else:
        print("Searching the project for test images ...")
        cand = [
            f for f in P(PROJECT_DIR).rglob("*")
            if f.suffix.lower() in EXT
            and any(f.name.lower().startswith(c.lower()) for c in CLASSES)
            and not any(x in str(f).lower() for x in ("runs", ".venv", "demo_out", "site-packages", "figures"))
        ]
        rank = lambda f: (0 if "test" in str(f).lower() else 1 if "val" in str(f).lower() else 2, str(f))
        all_imgs = sorted(cand, key=rank)
    IMAGES = []
    for c in CLASSES:
        hit = next((f for f in all_imgs if f.name.lower().startswith(c.lower())), None)
        if hit:
            IMAGES.append((c, hit))
    if not IMAGES:
        IMAGES = [(f.stem, f) for f in all_imgs[:6]]
    if not IMAGES:
        print(f"No images found in {img_dir}. Put some NEU-DET test images there (or run scripts/prepare_dataset.py).")
        sys.exit(1)

    torch.set_num_threads(THREADS)
    KW = dict(imgsz=IMGSZ, conf=CONF, device="cpu", verbose=False)

    print("Loading models (no training, only loading) ...")
    LOADED = []
    for name, w in MODELS:
        try:
            m = YOLO(str(P(w)))
            m.predict(str(IMAGES[0][1]), **KW)
        except Exception as e:
            print(f"\nCOULD NOT LOAD: {name}\n  file: {P(w)}\n  error: {type(e).__name__}: {e}")
            sys.exit(1)
        for _ in range(WARMUP):
            m.predict(str(IMAGES[0][1]), **KW)
        params = sum(p.numel() for p in m.model.parameters()) / 1e6
        LOADED.append((name, m, params, P(w).stat().st_size / 1e6))
        print(f"  ready: {name:22s} {params:.2f} M parameters")

    def run_image(i):
        cls, path = IMAGES[i]
        times = [[] for _ in LOADED]
        last = [None] * len(LOADED)
        for _ in range(RUNS):
            for k, (_, m, _, _) in enumerate(LOADED):
                t0 = time.perf_counter()
                last[k] = m.predict(str(path), **KW)[0]
                times[k].append((time.perf_counter() - t0) * 1000)
        out = []
        for k, r in enumerate(last):
            dets = [f"{r.names[int(b.cls)]} {float(b.conf):.2f}" for b in r.boxes]
            out.append({"ms": round(statistics.median(times[k]), 1), "img": jpg64(r.plot(line_width=2)), "dets": dets})
        return {"cls": cls, "file": path.name, "results": out}

    INFO = {
        "models": [{"name": n, "params": round(p, 2), "size": round(s, 1)} for n, _, p, s in LOADED],
        "images": [c for c, _ in IMAGES],
        "threads": THREADS,
        "imgsz": IMGSZ,
        "runs": RUNS,
        "conf": CONF,
    }

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/run":
                i = int(parse_qs(u.query).get("i", ["0"])[0])
                res = run_image(i)
                print(f"  {res['cls']:18s} " + "  ".join(f"{r['ms']:6.1f} ms" for r in res["results"]))
                self.send(json.dumps(res).encode(), "application/json")
            elif u.path == "/":
                self.send(PAGE.replace("__INFO__", json.dumps(INFO)).encode("utf-8"), "text/html; charset=utf-8")
            else:
                self.send_response(404)
                self.end_headers()

    url = f"http://127.0.0.1:{PORT}"
    print(f"\nImages: {', '.join(f.name for _, f in IMAGES)}")
    print(f"\nREADY. Open {url} and press Start. Keep this window open. Press Ctrl+C to stop.\n")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    HTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
