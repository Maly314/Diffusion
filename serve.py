"""Tiny local web UI for generating images from a trained checkpoint.

  python serve.py                                  # auto device
  python serve.py --ckpt model/ema.pt --device cuda
  python serve.py --device cuda                    # force GPU

Then open http://localhost:7860 . Uses CPU by default when the shared GPU is
reserved (see arena_lock.py); pass --device cuda to override.
"""

import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

import train as T

STATE = {"net": None, "vae": None, "cfg": {}, "classes": [], "device": "cpu",
         "lock": threading.Lock()}

PAGE = """<!doctype html><meta charset=utf-8><title>generate</title>
<style>
:root{color-scheme:dark}
body{background:#0d1117;color:#e6edf3;font:15px/1.6 ui-sans-serif,system-ui,sans-serif;
     margin:0;padding:28px;max-width:1000px}
h1{font-size:19px;margin:0 0 2px}
.sub{color:#8b949e;font-size:13px;margin-bottom:22px}
.row{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end;margin-bottom:18px}
label{display:block;font-size:12px;color:#8b949e;margin-bottom:5px}
select,input{background:#161b22;color:#e6edf3;border:1px solid #30363d;
     border-radius:7px;padding:8px 10px;font:inherit;font-size:14px}
input[type=range]{padding:0;width:150px;vertical-align:middle}
button{background:#238636;border:0;color:#fff;border-radius:7px;padding:10px 22px;
     font:inherit;font-weight:600;cursor:pointer}
button:disabled{background:#30363d;color:#8b949e;cursor:default}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
#grid img{width:100%;border-radius:8px;display:block;background:#161b22}
#msg{color:#8b949e;font-size:13px;margin-bottom:14px;min-height:20px}
.val{color:#e6edf3;font-variant-numeric:tabular-nums}
</style>
<h1>__TITLE__</h1>
<div class=sub>__SUB__</div>
<div class=row>
  __CLASSSEL__
  <div><label>images</label><select id=n>
    <option>4</option><option selected>8</option><option>16</option></select></div>
  <div><label>quality (steps <span class=val id=sv>18</span>)</label>
    <input type=range id=steps min=4 max=40 value=18 oninput="sv.textContent=this.value"></div>
  __CFGSEL__
  <div><label>seed (blank = random)</label><input id=seed size=8 placeholder="random"></div>
  <div><button id=go onclick=gen()>Generate</button></div>
</div>
<div id=msg></div>
<div id=grid></div>
<script>
async function gen(){
  const b=document.getElementById('go'); b.disabled=true;
  const t0=Date.now();
  document.getElementById('msg').textContent='generating…';
  const body={n:+n.value, steps:+steps.value,
              seed:seed.value===''?null:+seed.value,
              cls:document.getElementById('cls')?cls.value:null,
              cfg:document.getElementById('cfg')?+cfg.value:1.0};
  try{
    const r=await fetch('/generate',{method:'POST',body:JSON.stringify(body)});
    const d=await r.json();
    if(d.error){document.getElementById('msg').textContent='error: '+d.error;}
    else{
      grid.innerHTML=d.images.map(s=>`<img src="data:image/png;base64,${s}">`).join('');
      document.getElementById('msg').textContent=
        `${d.images.length} images in ${((Date.now()-t0)/1000).toFixed(1)}s `
        +`· seed ${d.seed} · ${d.device}`;
    }
  }catch(e){document.getElementById('msg').textContent='error: '+e;}
  b.disabled=false;
}
</script>"""


def load(ckpt, device):
    cfg_path = os.path.join(os.path.dirname(ckpt), "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    classes = cfg.get("classes", [])
    net = T.UNet(ch=cfg.get("ch", 128), num_blocks=cfg.get("num_blocks", 4),
                 in_ch=cfg.get("in_ch", 3), num_classes=len(classes)).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    net.eval()
    vae = None
    if cfg.get("latent_scale"):
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained(cfg["latent_vae"]).to(device).eval()
    STATE.update(net=net, vae=vae, cfg=cfg, classes=classes, device=device)
    print(f"loaded {ckpt} on {device}"
          + (f" | classes: {classes}" if classes else " | unconditional"))


@torch.no_grad()
def generate(n, steps, seed, cls, cfg_scale):
    dev, net, vae, cfg = STATE["device"], STATE["net"], STATE["vae"], STATE["cfg"]
    if seed is None:
        seed = int(time.time() * 1000) % 2**31
    torch.manual_seed(seed)
    y = None
    if STATE["classes"] and cls is not None and cls != "":
        y = torch.full((n,), STATE["classes"].index(cls), device=dev, dtype=torch.long)
    x = T.edm_sample(net, n, in_ch=cfg.get("in_ch", 3), steps=steps,
                     device=dev, y=y, cfg=cfg_scale)
    if vae is not None:
        x = vae.decode(x.float() / cfg["latent_scale"]).sample
    x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    from PIL import Image
    out = []
    for i in range(n):
        im = Image.fromarray(x[i].permute(1, 2, 0).cpu().numpy())
        buf = io.BytesIO()
        im.save(buf, "PNG")
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out, seed


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        cls_sel = cfg_sel = ""
        if STATE["classes"]:
            opts = "".join(f"<option>{c}</option>" for c in STATE["classes"])
            cls_sel = f"<div><label>subject</label><select id=cls>{opts}</select></div>"
            cfg_sel = ("<div><label>guidance <span class=val id=gv>2.0</span></label>"
                       "<input type=range id=cfg min=1 max=5 step=0.5 value=2 "
                       "oninput=\"gv.textContent=(+this.value).toFixed(1)\"></div>")
        title = "Generate — " + ("5-domain model" if STATE["classes"] else "unconditional model")
        sub = (f"{STATE['device'].upper()} · "
               + (", ".join(STATE["classes"]) if STATE["classes"]
                  else "unconditional model"))
        html = (PAGE.replace("__CLASSSEL__", cls_sel).replace("__CFGSEL__", cfg_sel)
                .replace("__TITLE__", title).replace("__SUB__", sub))
        b = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or "{}")
        try:
            with STATE["lock"]:  # one generation at a time
                imgs, seed = generate(min(int(req.get("n", 8)), 16),
                                      int(req.get("steps", 18)),
                                      req.get("seed"), req.get("cls"),
                                      float(req.get("cfg", 1.0)))
            body = json.dumps({"images": imgs, "seed": seed,
                               "device": STATE["device"]}).encode()
        except Exception as e:
            body = json.dumps({"error": str(e)[:300]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model/ema.pt")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="auto",
                    help="auto respects arena_lock.py; or cpu / cuda")
    args = ap.parse_args()

    dev = args.device
    if dev == "auto":
        dev = "cpu"
        if torch.cuda.is_available():
            try:  # shared-box convention: don't touch the GPU while reserved
                import subprocess
                out = subprocess.run(["python", r"E:\CODEXRESEARCH\arena_lock.py",
                                      "status"], capture_output=True, text=True,
                                     timeout=20).stdout
                dev = "cpu" if "HELD" in out else "cuda"
            except Exception:
                dev = "cuda"
        print(f"device: {dev}" + (" (GPU reserved by arena lock)" if dev == "cpu"
                                  and torch.cuda.is_available() else ""))
    load(args.ckpt, dev)
    print(f"\n  open http://localhost:{args.port}\n")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
