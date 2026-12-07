"""Read-only live page for the single paired experiment."""
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

root = Path(sys.argv[1])
def data(path, default):
    try:
        return json.loads((root / path).read_text())
    except (OSError, ValueError):
        return default

def page():
    progress = data("elegant_pi05_q10/progress.json", {})
    state = data("state.json", {})
    refs = {r["initial_state_index"]:r for r in data("m4.json", [])}
    rows = []
    if (root / "episodes.jsonl").exists():
        for line in (root / "episodes.jsonl").read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    ref = [refs[r["initial_state_index"]] for r in rows]
    q10_map = {r["initial_state_index"]: r for r in data("q10.json", [])}
    q10 = [q10_map[r["initial_state_index"]] for r in rows]
    previous_map = {r["initial_state_index"]: r for r in data("previous.json", [])}
    previous = [previous_map[r["initial_state_index"]] for r in rows if r["initial_state_index"] in previous_map]
    task = "Long 0" if data("plan.json", {}).get("elegant_suite") == "libero_10" or "long0" in root.name else "Spatial 0"
    n = len(rows)
    def savings(group):
        ours = sum(r["total_energy_j"] for r in rows)
        other = sum(r["total_energy_j"] for r in group)
        return f"{100 * (1 - ours / other):.1f}%" if other else "—"

    def summary(label, group):
        wins = sum(r["outcome"] == "success" for r in group)
        energy = sum(r["total_energy_j"] for r in group)
        return f"<tr><td>{label}<td>{wins}/{n}<td>{energy/n:.2f}<td>{energy/wins:.2f}" if wins else f"<tr><td>{label}<td>0/{n}<td>{energy/n:.2f}<td>—"
    lines = "".join(f"<tr><td>{r['initial_state_index']}<td>{r['outcome']} / {b['outcome']}<td>{r['total_energy_j']:.2f} / {b['total_energy_j']:.2f}<td>{r.get('wall_seconds','—')}<td>{r.get('underflow_steps','—')}<td>{r.get('requests','—')}<td>{html.escape(str(r['backbone_counts']))}" for r,b in zip(rows,ref))
    info = state.get("detail") or progress.get("current_trial") or ""
    return f"""<!doctype html><html lang="zh"><meta charset=utf-8><meta http-equiv=refresh content=4><title>AGX · ElegantVLA 策略移植</title><style>body{{font:18px system-ui;margin:3vw;color:#183249}}td,th{{padding:7px 16px;text-align:left;border-bottom:1px solid #ddd}}</style><h1>ElegantVLA 运动输入修复 · AGX π0.5</h1><p>{task} · seed 8 · 初态 0–19 · {n}/20 · {html.escape((progress.get('status') or '加载中') if state.get('status') == '加载中' else state.get('status','等待'))}　{html.escape(str(info))}</p><table><tr><th>方法<th>成功<th>平均整板能量 J<th>总能量/成功数 J</tr>{(summary("修复后",rows)+(summary("修复前",previous) if len(previous)==n else "")+summary("M4 同初态",ref)+summary("q10 同初态",q10)) if n else ""}</table><p>按已完成的相同初态，移植版整板总能量相对 q10 节省 {savings(q10)}，相对 M4 节省 {savings(ref)}。含失败回合。</p><h2>逐回合</h2><table><tr><th>初态<th>移植 / M4<th>能量 J<th>移植耗时 s<th>断供步<th>请求<th>调度次数</tr>{lines}</table></html>"""
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        body=page().encode()
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)
ThreadingHTTPServer(("",int(sys.argv[2])),Handler).serve_forever()
