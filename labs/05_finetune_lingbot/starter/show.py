"""第 6 步：把训练前后的动作画成一个本地网页，用浏览器打开就能看。"""

import argparse
import base64
import io
import json

import torch
from PIL import Image

from starter.data import load_dataset
from starter.paths import JOINTS, OUTPUTS
from starter.policy import Samples
from starter.train import copy_nearest

NAMES = dict(zip(JOINTS, ["底座转动", "大臂抬放", "小臂弯伸", "手腕弯伸", "手腕旋转", "夹爪开合"]))


def picture(chw):
    img = Image.fromarray((chw.permute(1, 2, 0) * 255).byte().numpy()).resize((320, 240))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run")
    ap.add_argument("--per-split", type=int, default=4)
    args = ap.parse_args()
    run = OUTPUTS / args.name
    saved = torch.load(run / "predictions.pt", weights_only=True)
    summary = json.loads((run / "summary.json").read_text())
    ds = load_dataset()
    s = Samples(torch.device("cpu"), with_backbone=False)
    items = []
    for split, title in (("holdout", "没见过的示范"), ("train", "训练用过的示范")):
        rows = getattr(s, split)
        for j in torch.linspace(0, len(rows) - 1, min(args.per_split, len(rows))).long().tolist():
            x = ds[s.meta["indices"][rows[j]]]
            items.append({
                "title": f"{title} · 第 {s.meta['episode'][rows[j]]} 段第 {s.meta['frame'][rows[j]]} 帧",
                "top": picture(x["observation.images.top"]), "wrist": picture(x["observation.images.wrist"]),
                "true": saved["base"][split]["true"][j].T.round(decimals=2).tolist(),
                "before": saved["base"][split]["pred"][j].T.round(decimals=2).tolist(),
                "after": saved["after"][split]["pred"][j].T.round(decimals=2).tolist()})
    res = summary["结果"]
    copied = copy_nearest(s.meta["raw_state"], s, saved["base"]).mean().item()
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    rows = "".join(
        f"<tr><th>{t}</th><td>{mean(res[k]['训练前动作误差']):.1f}</td><td>{mean(res[k]['训练后动作误差']):.1f}</td>"
        f"<td>{mean(res[k]['原地不动的误差']):.1f}</td><td>{c}</td></tr>"
        for k, t, c in (("train", "训练用过的示范", "—"), ("holdout", "没见过的示范", f"{copied:.1f}")))
    n = summary["参数"]
    html = (TEMPLATE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False))
            .replace("__JOINTS__", json.dumps([NAMES[j] for j in JOINTS], ensure_ascii=False)).replace("__ROWS__", rows)
            .replace("__NOTE__", f"训练 {n['steps']} 步，每步 {n['batch']} 帧，用时 {summary['训练秒数'] / 60:.0f} 分钟，"
                                 f"可训练参数 {summary['可训练参数'] / 1e6:.1f} M"))
    out = run / "看结果.html"
    out.write_text(html, encoding="utf-8")
    print("已生成", out.relative_to(OUTPUTS.parent))


TEMPLATE = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>灵波微调前后对照</title><style>
:root{--ink:#191919;--sub:#5f6672;--grid:#e6eaf0;--blue:#2a78d6;--orange:#eb6834}
body{margin:0;background:#fff;color:var(--ink);font:16px/1.7 -apple-system,"PingFang SC",sans-serif}
main{max-width:1080px;margin:0 auto;padding:40px 24px 80px}h1{font-size:28px;margin:0 0 6px}p{color:var(--sub);margin:4px 0 20px}
table{border-collapse:collapse;margin:8px 0 28px}th,td{padding:8px 20px 8px 0;border-bottom:1px solid var(--grid);text-align:left;font-variant-numeric:tabular-nums}
td{text-align:right}thead th{color:var(--sub);font-weight:500}
nav{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 18px}button{font:inherit;font-size:14px;padding:6px 12px;border:1px solid var(--grid);background:#fff;border-radius:6px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--blue);box-shadow:inset 0 0 0 1px var(--blue)}
.pics{display:flex;gap:16px;margin-bottom:18px}figure{margin:0}img{display:block;border-radius:6px;width:320px}figcaption{color:var(--sub);font-size:14px}
.legend{display:flex;gap:22px;font-size:14px;color:var(--sub);margin-bottom:8px}.legend i{display:inline-block;width:22px;height:0;border-top:2.5px solid;vertical-align:middle;margin-right:6px}
.charts{display:grid;grid-template-columns:repeat(3,1fr);gap:20px 24px}.c h3{font-size:15px;margin:0 0 2px}svg{width:100%;display:block;overflow:visible}text{font-size:11px;fill:var(--sub)}
#tip{position:fixed;pointer-events:none;background:#fff;border:1px solid var(--grid);box-shadow:0 4px 16px #0002;border-radius:6px;padding:8px 12px;font-size:13px;display:none;line-height:1.6}
</style></head><body><main><h1>同一帧画面，微调前后给出的动作</h1><p>__NOTE__</p>
<table><thead><tr><th>动作平均误差</th><th>训练前</th><th>训练后</th><th>原地不动</th><th>照抄</th></tr></thead><tbody>__ROWS__</tbody></table>
<p>误差是模型给出的 50 步动作和人遥操作的动作之间的平均差距，用数据集里的关节读数单位，越小越好。「原地不动」和「照抄」都不用模型，拿来当参照：照抄是找一帧关节姿态最像的训练画面，照搬人接下来移动了多少。这里没有让真机执行，不代表任务成功率。</p>
<nav id="nav"></nav><div class="pics"><figure><img id="top" alt="顶视相机画面"><figcaption>顶视相机</figcaption></figure><figure><img id="wrist" alt="腕部相机画面"><figcaption>腕部相机</figcaption></figure></div>
<div class="legend"><span><i style="border-color:#191919"></i>人的示范</span><span><i style="border-color:var(--orange)"></i>训练前</span><span><i style="border-color:var(--blue)"></i>训练后</span></div>
<div class="charts" id="charts"></div></main><div id="tip"></div><script>
const D=__ITEMS__,J=__JOINTS__,S=[["true","人的示范","#191919"],["before","训练前","#eb6834"],["after","训练后","#2a78d6"]],W=320,H=170,L=38,B=22,tip=document.getElementById("tip");
const el=(n,a)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",n);for(const k in a)e.setAttribute(k,a[k]);return e};
function ticks(lo,hi){const s=(hi-lo)/3,p=10**Math.floor(Math.log10(s)),u=[1,2,5,10].map(x=>x*p).find(x=>x>=s);const r=[];for(let v=Math.ceil(lo/u)*u;v<=hi;v+=u)r.push(+v.toFixed(6));return r}
function draw(k){const d=D[k];document.querySelectorAll("nav button").forEach((b,i)=>b.setAttribute("aria-pressed",i==k));
for(const c of["top","wrist"])document.getElementById(c).src=d[c];const box=document.getElementById("charts");box.replaceChildren();
J.forEach((name,j)=>{const all=S.flatMap(s=>d[s[0]][j]);let lo=Math.min(...all),hi=Math.max(...all);const m=Math.max((hi-lo)*.08,2);lo-=m;hi+=m;
const x=i=>L+i/49*(W-L-6),y=v=>6+(hi-v)/(hi-lo)*(H-B-6),c=document.createElement("div");c.className="c";const h=document.createElement("h3");h.textContent=name;c.append(h);
const g=el("svg",{viewBox:`0 0 ${W} ${H}`});for(const t of ticks(lo,hi)){g.append(el("line",{x1:L,x2:W-6,y1:y(t),y2:y(t),stroke:"#e6eaf0"}));const e=el("text",{x:L-6,y:y(t)+4,"text-anchor":"end"});e.textContent=t;g.append(e)}
for(const[i,t]of[[0,"现在"],[29,"1 秒后"],[49,"50 步"]]){const e=el("text",{x:x(i),y:H-4,"text-anchor":i==49?"end":i?"middle":"start"});e.textContent=t;g.append(e)}
for(const s of S)g.append(el("path",{d:d[s[0]][j].map((v,i)=>(i?"L":"M")+x(i).toFixed(1)+" "+y(v).toFixed(1)).join(""),fill:"none",stroke:s[2],"stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"}));
const cur=el("line",{y1:6,y2:H-B,stroke:"#9aa3b0",visibility:"hidden"});g.append(cur);
g.addEventListener("pointermove",e=>{const r=g.getBoundingClientRect(),i=Math.max(0,Math.min(49,Math.round(((e.clientX-r.left)/r.width*W-L)/(W-L-6)*49)));cur.setAttribute("x1",x(i));cur.setAttribute("x2",x(i));cur.setAttribute("visibility","visible");
tip.replaceChildren(`${name} · 第 ${i+1} 步`,...S.map(s=>{const p=document.createElement("div");const b=document.createElement("b");b.textContent=d[s[0]][j][i].toFixed(1)+" ";p.append(b,s[1]);return p}));tip.style.display="block";tip.style.left=Math.min(e.clientX+14,innerWidth-160)+"px";tip.style.top=e.clientY+14+"px"});
g.addEventListener("pointerleave",()=>{tip.style.display="none";cur.setAttribute("visibility","hidden")});c.append(g);box.append(c)})}
D.forEach((d,i)=>{const b=document.createElement("button");b.textContent=d.title;b.onclick=()=>draw(i);document.getElementById("nav").append(b)});draw(0);
</script></body></html>"""


if __name__ == "__main__":
    main()
