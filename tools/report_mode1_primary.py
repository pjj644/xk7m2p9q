"""Build a self-contained dashboard from primary Mode 1 hardware logs."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_runs():
    runs = []
    for meta_path in sorted((ROOT / 'logs').glob('mode1_pos45_primary_*.json'), key=lambda p: p.stat().st_mtime):
        csv_path = meta_path.with_suffix('.csv')
        if not csv_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        start = float(rows[-1]['timestamp']) - meta['elapsed_s']
        points = [dict(t=round(float(r['timestamp'])-start, 4), p=float(r['alpha_deg_precise']),
                       th=float(r['theta_deg']), pwm=int(r['pwm_duty']), z=int(r['zero_offset']),
                       state=int(r['state']), locked=bool(int(r.get('dbg_fl') or '0',16)&2),
                       raw_tilt=((int(r['raw_adc'])-int(r['zero_offset'])+2048)%4096-2048)*360/4096)
                  for r in rows]
        reference=meta.get('internal_reference_deg',45.)
        reference_updates=iter(meta.get('trim_status_events', []))
        update=next(reference_updates,None)
        for point in points:
            while update is not None and update['elapsed_s']<=point['t']:
                reference=update['target_pulses']*.09
                update=next(reference_updates,None)
            point['ref']=reference
        tail = [p for p in points if p['t'] >= points[-1]['t']-2]
        low, high = min(p['p'] for p in tail), max(p['p'] for p in tail)
        error = max(abs(low-45), abs(high-45))
        passed = (meta['stop_reason'] == 'duration' and tail[-1]['t']-tail[0]['t'] >= 1.9
                  and error <= .6 and all(p['state'] == 2 for p in points))
        runs.append(dict(name=meta['rep'], points=points, duration=points[-1]['t'], low=low, high=high,
                         reference=meta.get('internal_reference_deg',45.),
                         error=error, passed=passed, reason=meta['stop_reason'], csv=csv_path.name,
                         events=[dict(t=e['elapsed_s'],label='校零冻结' if e['zero_hold_requested'] else '校零恢复') for e in meta.get('diagnostic_events', [])] +
                                [dict(t=e['elapsed_s'],label=e.get('profile', '线性位置' if e['linear_position_requested'] else '166整形')) for e in meta.get('position_events', [])],
                         gain_events=[dict(t=e['elapsed_s'],label=e['profile']) for e in meta.get('gain_events', [])],
                         trim_events=[dict(t=e['elapsed_s'],label=f"目标微调 {e['pulses']:+d}脉冲") for e in meta.get('trim_events', [])],
                         bias_events=[dict(t=e['elapsed_s'],label=f"参考偏置 {e['bias_codes']:+d}码")
                                      for i,e in enumerate(meta.get('bias_events', []))
                                      if i==len(meta['bias_events'])-1 or meta['bias_events'][i+1]['elapsed_s']-e['elapsed_s']>.5],
                         origin=meta.get('origin_before_zero', {}).get('arm_deg_from_swingup_start'),
                         source=meta.get('source_sha256', ''), bitstream=meta.get('bitstream_sha256', '')))
    return runs


HTML = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Mode 1 · 45° 实测对比</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#172a43;font:15px/1.6 "Microsoft YaHei",sans-serif}main{max-width:1280px;margin:auto;padding:28px}h1{margin:0;font-size:28px}h2{font-size:17px;margin:0 0 8px}.muted{color:#617089}.card{background:white;border:1px solid #dfe5ed;border-radius:12px;padding:18px;margin-top:18px}.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center}select,input,button{font:inherit;padding:6px 10px;border:1px solid #c5d0df;border-radius:6px;background:white;color:inherit}input{width:85px}button{cursor:pointer}button:hover{background:#eaf2ff}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}canvas{width:100%;height:230px;display:block}table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap}th,td{text-align:left;border-bottom:1px solid #e5eaf0;padding:8px}tr[data-index]{cursor:pointer}tr[data-index]:hover,tr.selected{background:#edf4ff}.ok{color:#187548}.fail{color:#a54935}.scroll{overflow:auto;max-height:460px}code{font-size:12px;word-break:break-all}a{color:#195db3}@media(max-width:800px){.grid{grid-template-columns:1fr}main{padding:14px}}
</style><main><h1>Mode 1 · 45° 实测对比</h1>
<p class="muted">2026-11-01 · 实际验收固定为立稳清零后的相对45°，内部参考另行标注。观察带为±0.6°；TH和调节时间仅记录。本页“通过”仅表示末2秒所有遥测采样在观察带内，并非长期稳定验证。手动复位不能统一起摆后的机械方位；清零前位移仅相对该轮起摆初始位置，各轮数据不能视为相同工况的严格对照。</p>
<section class="card controls"><label>试验 <select id="run"></select></label><label>起点 <input id="lo" type="number" step="0.1" min="0"> s</label><label>终点 <input id="hi" type="number" step="0.1" min="0.1"> s</label><button id="full">全程</button><button id="tail">末2秒</button><a id="csv">原始CSV</a></section>
<section class="card"><strong id="summary"></strong><p id="hover" class="muted">移动鼠标可查看同一采样时刻的数据。浅蓝底色标出保持态采样；TH图虚线为原始ADC相对当前零位的角度，不等同于真实重力倾角。</p><div class="grid"><div><h2>转臂角度（°）</h2><canvas id="p"></canvas></div><div><h2>TH遥测与ADC角度（°）</h2><canvas id="th"></canvas></div><div><h2>电机PWM</h2><canvas id="pwm"></canvas></div><div><h2>控制零位估计（ADC码）</h2><canvas id="z"></canvas></div></div><p id="hash" class="muted"></p></section>
<section class="card"><h2>所有试验 · 统一末2秒位置观察</h2><div class="scroll"><table><thead><tr><th>试验</th><th>时长/s</th><th>末2秒范围/°</th><th>最大误差/°</th><th>位置观察</th><th>停止原因</th></tr></thead><tbody id="rows"></tbody></table></div></section></main>
<script>
const runs=__RUNS__;
const $=id=>document.getElementById(id); let current=runs.length-1, hover=null;
const number=n=>n.toFixed(2);
runs.forEach((r,i)=>{let o=new Option(r.name,i);$('run').add(o);let tr=document.createElement('tr');tr.dataset.index=i;
 [r.name,number(r.duration),number(r.low)+' ～ '+number(r.high),number(r.error),r.passed?'采样通过':'未通过',r.reason].forEach((v,k)=>{let td=document.createElement('td');td.textContent=v;if(k===4)td.className=r.passed?'ok':'fail';tr.append(td)});tr.onclick=()=>choose(i);$('rows').append(tr)});
function choose(i){current=Number(i);hover=null;$('run').value=current;$('lo').value=0;$('hi').value=runs[current].duration.toFixed(2);render()}
function chart(key,color,lo,hi){const c=$(key),dpr=window.devicePixelRatio||1,w=c.clientWidth,h=230;c.width=w*dpr;c.height=h*dpr;let x=c.getContext('2d');x.scale(dpr,dpr);x.font='12px sans-serif';
 let all=runs[current].points,pts=all.filter(p=>p.t>=lo&&p.t<=hi);if(!pts.length)return;let values=pts.map(p=>p[key]);if(key==='th')values.push(...pts.map(p=>p.raw_tilt));if(key==='p')values.push(44.4,45.6,...pts.map(p=>p.ref));let ymin=Math.min(...values),ymax=Math.max(...values),pad=Math.max((ymax-ymin)*.12,key==='p'?.15:key==='z'?1:2);ymin-=pad;ymax+=pad;
 const left=50,right=w-12,top=12,bottom=h-30,X=t=>left+(t-lo)/(hi-lo)*(right-left),Y=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
 x.fillStyle='rgba(70,120,210,.12)';pts.filter(p=>p.locked).forEach(p=>{let a=Math.max(lo,p.t-.025),b=Math.min(hi,p.t+.025);x.fillRect(X(a),top,Math.max(1,X(b)-X(a)),bottom-top)});
 x.strokeStyle='#e3e9f1';x.fillStyle='#66758b';for(let k=0;k<=4;k++){let v=ymin+(ymax-ymin)*k/4,y=Y(v);x.beginPath();x.moveTo(left,y);x.lineTo(right,y);x.stroke();x.fillText(v.toFixed(key==='p'||key==='th'?1:0),3,y+4);let t=lo+(hi-lo)*k/4;x.fillText(t.toFixed(1)+'s',X(t)-12,h-6)}
 if(key==='p'){x.fillStyle='rgba(41,146,95,.09)';x.fillRect(left,Y(45.6),right-left,Y(44.4)-Y(45.6));[[45,'#bd7413'],[44.4,'#6c9d80'],[45.6,'#6c9d80']].forEach(([v,col])=>{x.strokeStyle=col;x.setLineDash(v===45?[7,4]:[2,4]);x.beginPath();x.moveTo(left,Y(v));x.lineTo(right,Y(v));x.stroke()});x.setLineDash([])}
 x.strokeStyle=color;x.lineWidth=1.7;x.beginPath();pts.forEach((p,i)=>i?x.lineTo(X(p.t),Y(p[key])):x.moveTo(X(p.t),Y(p[key])));x.stroke();
 if(key==='p'&&pts.some(p=>p.ref!==45)){x.strokeStyle='#a0539b';x.setLineDash([5,4]);x.beginPath();pts.forEach((p,i)=>i?x.lineTo(X(p.t),Y(p.ref)):x.moveTo(X(p.t),Y(p.ref)));x.stroke();x.setLineDash([]);x.fillStyle='#a0539b';x.fillText('内部参考',left+5,Y(pts[0].ref)-4)}
 if(key==='th'){x.strokeStyle='#9b5870';x.lineWidth=1;x.setLineDash([3,3]);x.beginPath();pts.forEach((p,i)=>i?x.lineTo(X(p.t),Y(p.raw_tilt)):x.moveTo(X(p.t),Y(p.raw_tilt)));x.stroke();x.setLineDash([])}
 [...(runs[current].events||[]),...(runs[current].bias_events||[]),...(runs[current].gain_events||[]),...(runs[current].trim_events||[])].filter(e=>e.t>=lo&&e.t<=hi).forEach(e=>{x.strokeStyle='#62748d';x.lineWidth=1;x.setLineDash([3,4]);x.beginPath();x.moveTo(X(e.t),top);x.lineTo(X(e.t),bottom);x.stroke();x.setLineDash([]);x.fillStyle='#334e71';x.fillText(e.label,Math.min(X(e.t)+4,w-100),top+12)});
 if(hover!==null){x.strokeStyle='#8391a4';x.lineWidth=1;x.beginPath();x.moveTo(X(hover),top);x.lineTo(X(hover),bottom);x.stroke()}
 c.onpointermove=e=>{let t=lo+(e.clientX-c.getBoundingClientRect().left-left)/(right-left)*(hi-lo);let p=all.reduce((a,b)=>Math.abs(b.t-t)<Math.abs(a.t-t)?b:a);hover=p.t;$('hover').textContent=`t=${number(p.t)} s · 转臂=${number(p.p)}° · TH=${p.th}° · ADC角=${number(p.raw_tilt)}° · PWM=${p.pwm} · 零位估计=${p.z} · 保持态=${p.locked?'是':'否'}`;draw()};c.onpointerleave=()=>{hover=null;draw()};
}
function draw(){let lo=Number($('lo').value),hi=Number($('hi').value);if(!Number.isFinite(lo)||!Number.isFinite(hi)||hi<=lo)return;[['p','#2463be'],['th','#c28019'],['pwm','#8562b0'],['z','#248774']].forEach(([k,c])=>chart(k,c,lo,hi))}
function render(){let r=runs[current];$('summary').textContent=`${r.name} · 初始内部参考${r.reference}° / 实际验收45° · ${number(r.duration)}秒 · 末2秒 ${number(r.low)}°～${number(r.high)}° · 最大误差 ${number(r.error)}°`;$('csv').href=r.csv;$('csv').download=r.csv;$('hash').textContent=`清零前位移（相对起摆初始位置）：${r.origin===null?'未记录':number(r.origin)+'°'} ｜ 源码SHA-256：${r.source} ｜ 位流SHA-256：${r.bitstream}`;document.querySelectorAll('tr[data-index]').forEach(tr=>tr.classList.toggle('selected',Number(tr.dataset.index)===current));draw()}
$('run').onchange=e=>choose(e.target.value);$('lo').oninput=draw;$('hi').oninput=draw;$('full').onclick=()=>choose(current);$('tail').onclick=()=>{$('lo').value=Math.max(0,runs[current].duration-2).toFixed(2);$('hi').value=runs[current].duration.toFixed(2);draw()};window.onresize=draw;
if(runs.length)choose(current);else $('summary').textContent='暂无有效试验数据。';
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--html-out', type=Path, default=ROOT/'logs/mode1_primary_comparison.html')
    options = parser.parse_args()
    runs = load_runs()
    options.html_out.write_text(HTML.replace('__RUNS__', json.dumps(runs, ensure_ascii=False).replace('<', '\\u003c')), encoding='utf-8')
    print(f'{len(runs)} trials -> {options.html_out}')


if __name__ == '__main__':
    main()
