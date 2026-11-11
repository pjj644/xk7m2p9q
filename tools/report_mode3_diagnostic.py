"""Interactive offline report for mode3_bench CRC snapshot logs."""
import argparse, html, json, math
from pathlib import Path
from gui_tuner import mode3_reference


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('logs',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); runs=[]
    for path in a.logs:
        raw=json.loads(path.read_text(encoding='utf-8'))
        rows=[r for r in raw if r.get('stage','mode3')=='mode3' and r.get('eval_time',-1)>=0]
        points=[]
        for r in rows:
            ref=mode3_reference(r)
            y=r['pulse_count']*360/1040
            points.append(dict(t=r['eval_time'],actual=y,ref=ref['position_deg'],control=ref['control_position_deg'],theta=r['theta_q16']*180/(math.pi*65536)))
        fast_path=path.with_name(path.stem+'_fast.json')
        fast=json.loads(fast_path.read_text(encoding='utf-8')) if fast_path.exists() else []
        pole_points=[dict(t=r['eval_time'],theta=r['theta_deg'],actual=r['pulse_count']*360/1040,ref=None,control=None)
                     for r in fast if r['stage']=='mode3' and r['eval_time']>=0]
        steady=[x for x in points if x['t']>=5 and x['ref'] is not None]
        rms=math.sqrt(sum((x['actual']-x['ref'])**2 for x in steady)/len(steady)) if steady else None
        mode3_theta=[abs(r['theta_q16'])*180/(math.pi*65536) for r in raw if r.get('stage','mode3')=='mode3' and r['mode']==3]
        mode3_theta += [abs(r['theta_deg']) for r in fast if r['stage']=='mode3']
        metrics=dict(n=len(steady),rms=rms,theta_mode3=max(mode3_theta,default=None),
                     half_pp=(max(x['actual'] for x in steady)-min(x['actual'] for x in steady))/2 if steady else None,
                     mean=sum(x['actual'] for x in steady)/len(steady) if steady else None,
                     theta=max([abs(x['theta']) for x in points]+[abs(x['theta']) for x in pole_points],default=None))
        runs.append(dict(name=path.stem,points=points,pole_points=pole_points or points,metrics=metrics,
                         trim=sorted(set(r['trim_applied'] for r in rows)),
                         gains=sorted(set(r['active_k3'] for r in rows))))
    data=json.dumps(runs,ensure_ascii=True).replace('<',r'\u003c')
    page='''<!doctype html><meta charset="utf-8"><title>Mode 3 实测对照</title>
<style>body{font:15px system-ui;background:#101827;color:#e5edf8;max-width:1200px;margin:30px auto;padding:0 20px}select,button{font:inherit;padding:8px;background:#25344c;color:white;border:1px solid #53627b;border-radius:6px}canvas{width:100%;height:300px;background:#172338;border-radius:12px;margin-top:14px}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{text-align:right;padding:10px;border-bottom:1px solid #35435c}td:first-child,th:first-child{text-align:left}p{line-height:1.7;color:#b8c6d9}#tip{min-height:26px;color:#a5d6fa}</style>
<h1>Mode 3 · 实测与参考对照</h1>
<p>实测采用 PLS × 360 / 1040；摆杆采用 ADC 遥测角度。目标正弦根据板端位置/速度快照重建相位，扣除固定 4 步指令超前，未按实测波形拟合相位、中心或幅值。此处 RMS 用于诊断；独立硬件相位时间戳尚未实现，不能代替正式验收。RMS 统计排除包络完成后的前 5 秒，状态快照约 5 Hz；摆杆峰值包含包络完成后的全部记录，有快遥测时同时纳入约 20 Hz 的 ADC 数据。</p>
<table><thead><tr><th>记录</th><th>RMS °</th><th>半峰峰 °</th><th>均值 °</th><th>摆杆峰值：跟踪 °</th><th>摆杆峰值：模式3全段 °</th><th>Trim</th><th>K3</th></tr></thead><tbody id="metrics"></tbody></table>
<select id="run"></select><button id="window">显示全部 / 评估段</button>
<p>金：实测角度　蓝：目标正弦　绿：控制器执行参考；下图为摆杆角度，红虚线为 ±8°。</p>
<canvas id="arm" width="1200" height="300"></canvas><canvas id="pole" width="1200" height="300"></canvas><p id="tip">移动鼠标查看采样数值</p>
<script>const runs=__DATA__;let evalOnly=false;const sel=document.getElementById('run');
const fmt=x=>x==null?'—':x.toFixed(2);
for(let i=0;i<runs.length;i++){const r=runs[i],o=new Option(r.name,i);sel.add(o);const tr=document.createElement('tr');for(const v of [r.name,fmt(r.metrics.rms),fmt(r.metrics.half_pp),fmt(r.metrics.mean),fmt(r.metrics.theta),fmt(r.metrics.theta_mode3),r.trim.join(','),r.gains.join(',')]){const td=document.createElement('td');td.textContent=v;tr.appendChild(td)}document.getElementById('metrics').appendChild(tr)}
function points(pole=false){const r=runs[+sel.value];return (pole?r.pole_points:r.points).filter(p=>!evalOnly||p.t>=5)}
function draw(id,keys){const c=document.getElementById(id),ctx=c.getContext('2d'),ps=points(id==='pole');ctx.clearRect(0,0,c.width,c.height);if(!ps.length){ctx.fillStyle='white';ctx.fillText('本轮未进入稳态评估',40,40);return}const lo=ps[0].t,hi=ps.at(-1).t,range=Math.max(id==='pole'?10:30,...ps.flatMap(p=>keys.map(k=>Math.abs(p[k]||0))))*1.1;const X=t=>55+(t-lo)/Math.max(.1,hi-lo)*1120,Y=v=>150-v/range*125;ctx.font='13px system-ui';for(let k=-2;k<=2;k++){const v=k*range/2;ctx.strokeStyle='#34435e';ctx.beginPath();ctx.moveTo(55,Y(v));ctx.lineTo(1175,Y(v));ctx.stroke();ctx.fillStyle='#b8c6d9';ctx.fillText(v.toFixed(1),4,Y(v)+4)}for(let i=0;i<=5;i++){let t=lo+(hi-lo)*i/5;ctx.fillText(t.toFixed(1)+'s',X(t)-15,292)}if(id==='pole'){ctx.setLineDash([6,5]);ctx.strokeStyle='#ff6b6b';for(let v of [-8,8]){ctx.beginPath();ctx.moveTo(55,Y(v));ctx.lineTo(1175,Y(v));ctx.stroke()}ctx.setLineDash([])}const colors={actual:'#fbbf24',ref:'#38bdf8',control:'#34d399',theta:'#c084fc'};for(let key of keys){ctx.strokeStyle=colors[key];ctx.lineWidth=2;ctx.beginPath();let active=false;for(let p of ps){if(p[key]==null){active=false;continue}if(active)ctx.lineTo(X(p.t),Y(p[key]));else ctx.moveTo(X(p.t),Y(p[key]));active=true}ctx.stroke()}}
function render(){draw('arm',['actual','ref','control']);draw('pole',['theta'])}sel.onchange=render;document.getElementById('window').onclick=()=>{evalOnly=!evalOnly;render()};for(let id of ['arm','pole'])document.getElementById(id).onmousemove=e=>{const ps=points(id==='pole');if(!ps.length)return;const box=e.target.getBoundingClientRect(),t=ps[0].t+Math.max(0,Math.min(1,(e.clientX-box.left)/box.width))* (ps.at(-1).t-ps[0].t);const p=ps.reduce((a,b)=>Math.abs(a.t-t)<Math.abs(b.t-t)?a:b);document.getElementById('tip').textContent=`t=${fmt(p.t)}s · 实测 ${fmt(p.actual)}° · 目标 ${fmt(p.ref)}° · 执行参考 ${fmt(p.control)}° · 摆杆 ${fmt(p.theta)}°`};render();</script>'''
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(page.replace('__DATA__',data),encoding='utf-8')
    print(a.out.resolve())
    for r in runs: print(r['name'],json.dumps(r['metrics']))


if __name__=='__main__': main()
