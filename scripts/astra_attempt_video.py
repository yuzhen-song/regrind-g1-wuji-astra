"""Three actual-state views + auditable decision timeline, without dynamics/API.

Exports an MP4 with a default Chinese subtitle track, SRT/VTT, and a Chinese
HTML player showing full returned explanations. API waits are condensed and
labelled with their measured wall duration; physical motion plays at 1x.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def inside(value):
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Video input/output must stay in REGRIND')
    return path


def clips_from_events(events, report):
    clips = []
    end = 0.
    def add(phase, title, text, seconds, start, finish=None, round_id=None, **extra):
        nonlocal end
        # Align boundaries to encoded 24 FPS frames, including physical steps.
        duration = max(1, round(seconds*24))/24
        clips.append(dict(phase=phase, title=title, text=text,
            video_start_s=end, video_end_s=end+duration, simulation_start_s=start,
            simulation_end_s=start if finish is None else finish, round_id=round_id, **extra))
        end += duration
    for i, event in enumerate(events):
        kind, sim = event['event'], event['simulation_time_s']
        round_id = event.get('round_id')
        if kind == 'api_receive':
            next_event = next((e for e in events[i+1:] if e['event']=='decision' and e.get('round_id')==round_id), None)
            delay = None if next_event is None else next_event['wall_time']-event['wall_time']
            add('receive','GPT 接收观测',f"第 {round_id} 次决策：接收 {event['image_count']} 张按时间配对的头部、手部近景画面，以及实测轨迹、关节误差和历史执行回执。",1.5,sim,round_id=round_id)
            text = '物理保持暂停，等待模型返回。视频不展示模型内部思维过程。'
            if delay is not None:
                text += f' 本次 API 实际等待 {delay:.1f} 秒，视频压缩展示。'
            add('analyze','GPT 分析中（物理暂停）',text,3,sim,round_id=round_id,api_wall_seconds=delay)
        elif kind == 'decision':
            d = event['decision']
            add('decision','GPT 决策输出',d['reason']+'\n预期效果：'+str(d.get('expected_effect') or ''),4,sim,round_id=round_id,decision=d)
        elif kind == 'execute_begin':
            next_event = next((e for e in events[i+1:] if e['event']=='execute_end' and e.get('round_id')==round_id),None)
            if next_event:
                finish=next_event['simulation_time_s']
                add('execute','执行修改后的 motion（真实物理状态）',
                    f'执行已通过约束检查的动作，物理时间 {sim:.3f} → {finish:.3f} 秒；画面按物理时间原速播放。剪刀仅受物理作用，未写入目标姿态。',
                    max(finish-sim,1/24),sim,finish,round_id=round_id)
        elif kind == 'execute_end':
            r=event['receipt']; ev=r.get('task_evaluation',{})
            add('feedback','执行反馈 → 下一次观察',
                f"执行 {r['executed_steps']} 步；最大关节跟踪误差 {r.get('actual_joint_tracking_error_max_rad',0):.3f} rad。\n"
                f"成功判定：{'通过' if ev.get('success') else '未通过'}；停止/中断原因：{r.get('interrupted_by') or '本段执行完成'}。\n"
                '反馈将进入下一次 GPT 请求。',2,sim,round_id=round_id,receipt=r)
        elif kind in ('rejected','model_stop','evidence_requested','budget_stop'):
            text=event.get('receipt',{}).get('reason',event.get('message','请求更多已有观测'))
            add('stopped' if kind in ('model_stop','budget_stop') else 'rejected',
                {'rejected':'动作检查未通过：未执行','model_stop':'GPT 请求结束尝试',
                 'evidence_requested':'GPT 请求更多观测','budget_stop':'达到预算限制'}[kind],text,3,sim,round_id=round_id)
    success=report.get('success',False)
    add('finished','本轮结果：'+('任务完成' if success else '任务未完成'),
        f"实际物理时间 {report.get('physical_time_s',0):.3f} 秒；API {report.get('budget',{}).get('api_calls',0)} 次；"
        f"本轮状态：{report.get('status')}。\n最终判定依据真实物体运动、穿环与接触证据，不能把目标轨迹当作抓取成功。",
        5,events[-1]['simulation_time_s'] if events else 0)
    return clips


def stamp(seconds, decimal=','):
    ms=round(seconds*1000)
    return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02}{decimal}{ms%1000:03}'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output-name',default='video')
    args=parser.parse_args()
    run=inside(args.run_dir)
    out=inside(run/args.output_name)
    if out.exists():
        raise ValueError('Video destination already exists; preserve it and choose a new name')
    config=json.loads((run/'experiment_config.json').read_text())
    report=json.loads((run/'experiment_report.json').read_text())
    events=[json.loads(s) for s in (run/'timeline.jsonl').read_text().splitlines() if s.strip()]
    clips=clips_from_events(events,report)
    from astra_resources import require_gpu_headroom
    health=require_gpu_headroom()
    os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    import imageio_ffmpeg
    from astra_scene import SceneBridge
    from astra_baseline import STATE_FIELDS,NAME_FIELDS
    ffmpeg=inside(imageio_ffmpeg.get_ffmpeg_exe())
    scene=SceneBridge(config['reference'])
    with np.load(run/'isaac_physics_states.npz',allow_pickle=False) as saved:
        states={k:saved[k].copy() for k in saved.files}
    times=states['timestamps_s']
    names={key:states[key].tolist() for key in NAME_FIELDS}
    qposes=[]; max_pos=0.; max_rot=0.
    for index,t in enumerate(times):
        snap={key:states[key][index].tolist() for key in STATE_FIELDS}
        snap.update(names,time_s=float(t),table_size_m=states['table_size_m'].tolist(),table_pos_m=states['table_pos_m'].tolist())
        qposes.append(scene.snapshot_qpos(snap))
        max_pos=max(max_pos,scene.last_alignment_report['max_body_position_error_m'])
        max_rot=max(max_rot,scene.last_alignment_report['max_body_rotation_error_rad'])
    out.mkdir(parents=True)
    (out/'timeline.json').write_text(json.dumps(clips,ensure_ascii=False,indent=2)+'\n')
    srt=[];vtt=['WEBVTT\n']
    for i,c in enumerate(clips):
        # Full model reasons remain in timeline.json and the interactive player.
        caption=c['title']+'\n'+c['text'][:170]+('…' if len(c['text'])>170 else '')
        lines=['\n'.join(caption[j:j+40] for j in range(0,len(caption),40))]
        srt.append(f"{i+1}\n{stamp(c['video_start_s'])} --> {stamp(c['video_end_s'])}\n"+'\n'.join(lines)+'\n')
        vtt.append(f"{stamp(c['video_start_s'],'.')} --> {stamp(c['video_end_s'],'.')}\n"+'\n'.join(lines)+'\n')
    (out/'captions.zh.srt').write_text('\n'.join(srt),encoding='utf-8')
    (out/'captions.zh.vtt').write_text('\n'.join(vtt),encoding='utf-8')
    mj=scene.mujoco
    overall=mj.MjvCamera(); overall.lookat[:]=(.0,-.05,.75)
    overall.distance,overall.azimuth,overall.elevation=2.7,135,-18
    detail=mj.MjvCamera();detail.lookat[:]=(.03,-.08,1.05-float(scene.targets['lower_by_m']))
    detail.distance,detail.azimuth,detail.elevation=.55,135,-30
    options=mj.MjvOption();options.sitegroup[:]=0
    font=ImageFont.load_default(size=23); small=ImageFont.load_default(size=18)
    phases=['receive','analyze','decision','execute','feedback']
    writer=imageio_ffmpeg.write_frames(str(out/'attempt_views.mp4'),(1280,720),fps=24,
        codec='libx264',quality=7,macro_block_size=16,ffmpeg_log_level='error',
        output_params=['-threads','2','-movflags','+faststart'])
    writer.send(None)
    rendered=0; previous=-1; base=None
    try:
        with mj.Renderer(scene.model,height=360,width=640) as renderer:
            for clip in clips:
                count=round((clip['video_end_s']-clip['video_start_s'])*24)
                for frame in range(count):
                    sim=clip['simulation_start_s']+(clip['simulation_end_s']-clip['simulation_start_s'])*frame/max(1,count-1)
                    index=int(np.argmin(abs(times-sim)))
                    if index!=previous:
                        if rendered%48==0:
                            require_gpu_headroom()
                        scene.data.qpos[:]=qposes[index];scene.data.time=float(times[index]);mj.mj_forward(scene.model,scene.data)
                        base=Image.new('RGB',(1280,720),(17,23,34))
                        for camera,xy in ((overall,(0,0)),('g1_head_rgb',(640,0)),(detail,(0,360))):
                            renderer.update_scene(scene.data,camera=camera,scene_option=options)
                            base.paste(Image.fromarray(renderer.render()),xy)
                        previous=index;rendered+=1
                    image=base.copy(); draw=ImageDraw.Draw(image)
                    for label,xy in [('G1 + WUJI / ACTUAL PHYSICS',(14,12)),('HEAD CAMERA',(654,12)),('FIXED HAND CLOSEUP',(14,372))]:
                        draw.rectangle((xy[0]-4,xy[1]-3,xy[0]+370,xy[1]+28),fill=(17,23,34))
                        draw.text(xy,label,font=small,fill='white')
                    draw.text((664,388),f"ROUND 2 / DECISION {clip.get('round_id') or '-'}",font=font,fill='#70d7e3')
                    draw.text((664,430),f"PHASE: {clip['phase'].upper()}",font=font,fill='white')
                    draw.text((664,470),f"Physics time: {times[index]:.3f} s",font=small,fill='white')
                    draw.text((664,502),'Isaac CPU dynamics / measured states',font=small,fill='#afb9cc')
                    draw.text((664,530),'Chinese explanation: subtitles / HTML player',font=small,fill='#afb9cc')
                    for p,phase in enumerate(phases):
                        x=664+p*116
                        draw.rounded_rectangle((x,583,x+108,621),radius=7,fill='#176b74' if phase==clip['phase'] else '#2a3345')
                        draw.text((x+7,594),phase.upper(),font=ImageFont.load_default(size=12),fill='white')
                    progress=(clip['video_start_s']+frame/24)/clips[-1]['video_end_s']
                    draw.rectangle((664,652,1254,659),fill='#2a3345')
                    draw.rectangle((664,652,664+590*progress,659),fill='#70d7e3')
                    writer.send(np.asarray(image))
                print(json.dumps(dict(video_until_s=clip['video_end_s'],phase=clip['phase'],unique_rendered_states=rendered)),flush=True)
    finally:
        writer.close()
    subprocess.run([str(ffmpeg),'-nostdin','-n','-i',str(out/'attempt_views.mp4'),'-i',str(out/'captions.zh.srt'),
        '-map','0:v:0','-map','1:0','-c:v','copy','-c:s','mov_text','-metadata:s:s:0','language=zho',
        '-disposition:s:0','default','-movflags','+faststart',str(out/'attempt_with_gpt.mp4')],check=True,
        cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=60)
    embedded=json.dumps(clips,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第二轮：GPT 修改 motion</title>
<style>body{background:#111722;color:#e6edf5;font:17px/1.65 system-ui;margin:24px auto;max-width:1440px;padding:0 20px}h1{font-size:24px}video{width:100%;background:#000}main{display:grid;grid-template-columns:2fr 1fr;gap:22px}aside{padding:20px;background:#202a3b;border-radius:12px;white-space:pre-wrap;overflow:auto;max-height:780px}button{padding:9px;margin:5px;background:#205962;color:white;border:0;border-radius:6px;cursor:pointer}#title{color:#75dce7;font-size:21px}small{color:#adb9cd}@media(max-width:900px){main{display:block}}</style>
<h1>第二轮：GPT 观察 → 修改 motion → 执行反馈</h1>
<p>三路画面均来自 Isaac 实测状态。运动按物理时间原速播放；等待 API 的画面已压缩，并标注实际耗时。右侧展示模型返回的理由、预期效果和执行回执。</p>
<main><section><video id="v" controls preload="metadata" src="attempt_with_gpt.mp4"><track src="captions.zh.vtt" kind="subtitles" srclang="zh" label="中文字幕" default></video><div id="jump"></div></section><aside><div id="title"></div><div id="text"></div><small id="detail"></small></aside></main>
<p><a href="attempt_with_gpt.mp4" style="color:#75dce7" download>下载视频（内含中文字幕轨）</a> · <a href="captions.zh.srt" style="color:#75dce7" download>下载字幕</a></p>
<script>const clips=CLIPS;const v=document.getElementById('v');function show(){const c=clips.find(c=>v.currentTime>=c.video_start_s&&v.currentTime<c.video_end_s)||clips[clips.length-1];document.getElementById('title').textContent=c.title;document.getElementById('text').textContent=c.text;document.getElementById('detail').textContent=c.decision?'\\n动作参数：\\n'+JSON.stringify(c.decision,null,2):c.receipt?'\\n执行回执：\\n'+JSON.stringify(c.receipt,null,2):'';}v.addEventListener('timeupdate',show);clips.filter(c=>c.phase==='receive'||c.phase==='finished').forEach(c=>{const b=document.createElement('button');b.textContent=c.round_id?'决策 '+c.round_id:'结果';b.onclick=()=>{v.currentTime=c.video_start_s;show();};document.getElementById('jump').appendChild(b);});show();</script></html>'''.replace('CLIPS',embedded)
    (out/'index.html').write_text(html,encoding='utf-8')
    (out/'video_report.json').write_text(json.dumps(dict(status='complete',fps=24,width=1280,height=720,
        duration_s=clips[-1]['video_end_s'],actual_physics_duration_s=float(times[-1]),
        unique_rendered_states=rendered,physics_engine='Isaac Sim / PhysX',rendering_only='MuJoCo EGL',
        additional_physics_steps=0,api_calls=0,max_body_position_alignment_error_m=max_pos,
        max_body_rotation_alignment_error_rad=max_rot,gpu_before=health,
        chinese_subtitles='default MP4 mov_text + SRT + VTT + full HTML explanations'),indent=2)+'\n')
    print(str(out/'index.html'),flush=True)


if __name__=='__main__':
    main()
