"""CPU-only assembly of the explicitly named round-2 records and videos."""
import json
from pathlib import Path
import subprocess
import imageio_ffmpeg
import numpy as np
from astra_attempt_video import ROOT,inside,stamp


def main():
    runs=[ROOT/f'outputs/visualization/small_table/astra_closed_loop_round2_retry{i}' for i in (1,2,3)]
    out=ROOT/'outputs/visualization/small_table/astra_round2_complete'
    if out.exists():
        raise FileExistsError('Preserve existing complete record')
    reports=[json.loads((p/'experiment_report.json').read_text()) for p in runs]
    videos=[json.loads((p/'video/video_report.json').read_text()) for p in runs]
    if any(v['status']!='complete' for v in videos):
        raise ValueError('All actual attempt videos must finish first')
    out.mkdir()
    total_calls=sum(r['budget']['api_calls'] for r in reports)
    total_cost=sum(r['budget']['cost_usd'] for r in reports)
    total_tokens=sum(r['budget']['total_tokens'] for r in reports)
    total_physics=sum(r['physical_time_s'] for r in reports)
    assert total_calls<=16 and total_cost<=12 and total_physics<=20
    offset=0.;clips=[];attempts=[]
    for number,(path,report,video) in enumerate(zip(runs,reports,videos),1):
        current=json.loads((path/'video/timeline.json').read_text())
        for original in current:
            c=dict(original)
            c['video_start_s']+=offset;c['video_end_s']+=offset
            c['attempt']=number;c['source_run']=str(path.relative_to(ROOT))
            c['title']=f'调试 {number}/3 · '+c['title']
            if c['round_id'] is not None:c['round_id']=f'{number}.{c["round_id"]}'
            clips.append(c)
        offset+=video['duration_s']
        events=[json.loads(line) for line in (path/'timeline.jsonl').read_text().splitlines()]
        feedback=[json.loads(line) for line in (path/'physics_feedback.jsonl').read_text().splitlines()]
        contact_times=[r['time_s'] for r in feedback if r['task_evaluation'].get('diagnostics',{}).get('hand_contact_bodies')]
        with np.load(path/'isaac_physics_states.npz',allow_pickle=False) as states:
            z=states['object_root_state'][:,2]
            root_rise=float(z.max()-z[0])
        attempts.append(dict(attempt=number,source=str(path.relative_to(ROOT)),status=report['status'],
            success=report['success'],api_calls=report['budget']['api_calls'],cost_usd=report['budget']['cost_usd'],
            physical_time_s=report['physical_time_s'],video_duration_s=video['duration_s'],
            executed_segments=sum(e['event']=='execute_end' for e in events),
            rejected_proposals=sum(e['event']=='rejected' for e in events),
            first_hand_contact_time_s=contact_times[0] if contact_times else None,
            max_whole_object_clearance_m=max(r['task_evaluation'].get('diagnostics',{}).get('clearance_m',-1) for r in feedback),
            max_object_root_rise_m=root_rise,final_evaluation=report['task_evaluation']))
    (out/'timeline.json').write_text(json.dumps(clips,ensure_ascii=False,indent=2)+'\n')
    srt=[];vtt=['WEBVTT\n']
    for i,c in enumerate(clips):
        caption=c['title']+'\n'+c['text'][:170]+('…' if len(c['text'])>170 else '')
        caption='\n'.join(caption[j:j+40] for j in range(0,len(caption),40))
        srt.append(f"{i+1}\n{stamp(c['video_start_s'])} --> {stamp(c['video_end_s'])}\n{caption}\n")
        vtt.append(f"{stamp(c['video_start_s'],'.')} --> {stamp(c['video_end_s'],'.')}\n{caption}\n")
    (out/'captions.zh.srt').write_text('\n'.join(srt),encoding='utf-8')
    (out/'captions.zh.vtt').write_text('\n'.join(vtt),encoding='utf-8')
    manifest=''.join(f"file '{inside(p/'video/attempt_views.mp4')}'\n" for p in runs)
    (out/'video_inputs.txt').write_text(manifest)
    ffmpeg=inside(imageio_ffmpeg.get_ffmpeg_exe())
    command=[str(ffmpeg),'-nostdin','-n','-f','concat','-safe','0','-i',str(out/'video_inputs.txt'),
        '-i',str(out/'captions.zh.srt'),'-map','0:v:0','-map','1:0','-c:v','copy','-c:s','mov_text',
        '-metadata:s:s:0','language=zho','-disposition:s:0','default','-movflags','+faststart',str(out/'attempt_with_gpt.mp4')]
    with (out/'assembly.log').open('x') as log:
        subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
    html=(runs[-1]/'video/index.html').read_text()
    source=json.dumps(json.loads((runs[-1]/'video/timeline.json').read_text()),ensure_ascii=False).replace('<','\\u003c')
    target=json.dumps(clips,ensure_ascii=False).replace('<','\\u003c')
    assert 'const clips='+source+';const v=' in html
    html=html.replace('const clips='+source+';const v=','const clips='+target+';const v=',1)
    html=html.replace('<h1>第二轮：GPT 观察 → 修改 motion → 执行反馈</h1>',
        '<h1>第二轮完整记录：GPT 修改动作与实际执行</h1><p>包含三次调试，每次从初始场景重新开始；原始任务始终是穿孔、拿起剪刀并剪两下。调试编号见中文字幕和右侧说明。</p>')
    (out/'index.html').write_text(html,encoding='utf-8')
    result=dict(success=any(r['success'] for r in reports),api_calls=total_calls,cost_usd=total_cost,
        total_tokens=total_tokens,physical_time_s=total_physics,video_duration_s=offset,
        physics_engine='Isaac Sim / PhysX CPU',graphics_gpu=1,api_waits_condensed=True,
        motion_playback_speed=1,task='Fingers through rings, lift scissors, two snips, stable hold',attempts=attempts)
    (out/'round2_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
