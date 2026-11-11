"""Run two frozen wrist-CNN seeds sequentially and score errors and rejection."""
import argparse
import json
from pathlib import Path
import subprocess
import re
import sys
import time


def read(path,default=None):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default or {}


def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def seed_metrics(folder):
    result=read(folder/'results.json') or read(folder/'progress.json')
    m=result.get('clear_sample_metrics',{})
    labeled=m.get('labeled',0);accepted=m.get('accepted',0);unknown=m.get('unknown',0)
    item=dict(completed=result.get('completed',0),successes=result.get('successes',0),
        samples=result.get('samples',0),labeled=labeled,accepted=accepted,
        errors=accepted-m.get('correct',0),unknown=unknown,
        rejection=unknown/labeled if labeled else None,alarms=result.get('alarms',0),
        status=result.get('status','not_started'),model_loads=result.get('model_loads',0))
    item['per_suite']=result.get('per_suite',{})
    item['success_rate']=item['successes']/item['completed'] if item['completed'] else None
    rows=result.get('rows')
    if rows is not None:
        all_samples=[s for row in rows for s in row['occupancy']]
        item.update(all_samples=len(all_samples),all_unknown=sum(s['predicted']=='unknown' for s in all_samples))
        item['all_sample_rejection']=item['all_unknown']/len(all_samples) if all_samples else None
    return item


def prepare(root,plan):
    """Create only run settings/wrappers; never copy weights or the repository."""
    if plan.get('model_frozen') and all((root/f'seed{s}/plan.json').exists() for s in plan['evaluation_seeds']):return plan
    training=Path(plan['training']);summary=read(training/'summary.json')
    if summary.get('status')!='completed':raise RuntimeError('Training has not completed')
    if summary.get('calibration_risk_passed') is False:raise RuntimeError('Old-validation risk gate not met; do not open fresh acceptance seeds')
    template=root.parent/'20261111T160254Z-夹爪持物识别_报警停等_seed489273_init1_40任务'
    source=read(template/'plan.json')
    plan['model_frozen']=dict(checkpoint=str(training/'model.pt'),architecture=summary.get('architecture','GripOccupancyCNN'),
        input_size=summary.get('input_size',128),confidence=summary['confidence_threshold'],
        temperature=summary['temperature'],train_seeds=[27,67],validation_seeds=[79])
    for seed in plan['evaluation_seeds']:
        folder=root/f'seed{seed}';(folder/'monitor').mkdir(parents=True,exist_ok=True)
        saved=dict(source,seed=seed,training_run=str(training),source_commit='coverage and temporal improvement',
            evaluation_scope='Frozen model, full40 task actual closed-loop; classification and task success both reported')
        saved['visual_monitor']=dict(source['visual_monitor'],checkpoint=str(training/'model.pt'),
            confidence_threshold=summary['confidence_threshold'],architecture=summary.get('architecture','GripOccupancyCNN'))
        command=list(source['command']);command[2]=str(folder/'monitor/candidate.py')
        command[command.index('--grip-cnn-model')+1]=str(training/'model.pt');saved['command']=command
        write(folder/'plan.json',saved);write(folder/'monitor/plan.json',saved)
        wrapper=re.sub(r'module.SEED=\d+',f'module.SEED={seed}',(template/'monitor/candidate.py').read_text())
        (folder/'monitor/candidate.py').write_text(wrapper)
        runner=(template/'run_validation.py').read_text().replace('/tmp/perceptbudget-grip-cnn-validation-current.json',
            '/tmp/perceptbudget-grip-temporal-active-seed.json')
        (folder/'run_validation.py').write_text(runner)
        (folder/'review_saved_samples.py').write_text((template/'review_saved_samples.py').read_text())
    write(root/'plan.json',plan)
    return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();root=args.run_dir.resolve();plan=prepare(root,read(root/'plan.json'))
    seeds=plan['evaluation_seeds'];last=None;started=time.monotonic();active=None
    def progress(status='running',error=None):
        nonlocal last
        values={str(s):seed_metrics(root/f'seed{s}') for s in seeds}
        result=dict(status=status,active_seed=active,completed=sum(r['completed'] for r in values.values()),total=80,
            successes=sum(r['successes'] for r in values.values()),errors=sum(r['errors'] for r in values.values()),
            seeds=values,elapsed_seconds=time.monotonic()-started,error=error,
            frozen_model=plan['model_frozen'])
        write(root/'progress.json',result)
        write('/tmp/perceptbudget-grip-cnn-improvement-current.json',dict(run=str(root),**result))
        lines=['# 夹爪持物识别：双seed验收','',
            '两个seed使用同一模型与门槛；各40任务，误判按采样帧的两个方向累计。拒判单列，目标10%–20%，上限20%。',
            '',f"状态{status}；完成{result['completed']}/80；任务成功{result['successes']}；累计已确认误判{result['errors']}。",'',
            '|seed|完成|任务成功|明确标签帧|误判|明确帧拒判|全部采样拒判|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for seed,row in values.items():
            rate=lambda v:'—' if v is None else f'{100*v:.2f}%'
            lines.append(f"|{seed}|{row['completed']}/40|{row['successes']}|{row['labeled']}|{row['errors']}|{rate(row['rejection'])}|{rate(row.get('all_sample_rejection'))}|")
        lines+=['','|seed|Spatial|Object|Goal|Long|','|---|---:|---:|---:|---:|']
        for seed,row in values.items():
            suites=row['per_suite']
            scores=[str(suites[s]['successes'])+'/'+str(suites[s]['completed']) if s in suites else '—'
                for s in ('libero_spatial','libero_object','libero_goal','libero_10')]
            lines.append('|'+seed+'|'+'|'.join(scores)+'|')
        if error:lines+=['',str(error)]
        (root/'progress.md').write_text('\n'.join(lines)+'\n')
        mark=status,result['completed'],result['errors']
        if mark!=last:print('GRIP_ACCEPTANCE_PROGRESS='+json.dumps(result,ensure_ascii=False),flush=True);last=mark
        return result
    try:
        for seed in seeds:
            active=seed;folder=root/f'seed{seed}'
            if read(folder/'results.json').get('completed')==40:continue
            with (root/f'seed{seed}.log').open('a') as log:
                child=subprocess.Popen([sys.executable,'-u',str(folder/'run_validation.py')],
                    cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress();time.sleep(2)
                code=child.wait()
            if code:raise RuntimeError(f'seed{seed} process exited{code}; inspect {root}/seed{seed}.log')
            with (root/f'seed{seed}.log').open('a') as log:
                subprocess.run([sys.executable,str(folder/'review_saved_samples.py')],
                    cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,check=True)
            progress()
        active=None;result=progress('completed')
        cap=plan['acceptance']['rejection_cap']
        result['acceptance_passed']=(result['completed']==80
            and result['errors']<=plan['acceptance']['combined_accepted_frame_errors_max']
            and all(r['labeled']>0 and r['rejection']<=cap
                and r.get('all_sample_rejection',1.)<=cap for r in result['seeds'].values()))
        result['acceptance_definition']='Combined accepted held/empty frame errors<=2; rejection<=20% on both labeled and all sampled frames in each seed.10-20% is a target, not a forced minimum.'
        write(root/'results.json',result)
        with (root/'progress.md').open('a') as stream:
            stream.write('\n验收：'+('通过' if result['acceptance_passed'] else '未通过')+'。\n')
        print('GRIP_ACCEPTANCE_RESULT='+json.dumps(result,ensure_ascii=False),flush=True)
        return 0
    except Exception as exc:
        progress('invalid',str(exc));raise


if __name__=='__main__':raise SystemExit(main())
