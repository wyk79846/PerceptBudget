"""Compare a local small wrist CNN on frozen saved inputs, without VLA rollouts."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))

import numpy as np
from PIL import Image
import torch

from perceptbudget.grip_occupancy import GripOccupancyMonitor,occupancy_state
from perceptbudget.stable_segments import PhysicalTeacher
from scripts.train_grip_occupancy import frame_label
from scripts.calibrate_grip_runtime import metrics as calibration_metrics


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def open_saved(path):
    return path.open() if path.exists() else gzip.open(str(path)+'.gz','rt')


def predict(monitor,previous,current,width,previous_width):
    parts=[np.asarray(Image.fromarray(rgb).resize((monitor.input_size,monitor.input_size),
            Image.Resampling.BILINEAR)) for rgb in (previous,current)]
    images=torch.from_numpy(np.concatenate(parts,axis=-1).transpose(2,0,1).copy()).float()[None]/255.
    state=torch.tensor([[width/.08,(width-previous_width)/.08]],dtype=torch.float32)
    with torch.inference_mode():
        return (monitor.model(images,state)/monitor.temperature).softmax(1)[0].numpy()


def score_saved_dataset(root,monitor,split=None):
    items=json.loads((root/'manifest.json').read_text())['items'];rows=[]
    with np.load(root/'dataset.npz',allow_pickle=False) as data:
        current=data['images'];previous=data['previous_images']
        for item in items:
            if split is not None and item['split']!=split:continue
            i=item['index']
            p=predict(monitor,previous[i],current[i],item['width_m'],item['previous_width_m'])
            rows.append(dict(item,probabilities=p.tolist()))
    return rows


def classify(rows,confidence):
    result=[]
    for row in rows:
        state=occupancy_state(torch.tensor([row['probabilities']]),confidence)[0]
        result.append(dict(row,predicted_state=state))
    return result


def frame_metrics(rows):
    known=[r for r in rows if r['label'] is not None and r['label']>=0]
    if not known:return dict(samples=len(rows),labeled=0)
    y=np.array([r['label'] for r in known]);p=np.array([r['probabilities'] for r in known])
    accepted=np.array([r['predicted_state']!='unknown' for r in known]);pred=p.argmax(1)
    matrix=[[int(np.sum((y==truth)&(pred==guess))) for guess in (0,1)] for truth in (0,1)]
    tn,fp=matrix[0];fn,tp=matrix[1]
    binary=dict(confusion_held_empty=matrix,accuracy=float((pred==y).mean()),
        empty_precision=tp/(tp+fp) if tp+fp else None,
        empty_recall=tp/(tp+fn) if tp+fn else None,
        false_empty_rate=fp/(tn+fp) if tn+fp else None,
        balanced_accuracy=.5*(tn/(tn+fp)+tp/(tp+fn)) if (tn+fp) and (tp+fn) else None)
    return dict(samples=len(rows),labeled=len(known),**binary,
        accepted=int(accepted.sum()),accepted_errors=int(np.sum(accepted&(pred!=y))),
        accepted_accuracy=float((pred[accepted]==y[accepted]).mean()) if accepted.any() else None,
        false_empty_accepted=int(np.sum(accepted&(pred==1)&(y==0))),
        false_held_accepted=int(np.sum(accepted&(pred==0)&(y==1))),
        empty_true_accepted=int(np.sum(accepted&(pred==1)&(y==1))),
        empty_total=int(np.sum(y==1)),
        all_rejection=sum(r['predicted_state']=='unknown' for r in rows)/len(rows))


def shadow_alarms(rows):
    windows=defaultdict(list);stopped=set();alarms=[]
    for row in rows:
        key=(row['source_run'],row['close_step'])
        if key in stopped:continue
        state=row['predicted_state']
        if row['eligible'] and row['carrying_window'] and state in ('empty','unknown'):
            windows[key].append(row);windows[key]=windows[key][-2:]
        else:windows[key].clear()
        pair=windows[key]
        if len(pair)==2 and any(r['predicted_state']=='empty' for r in pair):
            stopped.add(key)
            alarms.append(dict(seed=row['seed'],suite=row['suite'],task_id=row['task_id'],
                source_run=row['source_run'],close_step=row['close_step'],step=row['step'],
                label=row['label'],pair_steps=[r['step'] for r in pair],
                pair_states=[r['predicted_state'] for r in pair],pair_labels=[r['label'] for r in pair]))
    return dict(alarms=len(alarms),clear_empty=sum(a['label']==1 for a in alarms),
        clear_held=sum(a['label']==0 for a in alarms),unresolved=sum(a['label'] is None for a in alarms),
        records=alarms)


def calibrate(rows):
    p=np.array([r['probabilities'] for r in rows]);pred=p.argmax(1);score=p.max(1);choices=[]
    if any(not np.any(pred==c) for c in (0,1)):return None,[]
    # Reuse the original deployment procedure, on old seed79 validation only.
    for q0 in np.linspace(0,.20,21):
        for q1 in np.linspace(0,.20,21):
            cuts=[float(np.quantile(score[pred==c],q)) for c,q in enumerate((q0,q1))]
            choices.append(dict(confidence=cuts,quantiles=[float(q0),float(q1)],
                                **calibration_metrics(rows,cuts)))
    feasible=[r for r in choices if r['errors']==0 and r['all_rejection']<=.15
              and r['rejection']<=.15 and r['empty_recall']>=.8]
    chosen=min(feasible,key=lambda c:(abs(c['all_rejection']-.12),c['rejection'])) if feasible else None
    return chosen,choices


def runtime_inputs(base):
    for seed in (588157,731901):
        episodes=json.loads((base/f'seed{seed}/monitor/progress.json').read_text())['rows']
        for episode in episodes:
            source=Path(episode['run']);teacher=PhysicalTeacher();truth={}
            with open_saved(source/'rtc/trace.jsonl') as trace:
                for line in trace:
                    control=json.loads(line)
                    if control.get('event')=='control_step':
                        observed=teacher.observe(control)
                        truth[control['step']+1]=frame_label(control,observed,teacher)
            with open_saved(source/'rtc/q5_visual_monitor.json') as stored:
                samples=json.load(stored)
            if not samples:continue
            with np.load(source/'rtc/q5_visual_monitor_frames.npz',allow_pickle=False) as data:
                frames=data['frames']
            assert len(samples)==len(frames)
            by_step={s['step']:i for i,s in enumerate(samples)}
            for sample,image in zip(samples,frames):
                prior=frames[by_step[sample['temporal_previous_step']]]
                width=sample['gripper_width_m']
                previous_width=width-sample['gripper_features'][1]*.08
                row=dict(seed=seed,suite=episode['suite'],task_id=episode['task_id'],
                    source_run=str(source),step=sample['step'],close_step=sample['close_step'],
                    label=truth[sample['step']],eligible=sample['eligible'],
                    carrying_window=sample['carrying_window'],reference_alarm=sample['alarm'],
                    reference_probabilities=sample['probabilities'])
                yield row,prior,image,width,previous_width


def benchmark(monitors,inputs,thread_settings=(4,8)):
    # Uniformly select 16 saved pairs per suite; alternate model order to reduce drift.
    by_suite=defaultdict(list)
    for entry in inputs:by_suite[entry[0]['suite']].append(entry)
    selected=[]
    for entries in by_suite.values():
        selected.extend(entries[i] for i in np.linspace(0,len(entries)-1,16).astype(int))
    result={}
    action=[0.,0.,0.,0.,0.,0.,1.];opened=action[:-1]+[-1.]
    for threads in thread_settings:
        torch.set_num_threads(threads);timings={name:[] for name in monitors}
        for i,(_,previous,current,width,previous_width) in enumerate(selected[:8]+selected):
            for name in (list(monitors) if i%2==0 else list(monitors)[::-1]):
                monitor=monitors[name]
                before=[0.,0.,0.,0.,0.,0.,previous_width/2,-previous_width/2]
                after=[0.,0.,.03,0.,0.,0.,width/2,-width/2]
                monitor.on_control(opened,before,step=0);monitor.on_control(action,before,step=1)
                monitor.observe(previous,before,action,step=1)
                monitor.on_control(action,after,step=6)
                row=monitor.observe(current,after,action,step=6)
                if i>=8:timings[name].append(row)
        result[str(threads)]={name:{part:dict(median_ms=float(np.median([r[part]*1000 for r in rows])),
            p95_ms=float(np.percentile([r[part]*1000 for r in rows],95)))
            for part in ('preprocess_seconds','forward_seconds','detector_seconds')}
            for name,rows in timings.items()}
    return dict(cpu_threads=result,samples_per_model_per_thread_setting=len(selected),
                scope='CPU batch1, synchronous monitor preprocessing and classifier; camera and concurrent VLA excluded')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();root=args.root;plan=json.loads((root/'evaluation_plan.json').read_text())
    torch.set_num_threads(plan['cpu_threads'])
    original=GripOccupancyMonitor(plan['baseline_model'],confirmation_policy='empty_or_unknown')
    small_checkpoint=root/'training/model.pt';small=GripOccupancyMonitor(small_checkpoint,confirmation_policy='empty_or_unknown')
    calibration_file=root/'deployment_calibration.json'
    if calibration_file.exists():chosen=json.loads(calibration_file.read_text())['chosen']
    else:
        validation=score_saved_dataset(Path(plan['deployment_calibration']),small)
        chosen,candidates=calibrate(validation)
        save(calibration_file,dict(feasible=chosen is not None,chosen=chosen,candidates=candidates))
    if chosen is not None:
        if not (root/'small_deployment_model.pt').exists():
            checkpoint=torch.load(small_checkpoint,map_location='cpu',weights_only=True)
            checkpoint['confidence']=chosen['confidence']
            checkpoint['deployment_calibration']=dict(seed=79,chosen=chosen,weights_changed=False)
            torch.save(checkpoint,root/'small_deployment_model.pt')
        small=GripOccupancyMonitor(root/'small_deployment_model.pt',confirmation_policy='empty_or_unknown')
    monitors=dict(original=original,small=small)
    report=dict(status='evaluating',calibration_feasible=chosen is not None,sets={},
        limits='Saved-input comparisons cannot establish VLA task success or net energy savings. '
               'Alarm replay has no new recovery trajectory after a changed alarm.',models={})
    for name,monitor in monitors.items():
        report['models'][name]=dict(parameters=sum(p.numel() for p in monitor.model.parameters()),
            confidence=monitor.confidence,architecture=type(monitor.model).__name__)
        prediction_file=root/f'holdout_{name}.json'
        rows=(json.loads(prediction_file.read_text()) if prediction_file.exists() else
              classify(score_saved_dataset(root/'training',monitor,split='test'),monitor.confidence))
        report['sets'].setdefault('seed109-fixed-800',{})[name]=dict(overall=frame_metrics(rows),
            by_suite={s:frame_metrics([r for r in rows if r['suite']==s]) for s in sorted({r['suite'] for r in rows})})
        save(root/f'holdout_{name}.json',rows)
        print('HOLDOUT_RESULT='+json.dumps({name:report['sets']['seed109-fixed-800'][name]['overall']}),flush=True)
    base=Path(plan['deployment_calibration']).parent;scored={name:[] for name in monitors};bench_inputs=[]
    cached={name:root/f'runtime_{name}.json' for name in monitors}
    reuse={name:path.exists() for name,path in cached.items()}
    scored={name:json.loads(path.read_text()) if reuse[name] else [] for name,path in cached.items()}
    for i,(row,previous,current,width,old_width) in enumerate(runtime_inputs(base),1):
        bench_inputs.append((row,previous.copy(),current.copy(),width,old_width))
        if all(reuse.values()):continue
        for name,monitor in monitors.items():
            if reuse[name]:continue
            p=predict(monitor,previous,current,width,old_width)
            scored[name].append(dict(row,probabilities=p.tolist()))
        if i%200==0:print('RUNTIME_SCORED='+str(i),flush=True)
    for name,rows in scored.items():save(cached[name],rows)
    for name,rows in scored.items():
        rows=classify(rows,monitors[name].confidence);alarm=shadow_alarms(rows)
        reference={(r['source_run'],r['close_step']) for r in rows if r['reference_alarm'] and r['label']==1}
        predicted={(r['source_run'],r['close_step']) for r in alarm['records'] if r['label']==1}
        alarm['reference_true_alarm_cycles']=len(reference)
        alarm['reference_true_cycles_detected']=len(reference&predicted)
        report['sets'].setdefault('historical-runtime-80',{})[name]=dict(overall=frame_metrics(rows),alarms=alarm,
            episodes=len({r['source_run'] for r in rows}),
            by_suite={s:dict(frames=frame_metrics([r for r in rows if r['suite']==s]),
                            alarms=shadow_alarms([r for r in rows if r['suite']==s])) for s in sorted({r['suite'] for r in rows})})
        save(root/f'runtime_{name}.json',rows)
    report['baseline_replay_probability_max_error']=max(abs(p-q) for r in scored['original']
        for p,q in zip(r['probabilities'],r['reference_probabilities']))
    if report['baseline_replay_probability_max_error']>1e-4:
        raise RuntimeError('Baseline saved-input replay differs from recorded probabilities')
    benchmark_monitors=dict(monitors)
    if plan.get('reference_small_model'):
        benchmark_monitors['previous_small']=GripOccupancyMonitor(plan['reference_small_model'],
            confirmation_policy='empty_or_unknown')
    report['latency']=benchmark(benchmark_monitors,bench_inputs,
        thread_settings=plan.get('benchmark_cpu_threads',(4,8)))
    report['status']='completed';save(root/'comparison.json',report)
    print('COMPARISON_RESULT='+json.dumps(report),flush=True)


if __name__=='__main__':main()
