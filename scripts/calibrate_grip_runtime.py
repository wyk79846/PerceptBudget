"""Calibrate the frozen monitor on old validation inputs sampled like deployment."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PROJECT))


def save(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


def select(root,plan):
    from perceptbudget.stable_segments import PhysicalTeacher
    from scripts.train_grip_occupancy import frame_label
    source=PROJECT.parent/'任务产出/perceptbudget/M4/20261111T090955Z-stable-segments-dataset'
    selected=[]
    for file in sorted((source/'episodes').glob('*/case.json')):
        case=json.loads(file.read_text())
        if case['seed']!=79:continue
        teacher=PhysicalTeacher();close=None;last_z=None;previous=None
        terminal=json.loads((Path(case['source_run'])/'summary.json').read_text())['episode']['steps']
        for line in (Path(case['source_run'])/'rtc/trace.jsonl').open():
            row=json.loads(line)
            if row.get('event')!='control_step':continue
            truth=teacher.observe(row);at=row['step']+1;snapshot=row['after'];state=snapshot['raw_state'];g=row['action'][6]
            if g<=-.2:close=None;previous=None
            elif g>=.2 and close is None:close=dict(step=at,z=state[2] if last_z is None else last_z,carrying=False)
            if close is not None and g>=.2 and state[2]-close['z']>=.02:close['carrying']=True
            last_z=state[2]
            if g<.2 or at==terminal or (previous is not None and at-previous['step']<5):continue
            label=frame_label(row,truth,teacher);prior=previous['snapshot'] if previous else snapshot
            item=dict(case_id=int(file.parent.name),seed=79,suite=case['suite'],task_id=case['task_id'],
                source_run=case['source_run'],split='validation',step=at,label=-1 if label is None else label,
                label_name='unresolved' if label is None else ('held','empty')[label],close_step=close['step'],
                carrying_window=close['carrying'],width_m=abs(state[6]-state[7]),
                previous_step=previous['step'] if previous else at,
                previous_width_m=abs(prior['raw_state'][6]-prior['raw_state'][7]),
                physics=snapshot['sim_state'],poses={k:v for k,v in snapshot['observations'].items() if k.endswith(('_pos','_quat'))},
                previous_physics=prior['sim_state'],previous_poses={k:v for k,v in prior['observations'].items() if k.endswith(('_pos','_quat'))})
            selected.append(item);previous=dict(step=at,snapshot=snapshot)
    save(root/'selection.json',selected)
    capture=dict(plan,train_seeds=[],validation_seeds=[79],test_seeds=[],selection_file=str(root/'selection.json'),
        architecture='TemporalGripCNN',input_size=160)
    save(root/'plan.json',capture)
    return selected


def metrics(rows,cuts):
    bad=defaultdict(int);stopped=set();used=[]
    for r in rows:
        key=r['case_id'],r['close_step']
        if key in stopped:continue
        p=r['probabilities'];pred=int(p[1]>p[0]);accepted=p[pred]>=cuts[pred]
        used.append((r,accepted,pred))
        bad[key]=bad[key]+1 if accepted and pred==1 and r['carrying_window'] else 0
        if bad[key]>=2:stopped.add(key)
    known=[v for v in used if v[0]['label']>=0];empty=[v for v in known if v[0]['label']==1]
    return dict(samples=len(used),labeled=len(known),
        errors=sum(ok and pred!=r['label'] for r,ok,pred in known),
        all_rejection=sum(not ok for _,ok,_ in used)/len(used) if used else 1.,
        rejection=sum(not ok for _,ok,_ in known)/len(known) if known else 1.,
        empty_recall=sum(ok and pred==1 for _,ok,pred in empty)/len(empty) if empty else 0.)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--wait-unit');args=parser.parse_args();root=args.run_dir.resolve();root.mkdir(parents=True,exist_ok=True)
    if args.wait_unit:
        print('RUNTIME_CALIBRATION_WAIT='+args.wait_unit,flush=True)
        while subprocess.run(['systemctl','--user','is-active','--quiet',args.wait_unit]).returncode==0:time.sleep(5)
    print('RUNTIME_CALIBRATION_STAGE=rendering_old_validation',flush=True)
    plan=json.loads((root/'plan.json').read_text());select(root,plan)
    subprocess.run([sys.executable,'-u',str(PROJECT/'scripts/collect_grip_occupancy.py'),'--output',str(root)],cwd=PROJECT,check=True)
    import numpy as np
    import torch
    from perceptbudget.grip_occupancy import GripOccupancyMonitor
    print('RUNTIME_CALIBRATION_STAGE=scoring_old_validation_cpu',flush=True)
    torch.set_num_threads(4);monitor=GripOccupancyMonitor(plan['source_model'])
    items=json.loads((root/'manifest.json').read_text())['items'];rows=[]
    with np.load(root/'dataset.npz',allow_pickle=False) as stored:
        current=stored['images'];previous=stored['previous_images']
    with torch.inference_mode():
        for i,r in enumerate(items):
            rgb=np.concatenate((previous[i],current[i]),axis=-1)
            image=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0)/255.
            state=torch.tensor([[r['width_m']/.08,(r['width_m']-r['previous_width_m'])/.08]],dtype=torch.float32)
            probs=(monitor.model(image,state)/monitor.temperature).softmax(1)[0].tolist()
            rows.append(dict(r,probabilities=probs))
            if (i+1)%100==0:print('RUNTIME_CALIBRATION_SCORED='+str(i+1),flush=True)
    save(root/'scored_samples.json',rows)
    p=np.asarray([r['probabilities'] for r in rows]);pred=p.argmax(1);score=p.max(1)
    choices=[]
    for q0 in np.linspace(0,.20,21):
        for q1 in np.linspace(0,.20,21):
            cuts=[float(np.quantile(score[pred==c],q)) for c,q in enumerate((q0,q1))]
            m=metrics(rows,cuts)
            choices.append(dict(confidence=cuts,quantiles=[float(q0),float(q1)],**m))
    feasible=[c for c in choices if c['errors']==0 and c['all_rejection']<=.15 and c['rejection']<=.15 and c['empty_recall']>=.8]
    if not feasible:
        save(root/'calibration.json',dict(status='no_feasible_candidate',candidates=choices));raise RuntimeError('Old validation has no qualifying deployment calibration')
    chosen=min(feasible,key=lambda c:(abs(c['all_rejection']-.12),c['rejection']))
    saved=torch.load(plan['source_model'],map_location='cpu',weights_only=True);saved['confidence']=chosen['confidence']
    saved['deployment_calibration']=dict(seed=79,sampling='first closed image then5-step, no future-state inputs',chosen=chosen)
    torch.save(saved,root/'model.pt')
    source=json.loads((Path(plan['source_model']).parent/'summary.json').read_text())
    summary={k:source[k] for k in ('parameters','architecture','input_size','state_features','temperature','pool_grid','latency')}
    summary.update(status='completed',confidence_threshold=chosen['confidence'],calibration_risk_passed=True,
        source_model=plan['source_model'],weights_changed=False,calibration=chosen)
    save(root/'summary.json',summary);save(root/'calibration.json',dict(status='completed',chosen=chosen,candidates=choices))
    print('RUNTIME_CALIBRATION_RESULT='+json.dumps(chosen),flush=True)
    acceptance=root.parent
    subprocess.run([sys.executable,'-u',str(PROJECT/'scripts/run_grip_acceptance.py'),'--run-dir',str(acceptance)],cwd=PROJECT,check=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
