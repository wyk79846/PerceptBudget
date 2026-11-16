#!/usr/bin/env python3
"""Recorded first-frame and GEMM isolation; one model, no rollouts or changes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class RecordGemm:
    def __init__(self,native):self.native,self.calls=native,[]
    def __getattr__(self,name):return getattr(self.native,name)
    def autotune_bf16_nn(self,*args,**kwargs):
        self.calls.append(tuple(args[:6]))
        return self.native.autotune_bf16_nn(*args,**kwargs)


def worker(run):
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',MALLOC_ARENA_MAX='2')
    import numpy as np
    from perceptbudget.experiment import _write_json_atomically as write
    from scripts import eval_q as base
    from perceptbudget.h50_checkpoint import image_input,normalize_state,decode_actions
    from perceptbudget.libero_input import load_libero_norm_stats
    from perceptbudget.context_preparation import prepare_context_only
    from perceptbudget.rtc_memory import release_unused_native_expert
    from perceptbudget.rtc_openpi import OriginalOpenPiRTCAdapter
    from perceptbudget.rtc_condition_cache import enable_condition_cache
    from perceptbudget.openpi_reference import sample_original_rtc,original_prefix
    plan=json.loads((run/'plan.json').read_text())
    cases=[]
    for item in plan['cases']:
        samples={}
        for label,path in item['runs'].items():
            p=Path(path);request=json.loads(next((p/'rtc').glob('q*_requests.json')).read_text())[0]
            with np.load(next((p/'rtc').glob('q*_frames.npz')),allow_pickle=False) as z:
                frame=z['frames'][list(z['frame_steps']).index(0)].copy()
            samples[label]=dict(request=request,frame=frame)
        cases.append(dict(task_id=item['task_id'],samples=samples))
    cfg=json.loads((Path(plan['cases'][0]['runs']['v4'])/'run.json').read_text())['config_snapshot']
    cfg.update(rtc_audit_inputs=False,rtc_audit_attention_same_input=False,rtc_audit_fused_norm=False,m4_validate_setup=False)
    result=dict(status='running',model_loads=0,scope='Fixed recorded first inputs only; image swap and active GEMM policy isolation, no closed-loop inference',cases=[])
    def save():write(run/'summary.json',result)
    save();adapter=None
    try:
        torch,_=base._check_cuda_and_native(cfg);torch.use_deterministic_algorithms(True)
        stats=load_libero_norm_stats(cfg['norm_stats_path'])
        def snapshot(sample):
            frame=sample['frame'];r=sample['request'];raw=np.asarray(r['observation_raw_state'],dtype=np.float32)
            return dict(images=[image_input(frame[:,:256]),image_input(frame[:,256:])],raw_state=raw,state=normalize_state(raw,stats))
        def prompt_for(task_id):return base._load_tasks([task_id],['libero_spatial'])[0]['instruction']
        model=base._load_and_check_model(cfg,torch);result['model_loads']=1
        from flash_rt.core.cuda_graph import CUDAGraph
        from flash_rt.subgraphs.pi05.context_action import _run_context
        recorder=RecordGemm(model._pipe.gemm);model._pipe.gemm=recorder
        initial=snapshot(cases[0]['samples']['v4']);prompt=prompt_for(cases[0]['task_id'])
        result['context_preparation']=prepare_context_only(model,initial,prompt,torch)
        release_unused_native_expert(model,torch)
        adapter=OriginalOpenPiRTCAdapter(model,torch,cfg);adapter.bootstrap(initial,prompt,{})
        result['conditioning']=enable_condition_cache(adapter.expert,graph_live=True)
        adapter.expert.enable_graph_constants()
        pl=model._pipe.pipeline;original_graph=pl._context_graph
        result['tuned_shapes']=[dict(index=i,M=c[3],N=c[4],K=c[5],used_by_context=i<11) for i,c in enumerate(recorder.calls)]
        # Only the first11 tuning calls belong to vision/language; the last7
        # are the unused native expert. No released decoder pointers are used.
        if len(recorder.calls)!=18:raise ValueError('Unexpected shape list; do not guess live vs unused algorithms')
        for call in recorder.calls[:11]:recorder.native.autotune_bf16_nn(*call,num_algos=1)
        stream=model._pipe._graph_torch_stream;handle=pl._graph_stream
        with torch.cuda.stream(stream):
            for _ in range(2):_run_context(pl,stream.cuda_stream)
            stream.synchronize()
            fixed_graph=CUDAGraph();fixed_graph.begin_capture(handle)
            _run_context(pl,stream.cuda_stream)
            fixed_graph.end_capture(handle);stream.synchronize()
        policies=dict(autotuned=original_graph,first_heuristic=fixed_graph)

        def distance(a,b):
            a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
            return dict(max_abs=float(np.max(np.abs(a-b))),mean_abs=float(np.mean(np.abs(a-b))),
                differing_elements=int(np.count_nonzero(a!=b)))
        for case in cases:
            samples=case['samples'];task_id=case['task_id'];prompt=prompt_for(task_id)
            noise=torch.tensor(samples['v4']['request']['rtc_solver_inputs']['noise'],device='cuda',dtype=torch.float32)
            if samples['v4']['request']['rtc_solver_inputs']!=samples['candidate']['request']['rtc_solver_inputs']:
                raise ValueError('Noise/solver differs; cannot attribute to pixels')
            if samples['v4']['request']['model_state']!=samples['candidate']['request']['model_state']:
                raise ValueError('State differs; cannot attribute to pixels')
            snaps={k:snapshot(v) for k,v in samples.items()}
            outputs={};row=dict(task_id=task_id,measurements={})
            for policy,graph in policies.items():
                pl._context_graph=graph;outputs[policy]={}
                for label in ('v4','candidate'):
                    generated=[];keys=[];values=[]
                    for repeat in range(3):
                        valid=adapter._prepare_context(snaps[label],prompt,{},guided=False)
                        adapter.expert.refresh_context(pl.attn.enc_K,pl.attn.enc_V,valid)
                        k,v=original_prefix(pl.attn.enc_K,pl.attn.enc_V,valid)
                        keys.append(k.detach().cpu().float().numpy());values.append(v.detach().cpu().float().numpy())
                        raw,_=sample_original_rtc(adapter.expert,noise,None,0,0,beta=adapter.beta,author_order=True)
                        generated.append(raw.detach().cpu().numpy().copy())
                    decoded=decode_actions(generated[0],model._pipe.norm_stats)
                    outputs[policy][label]=dict(raw=generated[0],decoded=decoded,keys=keys[0],values=values[0])
                    row['measurements'][policy+'_'+label]=dict(
                        repeat_raw=[distance(x,generated[0]) for x in generated[1:]],
                        repeat_keys=[distance(x,keys[0]) for x in keys[1:]],
                        repeat_values=[distance(x,values[0]) for x in values[1:]],
                        vs_historical_raw=distance(generated[0],samples[label]['request']['actions_raw']),
                        vs_historical_decoded=distance(decoded,samples[label]['request']['actions']))
                    del generated,keys,values
                a,b=outputs[policy]['v4'],outputs[policy]['candidate']
                row[policy+'_pixel_effect']={k:distance(a[k],b[k]) for k in ('raw','decoded','keys','values')}
            a,b=outputs['autotuned']['v4'],outputs['first_heuristic']['v4']
            row['active_algorithm_effect']={k:distance(a[k],b[k]) for k in ('raw','decoded','keys','values')}
            old_delta=np.asarray(samples['candidate']['request']['actions'])-np.asarray(samples['v4']['request']['actions'])
            current_delta=outputs['autotuned']['candidate']['decoded']-outputs['autotuned']['v4']['decoded']
            row['pixel_delta_vs_historical_delta']=distance(current_delta,old_delta)
            result['cases'].append(row);save();print('NUMERIC_CASE='+json.dumps(row),flush=True)
            del outputs
        pl._context_graph=original_graph
        result['status']='completed';save()
    except BaseException as exc:
        result.update(status='invalid',error=type(exc).__name__+': '+str(exc));save();raise
    finally:
        if adapter is not None:adapter.release_graph()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--worker',action='store_true')
    args=p.parse_args();run=args.run
    if args.worker:return worker(run)
    from scripts.profile_clock_screen import monitored_worker
    plan=json.loads((run/'plan.json').read_text())
    with (Path(plan['output_root'])/'.async_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (run/'worker.log').open('w') as log:
            code=monitored_worker(['/home/wyk/venvs/lutvla/bin/python','-u',__file__,'--run',str(run),'--worker'],log)
    if code:raise RuntimeError('Numerical isolation failed; inspect '+str(run/'worker.log'))
    print('NUMERIC_DONE='+str(run/'summary.json'),flush=True)


if __name__=='__main__':main()
