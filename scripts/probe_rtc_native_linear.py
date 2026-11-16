#!/usr/bin/env python3
"""One resident model, fixed recorded inputs: original vs native FFN GEMMs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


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
    from perceptbudget.rtc_source_step_graph import SourceStepGraph
    from perceptbudget.rtc_native_linear import install
    plan=json.loads((run/'plan.json').read_text());source=Path(plan['source_run'])
    cfg=json.loads((source/'run.json').read_text())['config_snapshot']
    cfg.update(rtc_audit_inputs=False,rtc_audit_attention_same_input=False,
        rtc_audit_fused_norm=False,m4_validate_setup=False)
    result=dict(status='running',scope='Fixed input computation only; no simulation, quality claim or default change',
        model_loads=0,source_run=str(source),rows=[],clock_settings_changed=False)
    def save():write(run/'summary.json',result)
    save();adapter=None;native_graph=None;restore=None
    try:
        torch,_=base._check_cuda_and_native(cfg)
        torch.use_deterministic_algorithms(True)
        rs=json.loads(next((source/'rtc').glob('q*_requests.json')).read_text())
        index=next(i for i,r in enumerate(rs) if r.get('rtc_solver_inputs',{}).get('previous_raw') is not None
            and r.get('m3_fast_choice',{}).get('mode','Full')=='Full')
        req=rs[index];solver=req['rtc_solver_inputs']
        with np.load(next((source/'rtc').glob('q*_frames.npz')),allow_pickle=False) as z:
            frame=z['frames'][list(z['frame_steps']).index(req['observation_step'])].copy()
        stats=load_libero_norm_stats(cfg['norm_stats_path'])
        raw_state=np.asarray(req['observation_raw_state'],dtype=np.float32)
        snapshot=dict(images=[image_input(frame[:,:256]),image_input(frame[:,256:])],
            raw_state=raw_state,state=normalize_state(raw_state,stats))
        task=base._load_tasks([plan['task_id']],[plan['suite']])[0]
        prompt=task['instruction']
        model=base._load_and_check_model(cfg,torch);result['model_loads']=1
        result['context_preparation']=prepare_context_only(model,snapshot,prompt,torch)
        result['native_release']=release_unused_native_expert(model,torch)
        adapter=OriginalOpenPiRTCAdapter(model,torch,cfg)
        adapter.bootstrap(snapshot,prompt,{})
        valid=int(adapter.expert.prefix_mask.shape[1])
        adapter.prepare_step_bank([valid])
        expert,original_graph=adapter.step_bank.select(valid)
        noise=torch.tensor(solver['noise'],device='cuda',dtype=torch.float32)
        previous=torch.tensor(solver['previous_raw'],device='cuda',dtype=torch.float32)
        delay,executed=solver['delay'],solver['executed']
        result.update(request_index=index,observation_step=req['observation_step'],valid_prefix=valid,
            delay=delay,executed=executed,H=cfg['H'],N=cfg['N'])
        reference_trace=[]
        original_raw,original_norms=original_graph.replay(noise,previous,delay,executed,trace=reference_trace)
        original_raw=original_raw.clone();original_norms=original_norms.clone()
        restore,result['replacement']=install(expert,model._pipe.pipeline.gemm)
        # First use populates all descriptors before graph capture.
        native_graph=SourceStepGraph(expert,noise,pool=original_graph.graph.pool(),beta=adapter.beta)
        trace=[]
        got,norms=native_graph.replay(noise,previous,delay,executed,trace=trace)
        got=got.clone();norms=norms.clone()
        original_actions=decode_actions(original_raw.cpu().numpy(),model._pipe.norm_stats)
        native_actions=decode_actions(got.cpu().numpy(),model._pipe.norm_stats)
        result['differences']=dict(raw_max_abs=float((got-original_raw).abs().max()),
            decoded_max_abs=float(np.max(np.abs(original_actions-native_actions))),
            decoded_mean_abs=float(np.mean(np.abs(original_actions-native_actions))),
            vjp_norm_max_abs=float((norms-original_norms).abs().max()),
            steps=[{k:float((a[k]-b[k]).abs().max()) for k in ('velocity','vjp','output')}
                for a,b in zip(reference_trace,trace)])
        result['finite']=bool(torch.isfinite(got).all() and torch.isfinite(norms).all())
        save()
        graphs=dict(original=original_graph,native_ffn=native_graph)
        # ABBA keeps both CUDA graphs, KV, noise and target identical.
        for name in ('original','native_ffn','native_ffn','original')*3:
            graph=graphs[name]
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record();graph.replay(noise,previous,delay,executed);end.record();end.synchronize()
            t=time.monotonic()
            adapter._prepare_context(snapshot,prompt,{},guided=True)
            expert.refresh_context(model._pipe.pipeline.attn.enc_K,model._pipe.pipeline.attn.enc_V,valid)
            graph.replay(noise,previous,delay,executed)[0].cpu();torch.cuda.synchronize()
            row=dict(backend=name,expert_ms=start.elapsed_time(end),full_prepared_request_ms=1000*(time.monotonic()-t))
            row['gpu_hz']=int(Path('/sys/class/devfreq/17000000.gpu/cur_freq').read_text())
            result['rows'].append(row);save();print('LINEAR_SAMPLE='+json.dumps(row),flush=True)
        result['timing']={name:{key:statistics.median(r[key] for r in result['rows'] if r['backend']==name)
            for key in ('expert_ms','full_prepared_request_ms')} for name in graphs}
        result['expert_speedup_percent']=100*(1-result['timing']['native_ffn']['expert_ms']/result['timing']['original']['expert_ms'])
        result['full_speedup_percent']=100*(1-result['timing']['native_ffn']['full_prepared_request_ms']/result['timing']['original']['full_prepared_request_ms'])
        result['status']='completed';save()
        print('LINEAR_RESULT='+json.dumps(result),flush=True)
    except BaseException as exc:
        result.update(status='invalid',error=type(exc).__name__+': '+str(exc));save();raise
    finally:
        if restore is not None:restore()
        if native_graph is not None:native_graph.release()
        if adapter is not None:adapter.release_graph()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args();run=args.run
    if args.worker:return worker(run)
    from scripts.profile_clock_screen import monitored_worker
    from perceptbudget.experiment import _write_json_atomically as write
    plan=json.loads((run/'plan.json').read_text())
    with (Path(plan['output_root'])/'.async_gpu.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (run/'worker.log').open('w') as log:
            code=monitored_worker(['/home/wyk/venvs/lutvla/bin/python','-u',__file__,'--run',str(run),'--worker'],log)
    if code:raise RuntimeError('Native FFN probe failed; inspect '+str(run/'worker.log'))
    d=json.loads((run/'summary.json').read_text());a=d['timing']['original'];b=d['timing']['native_ffn']
    text=['# RTC局部替换：FlashRT FFN矩阵乘法','','同一模型、KV、噪声、旧动作；仅替换54个BF16 FFN矩阵乘法，不改RTC与其他算子。','',
        '|路径|专家中位ms|完整已准备输入请求中位ms|','|---|---:|---:|',
        f"|当前原版|{a['expert_ms']:.2f}|{a['full_prepared_request_ms']:.2f}|",
        f"|FlashRT FFN|{b['expert_ms']:.2f}|{b['full_prepared_request_ms']:.2f}|",'',
        '注意：不含真实取图、执行、调频；不代表闭环成功率。','',
        '动作与梯度差异：'+json.dumps(d['differences'],ensure_ascii=False),'',
        '实验独立、v4不变；完整结果见summary.json。']
    (run/'results.md').write_text('\n'.join(text)+'\n')
    print('REPORT='+str(run/'results.md'),flush=True)


if __name__=='__main__':main()
