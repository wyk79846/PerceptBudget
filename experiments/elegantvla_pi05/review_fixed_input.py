"""One AGX load. Compare the native q10 and port on the same inputs before a rollout."""
import contextlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from evaluate import VENDOR, SOURCE, write
sys.path[:0] = [str(VENDOR / "ElegantVLA"), str(VENDOR / "policy-deps-py312")]
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
import numpy as np
from elegantvla.scheduling.types import ScheduleAction
from elegantvla.scheduling.rl_policy import RLSchedulePolicy
from perceptbudget import m5_evaluation as evaluation
from perceptbudget.rtc_openpi import OriginalOpenPiRTCAdapter as Adapter
from perceptbudget.openpi_reference import OriginalOpenPiExpert, sample_original_rtc
from perceptbudget.rtc_source_step_graph import SourceStepGraph
import port

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
native_context = Adapter._prepare_context
native_velocity = OriginalOpenPiExpert.velocity
native_graph_init = SourceStepGraph.__init__
prepare_bank = Adapter.prepare_step_bank
port.install(VENDOR / "ElegantVLA/checkpoints/gr00t/google_robot", 220)
port_context = Adapter._prepare_context
latest = {}


def grab(adapter, snapshot, prompt, request, **kw):
    latest.update(snapshot=snapshot, prompt=prompt)
    return port_context(adapter, snapshot, prompt, request, **kw)


class Done(Exception):
    pass


def inspect(adapter, lengths, **kwargs):
    snap = latest["snapshot"]
    prompt = latest["prompt"]
    alt = dict(snap, images=[np.ascontiguousarray(np.flip(v, axis=1)) for v in snap["images"]])
    valid = native_context(adapter, snap, prompt, {}, guided=True)
    prepare_bank(adapter, [valid], **kwargs)
    expert, port_graph = adapter.step_bank.select(valid)
    head = expert.suffix._elegant_head
    head.mode = 0
    pl = adapter.pipeline
    def refresh():
        expert.refresh_context(pl.attn.enc_K, pl.attn.enc_V, valid)
    def getkv():
        refresh()
        return [x.clone() for x in (expert.keys, expert.values)]
    def diff(a, b):
        return float((a.float() - b.float()).abs().max().item())
    def kdiff(a, b, layers=slice(None)):
        return [diff(x[layers], y[layers]) for x,y in zip(a,b)]
    def sel(snapshot, backbone, head_action, step):
        request = dict(observation_step=step)
        act = ScheduleAction.from_any((backbone, head_action))
        with patch.object(RLSchedulePolicy, "select_action", return_value=act):
            got = port_context(adapter,snapshot,prompt,request,guided=True)
        assert got == valid
        return request["elegant"]
    gen = torch.Generator(device="cuda").manual_seed(91)
    noise = torch.randn(50,32,device="cuda",generator=gen)
    previous = torch.randn(40,32,device="cuda",generator=gen)
    def replay(g):
        x, grads = g.replay(noise, previous, 5, 10)
        return x.clone(), grads.clone()
    ref_graph = SourceStepGraph.__new__(SourceStepGraph)
    with contextlib.ExitStack() as stack:
        for mod in (head.model.layers[0],head.model.norm):
            stack.enter_context(patch.dict(mod._forward_pre_hooks,{},clear=True))
        stack.enter_context(patch.object(OriginalOpenPiExpert,"velocity",native_velocity))
        native_graph_init(ref_graph,expert,noise,stream=adapter._step_bank_stream,beta=adapter.beta)
    native_context(adapter,snap,prompt,{},guided=True)
    k_native = getkv()
    baseline, g0 = replay(ref_graph)
    sel(snap,0,0,0)
    k_port = getkv()
    full, g1 = replay(port_graph)
    result={"full_KV_max_abs":kdiff(k_native,k_port), "full_RTC_action_max_abs":diff(baseline,full),
            "full_RTC_grad_norm_max_abs":diff(g0,g1),"expert":{}}
    # Two independently executed versions of the same transported residual rule.
    for mode in (0,1,2):
        head.mode = mode
        graph_actions,grad_norms = replay(port_graph)
        eager_actions,eager_norms = sample_original_rtc(expert,noise,previous,5,10,beta=adapter.beta,author_order=True)
        result["expert"][mode]={"graph_eager_max_abs":diff(graph_actions,eager_actions),
            "grad_norm_max_abs":diff(grad_norms,torch.tensor(eager_norms,device="cuda"))}
    native_context(adapter,alt,prompt,{},guided=True)
    b_native=getkv()
    sel(snap,0,0,10)
    k_a=getkv()
    light_info=sel(alt,3,1,20)
    k_b=getkv()
    image_free_info=sel(snap,1,0,30)
    k_free=getkv()
    result["light"]={"stage":light_info["stage"],"layer0_vs_native_B":kdiff(k_b,b_native,0),
        "middle_vs_previous_full_A":kdiff(k_b,k_a,slice(1,17)),
        "last_layer_change_from_A":kdiff(k_b,k_a,17),
        "native_input_changes_KV":kdiff(k_a,b_native)}
    result["no_image"]={"stage":image_free_info["stage"],"all_layers_vs_light":kdiff(k_free,k_b)}
    torch.cuda.synchronize()
    ref_graph.release()
    write(out/"parity.json",result)
    print("REVIEW="+json.dumps(result),flush=True)
    raise Done()


Adapter._prepare_context=grab
Adapter.prepare_step_bank=inspect
plan=json.loads((SOURCE/"sessions/libero_spatial-0/plan.json").read_text())
plan.update(initial_state_indices=[0],episodes_per_method=1)
write(out/"plan.json",plan)
block=out/"review"/"M4"/"block"
evaluation.prepare_environment_cache(plan["release_profile"]["environment_model_cache_source"],block,[("libero_spatial",0)])
write(block/"run.json",{"status":"fixed input review"})
try:
    evaluation.worker(out,"review",block,task_index=0)
except Done:
    pass
if not (out/"parity.json").exists():
    raise RuntimeError("review never reached checks")
