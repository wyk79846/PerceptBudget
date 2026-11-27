"""One-step original expert/VJP replay, retaining author source arithmetic.

Exact prefix shape only. No attention replacement, padding or precision change.
Unlike a five-step graph, the expert time is a live scalar tensor input.
"""
import copy
import math


def h50_state_prefix_lengths(initial_valid,prompt,tokenizer=None,*,num_views=2,pool_factor=1,pooled_view='both',state_dimensions=32):
    """8 varying state bins (-1..255), each 2..4 tokenizer tokens.

    In32-dimensional mode the other24 padded values stay fixed;8-dimensional
    mode omits them from Fast's text. Enumerate exact shapes for the selected
    representation before the timed episode.
    """
    if type(num_views) is not int or num_views not in (1,2):
        raise ValueError('H50 prefix coverage supports one or two views')
    if type(pool_factor) is not int or pool_factor not in (1,2,4):
        raise ValueError('invalid vision pooling factor')
    visual = 256*num_views//(pool_factor*pool_factor)
    if pooled_view not in ('both','agent','wrist'):
        raise ValueError('invalid pooled view')
    if pooled_view!='both':
        if num_views!=2 or pool_factor==1:
            raise ValueError('Mixed pooling requires two cameras and factor2/4')
        visual=256+256//pool_factor**2
    capacity = visual+(104 if state_dimensions==8 else 200)
    if type(initial_valid) is not int or not visual<=initial_valid<=capacity:
        raise ValueError('invalid H50 initial prefix for selected view count')
    if tokenizer is None:
        from flash_rt.utils.paligemma_tokenizer import load_paligemma_sentencepiece
        tokenizer=load_paligemma_sentencepiece()
    cleaned=str(prompt).strip().replace('_',' ').replace('\n',' ')
    def count(value):
        # normalize_state pads the last 24 entries with zero, whose bin is127.
        state=' '.join(map(str,[value]*8+[127]*(state_dimensions-8)))
        return min(capacity,visual+len(tokenizer.encode(f'Task: {cleaned}, State: {state};\nAction: ',add_bos=True)))
    low,high=count(0),count(255)
    if not low<=initial_valid<=high or not 1<=high-low+1<=17:
        raise ValueError('state tokenizer prefix bound does not match live context')
    return list(range(low,high+1))


def lengths_from_reference_profile(profile,*,task_id,suite,horizon):
    """Use historical lengths only for prewarming, never for action decisions."""
    import hashlib
    import json
    from pathlib import Path
    profile=Path(profile)
    record=json.loads(profile.read_text())
    entries=[r for r in record['records'] if r['task_id']==task_id]
    if len(entries)!=1:
        raise ValueError('reference profile must contain this task exactly once')
    run=Path(entries[0]['source_run'])
    config=json.loads((run/'run.json').read_text())['config_snapshot']
    expected=dict(H=horizon,N=5,state_enabled=True,state_prompt_capacity=80,
        controlled_delay_steps=5,rtc_suite=suite,rtc_author_order=True,
        experimental_original_varlen=False,original_cuda_graph=False)
    if any(config.get(k)!=v for k,v in expected.items()):
        raise ValueError('reference profile configuration mismatch')
    summary=json.loads((run/'summary.json').read_text())
    if summary.get('task_id')!=task_id or summary.get('suite')!=suite:
        raise ValueError('reference profile task/suite mismatch')
    requests=run/'rtc/q5_requests.json'
    lengths=sorted(set(r['rtc_guidance']['valid_prefix_length'] for r in json.loads(requests.read_text())))
    if not lengths or len(lengths)>8 or any(type(n) is not int or not 1<=n<=592 for n in lengths):
        raise ValueError('invalid reference prefix lengths')
    return lengths,dict(profile=str(profile.resolve()),source_run=str(run),
        requests_sha256=hashlib.sha256(requests.read_bytes()).hexdigest(),
        limitation='historical shape preparation only; unseen lengths fall back to slow reference')


class SourceStepGraph:
    def __init__(self,expert,noise,*,pool=None,stream=None,beta=5.,unguided_recovery=False):
        import torch
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError('beta must be finite and positive')
        self.beta_value=float(beta)
        if expert.context_capacity is not None or getattr(expert,'varlen_attention_enabled',False):
            raise ValueError('source step graph requires exact original attention context')
        if noise.shape!=(expert.horizon,32) or noise.dtype!=torch.float32:
            raise ValueError('source step graph requires FP32 Hx32 noise')
        if expert.suffix.training or any(p.requires_grad for p in expert.suffix.parameters()):
            raise ValueError('source step graph requires frozen eval expert')
        if getattr(expert,'_condition_cache',None) is not None and getattr(expert,'_packed_condition_cache',None) is None:
            raise ValueError('step graph gate must use original uncached conditioning')
        expert.enable_graph_constants()
        self.times=[x.detach().clone() for x in expert.times]
        self.expert=copy.copy(expert)
        self.condition_cache=getattr(expert,'_packed_condition_cache',None)
        self.expert._condition_upload_external=True
        if self.condition_cache is not None:
            self.condition_cache.select_step(0)
        self.expert.times=[self.times[0].clone(),*self.times[1:]]
        self.context=(expert.keys,expert.values,expert.prefix_mask)
        self.binding=tuple(x.data_ptr() for x in self.context)
        self.x=noise.detach().clone().requires_grad_(True)
        self.target=torch.zeros_like(noise)
        self.mask=torch.zeros(expert.horizon,1,device=noise.device)
        self.tau=torch.zeros((),device=noise.device)
        self.beta=torch.tensor(self.beta_value,device=noise.device)
        stream=stream if stream is not None else torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2): self._step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,pool=pool,stream=stream),torch.enable_grad():
            self.outputs=self._step()
        torch.cuda.synchronize()
        self.unguided_graph = self.unguided_output = None
        if unguided_recovery:
            def unguided_step():
                return self.x - self.expert.velocity(self.x, 0) / self.expert.num_steps

            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(2):
                    unguided_step()
            torch.cuda.synchronize()
            self.unguided_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.unguided_graph, pool=pool, stream=stream), torch.no_grad():
                self.unguided_output = unguided_step()
            torch.cuda.synchronize()

    def replay_unguided(self, noise):
        import torch
        if self.unguided_graph is None:
            raise RuntimeError('unguided recovery graph not prepared')
        if noise.shape != self.x.shape:
            raise ValueError('invalid source-step noise shape')
        if tuple(x.data_ptr() for x in (self.expert.keys, self.expert.values, self.expert.prefix_mask)) != self.binding:
            raise RuntimeError('source-step context replaced')
        with torch.no_grad():
            self.x.copy_(noise)
            for k, timestamp in enumerate(self.times):
                self.expert.times[0].copy_(timestamp)
                if self.condition_cache is not None:
                    self.condition_cache.select_step(k)
                self.unguided_graph.replay()
                self.x.copy_(self.unguided_output)
        return self.x.detach()

    def release(self):
        # Caller synchronizes before eviction; destroy native graph executables
        # before dropping the tensors whose addresses they capture.
        for name in ('unguided_graph','full_graph','graph'):
            graph=getattr(self,name,None)
            if graph is not None:
                graph.reset()
                setattr(self,name,None)
        self.outputs=None
        self.full_outputs=None
        self.unguided_output=None
        self.context=None
        self.expert=None
        self.condition_cache=None

    def capture_full(self,pool=None,stream=None):
        """Capture all num_steps denoising iterations into one graph.

        The per-step sequence is identical to replay(): same author arithmetic,
        same per-step time upload and conditioning select. Only the Python loop
        between step replays is removed; each step's kernels are unchanged.
        Returns the captured graph; self.replay still uses the step graph.
        """
        import torch
        if getattr(self,'full_graph',None) is not None:
            raise RuntimeError('full graph already captured; duplicate capture is forbidden')
        stream=stream if stream is not None else torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.tau.zero_()
                self._full_run(warm=True)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.tau.zero_()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,pool=pool,stream=stream),torch.enable_grad():
            self.full_outputs=self._full_run()
        torch.cuda.synchronize()
        self.full_graph=graph
        return graph

    def _full_run(self,warm=False):
        """All num_steps iterations; capture-safe (no host reads inside).

        tau advances on-device by 1/num_steps each iteration, matching the
        author's accumulated flow time exactly; times[k] and conditioning row
        k are uploaded from host before each step's kernels, same as replay().
        """
        import torch
        steps=self.expert.num_steps
        norms=[]
        with torch.enable_grad():
            x=self.x.detach().requires_grad_(True)
            for k in range(steps):
                self.expert.times[0].copy_(self.times[k])
                if self.condition_cache is not None:
                    self.condition_cache.select_step(k)
                velocity=-self.expert.velocity(x,0)
                clean=x+velocity*(1-self.tau)
                residual=((self.target-clean)*self.mask).detach()
                correction,=torch.autograd.grad(clean,x,grad_outputs=residual)
                inv_r2=(self.tau**2+(1-self.tau)**2)/((1-self.tau)**2)
                c=torch.nan_to_num((1-self.tau)/self.tau,posinf=self.beta_value)
                gain=torch.minimum(c*inv_r2,self.beta)
                updated=(x+(1/self.expert.num_steps)*(velocity+gain*correction)).detach()
                norms.append(correction.norm())
                if k+1<steps:
                    x=updated.requires_grad_(True)
                else:
                    x=updated
                self.tau.add_(1/self.expert.num_steps)
            if warm:
                return None
        return x.detach(),torch.stack(norms)

    def replay_full(self,noise,previous,delay,executed,*,trace=None):
        """Replay the whole-denoising graph; one launch for all steps."""
        import torch
        if getattr(self,'full_graph',None) is None:
            raise RuntimeError('full graph not captured')
        h=self.expert.horizon
        if not 0<=delay<=h-executed or previous.shape!=(h-executed,32):
            raise ValueError('invalid source-step RTC overlap')
        if tuple(x.data_ptr() for x in (self.expert.keys,self.expert.values,self.expert.prefix_mask))!=self.binding:
            raise RuntimeError('source-step context replaced')
        if noise.shape!=self.x.shape:
            raise ValueError('invalid source-step noise shape')
        i=torch.arange(h,device=noise.device,dtype=torch.float32)
        end=h-executed
        start=torch.minimum(torch.tensor(delay,device=noise.device),torch.tensor(end,device=noise.device))
        weights=((start-1-i)/(end-start+1)+1).clamp(0,1)
        weights=torch.where(i>=end,0,weights*torch.expm1(weights)/(math.e-1))[:,None]
        with torch.no_grad():
            self.x.copy_(noise)
            self.target.zero_();self.target[:len(previous)].copy_(previous)
            self.mask.copy_(weights);self.tau.zero_()
            self.full_graph.replay()
        if trace is not None:
            # Full-graph mode cannot emit per-step traces; caller must use the
            # step graph for per-step records. Refuse silently reduced records.
            raise ValueError('per-step trace requires the single-step graph')
        raw,norms=self.full_outputs
        return raw.clone(),norms.clone()

    def _step(self):
        import torch
        with torch.enable_grad():
            x=self.x.detach().requires_grad_(True)
            velocity=-self.expert.velocity(x,0)
            clean=x+velocity*(1-self.tau)
            residual=((self.target-clean)*self.mask).detach()
            correction,=torch.autograd.grad(clean,x,grad_outputs=residual)
            inv_r2=(self.tau**2+(1-self.tau)**2)/((1-self.tau)**2)
            c=torch.nan_to_num((1-self.tau)/self.tau,posinf=self.beta_value)
            gain=torch.minimum(c*inv_r2,self.beta)
            updated=(x+(1/self.expert.num_steps)*(velocity+gain*correction)).detach()
        return updated,-velocity.detach(),clean.detach(),residual,correction.detach()

    def replay(self,noise,previous,delay,executed,*,trace=None,clean_trace=None):
        import torch
        h=self.expert.horizon
        if not 0<=delay<=h-executed or previous.shape!=(h-executed,32):
            raise ValueError('invalid source-step RTC overlap')
        if tuple(x.data_ptr() for x in (self.expert.keys,self.expert.values,self.expert.prefix_mask))!=self.binding:
            raise RuntimeError('source-step context replaced')
        if noise.shape!=self.x.shape:
            raise ValueError('invalid source-step noise shape')
        i=torch.arange(h,device=noise.device,dtype=torch.float32)
        end=h-executed
        start=torch.minimum(torch.tensor(delay,device=noise.device),torch.tensor(end,device=noise.device))
        weights=((start-1-i)/(end-start+1)+1).clamp(0,1)
        weights=torch.where(i>=end,0,weights*torch.expm1(weights)/(math.e-1))[:,None]
        norms=[]
        with torch.no_grad():
            self.x.copy_(noise)
            self.target.zero_();self.target[:len(previous)].copy_(previous)
            self.mask.copy_(weights);self.tau.zero_()
            for k,t in enumerate(self.times):
                self.expert.times[0].copy_(t)
                if self.condition_cache is not None:
                    self.condition_cache.select_step(k)
                before=self.x.detach().clone() if trace is not None else None
                self.graph.replay()
                out,v,clean,error,g=self.outputs
                if clean_trace is not None:
                    clean_trace.append(clean[:,:7].clone())
                if trace is not None:
                    trace.append(dict(input=before,velocity=v.clone(),clean=clean.clone(),
                        error=error.clone(),vjp=g.clone(),output=out.clone()))
                norms.append(g.norm())
                self.x.copy_(out)
                self.tau.add_(1/self.expert.num_steps)
        return self.x.detach(),torch.stack(norms)


class SourceStepBank:
    """Sequential exact-length graphs sharing scratch pool; miss uses fallback.

    Only setup may build graphs. No runtime padding, recapture or LRU eviction.
    Returned buffers must be consumed before any other graph is replayed.
    """
    def __init__(self,expert,lengths,noise,*,progress=None,beta=5.,max_lengths=8,stream=None,resident=False,pool=None,verify=True,cache_limit=None,unguided_recovery=False):
        import time
        import torch
        from perceptbudget.openpi_reference import sample_original_rtc
        lengths=tuple(sorted(set(lengths)))
        if type(max_lengths) is not int or not 1<=max_lengths<=17:
            raise ValueError('invalid exact prefix bank size limit')
        if not lengths or len(lengths)>max_lengths or any(type(n) is not int or not 1<=n<=712 for n in lengths):
            raise ValueError('prepare between one and eight exact prefix lengths by default; explicit limit up to17')
        if cache_limit is not None and (not resident or type(cache_limit) is not int
                or not max_lengths<=cache_limit<=32):
            raise ValueError('Resident cache must cover the active family and stay within32 lengths')
        self.cache_limit=cache_limit
        self.active_lengths=set(lengths)
        self.fallback=expert
        self.verify=verify
        self.unguided_recovery=unguided_recovery
        self.entries={}
        self.audits=[]
        # Only one exact-length graph may execute at a time. Keep one maximum
        # KV allocation; each layer's selected prefix is still contiguous and
        # exact length (no attention padding or change to token positions).
        capacity=712 if resident else max(lengths)
        self.resident=resident
        shared_keys=torch.zeros(18,1,1,capacity,256,device=noise.device,dtype=expert.keys.dtype)
        shared_values=torch.zeros_like(shared_keys)
        shared_mask=torch.ones(1,capacity,device=noise.device,dtype=torch.bool)
        self.storage_record=dict(shared_kv=True,capacity=capacity,
            kv_mib=2*shared_keys.numel()*shared_keys.element_size()/2**20,
            separate_kv_mib=2*18*sum(lengths)*256*shared_keys.element_size()/2**20)
        pool=pool if pool is not None else torch.cuda.graph_pool_handle()
        # cuBLAS keeps workspaces keyed by CUDA stream beyond Python stream
        # lifetime. Resident adapters must reuse their capture stream across tasks.
        stream=stream if stream is not None else torch.cuda.Stream()
        self._shared=(shared_keys,shared_values,shared_mask)
        self._pool,self._stream=pool,stream
        self._prepare(lengths,noise,beta,progress)

    def prepare_resident(self,lengths,noise,*,beta,progress=None):
        """Between episodes only: retain a bounded cache of exact graphs."""
        import torch
        lengths=tuple(sorted(set(lengths)))
        if not self.resident or not lengths or len(lengths)>17 or any(type(n) is not int or not 1<=n<=712 for n in lengths):
            raise ValueError('Invalid resident graph bounds')
        if any(a['beta']!=float(beta) for a in self.audits):
            raise ValueError('Resident graph beta changed')
        torch.cuda.synchronize()
        limit=getattr(self,'cache_limit',None) or len(lengths)
        if limit<len(lengths):
            raise ValueError('Resident cache cannot evict a currently required length')
        missing=set(lengths)-self.entries.keys()
        evicted=[]
        for n in self.entries:
            if len(self.entries)+len(missing)-len(evicted)<=limit:
                break
            if n not in lengths:
                evicted.append(n)
        for n in evicted:
            _,graph=self.entries.pop(n)
            graph.release()
        if evicted:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        retained=set(self.entries)
        self.audits=[dict(a,reused=True) for a in self.audits if a['valid'] in retained]
        self._prepare([n for n in lengths if n not in retained],noise,beta,progress)
        self.active_lengths=set(lengths)
        # Dict insertion order is the setup-only recency list. All currently
        # required lengths are protected; inference never evicts or captures.
        for n in lengths:
            entry=self.entries.pop(n)
            self.entries[n]=entry

    def _prepare(self,lengths,noise,beta,progress):
        import time
        import torch
        from perceptbudget.openpi_reference import sample_original_rtc
        shared_keys,shared_values,shared_mask=self._shared
        expert=self.fallback
        pool,stream=self._pool,self._stream
        for valid in lengths:
            started=time.monotonic()
            bound=copy.copy(expert)
            bound.keys=shared_keys[...,:valid,:]
            bound.values=shared_values[...,:valid,:]
            bound.prefix_mask=shared_mask[:,:valid]
            bound.keys.zero_();bound.values.zero_()
            count=min(valid,expert.keys.shape[-2])
            bound.keys[...,:count,:].copy_(expert.keys[...,:count,:])
            bound.values[...,:count,:].copy_(expert.values[...,:count,:])
            if self.verify:
                reference,reference_norms=sample_original_rtc(bound,noise,noise[5:].clone(),5,5,beta=beta,author_order=True)
            graph=SourceStepGraph(bound,noise,pool=pool,stream=stream,beta=beta,
                unguided_recovery=self.unguided_recovery)
            raw_error=norm_error=passed=None
            if self.verify:
                got,norms=graph.replay(noise,noise[5:].clone(),5,5)
                raw_error=float((reference-got).abs().max())
                norm_error=float((norms-torch.tensor(reference_norms,device=noise.device)).abs().max())
                passed=math.isfinite(raw_error) and math.isfinite(norm_error) and max(raw_error,norm_error)<1e-4
            record=dict(valid=valid,beta=float(beta),raw_max_abs=raw_error,vjp_norm_max_abs=norm_error,
                passed=passed,prepared=True,validation_performed=self.verify,prepare_seconds=time.monotonic()-started,
                allocated_mib=torch.cuda.memory_allocated()/2**20,reserved_mib=torch.cuda.memory_reserved()/2**20)
            self.audits.append(record)
            if progress is not None: progress(record)
            if self.verify and not passed: raise RuntimeError('source-step bank parity failed')
            self.entries[valid]=(bound,graph)

    def release(self):
        import torch
        torch.cuda.synchronize()
        for _,graph in self.entries.values():
            graph.release()
        self.entries.clear()
        self._shared=None
        self._pool=None
        self.fallback=None

    def select(self,valid):
        if valid not in getattr(self,'active_lengths',self.entries):
            return self.fallback,None
        return self.entries.get(valid,(self.fallback,None))
