"""Correctness-first RTC adapter: FlashRT context, original OpenPI suffix."""
import time


class OriginalOpenPiRTCAdapter:
    def __init__(self, model, torch, config):
        if config.get('rtc_fused_norm') and not config.get('rtc_exact_flash_attention'):
            raise ValueError('fused norm experiment requires exact FlashAttention')
        from perceptbudget.openpi_reference import OriginalOpenPiExpert
        self.model, self.torch, self.config = model, torch, config
        self.pipe, self.pipeline = model._pipe, model._pipe.pipeline
        self.horizon, self.num_steps = config['H'], config['N']
        import math
        self.beta=float(config.get('rtc_beta',5.))
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError('RTC beta must be finite and positive')
        if self.beta != 5. and config.get('original_cuda_graph'):
            raise ValueError('non-default beta requires source-step graph or eager solver')
        self.expert = OriginalOpenPiExpert(config, self.horizon, self.num_steps,
            context_capacity=592 if config.get('experimental_original_varlen') else None)
        self.latency_estimate_seconds = 0.
        self.graph = None
        self.capture_seconds = 0.
        self.graph_expert = None
        self.fallback_expert = None
        self.step_bank = None
        self._step_bank_stream = None
        if config.get('rtc_exact_flash_attention') and config.get('rtc_suffix_only_vjp'):
            raise ValueError('exact FlashAttention and suffix-only eager VJP are alternative backends, not stackable')
        self._attention_restore = None
        self._norm_restore = None
        self._safe_monitor = None
        if config.get('safe_failure_probe'):
            from perceptbudget.safe_runtime import SafeFailureMonitor
            self._safe_monitor = SafeFailureMonitor(self.expert, torch, config['safe_failure_probe'])

    def prepare_step_bank(self,lengths,*,progress=None,prepare_recovery=True):
        from perceptbudget.rtc_source_step_graph import SourceStepBank
        from perceptbudget.visual_monitor import stop_response
        torch=self.torch
        noise=torch.randn(self.horizon,32,device='cuda',dtype=torch.float32)
        import json
        started=time.monotonic()
        conditioning=None
        if self.config.get('source_packed_conditioning') and getattr(self.expert,'_condition_cache',None) is None:
            from perceptbudget.rtc_condition_cache import enable_condition_cache
            conditioning=enable_condition_cache(self.expert,graph_live=True)
        elif self.config.get('source_packed_conditioning'):
            if getattr(self.expert,'_packed_condition_cache',None) is None:
                raise ValueError('resident graph preparation requires graph-live conditioning cache')
            conditioning=dict(reused=True,scope='same frozen resident suffix and time schedule')
        def report(record):
            print('step_graph_prepared='+json.dumps(record),flush=True)
            if progress is not None:progress(record)
        if getattr(self, '_step_bank_stream', None) is None:
            self._step_bank_stream = torch.cuda.Stream()
        resident=bool(getattr(self,'_dual_bank_preparing',False)
            or self.config.get('m4_resident_prefix_graphs',False)
            or (self.config.get('m4_acceptance_group')=='m3' and self.config.get('experimental_setup_reuse',False)))
        bank=getattr(self,'_resident_step_bank',None) if resident else None
        unguided_recovery = (prepare_recovery and stop_response(self.config)
            and self.config.get('visual_monitor', {}).get('kind') == 'cnn_occupancy'
            and self.config.get('rtc_unguided_recovery_graph', True)
            and self._safe_monitor is None)
        if bank is not None and bank.unguided_recovery != unguided_recovery:
            bank.release()
            bank = None
        if bank is not None:
            bank.prepare_resident(lengths,noise,beta=self.beta,progress=report)
            self.step_bank=bank
        else:
            options=dict(resident=True) if resident else {}
            options['verify']=self.config.get('m4_validate_setup',True)
            if resident:
                options['cache_limit']=self.config.get('m4_prefix_cache_limit')
            if getattr(self,'_shared_step_bank_pool',None) is not None:
                options['pool']=self._shared_step_bank_pool
            self.step_bank=SourceStepBank(self.expert,lengths,noise,beta=self.beta,
                stream=self._step_bank_stream,
                max_lengths=17 if self.config.get('source_prefix_coverage_rule')=='h50_state8_tokenizer_bounds_v1' else 8,
                progress=report,unguided_recovery=unguided_recovery,**options)
            if resident:self._resident_step_bank=self.step_bank
        return dict(passed=True if self.config.get('m4_validate_setup',True) else None,
            prepared=True,validation_performed=self.config.get('m4_validate_setup',True),backend='source_order_step_graph',
            prepare_seconds=time.monotonic()-started,lengths=sorted(set(lengths)),
            cached_lengths=list(self.step_bank.entries),cache_limit=getattr(self.step_bank,'cache_limit',None),
            storage=getattr(self.step_bank,'storage_record',None),
            unguided_recovery=unguided_recovery,
            packed_conditioning=conditioning,
            audits=[a for a in self.step_bank.audits if a['valid'] in lengths],
            limitation='unprepared valid lengths use exact slow reference; no runtime capture')

    def prepare_graph(self, previous_raw):
        """Gate one exact prefix shape; never pad state tokens for capture."""
        if self.graph is not None:
            raise RuntimeError('graph already prepared; runtime recapture is forbidden')
        import numpy as np
        from perceptbudget.openpi_reference import sample_original_rtc
        from perceptbudget.openpi_graph import CapturedOriginalRtc
        torch = self.torch
        noise = torch.randn(self.horizon,32,device='cuda',dtype=torch.float32)
        previous = torch.as_tensor(np.asarray(previous_raw),device='cuda',dtype=torch.float32)
        executed = self.horizon-len(previous)
        delay = min(5,len(previous))
        reference, norms = sample_original_rtc(self.expert,noise,previous,delay,executed)
        started = time.monotonic()
        candidate = CapturedOriginalRtc(self.expert,noise)
        self.capture_seconds = time.monotonic()-started
        raw, _, corrections = candidate.replay(noise,previous,delay,executed)
        raw_error = float((raw-reference).abs().max())
        norm_error = float((corrections.norm(dim=(1,2))-torch.tensor(norms,device='cuda')).abs().max())
        import math
        if not math.isfinite(raw_error) or not math.isfinite(norm_error) or raw_error >= 1e-4 or norm_error >= 1e-4:
            raise RuntimeError('live original CUDA graph parity failed')
        self.graph = candidate
        self.graph_prefix_length = int(self.expert.prefix_mask.shape[1])
        self.graph_expert = self.expert
        return dict(raw_max_abs=raw_error,vjp_norm_max_abs=norm_error,passed=True,
                    prefix_length=self.graph_prefix_length,capture_seconds=self.capture_seconds,
                    parity_scope='same selected attention backend; not independent original attention parity',
                    limitation=('fixed-capacity dynamic valid length; experimental attention not original-parity'
                        if self.config.get('experimental_original_varlen') else
                        'other prefix lengths use original eager solver, never runtime recapture'))

    def _select_expert(self, valid):
        """Keep the captured KV buffers intact; share frozen weights only."""
        if self.graph is None:
            return False
        if valid == self.graph_prefix_length or getattr(self.graph_expert,'varlen_attention_enabled',False):
            self.expert = self.graph_expert
            return True
        if self.fallback_expert is None:
            import copy
            self.fallback_expert = copy.copy(self.graph_expert)
            self.fallback_expert.keys = self.fallback_expert.values = None
        self.expert = self.fallback_expert
        return False

    def estimate_delay_steps(self, period):
        import math
        return max(1, math.ceil(self.latency_estimate_seconds/period))

    def _prepare_context(self,snapshot,prompt,request,*,guided):
        torch,pipe,pl=self.torch,self.pipe,self.pipeline
        with torch.cuda.stream(pipe._graph_torch_stream):
            self.model.set_prompt(prompt, state=snapshot.get('state'))
            pipe._fill_img_buf({'images': snapshot['images']})
            pipe._copy_tensor_to_pipeline_buf_stream(pipe._img_buf, pl.input_images_buf,
                                                     pipe._graph_torch_stream.cuda_stream)
            pl._context_graph.replay(pl._graph_stream)
        pipe._graph_torch_stream.synchronize()
        return int(pl.attn.dec_devpos.item()) if pl._fixed_shape else int(pl.encoder_seq_len)

    def _predict(self, snapshot, prompt, previous_raw, delay, executed, request):
        import numpy as np
        from flash_rt.core.utils.actions import unnormalize_actions
        from perceptbudget.openpi_reference import sample_original_rtc
        torch, pipe, pl = self.torch, self.pipe, self.pipeline
        request['inference_started_monotonic'] = time.monotonic()
        valid = self._prepare_context(snapshot,prompt,request,guided=previous_raw is not None)
        if 'relayrt' in request:
            request['relayrt']['context_ready_monotonic'] = time.monotonic()
        step_graph=None
        if self.step_bank is not None:
            self.expert,step_graph=self.step_bank.select(valid)
            use_graph=False
        else:
            use_graph = self._select_expert(valid)
        self.expert.refresh_context(pl.attn.enc_K, pl.attn.enc_V, valid)
        if (self.config.get('rtc_exact_flash_attention') or self.config.get('rtc_suffix_only_vjp')) and self._attention_restore is None:
            from perceptbudget.rtc_exact_flash_probe import audit_attention_same_input
            backend='suffix_vjp' if self.config.get('rtc_suffix_only_vjp') else 'flash'
            if self.config.get('rtc_audit_attention_same_input'):
                self.attention_same_input_audit=audit_attention_same_input(self.expert,beta=self.beta,backend=backend)
            if backend=='suffix_vjp':
                from perceptbudget.rtc_suffix_vjp import enable_suffix_vjp
                self._attention_restore=enable_suffix_vjp(self.expert)
            else:
                from perceptbudget.rtc_exact_flash_probe import enable_exact_flash_probe
                self._attention_restore=enable_exact_flash_probe(self.expert)
        if self.config.get('rtc_fused_norm') and self._norm_restore is None:
            from perceptbudget.rtc_fused_norm import enable_fused_norm,audit_fused_norm_same_input
            if self.config.get('rtc_audit_fused_norm'):
                self.norm_same_input_audit=audit_fused_norm_same_input(self.expert,self.config['output_root'],beta=self.beta)
            self._norm_restore,self.norm_metadata=enable_fused_norm(self.expert,self.config['output_root'])
        if self.config.get('experimental_original_varlen') and not getattr(self.expert,'varlen_attention_enabled',False):
            from perceptbudget.openpi_varlen import enable_varlen_attention
            enable_varlen_attention(self.expert)
        if self.config.get('rtc_disable_guidance'):
            previous_raw=None
        noise = torch.randn(self.horizon, 32, device='cuda', dtype=torch.float32)
        previous = None if previous_raw is None else torch.as_tensor(np.asarray(previous_raw), device='cuda', dtype=torch.float32)
        clean_trace=[] if self.config.get('m3_dvac_enabled') and previous is not None else None
        if self._safe_monitor is not None:
            self._safe_monitor.begin_request()
        unguided_recovery = (previous is None and step_graph is not None
            and step_graph.unguided_graph is not None
            and request.get('rtc_guidance', {}).get('visual_stop_replan')
            and self.config.get('rtc_unguided_recovery_graph', True))
        if unguided_recovery:
            raw, norms = step_graph.replay_unguided(noise), []
        elif step_graph is not None and previous is not None:
            if clean_trace is None:
                raw,correction_norms=step_graph.replay(noise,previous,delay,executed)
            else:
                raw,correction_norms=step_graph.replay(noise,previous,delay,executed,clean_trace=clean_trace)
            norms=correction_norms.cpu().tolist()
        elif use_graph and previous is not None:
            raw, _, corrections = self.graph.replay(noise,previous,delay,executed)
            norms = corrections.norm(dim=(1,2)).cpu().tolist()
        else:
            raw, norms = sample_original_rtc(self.expert, noise, previous, delay, executed,beta=self.beta,
                author_order=self.config.get('rtc_author_order',False))
        if self.config.get('rtc_audit_inputs'):
            request['rtc_solver_inputs']=dict(noise=noise.detach().cpu().tolist(),
                previous_raw=None if previous is None else previous.detach().cpu().tolist(),
                delay=delay,executed=executed,
                solver='author_source_order' if self.config.get('rtc_author_order') else 'legacy')
        raw_actions = raw.cpu().numpy().copy()
        if self._safe_monitor is not None:
            request['safe_failure_probe'] = self._safe_monitor.observe(self.num_steps)
        if clean_trace:
            request['dvac']=self._dvac_tracker.observe(torch.stack(clean_trace).cpu().numpy())
        elif clean_trace is not None:
            request['dvac']=dict(available=False,reason='No intermediate estimates on fallback; original limits retained')
        if not np.isfinite(raw_actions).all() or not np.isfinite(norms).all():
            raise RuntimeError('nonfinite original OpenPI RTC output or VJP')
        request['actions_raw'] = raw_actions.tolist()
        request.setdefault('rtc_guidance', {}).update(dict(
            delay_estimate_steps=delay, executed_steps=executed, guidance_enabled=previous is not None,
            solver_backend=('original_source_step_graph_unguided' if unguided_recovery else
                'original_source_step_graph' if step_graph is not None and previous is not None else
                'original_openpi_cuda_graph' if use_graph and previous is not None else
                'original_openpi_eager_unguided' if previous is None else 'original_openpi_eager_vjp'),
            expert_backend='original_openpi_source',
            valid_prefix_length=valid, vjp_norms=norms, beta=self.beta,
            fused_norm=bool(self.config.get('rtc_fused_norm')),
            context_graph_rebuilt=False, context_prepare_seconds=0.,
            variable_length_fallback=(self.step_bank is not None and step_graph is None) or (self.graph is not None and not use_graph),
            attention_backend=('experimental_eager_suffix_vjp' if self.config.get('rtc_suffix_only_vjp') else
                'experimental_flash_exact' if self.config.get('rtc_exact_flash_attention') else
                'experimental_flash_varlen' if self.config.get('experimental_original_varlen') else 'original_eager'),
            state_in_prompt=snapshot.get('state') is not None))
        request['rtc_guidance']['author_source_order']=self.config.get('rtc_author_order',False)
        if self.config.get('checkpoint_profile')=='lerobot_h50_quantiles_v044':
            from perceptbudget.h50_checkpoint import decode_actions
            actions=decode_actions(raw_actions,pipe.norm_stats)
        else:
            actions = unnormalize_actions(raw_actions, pipe.norm_stats)[:, :7]
        request['inference_ended_monotonic'] = time.monotonic()
        self.latency_estimate_seconds = request['inference_ended_monotonic']-request['inference_started_monotonic']
        return actions

    def bootstrap(self, snapshot, prompt, request):
        if self._safe_monitor is not None:
            self._safe_monitor.reset()
        if self.config.get('m3_dvac_enabled'):
            from perceptbudget.dvac import DvacTracker
            self._dvac_tracker=DvacTracker()
        return self._predict(snapshot, prompt, None, 0, 0, request)

    def predict(self, snapshot, prompt, previous_raw, *, delay, executed, request):
        return self._predict(snapshot, prompt, previous_raw, delay, executed, request)

    def release_graph(self):
        import gc
        if self._safe_monitor is not None:
            self._safe_monitor.close()
            self._safe_monitor = None
        if self._norm_restore is not None:
            self._norm_restore()
            self._norm_restore=None
        if self._attention_restore is not None:
            self._attention_restore()
            self._attention_restore = None
        used_step_bank = self.step_bank is not None
        used_graph = self.graph is not None or used_step_bank
        self.graph = None
        self.step_bank = None
        self._resident_step_bank = None
        self.graph_expert = self.fallback_expert = None
        self.expert = None
        gc.collect()
        self.torch.cuda.empty_cache()
        return {'original_openpi_suffix_released': True, 'cuda_graph_used': used_graph,
                'source_step_bank_used': used_step_bank}
