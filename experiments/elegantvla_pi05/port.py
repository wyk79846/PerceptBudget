"""AGX π0.5 binding for the public ElegantVLA scheduler."""
import pickle
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from elegantvla.scheduling.controller import SkipController
from elegantvla.scheduling.rl_policy import RLSchedulePolicy
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer


def load_scheduler(checkpoint):
    model = MaskablePPO.load(Path(checkpoint) / "ppo_schedule.zip", device="cpu",
                             custom_objects={"rollout_buffer_class": MaskableDictRolloutBuffer})
    with (Path(checkpoint) / "ppo_schedule_vecnormalize.pkl").open("rb") as source:
        normalizer = pickle.load(source)
    return RLSchedulePolicy(model=model), normalizer


def with_motion(make_snapshot):
    def snapshot(observation, norm_stats, state_enabled):
        result = make_snapshot(observation, norm_stats, state_enabled)
        pos = observation["robot0_eef_pos"]
        quat = observation["robot0_eef_quat"]
        fingers = observation["robot0_gripper_qpos"]
        # LIBERO Panda: each finger travels 0.04 m, in opposite directions.
        width_m = abs(float(fingers[0]) - float(fingers[1]))
        closedness = 1.0 - min(width_m / 0.08, 1.0)
        result["elegant_motion"] = {"state": dict(zip(
            ("x", "y", "z", "rx", "ry", "rz", "rw", "gripper"),
            (*pos, *quat, closedness), strict=True))}
        return result
    return snapshot


def invalidate_visual_cache(ctrl):
    """A different token layout invalidates visual reuse within the same episode."""
    ctrl._backbone_cache = None
    ctrl._backbone_middle_cache = None
    ctrl._anchor_matrix = None
    ctrl._consecutive_reuse_steps = 0
    ctrl._no_image_budget = 0


class Encoder:
    """First layer, middle-layer residual, last layer, on FlashRT's own buffers."""
    def __init__(self, pipeline, stream):
        self.pl = pipeline
        self.stream = stream
        shape = (pipeline.encoder_seq_len, 2048)
        address = pipeline.bufs["encoder_x"].ptr.value
        storage = torch._C._construct_storage_from_data_pointer(
            address, torch.device("cuda", torch.cuda.current_device()), shape[0] * shape[1] * 2)
        self.hidden = torch.empty(0, device="cuda", dtype=torch.bfloat16).set_(
            storage, 0, shape, (shape[1], 1))
        assert self.hidden.data_ptr() == address
        self.delta = torch.empty_like(self.hidden)
        self.first = torch.empty_like(self.hidden)
        self.graphs = {}

    def stage(self, name):
        if name not in self.graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                self._run(name)
            self.graphs[name] = graph
        self.graphs[name].replay()

    def _run(self, name):
        pl, stream = self.pl, self.stream.cuda_stream
        layer = pl._encoder_layer
        if name == "probe":
            pl._copy_lang_embeds_to_encoder_x(stream=stream)
            pl.vision_encoder(stream)
            def first_only(i, seq, fuse_b1, stream):
                if i == 0:
                    layer(i, seq, fuse_b1=fuse_b1, stream=stream)
            with patch.object(pl, "_encoder_layer", first_only):
                pl.transformer_encoder(stream)
            self.first.copy_(self.hidden)
        else:
            if name == "full":
                for i in range(1, 17):
                    layer(i, pl.encoder_seq_len, fuse_b1=False, stream=stream)
                torch.sub(self.hidden, self.first, out=self.delta)
            else:
                self.hidden.add_(self.delta)
            layer(17, pl.encoder_seq_len, fuse_b1=False, stream=stream)


class Head:
    def __init__(self, expert):
        self.mode = 0
        self.model = expert.suffix.paligemma_with_expert.gemma_expert.model
        self.delta = torch.empty((1, expert.horizon, 1024), device="cuda", dtype=torch.bfloat16)
        self.first = torch.empty_like(self.delta)
        def first(module, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            self.first.copy_(x.detach())
        def last(module, args, kwargs):
            x = args[0] if args else kwargs["x"]
            with torch.no_grad():
                torch.sub(x, self.first, out=self.delta)
        self.model.layers[0].register_forward_pre_hook(first, with_kwargs=True)
        self.model.norm.register_forward_pre_hook(last, with_kwargs=True)
        # Lite invokes the original final norm directly to leave the saved delta intact.

    def use_lite(self, k, n):
        return k > 0 and (self.mode == 2 or (self.mode == 1 and k < n - 1))

    def lite(self, expert, x, k):
        expert._rtc_condition_step = k
        packed = getattr(expert, "_packed_condition_cache", None)
        if packed is not None and not getattr(expert, "_condition_upload_external", False):
            packed.select_step(k)
        suffix = expert.suffix
        hidden, _, _, cond = suffix.embed_suffix(None, x[None], expert.times[k])
        hidden = hidden.to(self.delta.dtype) + self.delta
        hidden, _ = self.model.norm.forward(hidden, cond=cond)
        return suffix.action_out_proj(hidden[:, -expert.horizon:].float())[0]


class GraphChoice:
    def __init__(self, owner, head, lite_graph, lite_outputs):
        self.owner, self.head = owner, head
        self.full, self.lite = owner.graph, lite_graph
        self.full_outputs, self.lite_outputs = owner.outputs, lite_outputs
        self.k = 0

    def replay(self):
        lite = self.head.use_lite(self.k, self.owner.expert.num_steps)
        (self.lite if lite else self.full).replay()
        self.owner.outputs = self.lite_outputs if lite else self.full_outputs
        self.k = (self.k + 1) % self.owner.expert.num_steps

    def reset(self):
        self.full.reset()
        self.lite.reset()


def install(checkpoint, max_steps):
    from perceptbudget.openpi_reference import OriginalOpenPiExpert
    from perceptbudget.rtc_source_step_graph import SourceStepGraph
    from perceptbudget.rtc_openpi import OriginalOpenPiRTCAdapter
    from scripts import eval_q

    policy, norm = load_scheduler(checkpoint)
    base_velocity = OriginalOpenPiExpert.velocity
    original_graph_init = SourceStepGraph.__init__
    base_bootstrap = OriginalOpenPiRTCAdapter.bootstrap
    base_init = OriginalOpenPiRTCAdapter.__init__

    def init(adapter, *args, **kwargs):
        base_init(adapter, *args, **kwargs)
        adapter.expert.suffix._elegant_head = Head(adapter.expert)
        adapter.elegant_ctrl = SkipController()
        adapter.elegant_encoder = None

    def velocity(expert, x, step):
        head = getattr(expert.suffix, "_elegant_head", None)
        if head is not None and head.use_lite(step, expert.num_steps):
            return head.lite(expert, x, step)
        return base_velocity(expert, x, step)

    def graph_init(owner, expert, noise, **kwargs):
        original_graph_init(owner, expert, noise, **kwargs)
        head = getattr(expert.suffix, "_elegant_head", None)
        if head is None:
            return
        lite = torch.cuda.CUDAGraph()
        stream = kwargs.get("stream") or torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with patch.object(owner.expert, "velocity", lambda x, step: head.lite(owner.expert, x, step)):
            with torch.cuda.stream(stream), torch.enable_grad():
                owner._step()
            stream.synchronize()
            with torch.cuda.graph(lite, stream=stream), torch.enable_grad():
                outputs = owner._step()
        owner.graph = GraphChoice(owner, head, lite, outputs)

    def bootstrap(adapter, snapshot, prompt, request):
        adapter.elegant_ctrl.reset()
        adapter.elegant_layout = None
        adapter.elegant_similarity = 0.0
        adapter.expert.suffix._elegant_head.mode = 0
        return base_bootstrap(adapter, snapshot, prompt, request)

    def context(adapter, snapshot, prompt, request, *, guided):
        pipe, pl = adapter.pipe, adapter.pipeline
        if "elegant_motion" not in snapshot:
            raise ValueError("LIBERO pose missing in scheduler input")
        stream = pipe._graph_torch_stream
        ctrl, head = adapter.elegant_ctrl, adapter.expert.suffix._elegant_head
        with torch.cuda.stream(stream), torch.no_grad():
            adapter.model.set_prompt(prompt, state=snapshot.get("state"))
            valid = int(pl.attn.dec_devpos.item()) if pl._fixed_shape else int(pl.encoder_seq_len)
            images = snapshot["images"]
            layout = (id(pl), prompt, valid, tuple(tuple(v.shape) for v in images))
            changed = getattr(adapter, "elegant_layout", None) != layout
            if changed:
                invalidate_visual_cache(ctrl)
                adapter.elegant_similarity = 0.
            if adapter.elegant_encoder is None or adapter.elegant_encoder.pl is not pl:
                if pl.use_fp8:
                    raise ValueError("port expects the M4 BF16 encoder")
                adapter.elegant_encoder = Encoder(pl, stream)
            encoder = adapter.elegant_encoder
            probe = None
            def run_probe():
                pipe._fill_img_buf({"images": images})
                pipe._copy_tensor_to_pipeline_buf_stream(pipe._img_buf, pl.input_images_buf, stream.cuda_stream)
                encoder.stage("probe")
                return encoder.first[:valid]
            if ctrl._no_image_budget == 0:
                probe = run_probe()
            motion = snapshot["elegant_motion"]
            history_ready = len(ctrl._eef_position_history) >= ctrl.speed_smoothing_window
            features = ctrl.build_schedule_observation(motion, current_gate_feature=probe,
                                                         feature_similarity=adapter.elegant_similarity)
            adapter.elegant_similarity = features.feature_similarity
            obs = features.as_gym_observation()
            obs["step_progress"][:] = min(1., request.get("observation_step", 0) / max_steps)
            act = policy.select_action(norm.normalize_obs(obs), ctrl.build_backbone_action_mask())
            backbone = ctrl.resolve_backbone_action(act.backbone_action)
            reuse = bool(int(backbone))
            image_free = bool(reuse and ctrl._no_image_budget)
            if not image_free:
                if probe is None:
                    probe = run_probe()
                encoder.stage("light" if reuse else "full")
                ctrl._backbone_cache = True
                ctrl._backbone_middle_cache = True
            ctrl.record_motion(motion)
            ctrl.record_step(use_backbone_cache=reuse, image_free_skip=image_free,
                             gate_feature=probe, backbone_action=backbone)
            head.mode = 0 if changed else int(act.action_head_action)
            adapter.elegant_layout = layout
            request["elegant"] = dict(backbone=int(backbone), head=head.mode,
                stage="image_free" if image_free else ("light" if reuse else "full"),
                layout_reset=changed, valid=valid, similarity=features.feature_similarity,
                history_ready=history_ready, gripper_closedness=motion["state"]["gripper"])
        stream.synchronize()
        return valid

    eval_q._make_snapshot = with_motion(eval_q._make_snapshot)
    OriginalOpenPiRTCAdapter.__init__ = init
    OriginalOpenPiRTCAdapter.bootstrap = bootstrap
    OriginalOpenPiRTCAdapter._prepare_context = context
    OriginalOpenPiExpert.velocity = velocity
    SourceStepGraph.__init__ = graph_init
