"""Thin adapter to FlashRT with recorded loading and tokenizer-cache patches."""

import importlib
import os


def vision_pool_factor(config):
    factor = config.get('m2_vision_pool_factor', 1)
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError('vision pooling factor must be 1, 2 or 4')
    if factor != 1 and (not config.get('m2_profile') or config.get('m2_view', 'full') != 'full'):
        raise ValueError('Token pooling is restricted to explicit dual-view M2 experiments')
    view=config.get('m2_pool_view','both')
    if view not in ('both','agent','wrist') or (view!='both' and
        (not config.get('m2_profile') or config.get('m2_view','full')!='full' or factor==1)):
        raise ValueError('Mixed pooling requires explicit dual-view M2 factor2/4')
    return factor


def bind_checkpoint_norm_stats(pipe, config):
    """Bind this checkpoint's explicit statistics instead of neighbour fallbacks."""
    if config.get('checkpoint_profile') != 'lerobot_h50_quantiles_v044':
        return None
    import math
    from perceptbudget.libero_input import load_libero_norm_stats
    stats=load_libero_norm_stats(config['norm_stats_path'])
    if stats.get('_profile') != config['checkpoint_profile']:
        raise ValueError('Configured statistics do not match the H50 checkpoint profile')
    for name,width in [('state',8),('actions',7)]:
        for key in ['q01','q99']:
            values=stats.get(name,{}).get(key)
            if (not isinstance(values,list) or len(values)!=width
                    or any(not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in values)):
                raise ValueError('Invalid configured checkpoint statistics: '+name+'.'+key)
        if any(hi<lo for lo,hi in zip(stats[name]['q01'],stats[name]['q99'])):
            raise ValueError('Reversed configured checkpoint quantiles: '+name)
    pipe.norm_stats=stats
    pipe._pb_norm_stats_source=dict(path=config['norm_stats_path'],profile=config['checkpoint_profile'],
        binding='explicit_checkpoint_statistics')
    return dict(pipe._pb_norm_stats_source)


def load_model(config):
    """Use the existing constructor's chunk_size; inference is unchanged."""
    pool_factor = vision_pool_factor(config)
    if config["precision"] != "bfloat16":
        raise ValueError("This M1 adapter implements only the requested BF16 baseline")
    if config.get('native_gemm_policy', 'autotune') not in ('autotune', 'heuristic-first'):
        raise ValueError('Unknown native GEMM policy')
    from perceptbudget.flashrt_import import select_flashrt

    select_flashrt(config["flashrt_root"], config["openpi_root"])
    # Fail before allocating checkpoint copies if the clean checkout isn't built.
    for name in ("flash_rt.flash_rt_kernels", "flash_rt.flash_rt_fa2"):
        importlib.import_module(name)
    # Process-local settings only: no change to the board or shared environment.
    os.environ["FVK_PI05_RTX_FORCE_BF16"] = "1"
    os.environ["FVK_RTX_FA2"] = "1"
    os.environ.pop("FVK_RTX_FA2_SITES", None)
    for key in ("FVK_PI05_RTX_FORCE_INT8", "FVK_PI05_RTX_INT8_ENCODER_ONLY",
                "FVK_PI05_RTX_INT8_VISION"):
        os.environ[key] = "0"
    from flash_rt.api import VLAModel
    from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

    if config.get('state_prompt_capacity') is not None:
        from perceptbudget.compact_state import frontend_type
        mixed=None
        if config.get('m2_pool_view','both')!='both':
            from perceptbudget.mixed_view_pool import pipeline_type
            from flash_rt.models.pi05.pipeline_rtx import Pi05Pipeline
            mixed=pipeline_type(Pi05Pipeline,config['m2_pool_view'])
        Pi05TorchFrontendRtx=frontend_type(Pi05TorchFrontendRtx,config['state_prompt_capacity'],pipeline_type=mixed)

    view = config.get('m2_view', 'full')
    if view not in ('full', 'agent', 'wrist') or (view != 'full' and not config.get('m2_profile')):
        raise ValueError('Single-view input is limited to explicit M2 experiments')
    pipe = Pi05TorchFrontendRtx(
        config["checkpoint_path"], num_views=2 if view == 'full' else 1, chunk_size=config["H"],
        num_steps=config["N"], use_fp8=False, hardware="rtx_sm87",
        vision_pool_factor=pool_factor, vision_num_layers=27, cache_frames=1,
        state_prompt_mode="fixed",
    )
    bind_checkpoint_norm_stats(pipe, config)
    from perceptbudget.gemm_policy import apply_policy
    apply_policy(pipe, config.get('native_gemm_policy', 'autotune'))
    if not pipe._force_bf16 or any((pipe._fp8_weights, pipe._int8_weights,
                                  pipe._use_int8_encoder, pipe._use_int8_vision)):
        raise RuntimeError("Requested full BF16 path did not take effect")
    if config.get('mapped_prompt_embedding',bool(config.get('m3_ordinary_fast_context'))):
        from perceptbudget.mapped_embedding import install_mapped_prompt_embeddings
        install_mapped_prompt_embeddings([pipe],config['model_path'],
            checkpoint_prefix=config.get('checkpoint_key_prefix',''))
    if config.get('checkpoint_profile')=='lerobot_h50_quantiles_v044':
        # Mixed F32/BF16 source conversion can leave freed host arenas resident.
        # Release only already-unused allocator pages, never weights or GPU data.
        import gc
        import ctypes
        gc.collect()
        trimmed=ctypes.CDLL(None).malloc_trim(0)
        print('h50_host_allocator_trim='+str(trimmed),flush=True)
    return VLAModel(pipe, "torch")


def validate_actions(actions, horizon):
    import numpy as np

    actions = np.asarray(actions)
    if actions.shape != (horizon, 7) or not np.isfinite(actions).all():
        raise RuntimeError("Invalid action output: shape=" + str(actions.shape))
    return actions.copy()
