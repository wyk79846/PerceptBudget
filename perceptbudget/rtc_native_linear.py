"""Reversible FFN linear-only experiment using FlashRT BF16 GEMMs.

The original expert, nonlinearities, attention, FP32 projections, time cache
and RTC solver remain intact. Weights are frozen; only input VJPs are needed.
"""


def install(expert, gemm):
    import torch

    class Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, transposed):
            out=torch.empty((x.shape[0],weight.shape[0]),device=x.device,dtype=x.dtype)
            gemm.bf16_nn(x.data_ptr(),transposed.data_ptr(),out.data_ptr(),
                x.shape[0],weight.shape[0],weight.shape[1],
                stream=torch.cuda.current_stream().cuda_stream)
            ctx.save_for_backward(weight)
            return out

        @staticmethod
        def backward(ctx, dy):
            weight,=ctx.saved_tensors
            return dy @ weight,None,None

    model=expert.suffix.paligemma_with_expert.gemma_expert.model
    originals=[];prepared=[];names=[]
    for name,module in model.named_modules():
        if not isinstance(module,torch.nn.Linear) or '.mlp.' not in '.'+name:
            continue
        if module.weight.dtype!=torch.bfloat16 or module.bias is not None or module.weight.requires_grad:
            raise ValueError('Native linear probe expects frozen, bias-free BF16 FFN weights')
        original=module.forward
        weight_t=module.weight.detach().T.contiguous()
        prepared.append(weight_t);originals.append((module,original));names.append(name)
        def forward(x,m=module,wt=weight_t):
            if x.dtype!=torch.bfloat16:
                raise ValueError('Native linear probe never changes input precision')
            shape=(*x.shape[:-1],m.out_features)
            return Linear.apply(x.reshape(-1,m.in_features).contiguous(),m.weight,wt).reshape(shape)
        module.forward=forward
    if len(names)!=54:
        for module,original in originals:module.forward=original
        raise ValueError('Expected three FFN projections in each of18 layers')

    def restore():
        for module,original in originals:module.forward=original

    return restore,dict(modules=names,transposed_weight_mib=sum(w.numel()*w.element_size() for w in prepared)/2**20,
        backend='FlashRT bf16_nn forward; Torch input-only matmul backward',
        precision='Original BF16 FFN inputs/weights/outputs; original FP32 projections unchanged')
