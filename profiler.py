import time
import json
import os
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np
from dataclasses import dataclass, asdict
from collections import defaultdict
from megatron.core import mpu
from mindspeed.core.context_parallel import model_parallel_utils as ms_mpu
from megatron.training.training import setup_model_and_optimizer
from mindspeed_mm.training import no_wd_decay_cond, scale_lr_cond
from megatron.core.enums import ModelType

@dataclass
class ModuleProfileInfo:
    """Per-module profiling data."""
    name: str
    module_path: str
    module_type: str
    forward_times: List[float] = None
    backward_times: List[float] = None
    seq_lengths: List[int] = None
    cp_degrees: List[int] = None
    forward_coeffs: Tuple[float, float, float] = None  # (a, b, c) for ax^2 + bx + c
    backward_coeffs: Tuple[float, float, float] = None
    
    def __post_init__(self):
        if self.forward_times is None:
            self.forward_times = []
        if self.backward_times is None:
            self.backward_times = []
        if self.seq_lengths is None:
            self.seq_lengths = []
        if self.cp_degrees is None:
            self.cp_degrees = []


@dataclass
class SchedulerCostProfile:
    compute_coeffs: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    comm_coeffs: Tuple[float, float] = (0.0, 0.0)
    attention_compute_coeffs: Tuple[float, float, float] = None
    attention_comm_coeffs: Tuple[float, float] = None
    bandwidth: float = 1.0
    divide_compute_by_cp: bool = True

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict) -> "SchedulerCostProfile":
        return cls(
            compute_coeffs=tuple(payload.get("compute_coeffs", (0.0, 0.0, 0.0))),
            comm_coeffs=tuple(payload.get("comm_coeffs", (0.0, 0.0))),
            attention_compute_coeffs=payload.get("attention_compute_coeffs"),
            attention_comm_coeffs=payload.get("attention_comm_coeffs"),
            bandwidth=float(payload.get("bandwidth", 1.0)),
            divide_compute_by_cp=bool(payload.get("divide_compute_by_cp", True)),
        )

MODEL_MODULE_INFO = {
    "InternVL": {
        "vision_embedding": {
            "module_paths": ["module.module.image_encoder.encoder.embeddings"],
            "module_type": "embedding",
            "layer_num": 1
        },
        "vision_transformer_layer": {
            "module_paths": [f"module.module.image_encoder.encoder.encoder.layers.{i}" for i in range(4)],
            "module_type": "transformer_layer",
            "layer_num": 1
        },
        "vl_mlp": {
            "module_paths": ["module.module.image_encoder.projector"],
            "module_type": "mlp",
            "layer_num": 1
        },
        "text_embedding": {
            "module_paths": ["module.module.text_decoder.embedding"],
            "module_type": "embedding",
            "layer_num": 1
        },
        "text_transformer_layer": {
            "module_paths": [f"module.module.text_decoder.decoder.layers.{i}" for i in range(12)],
            "module_type": "transformer_layer",
            "layer_num": 1
        },
        "text_output_layer": {
            "module_paths": ["module.module.text_decoder.output_layer"],
            "module_type": "output_layer",
            "layer_num": 1
        }
    }
}

class MLLMProfiler:
    
    def __init__(
        self, 
        model_name, 
        model, 
        args,
        cluster_size: int = 8, 
        img_context_token_id = 151667,
        device: str = "npu",
        profile_on_init: bool = False,
    ):
        """
        Initialize the profiler.
        
        Args:
            model_name: Model name key in MODEL_MODULE_INFO.
            device: Runtime device.
        """

        self.model_name = model_name
        self.profile_error: Optional[Exception] = None
        try:
            lr_mult = args.lr_mult
            model, optimizer, opt_param_scheduler = setup_model_and_optimizer(
                lambda pre_process=True, post_process=True, modules=None: model,
                ModelType.encoder_or_decoder,
                no_wd_decay_cond=no_wd_decay_cond,
                scale_lr_cond=scale_lr_cond,
                lr_mult=lr_mult,
            )
            self.model = model[0]
        except Exception as exc:
            self.model = model
            self.profile_error = exc
            self._warn_rank0(
                f"[FCP Profiler] setup failed; scheduler will use fallback cost estimator: {exc}"
            )

        self.cluster_size = cluster_size
        self.device=device
        
        if model_name not in MODEL_MODULE_INFO:
            raise ValueError(f"Model {model_name} is not defined in MODEL_MODULE_INFO.")
        # torch.set_default_dtype(torch.bfloat16)

        self.module_info = MODEL_MODULE_INFO[model_name]
        self.profile_data_tmp: Dict[str, ModuleProfileInfo] = {}
        self.profile_data: Dict[str, ModuleProfileInfo] = {}
        self.hooks = []
        self.is_profiled = False
        self.scheduler_cost_model: Optional[SchedulerCostProfile] = None
        self.img_context_token_id = img_context_token_id
        self._init_module_profile_info()
        if profile_on_init or os.environ.get("FCP_PROFILE_ON_INIT", "").lower() == "true":
            lengths = os.environ.get("FCP_PROFILE_SEQ_LENGTHS", "8192")
            seq_lengths = [int(x) for x in lengths.split(",") if x.strip()]
            self.profile_with_fallback(seq_lengths=seq_lengths)

    def _warn_rank0(self, msg: str):
        try:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(msg)
        except Exception:
            print(msg)

    def profile_with_fallback(self, seq_lengths: List[int] = None,
                              num_warmup: int = 2, num_repeat: int = 3,
                              save_path: Optional[str] = None) -> Optional[SchedulerCostProfile]:
        """Run profiling and coefficient fitting, falling back on any failure.

        On failure the profiler leaves ``scheduler_cost_model`` as ``None``.
        ``Scheduler.set_profiler`` treats that as "no profiled model" and keeps
        the mock estimator, which is the default behavior.
        """
        try:
            self._profile_impl(seq_lengths=seq_lengths, num_warmup=num_warmup, num_repeat=num_repeat)
            self.fit()
            if save_path is not None:
                self.save_scheduler_cost_model(save_path)
            return self.scheduler_cost_model
        except Exception as exc:
            self.profile_error = exc
            self.scheduler_cost_model = None
            self.is_profiled = False
            try:
                self._remove_hooks()
            except Exception:
                pass
            self._warn_rank0(
                f"[FCP Profiler] profiling failed; scheduler will use fallback cost estimator: {exc}"
            )
            return None

    def _init_module_profile_info(self):
        """Initialize per-module profiling records."""
        for module_type, info in self.module_info.items():
            for i, path in enumerate(info["module_paths"]):
                module_name = f"{module_type}_{i}" if len(info["module_paths"]) > 1 else module_type
                self.profile_data_tmp[module_name] = ModuleProfileInfo(
                    name=module_name,
                    module_path=path,
                    module_type=info["module_type"],
                )
                self.profile_data[module_name] = ModuleProfileInfo(
                    name=module_name,
                    module_path=path,
                    module_type=info["module_type"],
                )

    def _get_module_by_path(self, model: nn.Module, path: str) -> nn.Module:
        """Resolve a module from a dotted module path."""
        modules = path.split(".")
        current_module = model
        
        for module_name in modules:
            if hasattr(current_module, module_name):
                current_module = getattr(current_module, module_name)
            elif hasattr(current_module, "_modules") and module_name in current_module._modules:
                current_module = current_module._modules[module_name]
            else:
                try:
                    idx = int(module_name)
                    if isinstance(current_module, (nn.ModuleList, nn.Sequential)):
                        current_module = current_module[idx]
                    else:
                        raise AttributeError(f"Cannot access module by index: {module_name}")
                except ValueError:
                    raise AttributeError(f"Module {module_name} was not found in path {path}")
        
        return current_module

    def _register_hooks(self, model: nn.Module):
        """Register forward and backward hooks for selected modules."""
        
        def create_forward_hook(module_name: str):
            def forward_hook(module, input, output):
                if not hasattr(module, '_forward_start_time'):
                    return
                forward_time = time.time() - module._forward_start_time
                torch.npu.synchronize()
                self.profile_data_tmp[module_name].forward_times.append(forward_time)
            return forward_hook
        
        def create_backward_hook(module_name: str):
            def backward_hook(module, grad_input, grad_output):
                if not hasattr(module, '_backward_start_time'):
                    return
                torch.npu.synchronize()
                backward_time = time.time() - module._backward_start_time
                self.profile_data_tmp[module_name].backward_times.append(backward_time)
            return backward_hook
        
        def create_pre_forward_hook(module_name: str):
            def pre_forward_hook(module, input):
                module._forward_start_time = time.time()
            return pre_forward_hook
        
        def create_pre_backward_hook(module_name: str):
            def pre_backward_hook(module, grad_output):
                module._backward_start_time = time.time()
            return pre_backward_hook
        
        for module_name, info in self.profile_data_tmp.items():
            try:
                module = self._get_module_by_path(model, info.module_path)
                
                pre_forward_hook = module.register_forward_pre_hook(create_pre_forward_hook(module_name))
                forward_hook = module.register_forward_hook(create_forward_hook(module_name))
                
                pre_backward_hook = module.register_full_backward_pre_hook(create_pre_backward_hook(module_name))
                backward_hook = module.register_full_backward_hook(create_backward_hook(module_name))
                
                self.hooks.extend([pre_forward_hook, forward_hook, pre_backward_hook, backward_hook])
                
            except AttributeError as e:
                print(f"Warning: could not register hooks for module {info.module_path}: {e}")

    def _remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def _profile_impl(self, seq_lengths: List[int] = None,
                      num_warmup: int = 2, num_repeat: int = 3):
        """
        Profile model runtime.
        
        Args:
            model: Model to profile.
            seq_lengths: Sequence lengths to profile. Defaults to
                [64, 128, 256, 512, 1024].
            num_warmup: Number of warmup iterations.
            num_repeat: Number of repeats for each sequence length.
        """
        if seq_lengths is None:
            seq_lengths = [64, 128, 256, 512, 1024]
        
        # model = self.model.to(self.device)
        model = self.model
        model.train()
        

        self._register_hooks(model)
        print("Starting warmup...")
        for _ in range(num_warmup):
            inputs = self._create_inputs(seq_lengths[0])
            outputs = model(**inputs)
            loss = outputs['loss_dict']['loss']
            loss.backward()

        torch.distributed.barrier()
        
        for info in self.profile_data_tmp.values():
            info.forward_times.clear()
            info.backward_times.clear()
            info.seq_lengths.clear()
            info.cp_degrees.clear()
        
        if (torch.distributed.get_rank() == 0): print("Starting profiling...")
        
        for seq_len in seq_lengths:
            min_cp = max(1, (seq_len + 4095) // 4096)
            max_cp = max(min_cp, (seq_len + 2047) // 2048)
            for cp_size in range(min_cp, max_cp + 1):
                if (torch.distributed.get_rank() == 0): print(f"Profiling sequence length: {seq_len}, CP_SIZE: {cp_size}")
                local_group_ranks = [r for r in range(cp_size)]
                group = mpu.create_group(ranks=local_group_ranks, use_local_synchronization=False)
                if (torch.distributed.get_rank() < cp_size):
                    for info in self.profile_data_tmp.values():
                        info.forward_times.clear()
                        info.backward_times.clear()
                    mpu._CONTEXT_PARALLEL_GROUP = group
                    mpu._CONTEXT_PARALLEL_GLOBAL_RANKS = local_group_ranks
                    torch.distributed.barrier(group)
                    ms_mpu._CONTEXT_PARALLEL_RANKS_FOR_RING_INTER_WINDOW_KV = local_group_ranks
                    ms_mpu._CONTEXT_PARALLEL_RANKS_FOR_RING_INTER_WINDOW_DKV = local_group_ranks
                    for repeat in range(num_repeat):
                        print(f"Repeat Num {repeat}")
                        cp_size_2 = cp_size * 2
                        inputs = self._create_inputs(((seq_len + cp_size_2 - 1) // cp_size_2) * cp_size_2)

                        model.zero_grad()
                         
                        torch.npu.synchronize() if self.device == "npu" else None
                        start_time = time.time()
                        
                        outputs = model(**inputs)
                        loss = outputs['loss_dict']['loss']
                        
                        torch.npu.synchronize() if self.device == "npu" else None
                        forward_time = time.time() - start_time
                        print("Forward finished")
                        
                        torch.npu.synchronize() if self.device == "npu" else None
                        start_time = time.time()
                        
                        loss.backward()
                        
                        torch.npu.synchronize() if self.device == "npu" else None
                        backward_time = time.time() - start_time
                        
                    for name, info in self.profile_data.items():
                        info.forward_times.append(
                            sum(self.profile_data_tmp[name].forward_times) / len(self.profile_data_tmp[name].forward_times)
                        )
                        info.backward_times.append(
                            sum(self.profile_data_tmp[name].backward_times) / len(self.profile_data_tmp[name].backward_times)
                        )
                        info.seq_lengths.append(seq_len)
                        info.cp_degrees.append(cp_size)
                torch.distributed.barrier()
                torch.distributed.destroy_process_group(group)
        
        self._remove_hooks()
        
        self.is_profiled = True
        print("Profiling completed.")

    def profile(self, seq_lengths: List[int] = None,
                num_warmup: int = 2, num_repeat: int = 3,
                fallback_on_error: bool = True) -> bool:
        """Profile runtime samples, falling back instead of aborting by default."""
        try:
            self._profile_impl(seq_lengths=seq_lengths,
                               num_warmup=num_warmup,
                               num_repeat=num_repeat)
            return True
        except Exception as exc:
            if not fallback_on_error:
                raise
            self.profile_error = exc
            self.scheduler_cost_model = None
            self.is_profiled = False
            try:
                self._remove_hooks()
            except Exception:
                pass
            self._warn_rank0(
                f"[FCP Profiler] profiling failed; scheduler will use fallback cost estimator: {exc}"
            )
            return False

    def _create_inputs(self, seq_length: int, batch_size: int = 1, 
                      image_patch_size: Tuple[int, int] = (448, 448), vision_tokens_ratio: float = 0.8) -> Dict:
        """
        Create random input data.
        
        Args:
            seq_length: Sequence length.
            batch_size: Batch size.
            image_patch_size: Image tile size; set this according to the model.
            
        Returns:
            Input dictionary.
        """
        # Create image inputs.
        vision_tokens_per_patch = 256
        num_patches = (int(seq_length * vision_tokens_ratio) // vision_tokens_per_patch)
        channel = 3
        pixel_values = torch.randn((batch_size * num_patches, 3, *image_patch_size), device=self.device, dtype=torch.bfloat16)
        
        # Create text inputs.
        input_ids = torch.randint(0, 151650, (batch_size, seq_length), device=self.device)
        input_ids[:, -num_patches * vision_tokens_per_patch:] = self.img_context_token_id
        
        # Create attention masks.
        attention_mask = torch.ones(batch_size, seq_length, device=self.device, dtype=torch.bool)
        
        # Create labels for loss computation.
        labels = torch.randint(0, 151674, (batch_size, seq_length), device=self.device)
        
        # Create image flags.
        image_flags = torch.ones([batch_size * num_patches], dtype=torch.long, device=self.device)
        
        return {
            'pixel_values': pixel_values,
            'image_flags': image_flags,
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': attention_mask,
            'transfer': None
        }

    def fit(self):
        """
        Fit quadratic functions from collected profiling samples.
        """
        if not self.is_profiled:
            raise RuntimeError("Call profile first to collect samples.")
        
        print("Fitting quadratic functions...")
        
        for module_name, info in self.profile_data.items():
            if len(info.seq_lengths) > 0 and len(info.forward_times) > 0:
                info.forward_coeffs = self._fit_cp_aware_quadratic(
                    info.seq_lengths, 
                    info.cp_degrees,
                    info.forward_times
                )
                if len(info.backward_times) > 0:
                    info.backward_coeffs = self._fit_cp_aware_quadratic(
                        info.seq_lengths,
                        info.cp_degrees,
                        info.backward_times
                    )
                
                print(f"Module {module_name}:")
                print(f"  forward: {info.forward_coeffs}")
                print(f"  backward: {info.backward_coeffs}")
        self.scheduler_cost_model = self.build_scheduler_cost_model()
        print(f"Scheduler cost model: {self.scheduler_cost_model.to_dict()}")

    def build_scheduler_cost_model(self) -> SchedulerCostProfile:
        """Aggregate module fits into the Scheduler's Eq. (8)-(10) format."""
        quad = 0.0
        linear = 0.0
        constant = 0.0
        for info in self.profile_data.values():
            for coeffs in (info.forward_coeffs, info.backward_coeffs):
                if coeffs is None:
                    continue
                a_val, b_val, c_val = coeffs
                quad += float(a_val)
                linear += float(b_val)
                constant += float(c_val)
        return SchedulerCostProfile(
            compute_coeffs=(quad, linear, constant),
            comm_coeffs=(0.0, 0.0),
            attention_compute_coeffs=(quad, 0.0, 0.0),
            attention_comm_coeffs=(0.0, 0.0),
            bandwidth=1.0,
            divide_compute_by_cp=True,
        )

    def save_scheduler_cost_model(self, path: str):
        if self.scheduler_cost_model is None:
            self.scheduler_cost_model = self.build_scheduler_cost_model()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.scheduler_cost_model.to_dict(), f, indent=2)

    def load_scheduler_cost_model(self, path: str) -> SchedulerCostProfile:
        with open(path, "r", encoding="utf-8") as f:
            self.scheduler_cost_model = SchedulerCostProfile.from_dict(json.load(f))
        return self.scheduler_cost_model

    def _fit_quadratic(self, x: List[float], y: List[float]) -> Tuple[float, float, float]:
        """
        Fit data with a quadratic function: y = ax^2 + bx + c.
        
        Args:
            x: Input values.
            y: Output values.
            
        Returns:
            Quadratic coefficients (a, b, c).
        """
        if len(x) == 0:
            return (0.0, 0.0, 0.0)
        if len(x) == 1:
            return (0.0, 0.0, float(y[0]))
        if len(x) == 2:
            b_val, c_val = np.polyfit(x, y, 1)
            return (0.0, float(b_val), float(c_val))

        a_val, b_val, c_val = np.polyfit(x, y, 2)
        return (float(a_val), float(b_val), float(c_val))

    def _fit_cp_aware_quadratic(
        self,
        seq_lengths: List[float],
        cp_degrees: List[float],
        times: List[float],
    ) -> Tuple[float, float, float]:
        """Fit runtime as a * L^2 / CP + b * L / CP + c."""
        if not seq_lengths or not times:
            return (0.0, 0.0, 0.0)
        if not cp_degrees or len(cp_degrees) != len(seq_lengths):
            return self._fit_quadratic(seq_lengths, times)

        lengths = np.asarray(seq_lengths, dtype=np.float64)
        cps = np.maximum(np.asarray(cp_degrees, dtype=np.float64), 1.0)
        y = np.asarray(times, dtype=np.float64)
        n = min(len(lengths), len(cps), len(y))
        if n == 0:
            return (0.0, 0.0, 0.0)

        lengths = lengths[:n]
        cps = cps[:n]
        y = y[:n]
        design = np.stack([(lengths ** 2) / cps, lengths / cps, np.ones(n)], axis=1)
        coeffs, *_ = np.linalg.lstsq(design, y, rcond=None)
        a_val, b_val, c_val = coeffs
        return (float(a_val), float(b_val), float(c_val))
