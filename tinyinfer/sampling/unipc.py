"""UniPC multistep scheduler for Wan2.2 flow-matching (``use_flow_sigmas``).

Numerically matches ``diffusers.UniPCMultistepScheduler`` configured with
``prediction_type="flow_prediction"``, ``predict_x0=True``, ``solver_order=2``,
``solver_type="bh2"``, ``use_flow_sigmas=True`` and ``lower_order_final=True``
(the Wan2.2-TI2V-5B scheduler config).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class UniPCConfig:
    num_train_timesteps: int = 1000
    flow_shift: float = 5.0
    solver_order: int = 2
    solver_type: str = "bh2"
    predict_x0: bool = True
    prediction_type: str = "flow_prediction"
    use_flow_sigmas: bool = True
    final_sigmas_type: str = "zero"
    lower_order_final: bool = True
    timestep_spacing: str = "linspace"
    steps_offset: int = 0
    thresholding: bool = False
    disable_corrector: tuple[int, ...] = ()
    use_dynamic_shifting: bool = False

    @classmethod
    def from_dict(cls, raw: dict) -> UniPCConfig:
        if isinstance(raw.get("scheduler_config"), dict):
            raw = raw["scheduler_config"]
        disable_corrector = raw.get("disable_corrector", ()) or ()
        cfg = cls(
            num_train_timesteps=int(raw.get("num_train_timesteps", 1000)),
            flow_shift=float(raw.get("flow_shift", 5.0)),
            solver_order=int(raw.get("solver_order", 2)),
            solver_type=str(raw.get("solver_type", "bh2")),
            predict_x0=bool(raw.get("predict_x0", True)),
            prediction_type=str(raw.get("prediction_type", "flow_prediction")),
            use_flow_sigmas=bool(raw.get("use_flow_sigmas", True)),
            final_sigmas_type=str(raw.get("final_sigmas_type", "zero")),
            lower_order_final=bool(raw.get("lower_order_final", True)),
            timestep_spacing=str(raw.get("timestep_spacing", "linspace")),
            steps_offset=int(raw.get("steps_offset", 0)),
            thresholding=bool(raw.get("thresholding", False)),
            disable_corrector=tuple(int(v) for v in disable_corrector),
            use_dynamic_shifting=bool(raw.get("use_dynamic_shifting", False)),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if not self.use_flow_sigmas:
            raise ValueError("only use_flow_sigmas=True is supported")
        if self.prediction_type != "flow_prediction":
            raise ValueError(f"unsupported prediction_type: {self.prediction_type!r}")
        if not self.predict_x0:
            raise ValueError("only predict_x0=True is supported")
        if self.solver_type not in ("bh1", "bh2"):
            raise ValueError(f"unsupported solver_type: {self.solver_type!r}")
        if self.solver_order < 1 or self.solver_order > 4:
            raise ValueError(f"unsupported solver_order: {self.solver_order}")
        if self.final_sigmas_type not in ("zero", "sigma_min"):
            raise ValueError(f"unsupported final_sigmas_type: {self.final_sigmas_type!r}")
        if self.thresholding:
            raise ValueError("thresholding=True is not supported")
        if self.use_dynamic_shifting:
            raise ValueError("use_dynamic_shifting=True is not supported")
        if self.timestep_spacing != "linspace":
            raise ValueError(f"unsupported timestep_spacing: {self.timestep_spacing!r}")
        if self.steps_offset != 0:
            raise ValueError("steps_offset != 0 is not supported")


class UniPCMultistepScheduler:
    """Minimal UniPC scheduler for Wan2.2 flow matching."""

    def __init__(self, config: UniPCConfig | None = None) -> None:
        self.config = config or UniPCConfig()
        self.config.validate()
        self.order = 1
        self.num_inference_steps: int | None = None
        self.sigmas: torch.Tensor | None = None
        self.timesteps: torch.Tensor | None = None
        self.model_outputs: list[torch.Tensor | None] = []
        self.timestep_list: list = []
        self.lower_order_nums = 0
        self.last_sample: torch.Tensor | None = None
        self.this_order = 1
        self._step_index: int | None = None

    @property
    def step_index(self) -> int | None:
        return self._step_index

    def set_timesteps(self, num_inference_steps: int, device: torch.device | str | None = None) -> None:
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be >= 1")
        cfg = self.config
        sigmas = np.linspace(1, 1 / cfg.num_train_timesteps, num_inference_steps + 1)[:-1]
        sigmas = cfg.flow_shift * sigmas / (1 + (cfg.flow_shift - 1) * sigmas)
        eps = 1e-6
        if np.fabs(sigmas[0] - 1) < eps:
            sigmas[0] -= eps
        timesteps = (sigmas * cfg.num_train_timesteps).copy()
        sigma_last = sigmas[-1] if cfg.final_sigmas_type == "sigma_min" else 0
        sigmas = np.concatenate([sigmas, [sigma_last]]).astype(np.float32)
        self.sigmas = torch.from_numpy(sigmas).to("cpu")
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
        self.num_inference_steps = len(timesteps)
        self.model_outputs = [None] * cfg.solver_order
        self.timestep_list = [None] * cfg.solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        self.this_order = 1
        self._step_index = 0

    def _sigma_to_alpha_sigma_t(self, sigma: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return 1 - sigma, sigma

    def convert_model_output(self, model_output: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        sigma = self.sigmas[self._step_index]
        sigma_t = self.sigmas[self._step_index]
        x0_pred = sample - sigma_t * model_output
        return x0_pred

    def multistep_uni_p_bh_update(self, sample: torch.Tensor, order: int) -> torch.Tensor:
        model_output_list = self.model_outputs
        m0 = model_output_list[-1]
        x = sample
        device = sample.device
        sigma_t, sigma_s0 = self.sigmas[self._step_index + 1].to(device), self.sigmas[self._step_index].to(device)
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)
        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks = []
        D1s = []
        for i in range(1, order):
            si = self._step_index - i
            mi = model_output_list[-(i + 1)]
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si].to(device))
            lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            D1s.append((mi - m0) / rk)
        rks.append(torch.ones((), device=device))
        rks = torch.stack(rks)

        R = []
        b = []
        hh = -h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        B_h = torch.expm1(hh) if self.config.solver_type == "bh2" else hh
        for i in range(1, order + 1):
            R.append(torch.pow(rks, i - 1))
            b.append(h_phi_k * factorial_i / B_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        R = torch.stack(R)
        b = torch.stack(b) if len(b) > 0 else torch.tensor(b, device=device)

        if len(D1s) > 0:
            D1s = torch.stack(D1s, dim=1)
            if order == 2:
                rhos_p = torch.ones(1, dtype=x.dtype, device=device) * 0.5
            else:
                rhos_p = torch.linalg.solve(R[:-1, :-1], b[:-1]).to(device).to(x.dtype)
        else:
            D1s = None

        x_t_ = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0
        if D1s is not None:
            pred_res = torch.einsum("k,bkc...->bc...", rhos_p, D1s)
        else:
            pred_res = 0
        x_t = x_t_ - alpha_t * B_h * pred_res
        return x_t.to(x.dtype)

    def multistep_uni_c_bh_update(
        self,
        this_model_output: torch.Tensor,
        last_sample: torch.Tensor,
        this_sample: torch.Tensor,
        order: int,
    ) -> torch.Tensor:
        model_output_list = self.model_outputs
        m0 = model_output_list[-1]
        x = last_sample
        x_t = this_sample
        model_t = this_model_output
        device = this_sample.device
        sigma_t, sigma_s0 = self.sigmas[self._step_index].to(device), self.sigmas[self._step_index - 1].to(device)
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)
        lambda_t = torch.log(alpha_t) - torch.log(sigma_t)
        lambda_s0 = torch.log(alpha_s0) - torch.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks = []
        D1s = []
        for i in range(1, order):
            si = self._step_index - (i + 1)
            mi = model_output_list[-(i + 1)]
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(self.sigmas[si].to(device))
            lambda_si = torch.log(alpha_si) - torch.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            D1s.append((mi - m0) / rk)
        rks.append(torch.ones((), device=device))
        rks = torch.stack(rks)

        R = []
        b = []
        hh = -h
        h_phi_1 = torch.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1
        factorial_i = 1
        B_h = torch.expm1(hh) if self.config.solver_type == "bh2" else hh
        for i in range(1, order + 1):
            R.append(torch.pow(rks, i - 1))
            b.append(h_phi_k * factorial_i / B_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1 / factorial_i
        R = torch.stack(R)
        b = torch.stack(b) if len(b) > 0 else torch.tensor(b, device=device)

        if len(D1s) > 0:
            D1s = torch.stack(D1s, dim=1)
        else:
            D1s = None
        if order == 1:
            rhos_c = torch.ones(1, dtype=x.dtype, device=device) * 0.5
        else:
            rhos_c = torch.linalg.solve(R, b).to(device).to(x.dtype)

        x_t_ = sigma_t / sigma_s0 * x - alpha_t * h_phi_1 * m0
        if D1s is not None:
            corr_res = torch.einsum("k,bkc...->bc...", rhos_c[:-1], D1s)
        else:
            corr_res = 0
        D1_t = model_t - m0
        x_t = x_t_ - alpha_t * B_h * (corr_res + rhos_c[-1] * D1_t)
        return x_t.to(x.dtype)

    def step(self, model_output: torch.Tensor, timestep, sample: torch.Tensor) -> torch.Tensor:
        if self.num_inference_steps is None:
            raise ValueError("call set_timesteps before step")
        if self._step_index is None:
            self._step_index = 0
        cfg = self.config
        use_corrector = (
            self._step_index > 0
            and self._step_index - 1 not in cfg.disable_corrector
            and self.last_sample is not None
        )
        model_output_convert = self.convert_model_output(model_output, sample=sample)
        if use_corrector:
            sample = self.multistep_uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )
        for i in range(cfg.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]
        self.model_outputs[-1] = model_output_convert
        self.timestep_list[-1] = timestep

        if cfg.lower_order_final:
            this_order = min(cfg.solver_order, len(self.timesteps) - self._step_index)
        else:
            this_order = cfg.solver_order
        self.this_order = min(this_order, self.lower_order_nums + 1)
        if self.this_order <= 0:
            raise RuntimeError("invalid UniPC order")
        self.last_sample = sample
        prev_sample = self.multistep_uni_p_bh_update(sample=sample, order=self.this_order)
        if self.lower_order_nums < cfg.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1
        return prev_sample
