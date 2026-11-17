"""冻结压缩表示的样本级评价与数值诊断，复用现有回归指标定义。"""

from typing import Any

import torch
from torch import Tensor, nn

from soh_pylut.modeling.lut_pikan import LUTKAN
from soh_pylut.tasks.metrics import SOHRegressionMetric


def evaluate_solution(
    solution: nn.Module, x: Tensor, target: Tensor, *,
    batch_size: int = 512, oracle_samples: int = 64,
) -> tuple[Tensor, dict[str, Any]]:
    """返回 CPU 预测与指标；LUT 另报逐层 clamp、饱和、溢出及 oracle 偏差。

    不选模型、不训练；oracle 不替换生产前向，也不把 B16 已知差异伪装成通过。
    """
    device = next(solution.buffers()).device
    metrics = {name: SOHRegressionMetric(name).to(device) for name in ("mae", "mape", "mse", "rmse", "count")}
    training = solution.training
    solution.eval()
    predictions = []
    telemetry: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                value = x[start : start + batch_size].to(device)
                if isinstance(solution, LUTKAN):
                    prediction, rows = solution(value, return_telemetry=True)
                    if not telemetry:
                        telemetry = [{**row} for row in rows]
                    else:
                        for total, row in zip(telemetry, rows):
                            for key in ("lookup_count", "clamp_count", "code_saturation_count", "accumulator_overflow_count", "nonfinite_count"):
                                total[key] += row[key]
                            total["maximum_clamp_distance"] = max(total["maximum_clamp_distance"], row["maximum_clamp_distance"])
                else:
                    prediction = solution(value)
                for metric in metrics.values():
                    metric.update(prediction, target[start : start + batch_size].to(device))
                predictions.append(prediction.cpu())
    finally:
        solution.train(training)
    predicted = torch.cat(predictions)
    for row in telemetry:
        row["clamp_fraction"] = row["clamp_count"] / row["lookup_count"]
    result = {
        "metrics": {name: float(metric.compute().cpu()) for name, metric in metrics.items()},
        "telemetry": telemetry,
    }
    if isinstance(solution, LUTKAN) and solution.bitwidth is not None and oracle_samples:
        count = min(oracle_samples, len(x))
        expected = torch.from_numpy(solution.integer_oracle(x[:count].cpu().numpy()))
        delta = predicted[:count] - expected
        result["integer_oracle"] = {
            "sample_count": count,
            "unequal_output_count": int(torch.count_nonzero(delta)),
            "maximum_absolute_difference": float(delta.abs().max()),
            "hard_forward": "reference_float32_simulation",
            "exact_integer_equivalence_claimed": False,
        }
    return predicted, result
