"""MCU 部署导出、体积核算、宿主机核验、云端 Wokwi 仿真与本地真机评测。"""

from soh_pylut.deployment.codegen import (
    CasePayload,
    export_case_header,
    pack_signed_nibbles,
    unpack_signed_nibbles,
)
from soh_pylut.deployment.host_benchmark import (
    benchmark_pytorch_cpu,
    run_host_benchmark,
)
from soh_pylut.deployment.loader import LoadedSolution, load_solution_for_deployment
from soh_pylut.deployment.protocol import (
    parse_mcu_serial_log,
    summarize_latency_us,
)

__all__ = [
    "CasePayload",
    "LoadedSolution",
    "benchmark_pytorch_cpu",
    "export_case_header",
    "load_solution_for_deployment",
    "pack_signed_nibbles",
    "parse_mcu_serial_log",
    "run_host_benchmark",
    "summarize_latency_us",
    "unpack_signed_nibbles",
]
