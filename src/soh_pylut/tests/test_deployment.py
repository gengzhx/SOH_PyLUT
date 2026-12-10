"""MCU 部署导出、体积核算、宿主机测速、Wokwi/硬件协议与工作流测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pytest
import torch

from soh_pylut.compression.artifacts import save_model_asset
from soh_pylut.compression.domains import trace_domains
from soh_pylut.compression.lut_builder import build_float_lut
from soh_pylut.compression.pruning import build_pruned_mask, rank_edges
from soh_pylut.compression.quantization import quantize_compact_kan, quantize_lut
from soh_pylut.deployment.codegen import (
    export_case_header,
    pack_signed_nibbles,
    unpack_signed_nibbles,
)
from soh_pylut.deployment.host_benchmark import benchmark_pytorch_cpu, run_host_benchmark
from soh_pylut.deployment.loader import load_solution_for_deployment
from soh_pylut.deployment.protocol import parse_mcu_serial_log, summarize_latency_us
from soh_pylut.deployment.size import compute_mcu_size_report, parse_model_rodata_from_map, parse_pio_size
from soh_pylut.deployment.targets import get_target_profile
from soh_pylut.deployment.wokwi import _redact_sensitive, run_wokwi_simulation
from soh_pylut.evaluation.deployment import (
    compute_pareto_frontier,
    format_deployment_terminal_summary,
)
from soh_pylut.modeling.compact_pikan import CompactKAN
from soh_pylut.modeling.layers.active_edges import all_active_edges
from soh_pylut.modeling.layers.bspline_kan import BSplineKAN
from soh_pylut.modeling.physics import PhysicsSOHModel
from soh_pylut.runners.deploy import run_deploy
from soh_pylut.runtime.context import RepositoryContext
from soh_pylut.utils.io import write_yaml
from workflows.deployment.stage import collect_deployment_items, run_deployment_workflow


def _make_small_physics_model(solution_u) -> PhysicsSOHModel:
    ddmm = BSplineKAN([5, 4, 1], grid_size=3, spline_order=2)
    return PhysicsSOHModel(solution_u=solution_u, dynamical_F=ddmm, input_key="x1", output_key="y1")


CONTAINER_CFG = {
    "_target_": "soh_pylut.modeling.physics.PhysicsSOHModel",
    "input_key": "x1",
    "output_key": "y1",
    "solution_u": {
        "_target_": "soh_pylut.modeling.layers.bspline_kan.BSplineKAN",
        "widths": [4, 5, 1],
        "grid_size": 5,
        "spline_order": 3,
    },
    "dynamical_F": {
        "_target_": "soh_pylut.modeling.layers.bspline_kan.BSplineKAN",
        "widths": [5, 4, 1],
        "grid_size": 3,
        "spline_order": 2,
    },
}


def test_nibble_pack_roundtrip():
    codes = np.array([-8, -1, 0, 5, 7, -3, 2], dtype=np.int8)
    packed = pack_signed_nibbles(codes)
    assert packed.dtype == np.uint8
    assert packed.size == 4
    unpacked = unpack_signed_nibbles(packed, len(codes))
    np.testing.assert_array_equal(unpacked, codes)


@pytest.mark.parametrize("bitwidth", [None, 4, 8, 16])
def test_four_representations_export_and_host_parity(tmp_path: Path, bitwidth: int | None):
    torch.manual_seed(0)
    widths = [4, 5, 1]
    dense = BSplineKAN(widths, grid_size=5, spline_order=3)
    x_train = torch.rand(16, 4) * 0.8 - 0.4

    # 1. Dense
    dense_asset = tmp_path / f"dense_{bitwidth}.pt"
    save_model_asset(dense_asset, _make_small_physics_model(dense), CONTAINER_CFG)
    loaded_dense = load_solution_for_deployment(asset_path=dense_asset, tag="dense")
    p_dense = export_case_header(loaded_dense, target="rp2040", input_count=4, repeats=3, inner_iters=2)
    h_dense = run_host_benchmark(p_dense, tmp_path / f"h_dense_{bitwidth}", repeats=3, inner_iters=2)
    assert h_dense["status"] == "PASS"
    assert h_dense["layer_max_abs"] < 1e-4

    # 2. Compact
    scores = [np.random.rand(widths[i + 1], widths[i]) for i in range(len(widths) - 1)]
    rankings = rank_edges(scores)
    pruned_edges = build_pruned_mask(widths, rankings, retention_percentage=50.0)
    compact = CompactKAN.from_dense(dense, pruned_edges)
    compact_asset = tmp_path / f"compact_{bitwidth}.pt"
    save_model_asset(compact_asset, _make_small_physics_model(compact), CONTAINER_CFG)
    loaded_compact = load_solution_for_deployment(asset_path=compact_asset, tag="compact")
    p_compact = export_case_header(loaded_compact, target="rp2040", input_count=4, repeats=3, inner_iters=2)
    h_compact = run_host_benchmark(p_compact, tmp_path / f"h_compact_{bitwidth}", repeats=3, inner_iters=2)
    assert h_compact["status"] == "PASS"
    assert p_compact.payload_bytes < p_dense.payload_bytes

    # 3. Quantized Compact (仅量化 / 剪枝+量化 CompactKAN)
    if bitwidth is not None:
        q_compact = quantize_compact_kan(compact, bitwidth=bitwidth)
        qc_asset = tmp_path / f"qcompact_{bitwidth}.pt"
        save_model_asset(qc_asset, _make_small_physics_model(q_compact), CONTAINER_CFG)
        loaded_qc = load_solution_for_deployment(asset_path=qc_asset, tag=f"qcompact_{bitwidth}")
        assert loaded_qc.representation == "quantized_compact"
        assert loaded_qc.bitwidth == bitwidth
        p_qc = export_case_header(loaded_qc, target="rp2040", input_count=4, repeats=3, inner_iters=2)
        h_qc = run_host_benchmark(p_qc, tmp_path / f"h_qc_{bitwidth}", repeats=3, inner_iters=2)
        assert h_qc["status"] == "PASS"
        assert h_qc["layer_max_abs"] < 1e-4

    # 4. Float / Quantized LUT
    domains = trace_domains(compact, x_train)
    lut = build_float_lut(compact, domains, resolution=8)
    if bitwidth is not None:
        lut = quantize_lut(lut, bitwidth=bitwidth)
    lut_asset = tmp_path / f"lut_{bitwidth}.pt"
    save_model_asset(lut_asset, _make_small_physics_model(lut), CONTAINER_CFG)
    loaded_lut = load_solution_for_deployment(asset_path=lut_asset, tag=f"lut_{bitwidth}")
    p_lut = export_case_header(loaded_lut, target="esp32s3", input_count=4, repeats=3, inner_iters=2)
    h_lut = run_host_benchmark(p_lut, tmp_path / f"h_lut_{bitwidth}", repeats=3, inner_iters=2)
    assert h_lut["status"] == "PASS"
    assert h_lut["overflow_count"] == 0

    pt_res = benchmark_pytorch_cpu(loaded_lut, p_lut.inputs, repeats=3, inner_iters=2)
    assert pt_res["latency_median_us"] > 0.0


def test_size_report_and_map_parsing(tmp_path: Path):
    map_file = tmp_path / "firmware.map"
    map_file.write_text(
        " .rodata.soh_model\n"
        "                0x10001000      0x400 src/main.cpp.o\n"
        " .rodata.soh_model\n"
        "                0x10001400      0x100 src/main.cpp.o\n",
        encoding="utf-8",
    )
    assert parse_model_rodata_from_map(map_file) == 0x500

    profile = get_target_profile("rp2040")
    ok = compute_mcu_size_report(
        payload_bytes=1280,
        payload_breakdown={"table_or_weight_bytes": 1000, "graph_index_bytes": 280},
        working_ram_bytes=480,
        size_metrics={"flash_bytes": 60000, "ram_bytes": 12000},
        target_profile=profile,
        map_path=map_file,
        empty_baseline={"flash_bytes": 55000, "ram_bytes": 11900},
    )
    assert ok["deployable"] is True
    assert ok["delta_flash_bytes"] == 5000
    assert ok["compiled_model_rodata_bytes"] == 1280

    too_big = compute_mcu_size_report(
        payload_bytes=3_000_000,
        payload_breakdown={},
        working_ram_bytes=480,
        size_metrics={"flash_bytes": 3_100_000, "ram_bytes": 12000},
        target_profile=profile,
    )
    assert too_big["deployable"] is False
    assert too_big["reason"] == "flash_capacity_exceeded"


def test_rp2040_orphan_section_map_and_pio_size_parsing(tmp_path: Path):
    # RP2040 孤儿段在 Map 中先输出空行与无缩进输出段，再输出缩进输入段，不能重复累加
    map_file = tmp_path / "rp2040_firmware.map"
    map_file.write_text(
        ".rodata._ZL12SOH_EXPECTED\n"
        "                0x0000000010013848       0x20\n"
        " .rodata._ZL12SOH_EXPECTED\n"
        "                0x0000000010013848       0x20 .pio/build/mcu/src/main.cpp.o\n"
        "\n"
        ".rodata.soh_model\n"
        "                0x0000000010013868    0x4c890\n"
        " .rodata.soh_model\n"
        "                0x0000000010013868    0x4c890 .pio/build/mcu/src/main.cpp.o\n",
        encoding="utf-8",
    )
    assert parse_model_rodata_from_map(map_file) == 0x4C890

    rp2040_log = (
        "RAM:   [==        ]  15.4% (used 41616 bytes from 270336 bytes)\n"
        "Flash: [          ]   0.2% (used 4262 bytes from 2097152 bytes)\n"
        "   text    data     bss     dec     hex filename\n"
        " 406220       0   39684  445904   6cdd0 .pio/build/mcu/firmware.elf\n"
    )
    rp_metrics = parse_pio_size(rp2040_log, target="rp2040")
    assert rp_metrics["flash_bytes"] == 406220
    assert rp_metrics["ram_bytes"] == 41616

    esp_log = (
        "RAM:   [=         ]   5.8% (used 19084 bytes from 327680 bytes)\n"
        "Flash: [=         ]   8.1% (used 593669 bytes from 7340032 bytes)\n"
        "   text    data     bss     dec     hex filename\n"
        " 213629  380296  244273  838198   cca36 .pio/build/mcu/firmware.elf\n"
    )
    esp_metrics = parse_pio_size(esp_log, target="esp32s3")
    assert esp_metrics["flash_bytes"] == 593669
    assert esp_metrics["ram_bytes"] == 19084


def test_serial_protocol_and_latency_stats():
    stats = summarize_latency_us([1000, 1100, 1200], inner_iters=2, input_count=5)
    assert stats["latency_median_us"] == pytest.approx(110.0)
    assert stats["throughput_sps"] == pytest.approx(1_000_000.0 / 110.0)

    log = (
        'SOH_MCU_PROGRESS:c1:begin:0\n'
        'SOH_MCU_JSON:{"schema_version":"soh-mcu-serial-v1","case_id":"c1","target":"esp32s3",'
        '"raw_total_us":[1000,1100,1200],"expected_max_abs":0.0001,"overflow_count":0,"nonfinite_count":0}\n'
        'SOH_MCU_DONE:c1:deadbeef\n'
    )
    parsed = parse_mcu_serial_log(
        log,
        expected_case_id="c1",
        expected_payload_sha256="deadbeef",
        expected_target="esp32s3",
        expected_repeats=3,
        expected_inner_iters=2,
        expected_input_count=5,
    )
    assert parsed["status"] == "SUCCESS"
    assert parsed["latency_median_us"] == pytest.approx(110.0)


def test_wokwi_quota_redaction_and_cache(tmp_path: Path, monkeypatch):
    redacted = _redact_sensitive("err token=secret123", {"WOKWI_CLI_TOKEN": "secret123"})
    assert "secret123" not in redacted

    cdir = tmp_path / "case"
    cdir.mkdir()
    (cdir / "meta.json").write_text(
        json.dumps({"case_id": "c1", "payload_sha256": "abc"}), encoding="utf-8"
    )
    (cdir / "wokwi_result.json").write_text(
        json.dumps({"case_id": "c1", "cache_key": "abc", "status": "SUCCESS", "latency_median_us": 55.0}),
        encoding="utf-8",
    )
    cached = run_wokwi_simulation(
        cdir, target="rp2040", repeats=3, inner_iters=2, input_count=4, skip_existing=True
    )
    assert cached["cached"] is True
    assert cached["latency_median_us"] == 55.0

    monkeypatch.delenv("WOKWI_CLI_TOKEN", raising=False)
    res = run_wokwi_simulation(
        cdir, target="rp2040", repeats=3, inner_iters=2, input_count=4, skip_existing=False
    )
    assert res["status"] in {"SKIPPED_TOKEN_MISSING", "SKIPPED_CLI_MISSING"}


def test_run_deploy_and_workflow_smoke(tmp_path: Path):
    torch.manual_seed(1)
    widths = [4, 5, 1]
    dense = BSplineKAN(widths, grid_size=4, spline_order=3)
    x_train = torch.rand(12, 4) * 0.6 - 0.3
    compact = CompactKAN.from_dense(dense, all_active_edges(widths))
    domains = trace_domains(compact, x_train)
    lut_b4 = quantize_lut(build_float_lut(compact, domains, resolution=4), bitwidth=4)
    lut_b8 = quantize_lut(build_float_lut(compact, domains, resolution=8), bitwidth=8)

    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    save_model_asset(p1, _make_small_physics_model(lut_b4), CONTAINER_CFG)
    save_model_asset(p2, _make_small_physics_model(lut_b8), CONTAINER_CFG)

    idx_path = tmp_path / "compressed_models.yaml"
    write_yaml(idx_path, {
        "models": [
            {"tag": "M100_R4_B4", "retention": 100.0, "resolution": 4, "bitwidth": 4, "asset": str(p1)},
            {"tag": "M100_R8_B8", "retention": 100.0, "resolution": 8, "bitwidth": 8, "asset": str(p2)},
        ]
    })

    repo = RepositoryContext(root=tmp_path, cwd=tmp_path, markers=())
    deploy_res = run_deploy({
        "run": {"name": "test_deploy", "path": "runs/deployment"},
        "source": {"asset_path": str(p1), "tag": "M100_R4_B4"},
        "targets": ["rp2040", "esp32s3"],
        "timing": {"input_count": 4, "input_seed": 42, "warmup_iters": 1, "repeats": 3, "inner_iters": 2},
        "host": {"enabled": True, "benchmark_pytorch": True},
        "build": {"enabled": False},
        "wokwi": {"enabled": False},
        "hardware": {"enabled": False},
    }, context=repo)
    assert deploy_res["status"] == "success"
    assert deploy_res["payload_bytes"] > 0

    wf_res = run_deployment_workflow({
        "workflow": {"name": "test_wf", "output_dir": "runs/wf_deploy"},
        "compression_index": str(idx_path),
        "targets": ["rp2040", "esp32s3"],
        "steps": ["export_and_host", "summarize"],
        "timing": {"input_count": 4, "input_seed": 42, "warmup_iters": 1, "repeats": 3, "inner_iters": 2},
        "build": {"enabled": False},
    }, repository=repo)
    assert wf_res["status"] == "success"
    assert wf_res["case_count"] == 4
    assert Path(wf_res["report"]["summary_csv"]).is_file()

    pareto = compute_pareto_frontier([
        {"target": "rp2040", "deployable": True, "payload_bytes": 100, "firmware_flash_bytes": 50000, "wokwi_median_us": 10.0},
        {"target": "rp2040", "deployable": True, "payload_bytes": 200, "firmware_flash_bytes": 60000, "wokwi_median_us": 20.0},
    ])
    assert len(pareto) == 1
    assert "M100_R4_B4" in format_deployment_terminal_summary([{"tag": "M100_R4_B4", "target": "rp2040", "representation": "quantized_lut", "payload_bytes": 100}])


def test_rp2040_hardware_handshake_and_batch_reboot(tmp_path: Path, monkeypatch):
    from soh_pylut.deployment import hardware as hw

    cdir = tmp_path / "case_rp2040"
    cdir.mkdir()
    (cdir / "firmware.uf2").write_bytes(b"UF2\x00dummy")
    (cdir / "meta.json").write_text(
        json.dumps({"case_id": "rp_case", "payload_sha256": "deadbeef"}),
        encoding="utf-8",
    )

    events: list[str] = []

    def fake_enter_bootsel(*args, **kwargs):
        events.append("enter_bootsel")
        return True

    def fake_flash(*args, **kwargs):
        events.append("flash_uf2")
        return True, "picotool"

    def fake_wait_port(*args, **kwargs):
        events.append("wait_port")
        return "/dev/ttyACM0"

    def fake_capture(port, *, baud, case_id, done_marker, timeout_s, on_progress=None):
        events.append(f"capture:{port}")
        return (
            f"SOH_MCU_READY:{case_id}:deadbeef\n"
            f'SOH_MCU_JSON:{{"schema_version":"soh-mcu-serial-v1","case_id":"{case_id}","target":"rp2040",'
            f'"raw_total_us":[1200,1210,1190],"expected_max_abs":0.0001,"overflow_count":0,"nonfinite_count":0}}\n'
            f"{done_marker}\n"
        )

    monkeypatch.setattr(hw, "_enter_rp2040_bootsel", fake_enter_bootsel)
    monkeypatch.setattr(hw, "_flash_rp2040_firmware", fake_flash)
    monkeypatch.setattr(hw, "_wait_for_port", fake_wait_port)
    monkeypatch.setattr(hw, "_capture_serial", fake_capture)

    res = hw.upload_and_capture_hardware(
        cdir,
        target="rp2040",
        repeats=3,
        inner_iters=2,
        input_count=4,
        upload=True,
        reboot_bootsel_after=True,
    )
    assert res["status"] == "SUCCESS"
    assert res["latency_median_us"] == pytest.approx(150.0)
    assert events == ["enter_bootsel", "flash_uf2", "wait_port", "capture:/dev/ttyACM0", "enter_bootsel"]
    assert (cdir / "hardware_result.json").is_file()


def test_esp32s3_esptool_fast_flash(tmp_path: Path, monkeypatch):
    from soh_pylut.deployment import hardware as hw

    cdir = tmp_path / "case_esp32s3"
    cdir.mkdir()
    for fname in ("bootloader.bin", "partitions.bin", "firmware.bin"):
        (cdir / fname).write_bytes(b"ESP32")
    (cdir / "flasher_args.json").write_text(
        json.dumps({
            "flash_files": {"0x0": "bootloader.bin", "0x8000": "partitions.bin", "0x10000": "firmware.bin"},
            "flash_settings": {"flash_mode": "dio", "flash_freq": "80m", "flash_size": "16MB"},
        }),
        encoding="utf-8",
    )
    (cdir / "meta.json").write_text(
        json.dumps({"case_id": "esp_case", "payload_sha256": "cafebabe"}),
        encoding="utf-8",
    )

    recorded_cmds: list[list[str]] = []

    class FakeProc:
        returncode = 0
        stdout = "Hash of data verified."
        stderr = ""

    monkeypatch.setattr(hw, "find_esptool_script", lambda core_dir=None: "/tmp/esptool.py")
    monkeypatch.setattr(hw, "_wait_for_port", lambda preferred, timeout_s=20.0: "/dev/ttyACM0")
    monkeypatch.setattr(hw.subprocess, "run", lambda cmd, **kwargs: (recorded_cmds.append(list(cmd)), FakeProc())[1])
    monkeypatch.setattr(hw.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        hw,
        "_capture_serial",
        lambda port, *, baud, case_id, done_marker, timeout_s, on_progress=None: (
            f'SOH_MCU_JSON:{{"schema_version":"soh-mcu-serial-v1","case_id":"{case_id}","target":"esp32s3",'
            f'"raw_total_us":[300,320,310],"expected_max_abs":0.0,"overflow_count":0,"nonfinite_count":0}}\n'
            f"{done_marker}\n"
        ),
    )

    res = hw.upload_and_capture_hardware(
        cdir,
        target="esp32s3",
        repeats=3,
        inner_iters=2,
        input_count=4,
        upload=True,
    )
    assert res["status"] == "SUCCESS"
    assert res["latency_median_us"] == pytest.approx(38.75)
    assert recorded_cmds and "/tmp/esptool.py" in recorded_cmds[0]
    assert "0x10000" in recorded_cmds[0]


def test_collect_deployment_items_filters_by_compression_type(tmp_path: Path):
    idx_path = tmp_path / "compressed_models.yaml"
    dummy_assets = []
    for i in range(5):
        p = tmp_path / f"a{i}.pt"
        p.write_bytes(b"pt")
        dummy_assets.append(str(p))

    write_yaml(idx_path, {
        "models": [
            {"tag": "prune_M50", "compression_type": "prune_only", "retention": 50.0, "resolution": None, "bitwidth": None, "asset": dummy_assets[0]},
            {"tag": "quant_B8", "compression_type": "quant_only", "retention": 100.0, "resolution": None, "bitwidth": 8, "asset": dummy_assets[1]},
            {"tag": "M100_R8_Bfloat", "compression_type": "lut_only", "retention": 100.0, "resolution": 8, "bitwidth": None, "asset": dummy_assets[2]},
            {"tag": "M50_R8_Bfloat", "compression_type": "float_lut", "retention": 50.0, "resolution": 8, "bitwidth": None, "asset": dummy_assets[3]},
            {"tag": "M50_R8_B4", "compression_type": "mrb_quant_lut", "retention": 50.0, "resolution": 8, "bitwidth": 4, "asset": dummy_assets[4]},
        ]
    })
    repo = RepositoryContext(root=tmp_path, cwd=tmp_path, markers=())

    # 默认（含 prune_only / quant_only / lut_only / mrb_quant_lut，不含剪枝×float_lut）
    default_items = collect_deployment_items({
        "compression_index": str(idx_path),
        "include_prune_only": True,
        "include_quant_only": True,
        "include_lut_only": True,
        "include_float_lut": False,
        "include_mrb_quant_lut": True,
    }, repo)
    assert [it["tag"] for it in default_items] == ["prune_M50", "quant_B8", "M100_R8_Bfloat", "M50_R8_B4"]

    # 开启全量 float_lut
    all_items = collect_deployment_items({
        "compression_index": str(idx_path),
        "include_prune_only": True,
        "include_quant_only": True,
        "include_lut_only": True,
        "include_float_lut": True,
        "include_mrb_quant_lut": True,
    }, repo)
    assert len(all_items) == 5
