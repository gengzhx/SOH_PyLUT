"""训练电池等权 full-phi 重要性与 R32 精确配额、嵌套可达剪枝。"""

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from soh_pylut.modeling.layers.active_edges import all_active_edges, validate_active_edges
from soh_pylut.modeling.layers.bspline_kan import BSplineKAN


def endpoint_trajectories(train: Mapping[str, Tensor]) -> list[Tensor]:
    """按 split 内电池身份、特征精确字节去重，保留双端点首次出现顺序。

    只消费调用方提供的训练角色，不读取标签或其他 split。
    """
    groups: dict[str, dict[bytes, Tensor]] = {}
    current, following = train["x1"].cpu(), train["x2"].cpu()
    for index, battery in enumerate(train["battery_index"].tolist()):
        unique = groups.setdefault(str(battery), {})
        for value in (current[index], following[index]):
            value = value.contiguous()
            unique.setdefault(value.numpy().tobytes(), value)
    return [torch.stack(list(groups[battery].values())) for battery in sorted(groups)]


def edge_importance(
    solution: BSplineKAN, train: Mapping[str, Tensor], chunk_size: int = 2048,
) -> tuple[np.ndarray, ...]:
    """计算逐电池 mean(abs(full_phi)) 再电池等权平均，返回各层 [O,I] float64。

    与参考一致：chunk 内 float32 求和再累计为 float64，下一层用完整边值沿源求和。
    """
    trajectories = endpoint_trajectories(train)
    totals = [
        np.zeros((layer.out_features, layer.in_features), dtype=np.float64)
        for layer in solution.layers
    ]
    device = next(solution.parameters()).device
    training = solution.training
    solution.eval()
    try:
        with torch.no_grad():
            for trajectory in trajectories:
                current = trajectory.to(device=device, dtype=torch.float32)
                for index, layer in enumerate(solution.layers):
                    total = np.zeros_like(totals[index])
                    outputs = []
                    for chunk in current.split(chunk_size):
                        values = layer.edge_values(chunk)
                        total += values.abs().sum(0).T.cpu().numpy().astype(np.float64)
                        outputs.append(values.sum(1))
                    totals[index] += total / len(current)
                    current = torch.cat(outputs)
    finally:
        solution.train(training)
    return tuple(total / len(trajectories) for total in totals)


def rank_edges(
    importance: Sequence[np.ndarray],
) -> tuple[tuple[tuple[float, int, int], ...], ...]:
    """逐层按 score 降序，再按目标、源升序打破并列。"""
    return tuple(
        tuple(sorted(
            (
                (float(scores[dst, src]), dst, src)
                for dst in range(scores.shape[0])
                for src in range(scores.shape[1])
            ),
            key=lambda row: (-row[0], row[1], row[2]),
        ))
        for scores in importance
    )


def _rank_fill(ranking, quota, previous, coverage=()):
    """保留旧边，先补齐指定节点覆盖，再按重要性填满精确配额。"""
    selected = set(previous)
    for axis, nodes in coverage:
        present = {edge[axis] for edge in selected}
        for node in nodes:
            if node not in present:
                edge = next(
                    (dst, src) for _, dst, src in ranking
                    if (dst, src)[axis] == node and (dst, src) not in selected
                )
                selected.add(edge)
                present.add(node)
    if len(selected) > quota:
        raise ValueError("nested graph coverage exceeds the requested quota")
    for _, dst, src in ranking:
        if len(selected) == quota:
            break
        selected.add((dst, src))
    if len(selected) != quota:
        raise ValueError("ranking cannot satisfy the requested quota")
    return selected


def build_nested_masks(
    widths: Sequence[int], rankings: Sequence[Sequence[tuple[float, int, int]]],
    quotas: Mapping[float, Sequence[int]],
) -> dict[float, tuple[tuple[int, int, int], ...]]:
    """构造 R32 五层解网络的 nested/reachable 图；不使用独立逐层 top-k。

    先选输出边，其前一层保留输出连接节点的所有入边；更早层按参考顺序补覆盖。
    quotas 应包含从小到大的完整保留率阶梯，选取子集不得改变同一保留率的图。
    """
    masks = {}
    previous = [set() for _ in rankings]
    for retention, counts in sorted(quotas.items()):
        if retention == 100:
            canonical = all_active_edges(widths)
        else:
            selected = [set() for _ in rankings]
            selected[4] = _rank_fill(rankings[4], counts[4], previous[4])
            connected = {src for _, src in selected[4]}
            selected[3] = {
                (dst, src) for dst in connected for src in range(widths[3])
            }
            selected[2] = _rank_fill(
                rankings[2], counts[2], previous[2],
                ((1, range(widths[2])), (0, range(widths[3]))),
            )
            selected[1] = _rank_fill(
                rankings[1], counts[1], previous[1],
                ((1, range(widths[1])), (0, range(widths[2]))),
            )
            selected[0] = _rank_fill(
                rankings[0], counts[0], previous[0], ((0, range(widths[1])),),
            )
            canonical = tuple(
                (layer, dst, src)
                for layer, edges in enumerate(selected)
                for dst, src in sorted(edges)
            )
        canonical = validate_active_edges(widths, canonical)
        for layer, count in enumerate(counts):
            active = {(dst, src) for index, dst, src in canonical if index == layer}
            if len(active) != count or not previous[layer].issubset(active):
                raise ValueError("pruned graph violates exact quota or nesting")
            previous[layer] = active
        masks[float(retention)] = canonical
    return masks

def build_pruned_mask(
    widths: Sequence[int],
    rankings: Sequence[Sequence[tuple[float, int, int]]],
    retention_percentage: float,
) -> tuple[tuple[int, int, int], ...]:
    """按保留率自动确定各层配额，并从输出层向输入层反推保证信号贯通。"""
    if retention_percentage <= 0 or retention_percentage > 100:
        raise ValueError("retention_percentage must be in (0, 100]")
    if retention_percentage == 100:
        return all_active_edges(widths)

    ratio = retention_percentage / 100.0
    selected: list[set[tuple[int, int]]] = [set() for _ in rankings]

    # 从最后一层开始，按该层总边数 * 保留率选取 top-k
    last = len(rankings) - 1
    last_quota = max(1, round(widths[last] * widths[last + 1] * ratio))
    selected[last] = {(dst, src) for _, dst, src in rankings[last][:last_quota]}
    connected = {src for _, src in selected[last]}

    # 逐层向前反推：仅保留能通向下一层已连接节点的边
    for layer in range(last - 1, -1, -1):
        candidates = [(dst, src) for _, dst, src in rankings[layer] if dst in connected]
        target_quota = round(widths[layer] * widths[layer + 1] * ratio)
        quota = max(len(connected), min(len(candidates), target_quota))

        chosen: set[tuple[int, int]] = set()
        # 1. 先保证 connected 中的每个目标节点至少有一条入边
        covered: set[int] = set()
        for dst, src in candidates:
            if dst not in covered:
                chosen.add((dst, src))
                covered.add(dst)
                if len(covered) == len(connected):
                    break

        # 2. 再按重要性降序补齐该层配额
        for edge in candidates:
            if len(chosen) >= quota:
                break
            chosen.add(edge)

        selected[layer] = chosen
        connected = {src for _, src in chosen}

    canonical = tuple(
        (layer, dst, src)
        for layer, edges in enumerate(selected)
        for dst, src in sorted(edges)
    )
    return validate_active_edges(widths, canonical)