from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

from .errors import EvidenceError
from .results import scalar


@dataclass(frozen=True)
class Metric:
    label: str
    unit: str
    value: object
    rank: int

    @property
    def identity(self):
        return self.label, self.unit, self.rank

    @property
    def numeric(self):
        return isinstance(self.value, (float, int)) and not isinstance(self.value, bool) and isfinite(self.value)



def index_result(reading):
    items = reading.document["result"]["metrics"]
    counts = defaultdict(int)
    parsed = {}
    for item in items:
        key = item["label"], item.get("unit", "")
        counts[key] += 1
        metric = Metric(*key, item.get("value"), counts[key])
        parsed[metric.identity] = metric
    return parsed


def relative_numbers(a, b, similar_scale, source_matches):
    if not a.numeric or not b.numeric:
        return None, None, "Missing numeric value"
    if "px" in a.unit and (not similar_scale or not source_matches):
        return None, None, "Pixel scale differs"
    diff = b.value - a.value
    relative = diff / abs(a.value) * 100 if abs(a.value) > 1e-12 else None
    return scalar(diff), scalar(relative), "Comparable"


def describe_change(workspace, body):
    previous_id, current_id = body.get("previous"), body.get("current")
    if not isinstance(previous_id, str) or not isinstance(current_id, str) or previous_id == current_id:
        raise EvidenceError("Choose two saved readings of the same measurement tool.")
    earlier = workspace.observation(previous_id)
    present = workspace.observation(current_id)
    if earlier.tool != present.tool:
        raise EvidenceError("Choose two records that use the same measurement tool.")
    first = index_result(earlier)
    second = index_result(present)
    if not first or not second:
        raise EvidenceError("Both readings must contain at least one summary measurement.")
    previous_scale = earlier.document["input"]["setup"]["scale"]
    using_scale = present.document["input"]["setup"]["scale"]
    same_asset = earlier.asset == present.asset
    scale_known = previous_scale.get("mm_per_px") == using_scale.get("mm_per_px")
    keys = dict.fromkeys([*first, *second])
    values = []
    for item in keys:
        one, other = first.get(item), second.get(item)
        if one is not None and other is not None:
            numeric_delta, change, text = relative_numbers(one, other, scale_known, same_asset)
        else:
            numeric_delta, change, text = None, None, "Missing comparable label or unit"
        values.append({
            "label": item[0], "unit": item[1], "order": item[2],
            "before": one.value if one else None, "after": other.value if other else None,
            "delta": numeric_delta, "change_percent": change, "comparison": text,
        })
    inputs_changed = earlier.document["input"] != present.document["input"]
    summary = {
        "tool": earlier.tool,
        "previous": earlier.dump(summary=True),
        "current": present.dump(summary=True),
        "source_changed": not same_asset,
        "input_changed": inputs_changed,
        "same_scale": scale_known,
        "items": values,
    }
    if inputs_changed:
        summary["notice"] = "The readings use different input settings. Check their original marks before interpreting a change."
    return summary


def comparison_choices(workspace, asset, tool):
    accepted = workspace.observations(asset.key, tool)
    if len(accepted) > 100:
        accepted = accepted[:100]
    return [
        {"id": item.key, "label": item.title, "created": item.created, "adopted": item.adopted,
         "tool": item.tool, "source": item.asset}
        for item in accepted
    ]
