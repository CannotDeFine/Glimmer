#!/usr/bin/env python3
"""Compare a BERT training snapshot with the native one, bounded by native algorithm variance.

On the A100 (8.0), the owned SGEMM does not reproduce cuBLAS's split-K and
sliced summation order, and neither does native cuBLAS when it selects another
valid algorithm. The loss and all gradients still meet the fixed native
tolerance. AdamW, however, moves each parameter element by about lr whatever
its gradient's magnitude, so near-zero gradients whose sign differs change
parameters, and through them the next step's logits, by more than that
tolerance. Those tensors must therefore deviate from the native snapshot no
more than fresh native controls with other cuBLAS algorithms do.
"""

import argparse
import json
import math
import pathlib
import sys

RTOL, ATOL = 2e-4, 2e-5
MARGIN = 1.5
# Native controls with distinct cuBLAS workspace limits, hence algorithm choices.
CONTROLS = 3
GRADIENTS = PARAMETERS = 199
LOGITS = ("start_logits", "end_logits")
PARAMETER_STATISTICS = ("worst_ratio", "out_of_tolerance_elements", "max_relative_l2",
                        "median_relative_l2")
# Status of a qualification whose training passed this criterion.
VARIANCE_STATUS = "correctness_within_native_variance_and_selection_verified_full_device_pending"
# Result fields that make two training snapshots comparable.
IDENTITY = ("role", "profile", "seed", "dtype", "engine", "attention", "warmup", "iterations",
            "application_sha256", "contract_sha256", "inputs", "assets", "environment")


def deviation(actual, expected):
    """Return the worst tolerance ratio, out-of-tolerance count and relative L2 of one tensor."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("training tensor layouts differ")
    if not actual.isfinite().all().item() or not expected.isfinite().all().item():
        raise ValueError("nonfinite training tensor")
    expected = expected.double()
    difference = (actual.double() - expected).abs()
    ratio = difference / (ATOL + RTOL * expected.abs())
    norm = expected.norm().item()
    return (ratio.max().item(), int((ratio > 1).sum().item()),
            difference.norm().item() / norm if norm else difference.norm().item())


def statistics(candidate, reference):
    """Summarize a snapshot's deviation from the native snapshot by tensor class."""
    gradients = [name for name in reference if name.startswith("gradient/")]
    parameters = [name for name in reference if name.startswith("parameter/")]
    if (candidate.keys() != reference.keys() or len(gradients) != GRADIENTS
            or len(parameters) != PARAMETERS
            or {name.removeprefix("gradient/") for name in gradients}
            != {name.removeprefix("parameter/") for name in parameters}
            or set(reference) != {"loss", *LOGITS, *gradients, *parameters}):
        raise ValueError("training tensor inventories differ")
    values = {name: deviation(candidate[name], reference[name]) for name in reference}
    relative = sorted(values[name][2] for name in parameters)
    return {"loss_ratio": values["loss"][0],
            "gradient_worst_ratio": max(values[name][0] for name in gradients),
            "logits": {name: {"worst_ratio": values[name][0], "relative_l2": values[name][2]}
                       for name in LOGITS},
            "parameters": {"worst_ratio": max(values[name][0] for name in parameters),
                           "out_of_tolerance_elements": sum(values[name][1] for name in parameters),
                           "max_relative_l2": relative[-1],
                           "median_relative_l2": relative[len(relative) // 2]}}


def _number(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


def _well_formed(stats):
    return (isinstance(stats, dict)
            and set(stats) == {"loss_ratio", "gradient_worst_ratio", "logits", "parameters"}
            and _number(stats["loss_ratio"]) and _number(stats["gradient_worst_ratio"])
            and isinstance(stats["logits"], dict) and set(stats["logits"]) == set(LOGITS)
            and all(isinstance(row, dict) and set(row) == {"worst_ratio", "relative_l2"}
                    and all(_number(value) for value in row.values())
                    for row in stats["logits"].values())
            and isinstance(stats["parameters"], dict)
            and set(stats["parameters"]) == set(PARAMETER_STATISTICS)
            and all(_number(stats["parameters"][key]) for key in PARAMETER_STATISTICS))


def verdict(candidate, controls, margin=MARGIN):
    """Accept the candidate only within margin times the largest native control deviation.

    Which near-zero gradients flip sign, and so which logit tensor and how many
    parameter elements deviate, varies between cuBLAS algorithms. Each bound is
    therefore the largest deviation among several native controls, and the two
    logit tensors are judged together.
    """
    if (not _well_formed(candidate) or not isinstance(controls, list) or len(controls) < CONTROLS
            or not all(_well_formed(control) for control in controls)):
        raise ValueError("malformed training comparison statistics")
    for name, stats in (("candidate", candidate), *(("native control", item) for item in controls)):
        if stats["loss_ratio"] > 1 or stats["gradient_worst_ratio"] > 1:
            raise ValueError(f"{name} loss or gradients exceed the fixed native tolerance")
    if any(control["parameters"]["worst_ratio"] <= 0 for control in controls):
        raise ValueError("a native control did not change cuBLAS summation order")
    logit_bound = {key: max(control["logits"][name][key] for control in controls for name in LOGITS)
                   for key in ("worst_ratio", "relative_l2")}
    for name in LOGITS:
        actual = candidate["logits"][name]
        if actual["worst_ratio"] > 1 and any(actual[key] > margin * logit_bound[key]
                                             for key in logit_bound):
            raise ValueError(f"{name} deviation exceeds native algorithm variance")
    parameter_bound = {key: max(control["parameters"][key] for control in controls)
                       for key in PARAMETER_STATISTICS}
    exceeded = [key for key in PARAMETER_STATISTICS
                if candidate["parameters"][key] > margin * parameter_bound[key]]
    if exceeded:
        raise ValueError(f"updated-parameter deviation exceeds native algorithm variance: {exceeded}")
    return {"criterion": "strict loss and gradients; logits and updated parameters within the "
                         "largest deviation of several native cuBLAS algorithm controls",
            "margin": margin, "rtol": RTOL, "atol": ATOL, "candidate": candidate,
            "controls": controls, "logit_bound": logit_bound, "parameter_bound": parameter_bound}


def compare(reference, controls, candidate):
    """Load the snapshot directories and return the verdict (requires torch)."""
    import torch

    def load(directory):
        return torch.load(directory / "snapshot.pt", map_location="cpu", weights_only=True)

    expected = load(reference)
    return verdict(statistics(load(candidate), expected),
                   [statistics(load(control), expected) for control in controls])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate"):
        parser.add_argument(f"--{name}", type=pathlib.Path, required=True)
    parser.add_argument("--control", type=pathlib.Path, action="append", required=True)
    args = parser.parse_args()
    try:
        report = {"status": "ok", **compare(args.reference, args.control, args.candidate)}
    except Exception as error:
        report = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    print(json.dumps(report))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
