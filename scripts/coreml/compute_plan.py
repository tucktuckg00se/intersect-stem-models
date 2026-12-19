"""Says which chip Core ML picks for each step of a package, and how the estimated cost splits. macOS 14.4+.

usage: python compute_plan.py <model.mlpackage> [...]"""
import collections, sys
import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan


def summarise(path, units=ct.ComputeUnit.CPU_AND_GPU):
    model = ct.models.MLModel(path, compute_units=units)   # keep it: its compiled copy goes away with it
    plan = MLComputePlan.load_from_path(path=model.get_compiled_model_path(), compute_units=units)
    picked, can, cost = collections.Counter(), collections.Counter(), collections.Counter()
    for f in plan.model_structure.program.functions.values():
        for op in f.block.operations:
            use = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if use is None:
                continue
            chip = type(use.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
            kind = op.operator_name.split(".")[-1]
            picked[(kind, chip)] += 1
            can[(kind, "+".join(sorted(type(d).__name__.replace("ML", "").replace("ComputeDevice", "") for d in use.supported_compute_devices)))] += 1
            c = plan.get_estimated_cost_for_mlprogram_operation(op)
            cost[(kind, chip)] += c.weight if c else 0.0
    return picked, can, cost


if __name__ == "__main__":
    for path in sys.argv[1:]:
        picked, can, cost = summarise(path)
        chips = collections.Counter()
        for (_, chip), n in picked.items():
            chips[chip] += n
        print(f"PLAN {path.split('/')[-1]}: steps per chip {dict(chips)}")
        for (kind, chip), c in cost.most_common(8):
            print(f"  {kind:18s} on {chip:4s} x{picked[(kind, chip)]:5d}  {100 * c:5.1f}% of the estimated cost")
        for (kind, chip), n in picked.items():
            if "transpose" in kind and "conv" in kind:
                print(f"  -> {kind}: picked {chip}, could run on {[k[1] for k in can if k[0] == kind]}")
