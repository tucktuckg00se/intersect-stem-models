"""Converts a stem model from ONNX to a native Core ML ML Program (.mlpackage), fp32, same inputs/outputs.

Route: ONNX -> constant folding (ONNX Runtime, basic level: standard ONNX only) -> PyTorch (onnx2torch)
-> torch.jit.trace -> coremltools. Checks the PyTorch copy against ONNX Runtime before converting.

usage: python convert_coreml.py <model.onnx> <out.mlpackage> <input shape, e.g. 1,690,8196> [--no-step-checks]

--no-step-checks skips the ONNX Runtime run after each graph rewrite (each one is a full inference); the
final PyTorch-vs-ONNX Runtime check still covers them all. Use it for the big models (MVSep Mega 53).
Only one model copy is alive at a time, and the work folder follows TMPDIR: point it at a disk.
"""
import atexit, gc, os, shutil, sys, tempfile
import numpy as np
import onnx
import onnxruntime as ort
import torch
import coremltools as ct
from onnx import numpy_helper
from onnx2torch import convert
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # scripts/, for directml.*
import onnx2torch_lstm  # noqa: F401  (registers the LSTM converter)
import onnx2torch_stft  # noqa: F401  (registers the STFT converter)
from directml.graphinfo import GraphInfo
from directml.istft import rewrite_convtranspose_1d
from fp16_weights import PASS_NAME as FP16_EXACT_WEIGHTS, put_back_weights, take_fp16_weights


def snr_db(ref, test):
    err = (ref.astype(np.float64) - test.astype(np.float64))
    return 10 * np.log10((ref.astype(np.float64) ** 2).sum() / max((err ** 2).sum(), 1e-300))


def fix_scalar_unsqueeze_axes(model):
    g = model.graph
    tensors = {i.name: i for i in g.initializer}
    made = {}
    for n in g.node:
        if n.op_type == "Unsqueeze" and len(n.input) > 1 and n.input[1] in tensors and len(tensors[n.input[1]].dims) == 0:
            name = n.input[1] + "__axes1d"
            if name not in made:
                made[name] = numpy_helper.from_array(numpy_helper.to_array(tensors[n.input[1]]).reshape(1), name)
                g.initializer.append(made[name])
            n.input[1] = name
    return model


def drop_trailing_empty_inputs(model):
    """Removes unused optional inputs at the end of a node ("" names, e.g. Clip with only a min): onnx2torch
    looks "" up as a constant and fails. ONNX treats a missing trailing input and "" the same."""
    count = 0
    for n in model.graph.node:
        while len(n.input) and n.input[-1] == "":
            n.input.pop()
            count += 1
    return count


def reciprocal_to_div(model):
    """Reciprocal(x) -> Div(1, x). coremltools maps a reciprocal to MIL `inverse`, which adds epsilon 1e-4."""
    g = model.graph
    count = 0
    for n in g.node:
        if n.op_type == "Reciprocal":
            one = n.name + "__one" if n.name else f"__reciprocal_one_{count}"
            g.initializer.append(numpy_helper.from_array(np.array(1.0, dtype=np.float32), one))
            n.op_type = "Div"
            n.input.insert(0, one)
            count += 1
    return count


REDUCE_OPS = {"ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL1", "ReduceL2",
              "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare"}   # ReduceSum already takes axes as an input in 13


def downgrade_to_opset17(model):
    """Rewrites the opset-18 forms onnx2torch can't read into their opset-13..17 equivalents (same math)."""
    from onnx import helper, shape_inference
    g = model.graph
    consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    shapes = {}
    for v in shape_inference.infer_shapes(model).graph.value_info:
        shapes[v.name] = [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
    for v in list(g.input) + list(g.output):
        shapes[v.name] = [d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim]
    for n in g.node:
        attrs = {a.name: a for a in n.attribute}
        if n.op_type in REDUCE_OPS:
            if len(n.input) > 1 and n.input[1]:
                if n.input[1] not in consts:
                    raise RuntimeError(f"{n.name}: reduce axes aren't constant")
                n.attribute.append(helper.make_attribute("axes", [int(a) for a in consts[n.input[1]].reshape(-1)]))
                del n.input[1:]
            if "noop_with_empty_axes" in attrs:
                if attrs["noop_with_empty_axes"].i:
                    raise RuntimeError(f"{n.name}: noop_with_empty_axes isn't in opset 17")
                n.attribute.remove(attrs["noop_with_empty_axes"])
        elif n.op_type == "Split" and "num_outputs" in attrs:
            axis = attrs["axis"].i if "axis" in attrs else 0
            dims = shapes.get(n.input[0])
            if not dims or dims[axis] is None:
                raise RuntimeError(f"{n.name}: Split input size unknown")
            k = attrs["num_outputs"].i
            size = dims[axis]; part = -(-size // k)
            sizes = [part] * (k - 1) + [size - part * (k - 1)]
            name = n.name + "__split_sizes"
            g.initializer.append(numpy_helper.from_array(np.array(sizes, dtype=np.int64), name))
            n.input.append(name)
            n.attribute.remove(attrs["num_outputs"])
        elif n.op_type == "Reshape" and "allowzero" in attrs and attrs["allowzero"].i:
            # allowzero only changes how a 0 in the target shape is read; without a 0 it does nothing.
            if n.input[1] not in consts or (consts[n.input[1]] == 0).any():
                raise RuntimeError(f"{n.name}: Reshape allowzero=1 with a zero or unknown shape")
            n.attribute.remove(attrs["allowzero"])
        elif n.op_type == "Pad" and len(n.input) > 3 and n.input[3]:
            raise RuntimeError(f"{n.name}: Pad with axes isn't in opset 17")
        elif n.op_type in ("ScatterND", "ScatterElements") and "reduction" in attrs and attrs["reduction"].s in (b"max", b"min"):
            raise RuntimeError(f"{n.name}: {n.op_type} max/min reduction isn't in opset 17")
    for o in model.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 17
    return model


def replace_istft_convtranspose(model, work, in_name, x):
    """iSTFT ConvTranspose -> MatMul + overlap-add (scripts/directml/istft.py, same output). The transposed
    convolution is extremely slow on GPUs at these sizes: MVSep Mega 53 took 27 minutes a segment on an M5 Ultra
    (INTERSECT issue 68). Its input sizes come from one ONNX Runtime run, as static inference can't find them."""
    g = model.graph
    names = [n.input[0] for n in g.node if n.op_type == "ConvTranspose"]
    if not names:
        return 0
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    del probe.graph.output[:]   # only the steps before the transposed convolutions run
    probe.graph.output.extend(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None) for n in names)
    path = os.path.join(work, "sizes.onnx")
    onnx.save(probe, path)
    del probe
    gc.collect()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.enable_cpu_mem_arena = False
    session = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    sizes = [list(y.shape) for y in session.run(names, {in_name: x})]
    del session
    os.remove(path)
    gc.collect()
    count = rewrite_convtranspose_1d(model, GraphInfo(model, {n: (onnx.TensorProto.FLOAT, d) for n, d in zip(names, sizes)}))
    print(f"replaced {count} of {len(names)} transposed convolutions (input sizes {sizes})", flush=True)
    if count != len(names):
        raise RuntimeError("a transposed convolution couldn't be replaced")
    return count


def run_onnx(path, in_name, x):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.enable_cpu_mem_arena = False   # the arena holds on to the peak; these are one-off runs
    session = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    y = session.run(None, {in_name: x})[0]
    del session
    gc.collect()
    return y


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    step_checks = "--no-step-checks" not in sys.argv
    src, out, shape = args[0], args[1], [int(v) for v in args[2].split(",")]
    work = tempfile.mkdtemp(prefix="coreml-convert-")
    atexit.register(shutil.rmtree, work, True)   # it holds full model copies
    folded = os.path.join(work, "folded.onnx")

    probe = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
    in_name, out_name = probe.get_inputs()[0].name, probe.get_outputs()[0].name
    del probe
    gc.collect()
    x = (np.random.default_rng(63).standard_normal(shape) * 0.1).astype(np.float32)
    ref = run_onnx(src, in_name, x)
    print(f"input {in_name} {shape}, output {out_name} {list(ref.shape)}", flush=True)

    # Constant folding (ONNX Runtime, basic level), with fp16 weights kept out of it (see fp16_weights.py).
    source = onnx.load(src)
    hidden = take_fp16_weights(source)
    fold_input = src
    if hidden:
        fold_input = os.path.join(work, "without_fp16_weights.onnx")
        onnx.save(source, fold_input)
        print(f"{len(hidden)} fp16 weights kept out of constant folding", flush=True)
    del source
    gc.collect()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = folded
    so.log_severity_level = 3
    ort.InferenceSession(fold_input, so, providers=["CPUExecutionProvider"])   # writes folded.onnx
    model = onnx.load(folded)
    if hidden:
        put_back_weights(model, hidden)
        del hidden
        gc.collect()
    model = fix_scalar_unsqueeze_axes(model)
    opset = next(o.version for o in model.opset_import if o.domain in ("", "ai.onnx"))
    if opset > 17 or any(n.op_type == "Reshape" for n in model.graph.node):   # opset-18 forms, allowzero
        model = downgrade_to_opset17(model)
        if step_checks:
            down = os.path.join(work, "opset17.onnx")
            onnx.save(model, down)
            y17 = run_onnx(down, in_name, x)
            print(f"opset {opset} -> 17 rewrite vs original: {'bit-identical' if np.array_equal(ref, y17) else f'SNR {snr_db(ref, y17):.1f} dB'}", flush=True)
            del y17
    if replace_istft_convtranspose(model, work, in_name, x) and step_checks:
        istft = os.path.join(work, "istft.onnx")
        onnx.save(model, istft)
        yi = run_onnx(istft, in_name, x)
        print(f"iSTFT rewrite vs original: {'bit-identical' if np.array_equal(ref, yi) else f'SNR {snr_db(ref, yi):.1f} dB'}", flush=True)
        del yi
    for i, n in enumerate(model.graph.node):   # node names become module names: avoid clashes like "to"
        n.name = f"n{i}_{n.op_type}"
    dropped = drop_trailing_empty_inputs(model)
    if dropped:
        print(f"dropped {dropped} unused trailing optional inputs", flush=True)
    converted = reciprocal_to_div(model)
    if converted and step_checks:
        rdiv = os.path.join(work, "rdiv.onnx")
        onnx.save(model, rdiv)
        yr = run_onnx(rdiv, in_name, x)
        print(f"{converted} Reciprocal -> Div(1, x) vs original: SNR {snr_db(ref, yr):.1f} dB", flush=True)
        del yr
    torch_model = convert(model).eval()
    del model
    gc.collect()
    with torch.no_grad():
        y = torch_model(torch.from_numpy(x))
    y = (y[0] if isinstance(y, (tuple, list)) else y).numpy()
    print(f"PyTorch copy vs ONNX Runtime: SNR {snr_db(ref, y):.1f} dB, max abs error {np.abs(ref - y).max():.2e}", flush=True)
    del y
    gc.collect()

    with torch.no_grad():
        traced = torch.jit.trace(torch_model, torch.from_numpy(x), check_trace=False)
    del torch_model
    gc.collect()
    pipeline = ct.PassPipeline.DEFAULT
    pipeline.append_pass(FP16_EXACT_WEIGHTS)   # last: fp16-valued weights stay fp16 in the package
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name=in_name, shape=shape, dtype=np.float32)],
        outputs=[ct.TensorType(name=out_name, dtype=np.float32)],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_AND_GPU,
        minimum_deployment_target=ct.target.macOS13,
        pass_pipeline=pipeline,
    )
    mlmodel.short_description = os.path.basename(src) + " (fp32 ML Program, converted from ONNX)"
    mlmodel.save(out)
    ops = {}
    for f in mlmodel._spec.mlProgram.functions.values():
        for block in f.block_specializations.values():
            for op in block.operations:
                ops[op.type] = ops.get(op.type, 0) + 1
    print(f"saved {out}: {sum(ops.values())} MIL ops; most common: {sorted(ops.items(), key=lambda kv: -kv[1])[:12]}")
    np.save(os.path.join(os.path.dirname(os.path.abspath(out)), os.path.basename(out) + ".ref_input.npy"), x)
    np.save(os.path.join(os.path.dirname(os.path.abspath(out)), os.path.basename(out) + ".ref_output.npy"), ref)


if __name__ == "__main__":
    main()
