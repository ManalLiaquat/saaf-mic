"""Checkpoint -> Core ML. usage: convert.py model_120.ckpt.best OUTPUT_DIR"""
import shutil, sys
import coremltools as ct, numpy as np, torch
from dfn3_stream import TwoFrames, load

m = TwoFrames(load(sys.argv[1])[0]).eval()
ex = (torch.zeros(1, 1, 4, 32), torch.zeros(1, 2, 8, 96), torch.zeros(1, 1280, 1, 1))
with torch.no_grad():
    tr = torch.export.export(m, ex).run_decompositions({})
f16 = np.float16
ml = ct.convert(tr, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE,
                inputs=[ct.TensorType(n, x.shape, dtype=f16) for n, x in zip(("erb", "spec", "h"), ex)],
                outputs=[ct.TensorType(n, dtype=f16) for n in ("mask", "coefs", "lsnr", "h_out")])
ml.author = "Hendrik Schroeter (DeepFilterNet3); streaming conversion for Saaf Mic"
ml.license = "MIT OR Apache-2.0"
ml.short_description = "DeepFilterNet3, two 10 ms frames per call, explicit state"
out = sys.argv[2]
ml.save(f"{out}/DeepFilterNet3Stream.mlpackage")
shutil.rmtree(f"{out}/DeepFilterNet3Stream.mlmodelc", ignore_errors=True)
print(ct.models.utils.compile_model(f"{out}/DeepFilterNet3Stream.mlpackage", f"{out}/DeepFilterNet3Stream.mlmodelc"))
