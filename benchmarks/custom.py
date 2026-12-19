"""Optional A16-specific experiments using the locally built HTP handoff server."""

from speed import trial, strict, out
from pathlib import Path
import os
import re

lab = Path(os.getenv("ACCEL_ROOT", "../qwen4-cpu/accel-research")).resolve()
htp = lab / "linux-arm64-snapdragon/llama-b12973/lib"
env = dict(
    os.environ,
    LD_LIBRARY_PATH=f"{lab}/unified-build/bin:{lab}/fastrpc-src/src/.libs:{htp}",
    ADSP_LIBRARY_PATH=f"{htp};{lab}/asus-firmware/QualcommBSP/NPU/qcnspmcdm8480/CDSP",
)
binary = str(lab / "unified-accel/llama-server")
if __name__ == "__main__":
    trial("stock-before", extra=strict)
    for i in (1, 2):
        trial(
            f"neon{i}",
            extra=strict,
            server_env=dict(os.environ, LD_PRELOAD=str((out / "q5.so").resolve())),
        )
    trial("stock-after", extra=strict)
    for name, device, handoff in [
        ("unifiedCPU", "none", 0),
        ("adrenoProj", "Vulkan0", 0),
        ("hexProj", "HTP0", 0),
        ("hexSplit", "HTP0", 1),
    ]:
        # Only the patched HTP path supports direct CPU access to the shared buffers.
        args = strict + " --no-repack --device " + device
        if device != "none":
            args += (
                r" -ot blk\.[0-9]+\.(attn_q|attn_k|attn_v|attn_output|ssm_out)\.weight="
                + device
            )
        row = trial(
            name,
            extra=args,
            binary=binary,
            server_env=dict(env, LLAMA_UNIFIED_CPU_DECODE=str(handoff)),
        )
        if row and device != "none":
            text = (out / f"{name}.log").read_text(errors="replace")
            placement = re.findall(
                device + r"\s+model buffer size\s*=\s*([0-9.]+)", text
            )
            print(name, "device MiB", placement, flush=True)
