"""mars_hctlass_dsl.runtime — compile + launch bridge.

Two execution modes:
  * ``LocalMarsRuntime``  — running ON a Mars machine: compile with htcc
    directly, load the .so with ctypes, launch on torch streams.
  * ``RemoteMarsRuntime`` — driving a Mars machine over ssh (control channel):
    sync sources, compile remotely, run a generated runner script remotely.

Compile line (proven on Mars GPU, SDK 3.10.2.6):
    htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w \
        -I<vendored-or-SDK cute/hctlass includes> src.cpp -o lib.so -shared
with HTCC_TOOLCHAIN_PROGRAM_TIMEOUT set to avoid arch-probe hangs.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Sequence

__all__ = ["CompileError", "MarsCompileConfig", "compile_local",
           "LocalMarsRuntime", "RemoteMarsRuntime", "load_launcher"]


class CompileError(RuntimeError):
    pass


@dataclass
class MarsCompileConfig:
    hpcc_path: str = "/opt/hpcc"
    # header roots providing cute/ + hctlass/ (SDK or vendored FA2 tree)
    include_dirs: Sequence[str] = ()
    extra_flags: Sequence[str] = ()
    opt: str = "-O2"
    std: str = "-std=c++17"
    htcc_timeout_s: int = 3  # HTCC_TOOLCHAIN_PROGRAM_TIMEOUT (arch probe guard)

    def htcc(self) -> str:
        return os.path.join(self.hpcc_path, "htgpu_llvm", "bin", "htcc")

    def command(self, src: str, out: str) -> List[str]:
        cmd = [self.htcc(), "-x", "hpcc", self.opt, self.std,
               "--compiler-options", "-fPIC", "-w"]
        for d in self.include_dirs:
            cmd += ["-I", d]
        cmd += list(self.extra_flags)
        cmd += [src, "-o", out, "-shared"]
        return cmd


def compile_local(src_path: str, out_path: str, cfg: MarsCompileConfig,
                  env_extra: Optional[dict] = None) -> None:
    cmd = cfg.command(src_path, out_path)
    env = dict(os.environ)
    env["HTCC_TOOLCHAIN_PROGRAM_TIMEOUT"] = str(cfg.htcc_timeout_s)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0 or not os.path.exists(out_path):
        tail = "\n".join(proc.stderr.splitlines()[-25:])
        raise CompileError(f"htcc failed rc={proc.returncode}\nCMD: {' '.join(cmd)}\n{tail}")


def load_launcher(so_path: str, fn_name: str):
    """ctypes-load an extern "C" launcher from a compiled .so."""
    lib = ctypes.CDLL(so_path)
    fn = getattr(lib, fn_name)
    fn.restype = ctypes.c_int
    return lib, fn


class LocalMarsRuntime:
    """Compile + run on the local (Mars) machine.  Requires torch for tensors."""

    def __init__(self, cfg: Optional[MarsCompileConfig] = None,
                 workdir: Optional[str] = None):
        self.cfg = cfg or MarsCompileConfig()
        self.workdir = workdir or tempfile.mkdtemp(prefix="mhd_")

    def build(self, cu_src: str, tag: str) -> str:
        src = os.path.join(self.workdir, f"{tag}.cu")
        out = os.path.join(self.workdir, f"lib{tag}.so")
        with open(src, "w") as f:
            f.write(cu_src)
        compile_local(src, out, self.cfg)
        return out

    @staticmethod
    def torch_stream() -> int:
        import torch
        return torch.cuda.current_stream().cuda_stream


class RemoteMarsRuntime:
    """Drive a Mars machine over ssh (flaky-SSH tolerant: caller retries).

    This is the control-channel mode used from a dev workstation: sources are
    synced, compiled remotely with htcc, and a runner python script executes
    remotely against the Mars torch install.
    """

    def __init__(self, host: Optional[str] = None,
                 key_path: str = "~/.ssh/id_ed25519",
                 remote_dir: str = "~/cute-dsl-proto",
                 cfg: Optional[MarsCompileConfig] = None,
                 gpu_visible: str = "1"):
        # Host is supplied by the caller (or MARS_HOST env); no hardcoded endpoint.
        self.host = host or os.environ.get("MARS_HOST", "")
        if not self.host:
            raise ValueError("RemoteMarsRuntime requires host=... or MARS_HOST env")
        self.key_path = os.path.expanduser(key_path)
        self.remote_dir = remote_dir
        self.cfg = cfg or MarsCompileConfig()
        self.gpu_visible = gpu_visible

    def _ssh(self, cmd: str, timeout: int = 600) -> subprocess.CompletedProcess:
        ssh = ["ssh", "-F", "/dev/null", "-o", "StrictHostKeyChecking=no",
               "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=25",
               "-i", self.key_path, self.host, cmd]
        return subprocess.run(ssh, capture_output=True, text=True, timeout=timeout)

    def _scp_up(self, local_path: str, remote_name: str) -> None:
        scp = ["scp", "-F", "/dev/null", "-o", "StrictHostKeyChecking=no",
               "-o", "UserKnownHostsFile=/dev/null", "-o", "ConnectTimeout=25",
               "-i", self.key_path, local_path,
               f"{self.host}:{self.remote_dir}/{remote_name}"]
        subprocess.run(scp, capture_output=True, text=True, timeout=120, check=True)

    def ensure_remote_dir(self) -> None:
        self._ssh(f"mkdir -p {self.remote_dir}")

    def compile_remote(self, cu_src: str, tag: str) -> str:
        """Sync a generated .cu, compile remotely, return remote .so path."""
        self.ensure_remote_dir()
        local = os.path.join(tempfile.mkdtemp(prefix="mhd_"), f"{tag}.cu")
        with open(local, "w") as f:
            f.write(cu_src)
        self._scp_up(local, f"{tag}.cu")
        inc = " ".join(f"-I{d}" for d in self.cfg.include_dirs)
        cmd = (f"cd {self.remote_dir} && "
               f"export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT={self.cfg.htcc_timeout_s} && "
               f"{self.cfg.htcc()} -x hpcc {self.cfg.opt} {self.cfg.std} "
               f"--compiler-options -fPIC -w {inc} {tag}.cu -o lib{tag}.so -shared "
               f"2>&1 | tail -5; ls -la lib{tag}.so")
        proc = self._ssh(cmd, timeout=1800)
        if f"lib{tag}.so" not in proc.stdout:
            raise CompileError(f"remote compile failed:\n{proc.stdout}\n{proc.stderr}")
        return f"{self.remote_dir}/lib{tag}.so"

    def run_python_remote(self, script: str, timeout: int = 600) -> str:
        """Run a python script remotely (Mars venv), return stdout."""
        local = os.path.join(tempfile.mkdtemp(prefix="mhd_"), "runner.py")
        with open(local, "w") as f:
            f.write(script)
        self.ensure_remote_dir()
        self._scp_up(local, "runner.py")
        cmd = (f"cd {self.remote_dir} && export CUDA_VISIBLE_DEVICES={self.gpu_visible} && "
               f"timeout {timeout} $FA_VENV/bin/python runner.py 2>&1")
        proc = self._ssh(cmd, timeout=timeout + 120)
        return proc.stdout