"""Parallel batch execution engine for OpenCourant / OpenRadioss decks (Docker or native Linux)."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class RunExecStatus:
    """Execution result for a single OpenCourant solver invocation."""

    run_id: str
    run_dir: Path
    return_code: int
    stdout_tail: str
    stderr_tail: str


def _discover_run_dirs(doe_dir: Path) -> list[Path]:
    return sorted(p for p in doe_dir.iterdir() if p.is_dir() and p.name.startswith("run_"))


def _run_single_local(
    run_dir: Path,
    job_name: str,
    threads: int,
    opencourant_bin_dir: Path | None,
) -> RunExecStatus:
    """Execute Starter + Engine (+ optional th_to_csv / anim_to_vtk) natively on Linux."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    if opencourant_bin_dir is not None:
        env["PATH"] = f"{opencourant_bin_dir}:{env.get('PATH', '')}"

    starter = shutil.which("starter_linux64_gf", path=env["PATH"]) or "starter_linux64_gf"
    engine = shutil.which("engine_linux64_gf_ompi", path=env["PATH"]) or "engine_linux64_gf"

    cmd = (
        f'"{starter}" -i {job_name}_0000.rad -np 1 && '
        f'"{engine}" -i {job_name}_0001.rad -nt {threads} && '
        f"(command -v th_to_csv >/dev/null 2>&1 && th_to_csv {job_name}T01 || true)"
    )
    proc = subprocess.run(
        ["bash", "-lc", cmd],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return RunExecStatus(
        run_id=run_dir.name,
        run_dir=run_dir,
        return_code=proc.returncode,
        stdout_tail="\n".join(proc.stdout.splitlines()[-15:]),
        stderr_tail="\n".join(proc.stderr.splitlines()[-15:]),
    )


def _run_single_docker(
    run_dir: Path,
    job_name: str,
    threads: int,
    docker_image: str,
    platform: str | None,
) -> RunExecStatus:
    """Execute Starter + Engine inside the OpenCourant Linux container (Docker / OrbStack)."""
    inner_cmd = (
        f"OMP_NUM_THREADS={threads} starter_linux64_gf -i /work/{job_name}_0000.rad -np 1 && "
        f"OMP_NUM_THREADS={threads} engine_linux64_gf_ompi -i /work/{job_name}_0001.rad -nt {threads} && "
        f"(command -v th_to_csv >/dev/null 2>&1 && th_to_csv /work/{job_name}T01 || true)"
    )
    docker_cmd = ["docker", "run", "--rm"]
    if platform:
        docker_cmd.extend(["--platform", platform])
    docker_cmd.extend(["-v", f"{run_dir.resolve()}:/work", "-w", "/work", docker_image, inner_cmd])

    proc = subprocess.run(
        docker_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    return RunExecStatus(
        run_id=run_dir.name,
        run_dir=run_dir,
        return_code=proc.returncode,
        stdout_tail="\n".join(proc.stdout.splitlines()[-15:]),
        stderr_tail="\n".join(proc.stderr.splitlines()[-15:]),
    )


def run_doe_batch(
    doe_dir: Path,
    backend: Literal["docker", "local", "dry_run"] = "docker",
    max_workers: int = 2,
    threads_per_run: int = 2,
    job_name: str = "crashbox",
    docker_image: str = "cfk-opencourant:latest",
    docker_platform: str | None = "linux/amd64",
    opencourant_bin_dir: Path | None = None,
) -> list[RunExecStatus]:
    """Run all generated OpenCourant decks in parallel and collect execution statuses."""
    run_dirs = _discover_run_dirs(doe_dir)
    if backend == "dry_run":
        statuses: list[RunExecStatus] = []
        for rd in run_dirs:
            ok = (rd / f"{job_name}_0000.rad").exists() and (rd / f"{job_name}_0001.rad").exists()
            statuses.append(
                RunExecStatus(
                    run_id=rd.name,
                    run_dir=rd,
                    return_code=0 if ok else 1,
                    stdout_tail="dry_run: starter & engine decks verified"
                    if ok
                    else "dry_run: missing .rad decks",
                    stderr_tail="",
                )
            )
        return statuses

    if backend == "docker" and shutil.which("docker") is None:
        raise RuntimeError(
            "Docker runtime not found in PATH. Install OrbStack (https://orbstack.dev) or Docker Desktop, "
            "or run the DoE campaign on Google Colab using notebooks/colab_run_and_train.ipynb."
        )

    results: list[RunExecStatus] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = []
        for rd in run_dirs:
            if backend == "docker":
                futures.append(
                    pool.submit(
                        _run_single_docker,
                        rd,
                        job_name,
                        threads_per_run,
                        docker_image,
                        docker_platform,
                    )
                )
            else:
                futures.append(
                    pool.submit(
                        _run_single_local,
                        rd,
                        job_name,
                        threads_per_run,
                        opencourant_bin_dir,
                    )
                )
        for fut in as_completed(futures):
            results.append(fut.result())

    return sorted(results, key=lambda r: r.run_id)
