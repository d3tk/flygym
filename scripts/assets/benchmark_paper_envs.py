"""Benchmark an unchanged paper environment in its original MuJoCo 3.9 runtime."""

import argparse
import collections
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np


def memory():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    values = [int(v) for v in result.stdout.splitlines()]
    assert len(values) == 1, "Use one exclusive GPU"
    return values[0]


def run(repo, package, profile, worlds, output, blocks=3, steps=50, warmup=5):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    repo = repo.resolve()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    prefix = "autonomous_drosophila.flygym." if package == "full" else ""
    print("IMPORTS", package, profile, worlds, flush=True)
    from hydra import initialize_config_dir, compose
    from omegaconf import OmegaConf
    import torch
    import warp as wp

    torch.set_num_threads(8)
    config_dir = repo / (
        "autonomous_drosophila/flygym/configs" if package == "full" else "configs"
    )
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="configs",
            overrides=[f"envs={profile}", "seed=0", "wandb.enabled=false"],
        )
    config.envs.env_num = worlds
    (output / "resolved.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    make = importlib.import_module(prefix + "envs.warp").make_flygym_warp_vec_env
    baseline = memory()
    samples = []
    errors = []
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.current.graphics",
            "--format=csv,noheader,nounits",
            "--loop-ms=250",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def collect():
        for line in monitor.stdout:
            try:
                samples.append(
                    [time.perf_counter(), *[float(v.strip()) for v in line.split(",")]]
                )
            except ValueError:
                errors.append(line.strip())

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        print("CONSTRUCT", package, profile, worlds, flush=True)
        env = make(config.envs, num_envs=worlds, layout_seed_base=0)
        obs = env.reset()
        wp.synchronize()
        startup = time.perf_counter() - start
        assert env.runner.sim.mjw_data.nworld == worlds
        for key, value in obs.items():
            assert value.shape[0] == worlds and np.isfinite(value).all(), key
        rng = np.random.default_rng(390)

        def step():
            nonlocal obs
            result = env.step(rng.integers(0, env.action_space.n, size=worlds))
            wp.synchronize()
            obs, rewards, dones, infos = result
            return dones, infos

        for _ in range(warmup):
            step()
        resident = memory()
        results = []
        failures = collections.Counter()
        done_count = 0
        for block in range(blocks):
            elapsed = []
            begin = time.perf_counter()
            for _ in range(steps):
                start = time.perf_counter()
                dones, infos = step()
                elapsed.append(time.perf_counter() - start)
                done_count += int(np.count_nonzero(dones))
                for done, info in zip(dones, infos, strict=True):
                    if done:
                        failures[str(info.get("failure_reason"))] += 1
            end = time.perf_counter()
            assert all(np.isfinite(value).all() for value in obs.values())
            results.append(
                dict(
                    block=block,
                    wall_s=end - begin,
                    decisions_per_second=worlds * steps / (end - begin),
                    batch_decision_ms_median=float(np.median(elapsed) * 1000),
                    batch_decision_ms_p95=float(np.percentile(elapsed, 95) * 1000),
                    batch_step_s=elapsed,
                    vram_resident_mib=memory(),
                    telemetry=[s[1:] for s in samples if begin <= s[0] <= end],
                )
            )
            print(
                "BLOCK",
                profile,
                worlds,
                results[-1]["decisions_per_second"],
                flush=True,
            )
        start_reset = time.perf_counter()
        env.reset()
        wp.synchronize()
        reset_s = time.perf_counter() - start_reset
        runner = env.runner
        eye = []
        for i in range(10 + 30):
            runner._vision_readouts_valid = False
            wp.synchronize()
            start = time.perf_counter()
            runner._refresh_vision_readouts()
            wp.synchronize()
            if i >= 10:
                eye.append(time.perf_counter() - start)
        assert eye and all(np.isfinite(eye))
        model = runner.sim.mj_model
        summary = dict(
            package=package,
            profile=profile,
            worlds=worlds,
            seed=0,
            blocks=results,
            startup_s=startup,
            warmup_decisions=warmup,
            measured_batch_decisions=blocks * steps,
            decision_dt=runner.config.decision_steps * runner.config.timestep,
            physics_steps_per_decision=runner.config.decision_steps,
            env_decisions_per_second=worlds
            * steps
            * blocks
            / sum(r["wall_s"] for r in results),
            vram_baseline_mib=baseline,
            vram_after_warmup_mib=resident,
            vram_peak_observed_mib=max(s[1] for s in samples),
            full_reset_s=reset_s,
            completed_episodes=done_count,
            termination_reasons=dict(failures),
            eye_camera_resolution=[
                int(runner._retina.ncols),
                int(runner._retina.nrows),
            ],
            observation_shapes={k: list(v.shape) for k, v in obs.items()},
            eye_pipeline_batch_ms_mean=float(np.mean(eye) * 1000),
            eye_pipeline_world_observations_per_second=worlds / float(np.mean(eye)),
            eye_pipeline_s=sum(eye),
            eye_pipeline_seconds=eye,
            eye_pipeline_scope="Frozen state: BVH refit, two eye renders, ommatidia and pixel reduction; GPU only, no NumPy readback",
            ngeom=model.ngeom,
            nmesh=model.nmesh,
            ntex=model.ntex,
            versions={
                n: importlib.metadata.version(n)
                for n in [
                    "flygym",
                    "mujoco",
                    "mujoco-warp",
                    "warp-lang",
                    "torch",
                    "stable-baselines3",
                ]
            },
            scope="Unchanged paper VecEnv collection with seeded random actions, physics, vision/odor/proprioception, reward bookkeeping and automatic resets; no policy inference, PPO or IDM updates",
        )
        (output / "result.json").write_text(json.dumps(summary, indent=2))
        env.close()
        print(
            "DONE",
            profile,
            worlds,
            summary["env_decisions_per_second"],
            summary["vram_peak_observed_mib"],
            flush=True,
        )
    finally:
        monitor.terminate()
        thread.join(timeout=5)
        monitor.wait(timeout=5)
    assert not errors, errors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--package", choices=["release", "full"], required=True)
    p.add_argument(
        "--profile",
        choices=["flygym_odor_navigation", "flygym_intrinsic_exploration"],
        required=True,
    )
    p.add_argument("--worlds", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=5)
    a = p.parse_args()
    assert a.worlds > 0 and a.blocks > 0 and a.steps > 0 and a.warmup >= 0
    run(
        a.repo,
        a.package,
        a.profile,
        a.worlds,
        a.output.resolve(),
        a.blocks,
        a.steps,
        a.warmup,
    )
