"""
Batch evaluator for handwritten / auto-generated expert scripts.

Runs the env's play_once() over N seeds without saving trajectory data and
records, per task, how many seeds:
  - planned successfully
  - passed check_success
  - failed with each named sub-condition
  - threw an exception

Usage:
    python script/run_expert_eval.py \\
        --tasks place_object_stabilized_basket open_microwave_place_food \\
        --task_config demo_clean \\
        --episodes 100 \\
        --label handwritten \\
        --output eval_results/handwritten.json

Compare two runs (e.g. handwritten vs auto-gen) by pointing --output at
different JSON files and diffing the summaries.
"""

import sys
import os
import json
import time
import importlib
import traceback
from argparse import ArgumentParser
from collections import Counter

sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

import yaml

# Match collect_data.py imports.
import sapien.core as sapien  # noqa: F401
from envs import *  # noqa: F401,F403
from envs._GLOBAL_CONFIGS import CONFIGS_PATH


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def get_embodiment_config(robot_file):
    with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def build_args(task_name, task_config):
    config_path = f"./task_config/{task_config}.yml"
    with open(config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    args["task_name"] = task_name

    embodiment_type = args["embodiment"]
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def _file(name):
        return types[name]["file_path"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = _file(embodiment_type[0])
        args["right_robot_file"] = _file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = _file(embodiment_type[0])
        args["right_robot_file"] = _file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment must have 1 or 3 entries")

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        args["embodiment_name"] = str(embodiment_type[0])
    else:
        args["embodiment_name"] = f"{embodiment_type[0]}+{embodiment_type[1]}"

    args["task_config"] = task_config
    args["save_path"] = os.path.join(args["save_path"], task_name, task_config + "_eval")
    args["save_data"] = False
    args["collect_data"] = False
    args["need_plan"] = True
    args["render_freq"] = 0
    args["eval_video_log"] = False
    return args


def evaluate_task(task_name, task_config, episodes, base_seed=0):
    task = class_decorator(task_name)
    args = build_args(task_name, task_config)

    summary = {
        "task_name": task_name,
        "task_config": task_config,
        "episodes_attempted": 0,
        "plan_success": 0,
        "check_success": 0,
        "exception": 0,
        "failure_modes": Counter(),
        "exception_types": Counter(),
        "min_check_values": {},
        "wall_seconds": 0.0,
    }

    t0 = time.time()
    for offset in range(episodes):
        seed = base_seed + offset
        summary["episodes_attempted"] += 1
        try:
            task.setup_demo(now_ep_num=offset, seed=seed, **args)
            task.play_once()

            plan_ok = bool(task.plan_success)
            if plan_ok:
                summary["plan_success"] += 1
            else:
                summary["failure_modes"]["plan_fail"] += 1

            success = bool(plan_ok and task.check_success())
            if success:
                summary["check_success"] += 1
            elif plan_ok:
                info = getattr(task, "last_check_info", {}) or {}
                logged_any = False
                for key, val in info.items():
                    if isinstance(val, bool) and not val:
                        summary["failure_modes"][f"check_fail::{key}"] += 1
                        logged_any = True
                    elif isinstance(val, (int, float)):
                        cur = summary["min_check_values"].get(key)
                        summary["min_check_values"][key] = (
                            float(val) if cur is None else min(cur, float(val))
                        )
                if not logged_any:
                    summary["failure_modes"]["check_fail::unknown"] += 1

            task.close_env()
        except Exception as e:
            summary["exception"] += 1
            summary["exception_types"][type(e).__name__] += 1
            summary["failure_modes"][f"exception::{type(e).__name__}"] += 1
            try:
                task.close_env()
            except Exception:
                pass
            traceback.print_exc()

    summary["wall_seconds"] = time.time() - t0
    summary["plan_success_rate"] = summary["plan_success"] / max(1, summary["episodes_attempted"])
    summary["check_success_rate"] = summary["check_success"] / max(1, summary["episodes_attempted"])
    summary["failure_modes"] = dict(summary["failure_modes"])
    summary["exception_types"] = dict(summary["exception_types"])
    return summary


def main():
    parser = ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--task_config", default="demo_clean")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--base_seed", type=int, default=0)
    parser.add_argument("--label", default="handwritten",
                        help="free-form tag stored in the result JSON")
    parser.add_argument("--output", default=None,
                        help="path to write JSON; if omitted, prints to stdout")
    args = parser.parse_args()

    results = {
        "label": args.label,
        "task_config": args.task_config,
        "episodes": args.episodes,
        "base_seed": args.base_seed,
        "per_task": {},
    }
    for t in args.tasks:
        print(f"\n=== Evaluating {t} (label={args.label}) ===")
        results["per_task"][t] = evaluate_task(
            t, args.task_config, args.episodes, args.base_seed
        )
        print(json.dumps(results["per_task"][t], indent=2))

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote: {args.output}")
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
