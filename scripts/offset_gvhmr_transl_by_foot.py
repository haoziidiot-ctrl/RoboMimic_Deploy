#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import pathlib
import sys
import types

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SMPL_UTILS_PATH = REPO_ROOT / "general_motion_retargeting" / "utils" / "smpl.py"

# Create a minimal package structure to satisfy intra-package imports without
# executing general_motion_retargeting/__init__.py.
pkg = types.ModuleType("general_motion_retargeting")
pkg.__path__ = [str(REPO_ROOT / "general_motion_retargeting")]
sys.modules.setdefault("general_motion_retargeting", pkg)
utils_pkg = types.ModuleType("general_motion_retargeting.utils")
utils_pkg.__path__ = [str(REPO_ROOT / "general_motion_retargeting" / "utils")]
sys.modules.setdefault("general_motion_retargeting.utils", utils_pkg)

spec = importlib.util.spec_from_file_location("gmr_smpl_utils", SMPL_UTILS_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Failed to load {SMPL_UTILS_PATH}")
smpl_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smpl_utils)

get_gvhmr_data_offline_fast = smpl_utils.get_gvhmr_data_offline_fast
load_gvhmr_pred_file = smpl_utils.load_gvhmr_pred_file


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export GVHMR joint XYZ CSV and offset smpl_params_global.transl by per-frame "
            "min(left_foot, right_foot) along a chosen axis."
        )
    )
    parser.add_argument(
        "--gvhmr_pred_file",
        required=True,
        help="Path to GVHMR prediction .pt file (hmr4d_results.pt).",
    )
    parser.add_argument(
        "--out_pt",
        required=True,
        help="Output GVHMR .pt path with adjusted transl.",
    )
    parser.add_argument(
        "--out_csv",
        default=None,
        help="Optional output joint XYZ CSV path.",
    )
    parser.add_argument(
        "--tgt_fps",
        type=float,
        default=30.0,
        help="Target FPS for joint export (default: 30).",
    )
    parser.add_argument(
        "--smplx_folder",
        default="assets/body_models",
        help="Path to SMPL-X body model folder.",
    )
    parser.add_argument(
        "--left_joint",
        default="left_foot",
        help="Left foot joint name (default: left_foot).",
    )
    parser.add_argument(
        "--right_joint",
        default="right_foot",
        help="Right foot joint name (default: right_foot).",
    )
    parser.add_argument(
        "--foot_axis",
        choices=["x", "y", "z"],
        default="z",
        help="Axis to use for foot height (default: z).",
    )
    parser.add_argument(
        "--transl_axis",
        choices=["x", "y", "z"],
        default="y",
        help="Axis in transl to offset (default: y).",
    )
    parser.add_argument(
        "--ground_offset",
        type=float,
        default=0.036,
        help="Extra height to keep feet above ground (default: 0.036).",
    )
    args = parser.parse_args()

    smplx_folder = pathlib.Path(args.smplx_folder)
    smplx_data, body_model, smplx_output, _ = load_gvhmr_pred_file(
        args.gvhmr_pred_file, smplx_folder
    )
    frames, _fps = get_gvhmr_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=args.tgt_fps
    )
    if not frames:
        raise RuntimeError("No frames extracted from GVHMR file.")

    joint_names = list(frames[0].keys())
    foot_axis_idx = {"x": 0, "y": 1, "z": 2}[args.foot_axis]
    transl_axis_idx = {"x": 0, "y": 1, "z": 2}[args.transl_axis]

    min_foot = np.zeros(len(frames), dtype=np.float32)
    for frame_idx, frame in enumerate(frames):
        left_pos, _ = frame[args.left_joint]
        right_pos, _ = frame[args.right_joint]
        min_foot[frame_idx] = min(left_pos[foot_axis_idx], right_pos[foot_axis_idx])

    if args.out_csv is not None:
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame", "joint", "x", "y", "z"])
            for frame_idx, frame in enumerate(frames):
                for name in joint_names:
                    pos, _quat = frame[name]
                    writer.writerow([frame_idx, name, pos[0], pos[1], pos[2]])
        print(f"Wrote {args.out_csv} with {len(frames)} frames and {len(joint_names)} joints.")

    data = torch.load(args.gvhmr_pred_file, map_location="cpu")
    if "smpl_params_global" not in data or "transl" not in data["smpl_params_global"]:
        raise KeyError("Expected smpl_params_global.transl in GVHMR .pt file.")

    transl = data["smpl_params_global"]["transl"].clone()
    if transl.shape[0] != min_foot.shape[0]:
        raise ValueError(
            f"Frame count mismatch: transl has {transl.shape[0]} frames, "
            f"foot data has {min_foot.shape[0]} frames."
        )
    offset = torch.as_tensor(min_foot, dtype=transl.dtype)
    transl[:, transl_axis_idx] = transl[:, transl_axis_idx] - offset + args.ground_offset
    data["smpl_params_global"]["transl"] = transl

    if "smpl_params_incam" in data and "transl" in data["smpl_params_incam"]:
        incam_transl = data["smpl_params_incam"]["transl"].clone()
        if incam_transl.shape[0] == min_foot.shape[0]:
            incam_transl[:, transl_axis_idx] = (
                incam_transl[:, transl_axis_idx] - offset + args.ground_offset
            )
            data["smpl_params_incam"]["transl"] = incam_transl

    torch.save(data, args.out_pt)
    print(f"Wrote adjusted GVHMR to {args.out_pt}")


if __name__ == "__main__":
    main()
