#!/usr/bin/env python3
"""
Create an "actions-only" ONNX by keeping just the first output (usually `actions`)
and dropping the remaining reference-trajectory outputs from the graph outputs list.

This does NOT retrain or change the policy; it only changes what the model exposes
as outputs. The model will still expect the same inputs.

Usage:
  python tools/onnx_actions_only.py \
    --input policy/BeyondMimic/model/CR7_level1_17500.onnx \
    --output policy/BeyondMimic/model/CR7_level1_17500_actions_only.onnx
"""

import argparse

import onnx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to the source .onnx")
    parser.add_argument("--output", required=True, help="Path to write the new .onnx")
    parser.add_argument(
        "--output_name",
        default=None,
        help="Optional: choose which output name to keep (default: first graph output).",
    )
    args = parser.parse_args()

    model = onnx.load(args.input)
    outputs = list(model.graph.output)
    if not outputs:
        raise SystemExit("ONNX has no graph outputs.")

    if args.output_name is None:
        keep = outputs[0]
    else:
        matches = [o for o in outputs if o.name == args.output_name]
        if not matches:
            raise SystemExit(
                f"Output {args.output_name!r} not found. Available: {[o.name for o in outputs]}"
            )
        keep = matches[0]

    del model.graph.output[:]
    model.graph.output.extend([keep])

    onnx.save(model, args.output)
    print(f"[OK] Wrote actions-only ONNX: {args.output}")
    print(f"[OK] Kept output: {keep.name!r}")


if __name__ == "__main__":
    main()

