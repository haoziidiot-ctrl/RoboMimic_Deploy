import sys
from pathlib import Path

import onnx


def print_io(model_path: Path) -> None:
    print(f"=== {model_path} ===")
    model = onnx.load(str(model_path))
    graph = model.graph

    print("Inputs:")
    for inp in graph.input:
        tensor_type = inp.type.tensor_type
        shape = [d.dim_value for d in tensor_type.shape.dim]
        dtype = tensor_type.elem_type
        print(f"  {inp.name}: shape={shape}, dtype={dtype}")

    print("Outputs:")
    for out in graph.output:
        tensor_type = out.type.tensor_type
        shape = [d.dim_value for d in tensor_type.shape.dim]
        dtype = tensor_type.elem_type
        print(f"  {out.name}: shape={shape}, dtype={dtype}")

    print()


def main():
    root = Path(__file__).resolve().parent / "model"

    if len(sys.argv) > 1:
        # User provided specific model paths
        for p in sys.argv[1:]:
            path = Path(p)
            if not path.is_absolute():
                path = root / path
            print_io(path)
        return

    # Default: print original BeyondMimic and your new model (if they exist)
    candidates = [
        "policy_fightAndSports1_s1.onnx",
        "policy_dance2_subject1.onnx",
    ]

    for name in candidates:
        path = root / name
        if path.is_file():
            print_io(path)
        else:
            print(f"Skip {path} (not found)")


if __name__ == "__main__":
    main()

