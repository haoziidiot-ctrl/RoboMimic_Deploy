import sys

import onnx


def main(path: str) -> None:
    model = onnx.load(path)

    print("== Initializers ==")
    for init in model.graph.initializer:
        print(f"{init.name}: {list(init.dims)}")

    print("\n== Inputs ==")
    for inp in model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        print(f"{inp.name}: {shape}")

    print("\n== Outputs ==")
    for out in model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        print(f"{out.name}: {shape}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python print_time_step_total.py path/to/policy.onnx")
        sys.exit(1)
    main(sys.argv[1])
