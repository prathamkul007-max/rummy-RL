from __future__ import annotations

import sys

import train as train_entry


def main() -> None:
    argv = sys.argv[1:]
    if "--policy-arch" in argv:
        idx = argv.index("--policy-arch")
        if idx + 1 >= len(argv):
            raise ValueError("Expected value after --policy-arch")
        if argv[idx + 1].lower() != "mlp":
            raise ValueError("train_mlp_baseline.py requires --policy-arch mlp")
    else:
        argv.extend(["--policy-arch", "mlp"])

    sys.argv = [sys.argv[0], *argv]
    train_entry.main()


if __name__ == "__main__":
    main()
