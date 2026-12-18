"""Single entry point for the GazeTrak reproduction.

    python main.py record --participant P01      # collect sessions (paper Sec 5)
    python main.py train  --data-dir collected_data/P01 [--protocol ...]
    python main.py infer  smoke | eval ... | live ...

Each command accepts --help.
"""

import sys

USAGE = __doc__


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(USAGE)
        return
    command, argv = sys.argv[1], sys.argv[2:]
    if command == "record":
        from data_acquisition.recorder import main as run
    elif command == "train":
        from train import main as run
    elif command == "infer":
        from main_inference import main as run
    else:
        print(f"Unknown command '{command}'.\n{USAGE}")
        sys.exit(2)
    run(argv)


if __name__ == "__main__":
    main()
