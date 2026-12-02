# -*- coding: utf-8 -*-
"""Training entry point for the anonymous EGFD reproduction package."""

import sys


COMMANDS = {
    "train-vf": "utils.train_vf",
    "train-egfd": "utils.train_soft_flow_kd",
}


def print_help() -> None:
    names = "\n  ".join(COMMANDS)
    print(
        "Usage:\n"
        "  python main.py <command> [args]\n\n"
        "Commands:\n"
        f"  {names}\n\n"
        "Typical pipeline:\n"
        "  python download_model.py ...\n"
        "  python prepare_dataset.py ...\n"
        "  python prepare_vf_data.py ...\n"
        "  python main.py train-vf ...\n"
        "  python main.py train-egfd ..."
    )


def main() -> None:
    argv = sys.argv[1:]
    cleaned = []
    skip_next = False
    for i, arg in enumerate(argv):
        if skip_next:
            skip_next = False
            continue
        if arg.startswith("--local_rank="):
            continue
        if arg == "--local_rank":
            skip_next = True
            continue
        cleaned.append(arg)

    if len(cleaned) < 1 or cleaned[0] in {"-h", "--help"}:
        print_help()
        return

    command = cleaned[0]
    module_name = COMMANDS.get(command)
    if module_name is None:
        print(f"Unknown command: {command}\n")
        print_help()
        raise SystemExit(2)

    module = __import__(module_name, fromlist=["main"])
    sys.argv = [f"main.py {command}"] + cleaned[1:]
    module.main()


if __name__ == "__main__":
    main()
