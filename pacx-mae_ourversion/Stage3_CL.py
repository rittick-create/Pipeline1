"""Frozen reference CXR encoder and a 14-finding SYMILE linear probe."""
from Utils.local_runner import parse_args, run

if __name__ == "__main__":
    run("classification", parse_args("classification"))
