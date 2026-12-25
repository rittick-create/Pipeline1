"""Reference CXR-to-physiology distillation using local Stage 1 initialization."""
from Utils.local_runner import parse_args, run

if __name__ == "__main__":
    run("distillation", parse_args("distillation"))
