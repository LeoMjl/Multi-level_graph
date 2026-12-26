"""Fetch the pinned external source without changing its implementation."""
import subprocess
from .upstream import CHECKOUT, COMMIT, REPOSITORY


def main():
    if not CHECKOUT.exists():
        CHECKOUT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", REPOSITORY, str(CHECKOUT)], check=True)
        subprocess.run(["git", "-C", str(CHECKOUT), "checkout", "--detach", COMMIT], check=True)
    actual = subprocess.check_output(
        ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != COMMIT:
        raise RuntimeError(f"Existing checkout is {actual}; expected {COMMIT}")
    print(f"MAGMA {actual}: {CHECKOUT}")


if __name__ == "__main__":
    main()
