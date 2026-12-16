"""Run a check and expose its failure tail in GitHub's check annotations."""

from collections import deque
import subprocess
import sys


def main(args):
    with subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    ) as process:
        tail = deque(maxlen=50)
        for line in process.stdout:
            print(line, end="", flush=True)
            tail.append(line)
        code = process.wait()
    if code:
        output = "".join(tail).replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title=CI check failed::Exit status {code}%0A{output}")
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
