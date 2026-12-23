"""Run a command; when it fails, put the end of its output into the check's annotations."""

import subprocess
import sys

done = subprocess.run(
    sys.argv[1:], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False
)
text = done.stdout.decode("utf-8", "replace")
sys.stdout.reconfigure(encoding="utf-8")
print(text)
if done.returncode:
    lines = [line for line in text.splitlines() if line.strip()]
    # The ends of long outputs, in pieces: one annotation holds 4 KB.
    for part in (lines[-90:-60], lines[-60:-30], lines[-30:]):
        words = "\n".join(part)[-3500:]
        for sign, code in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
            words = words.replace(sign, code)
        if words:
            print(f"::error::{words}")
sys.exit(done.returncode)
