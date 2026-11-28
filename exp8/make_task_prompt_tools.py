"""Builds exp8/task_prompt_tools.txt (+ .diff): the authors' first-turn task prompt with the four tool-format edits of plan section 5.2, nothing else.
Every edit must match the expected number of times, or this fails. Run: python3 exp8/make_task_prompt_tools.py"""
import difflib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SRC = "/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp8_math/runs/p10c/turns/t001/prompt.txt"
EDITS = [("To run code, reply with exactly one block that starts with ```python and nothing else", "To run code, call the `run_python` tool", 1),
         ("Reply with exactly one block that starts with ```forward and contains JSON:", "Call the `forward_pass` tool with these arguments:", 1),
         ("Reply with a ```forward block containing JSON:", "Call the `forward_pass` tool with these arguments:", 1),
         ("replying without a code block does not end it earlier", "replying without a tool call does not end it earlier", 1),
         ("reply without a code block, saying what you changed", "reply without a tool call (or call `submit_final`), saying what you changed", 1)]
def build():
    old = open(SRC).read(); new = old
    for a, b, n in EDITS:
        assert new.count(a) == n, (a, new.count(a)); new = new.replace(a, b)
    return old, new
if __name__ == "__main__":
    old, new = build(); open(HERE + "/task_prompt_tools.txt", "w").write(new)
    open(HERE + "/task_prompt_tools.diff", "w").write("".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "task_prompt.txt (authors, p10c t001)", "task_prompt_tools.txt")))
    print("wrote task_prompt_tools.txt (%d chars, was %d) and .diff" % (len(new), len(old)))
