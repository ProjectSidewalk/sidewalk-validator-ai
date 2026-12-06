"""Tests for analysis/vlm_gemini_launch.py (#47): relaunch on exit 2, stop on 0/3/4 and other codes, kill a stall.
The child is a tiny Python script that walks through a list of exit codes, one per launch."""
import datetime
import json
import os
import sys

from analysis import vlm_gemini_launch as vl

CHILD = r"""
import json, os, sys, time
state, watch = sys.argv[1], sys.argv[2]
d = json.load(open(state))
i = d["i"]; d["i"] += 1
json.dump(d, open(state, "w"))
action = d["plan"][i]
if action == "hang":
    time.sleep(60)
else:
    open(os.path.join(watch, "x.csv"), "a").write("row\n")
    sys.exit(int(action))
"""


def _run(tmp_path, plan, stop_after=None, stall_s=600):
    child = tmp_path / "child.py"
    child.write_text(CHILD)
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"i": 0, "plan": plan}))
    watch = tmp_path / "scores"
    watch.mkdir(exist_ok=True)
    code = vl.launch([sys.executable, str(child), str(state), str(watch)], str(tmp_path / "leg.log"), str(watch),
                     stop_after, stall_s, relaunch_wait_s=0, poll_s=0.2)
    return code, json.load(open(state))["i"], open(tmp_path / "leg.log").read()


def test_relaunches_while_crops_are_left_then_stops_on_done(tmp_path):
    code, n, log = _run(tmp_path, ["2", "2", "0"])
    assert (code, n) == (0, 3) and log.count(" exit ") == 3


def test_cap_stop_time_and_fatal_codes_end_without_relaunch(tmp_path):
    for plan, want in ((["3", "0"], 3), (["4", "0"], 4), (["1", "0"], 1)):
        for p in tmp_path.glob("*"):
            if p.is_file():
                os.remove(p)
        code, n, _ = _run(tmp_path, plan)
        assert (code, n) == (want, 1)


def test_no_relaunch_after_the_stop_time(tmp_path):
    past = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
    code, n, _ = _run(tmp_path, ["2", "0"], stop_after=past)
    assert (code, n) == (4, 1)


def test_a_stalled_leg_is_killed_and_relaunched(tmp_path):
    code, n, log = _run(tmp_path, ["hang", "0"], stall_s=1.5)
    assert (code, n) == (0, 2) and "killed: stalled" in log


def test_exit_codes_agree_with_the_scorer():
    """The launcher keeps its own constants (it never imports the scorer); they must be the scorer's codes."""
    from analysis import vlm_gemini as vg
    assert vl.RELAUNCH_CODE == vg.EXIT_UNSCORED_LEFT and vl.STOP_TIME_CODE == vg.EXIT_STOP_TIME
    assert set(vl.DONE_CODES) == {0, vg.EXIT_COST_CAP, vg.EXIT_STOP_TIME}
