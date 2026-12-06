"""Run one ``vlm_gemini.py score`` leg to completion: relaunch it while crops are left, stop it when it stalls (#47).

``vlm_gemini.py score`` exits ``EXIT_UNSCORED_LEFT`` (2) when crops are still unscored after its retries (rate
limits, timeouts). This launcher runs the command, and:

* exit 0 (done), ``EXIT_COST_CAP`` (3) or ``EXIT_STOP_TIME`` (4): stops with that status;
* exit 2: waits ``--relaunch-wait-s`` and runs it again, until it exits otherwise or ``--stop-after`` has passed
  (then it exits 4; the leg itself refuses to send after that time anyway);
* any other status (a non-retryable error, a refused setting): stops with that status, no relaunch;
* no ``*.csv`` in ``--watch-dir`` has grown for ``--stall-min`` minutes (the #47 stop rule; counted from the later of
  the launch and the last write): kills the process and relaunches it. The ledger then misses at most the chunk in
  flight (reconcile from billing). At most ``--max-relaunches`` relaunches of either kind.

Everything goes to ``--log`` (appended), each launch headed by a line with the time and the command. One background
command per leg, no polling by the caller.

Usage::

    python analysis/vlm_gemini_launch.py --log D:/Data/.../logs/Z.log --watch-dir D:/Data/.../scores/<leg> \\
        --stop-after 2026-12-07T05:00-08:00 -- python analysis/vlm_gemini.py score --model gemini-3.8-flash ...
"""
import argparse
import datetime
import glob
import os
import subprocess
import sys
import time

DONE_CODES = (0, 3, 4)
RELAUNCH_CODE = 2
STOP_TIME_CODE = 4


def newest_write(watch_dir):
    """The latest mtime of a ``*.csv`` in ``watch_dir`` (0 when there is none)."""
    return max([os.path.getmtime(p) for p in glob.glob(os.path.join(watch_dir, "*.csv"))] or [0.0])


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def launch(cmd, log, watch_dir, stop_after, stall_s, relaunch_wait_s=60, max_relaunches=50, poll_s=20,
           sleep=time.sleep):
    """Run ``cmd`` under the rules above; returns the final exit status."""
    relaunches = 0
    while True:
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"=== {now_utc().isoformat(timespec='seconds')} launch {relaunches}: {' '.join(cmd)}\n")
            f.flush()
            started = time.time()
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            stalled = False
            while proc.poll() is None:
                sleep(poll_s)
                if proc.poll() is not None:
                    break
                if time.time() - max(started, newest_write(watch_dir)) > stall_s:
                    proc.kill()
                    proc.wait()
                    stalled = True
            code = proc.returncode
            f.write(f"=== {now_utc().isoformat(timespec='seconds')} exit {code}{' (killed: stalled)' if stalled else ''}"
                    f"\n")
        if not stalled and code != RELAUNCH_CODE:
            return code
        if stop_after is not None and now_utc() >= stop_after:
            return STOP_TIME_CODE
        relaunches += 1
        if relaunches > max_relaunches:
            return code if code else RELAUNCH_CODE
        sleep(relaunch_wait_s)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--log", required=True)
    p.add_argument("--watch-dir", required=True, help="the leg's score directory (<out-dir>/<leg>)")
    p.add_argument("--stop-after", default=None, help="ISO time with offset; no relaunch after it")
    p.add_argument("--stall-min", type=float, default=15.0)
    p.add_argument("--relaunch-wait-s", type=float, default=60.0)
    p.add_argument("--max-relaunches", type=int, default=50)
    p.add_argument("--poll-s", type=float, default=20.0)
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the vlm_gemini.py score command")
    a = p.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        raise SystemExit("give the command after --")
    stop = datetime.datetime.fromisoformat(a.stop_after) if a.stop_after else None
    if stop is not None and stop.tzinfo is None:
        raise SystemExit("--stop-after needs a UTC offset")
    os.makedirs(os.path.dirname(os.path.abspath(a.log)), exist_ok=True)
    sys.exit(launch(cmd, a.log, a.watch_dir, stop, a.stall_min * 60, a.relaunch_wait_s, a.max_relaunches, a.poll_s))


if __name__ == "__main__":
    main()
