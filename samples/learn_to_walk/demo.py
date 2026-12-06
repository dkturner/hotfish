# Copyright (c) 2026 David Turner
# SPDX-License-Identifier: Apache-2.0

"""Open the 3D monitor and train the controller in the same demo run."""

import argparse
from collections import deque
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
from time import monotonic


def training_worker(updates, stop, options, checkpoint):
    # Own the process group on POSIX so closing the window can clean up even
    # if one of the walking search workers gets stuck.
    if os.name == "posix":
        os.setsid()
    state = {"state": "starting"}

    def report(**change):
        state.update(change)
        updates.send(state)

    try:
        from train import parse_args, train

        args = parse_args([*options, "--checkpoint", str(checkpoint)])
        report(state="training")
        train(args, report=report, cancelled=stop.is_set)
    except SystemExit as status:
        report(state="error" if status.code else "complete")
        raise
    except Exception:
        report(state="error")
        raise
    finally:
        updates.close()


class LiveTraining:
    def __init__(self, run_dir, options):
        context = multiprocessing.get_context("spawn")
        self.path = run_dir / "best.npz"
        self._receive, self._send = context.Pipe(duplex=False)
        self._stop = context.Event()
        self._worker = context.Process(target=training_worker,
                                       args=(self._send, self._stop, options, self.path))
        self._started = False
        self._state = {"state": "starting"}
        self._history = deque(maxlen=40)

    def start(self):
        self._worker.start()
        self._started = True
        self._send.close()

    def poll(self):
        while self._receive is not None:
            try:
                if not self._receive.poll():
                    break
                state = self._receive.recv()
            except (EOFError, BrokenPipeError):
                self._receive.close()
                self._receive = None
                break
            if self._state.get("phase") != state.get("phase"):
                self._history.clear()
            step = state.get("validation_step")
            if step is not None and (not self._history or step != self._history[-1][0]):
                self._history.append((step, state["validation_value"]))
            self._state = state
        if self._started and self._worker.exitcode not in (None, 0) and self._state["state"] != "error":
            self._state["state"] = "error"

    def bindings(self):
        state = self._state
        kind = state["state"]
        phase = state.get("phase")
        standing = phase == "stand"
        step, limit = state.get("step", 0), state.get("limit", 1)
        status = {
            "starting": "Starting the trainer",
            "training": "Training in the background",
            "complete": "Training complete",
            "stopped": "Training stopped",
            "error": "Training failed. See the terminal.",
        }[kind]
        backend = "PyTorch PPO \u00b7 Stand" if standing else "Cross-entropy search \u00b7 Walk" if phase == "walk" else ""
        rounds = f"{'Update' if standing else 'Generation'}  {step} / {limit}" if phase else ""
        work = (f"{state.get('samples', 0):,} rollout steps" if standing else
                f"{state.get('candidates', 0):,} policies tested" if phase == "walk" else "")
        validation = state.get("validation_value")
        loss = state.get("value_loss")
        metric = ""
        if validation is not None:
            metric = (f"Upright {validation:.1f} s \u00b7 drift {state['drift']:.2f} m" if standing else
                      f"Travel {validation:.2f} m \u00b7 goals {state['goals']}/{state['trials']}")
        best = ""
        if state.get("best_update") is not None:
            best = f"Latest best  \u00b7  {state['best_phase'].title()} #{state['best_update']}"
        chart_top = 10.0 if standing else 3.0
        # Scale by the budget to keep the meaning of each x coordinate as new points arrive.
        curve = [{"x": 280 * n / max(1, limit),
                  "y": 82 * (1 - min(chart_top, max(0, value)) / chart_top)} for n, value in self._history]
        return dict(training_visible=True, training_status=status, training_backend=backend,
                    training_round=rounds, training_work=work, training_metric=metric,
                    training_loss=f"Value loss {loss:.3f}" if standing and loss is not None else "",
                    training_best=best, training_top=f"{chart_top:g} {'s' if standing else 'm'}" if phase else "",
                    training_fill=280 * min(1, step / max(1, limit)), training_curve=curve)

    def close(self):
        self._send.close()
        if self._started:
            self._stop.set()
            # Drain progress while waiting so the pipe cannot block worker shutdown.
            deadline = monotonic() + 5
            while self._worker.is_alive() and monotonic() < deadline:
                self.poll()
                self._worker.join(timeout=0.05)
            if self._worker.is_alive():
                try:
                    pid = self._worker.pid
                    if os.name == "posix" and os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
                    else:
                        self._worker.kill()
                except ProcessLookupError:
                    pass
                self._worker.join()
            self._worker.close()
        if self._receive is not None:
            self._receive.close()


def main():
    from view import add_viewer_arguments, run_viewer

    parser = argparse.ArgumentParser(description=__doc__)
    add_viewer_arguments(parser)
    parser.add_argument("--runs", type=Path, default=Path("build/walker-runs"),
                        help="directory for the checkpoints from each live run")
    parser.add_argument("training_options", nargs=argparse.REMAINDER,
                        help="options for train.py, after --")
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=args.runs.resolve()))
    options = args.training_options
    if options and options[0] == "--":
        options = options[1:]
    training = LiveTraining(run_dir, options)
    print(f"Live run checkpoint: {training.path}", flush=True)
    try:
        run_viewer(args, training.path, training)
    finally:
        training.close()


if __name__ == "__main__":
    main()
