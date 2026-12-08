"""Run the registered 32 native continuations in the refined basin."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parent


@contextmanager
def graphical_session(xvfb):
    if not xvfb:
        yield {}
        return
    with tempfile.TemporaryFile() as display:
        args=[xvfb,"-displayfd",str(display.fileno()),"-screen","0","800x600x24","-nolisten","tcp"]
        server=subprocess.Popen(args,pass_fds=(display.fileno(),),stderr=subprocess.DEVNULL)
        try:
            until=time.monotonic()+15
            while os.fstat(display.fileno()).st_size==0 and server.poll() is None and time.monotonic()<until:
                time.sleep(.10)
            display.seek(0)
            identifier=display.read().decode().strip()
            if not identifier.isdigit():
                raise RuntimeError("Cannot start the headless display.")
            yield {"DISPLAY":":"+identifier,"LIBGL_ALWAYS_SOFTWARE":"1","QT_X11_NO_MITSHM":"1"}
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait(timeout=10)


def run(args, plan):
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/"plan.json").write_bytes(args.plan.read_bytes())
    sources=[ROOT/"worlds/coastal_cleanup.wbt",ROOT/"protos/BaySkimmer.proto",ROOT/"protos/WhiteCatamaranBody.proto",
             *sorted((ROOT/"controllers/bay").glob("*.py")),Path(__file__)]
    (out/"source_hashes.json").write_text(json.dumps(
        {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+"\n")
    base={**os.environ,"SKIMCUE_REPO":str(args.repo.resolve()),"BAY_CAPTURE":"0",
          "PATH":os.pathsep.join((str(Path(sys.executable).parent),os.environ.get("PATH",""))),
          "PYTHONPATH":os.pathsep.join(site.getsitepackages()),"OMP_NUM_THREADS":"1",
          "OPENBLAS_NUM_THREADS":"1","NUMBA_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
          "QT_LOGGING_RULES":"*.debug=false"}
    cmd=[args.webots,"--batch","--no-rendering","--mode=fast","--stdout","--stderr",
         str(ROOT/"worlds/coastal_cleanup.wbt")]
    jobs=[
        (history,future,arm) for history in range(len(plan["history_keys"]))
        for future in plan["suffix_repetitions"]
        for arm in (plan["arms"] if future%2==0 else ["none","content","masked","cao"])
    ]
    assert len(jobs)==plan["mission_count"]

    def execute(job):
        history,future,arm=job
        case=f"h{history+1}_f{future+1}_{arm}"
        folder=out/case
        folder.mkdir()
        config=dict(plan=plan,history=history,future=future,arm=arm)
        with graphical_session(args.xvfb) as display, (folder/"run.log").open("w") as log:
            env={**base,**display,"BAY_OUTPUT":str(folder),"BAY_PAID_CONFIG":json.dumps(config)}
            result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
        completed=result.returncode==0 and (folder/"diagnosis.json").is_file()
        print(case,"complete" if completed else f"failed ({result.returncode})",flush=True)
        return dict(case=case,exit_code=result.returncode,completed=completed)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results=list(executor.map(execute,jobs))
    (out/"runs.json").write_text(json.dumps(results,indent=2)+"\n")
    if not all(row["completed"] for row in results):
        raise SystemExit("Some missions did not complete. Inspect the first-run logs.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,default=ROOT/"paid_report_plan.json")
    parser.add_argument("--repo",type=Path,default=ROOT.parent)
    parser.add_argument("--webots",default=shutil.which("webots"),required=shutil.which("webots") is None)
    parser.add_argument("--xvfb",help="headless X-server executable on Linux")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.workers<1:
        parser.error("--workers must be positive")
    run(args,json.loads(args.plan.read_text()))


if __name__=="__main__":
    main()
