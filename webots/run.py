"""Run both policies in the native bay and capture the registered views."""

import argparse
import json
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=ROOT.parent,
                        help="SkimCue checkout containing the policy and experiment plans")
    parser.add_argument("--webots",default=os.environ.get("WEBOTS_EXECUTABLE") or shutil.which("webots"),
                        help="path to the Webots R2025a executable")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--policy",choices=("skimcue","ask-type"),nargs="+",default=("skimcue","ask-type"))
    parser.add_argument("--trial",type=int,default=1,help="one-based index in the frozen mechanism plan")
    parser.add_argument("--no-capture",action="store_true")
    parser.add_argument("--reassignment",action="store_true",help="run the four prescribed route and storage cases")
    parser.add_argument("--media-step",type=int,choices=(0,1,2),default=0,
                        help="seconds between additional native media frames (0 disables them)")
    args=parser.parse_args()
    if not args.webots:
        parser.error("Supply the Webots executable with --webots")
    repo=args.repo.resolve()
    plan=repo/"experiments"/"skimcue_mechanism_panel_20261126"/"plan.json"
    if not plan.is_file():
        parser.error("--repo must point at the SkimCue checkout")
    trial_numbers=json.loads(plan.read_text())["seeds"]
    if not 1 <= args.trial <= len(trial_numbers):
        parser.error("trial index is outside the registered plan")
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    base={**os.environ,"SKIMCUE_REPO":str(repo),"BAY_TRIAL":str(trial_numbers[args.trial-1]),
          "BAY_CAPTURE":"0" if args.no_capture else "1", "BAY_MEDIA_STEP":str(args.media_step),
          "PATH":os.pathsep.join((str(Path(sys.executable).parent),os.environ.get("PATH",""))),
          "PYTHONPATH":os.pathsep.join(site.getsitepackages()),
          "OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","NUMBA_NUM_THREADS":"1"}
    cmd=[args.webots,"--batch","--no-rendering","--mode=fast","--stdout","--stderr",str(ROOT/"worlds"/"coastal_cleanup.wbt")]
    cases=("held","early","delayed","limited") if args.reassignment else args.policy
    for method in cases:
        log_dir=output/method
        log_dir.mkdir()
        env={**base,"BAY_POLICY":method,"BAY_OUTPUT":str(log_dir)}
        with (log_dir/"run.log").open("w") as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        summary=log_dir/"summary.json"
        if not summary.is_file():
            raise RuntimeError(f"Mission did not finish; see {log_dir / 'run.log'}")
        print(summary.read_text(),flush=True)


if __name__=="__main__":
    main()
