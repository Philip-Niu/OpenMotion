"""Score an existing native common-task trace; no rollout or download starts.

This source example uses the public Python evaluator. It is not a core CLI
registration and does not convert a native standalone run into trace-v2.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path


def positive(value):
    number=float(value)
    if not math.isfinite(number) or number<=0:
        raise argparse.ArgumentTypeError('must be finite and positive')
    return number


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',required=True,type=Path)
    parser.add_argument('--task',required=True,choices=['flat_tracking','stop_go','push_recovery',
        'slope_traversal','step_traversal','rough_traversal'])
    parser.add_argument('--height-m',required=True,type=positive,
                        help='frozen preperturbation nominal root height, not current height')
    parser.add_argument('--command-mps',type=positive,
                        help='defaults to frozen .12*sqrt(9.81*height); evaluator checks equality')
    parser.add_argument('--output',type=Path,help='new JSON output; existing files are refused')
    args=parser.parse_args(argv)
    if not args.trace.is_file():parser.error('--trace must be an existing local NPZ')
    if args.output is not None and args.output.exists():parser.error('--output already exists')
    from openmotion.bench.trace_evaluator_v2 import evaluate_common_task_v3
    speed=args.command_mps if args.command_mps is not None else .12*math.sqrt(9.81*args.height_m)
    result=evaluate_common_task_v3(args.trace,args.task,speed,args.height_m)
    text=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f:f.write(text)
    print(text,end='')
    # A qualified physical task failure is still a valid scored result.
    return 0 if result.get('ok') and result.get('task_success') is not None else 1


if __name__=='__main__':raise SystemExit(main())
