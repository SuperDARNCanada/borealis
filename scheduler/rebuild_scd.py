#!/usr/bin/python3
"""Regenerate .scd lines from SWG files already in the local schedules repo (no git, no network)."""
import argparse, datetime as dt, os, sys

sys.path.append(f"{os.environ['BOREALISPATH']}/scheduler")
import scd_utils
import central_scd_server as css

p = argparse.ArgumentParser()
p.add_argument("months", nargs="+", help="YYYYMM, e.g. 202612")
p.add_argument("--scd-dir", default=os.environ.get("LOCAL_SCHEDULE_DIR", "/home/radar/borealis_schedules"))
p.add_argument("--site", default="cyp")
args = p.parse_args()

swg = css.SWG(args.scd_dir)          # only does a local rev-parse
site_scd = scd_utils.SCDUtils(f"{args.scd_dir}/{args.site}.scd", args.site)

for ym in args.months:
    target = dt.datetime(int(ym[:4]), int(ym[4:]), 1, tzinfo=dt.timezone.utc)
    # parse_swg_to_scd(first_run=False) calls this to pick the month
    scd_utils.get_next_month_from_date = lambda date=None, t=target: t
    for ex in swg.parse_swg_to_scd(css.EXPERIMENTS[args.site], args.site, False):
        try:
            site_scd.add_line(ex["yyyymmdd"], ex["hhmm"], ex["experiment"], ex["scheduling_mode"])
            print("added   ", ex)
        except ValueError as e:                 # duplicate or validation error
            print("skipped ", ex, "-", e)
        except scd_utils.ScheduleError as e:    # same time + priority already used
            print("CONFLICT", ex, "-", e)
