#!/usr/bin/env bash
# Run the three independent checks of Appendix J, in order.
set -u
cd "$(dirname "$0")"
fail=0
for s in check_formats.py check_perturbation.py check_design_floor.py; do
  echo "=== $s"
  python3 "$s" || { echo "FAILED: $s"; fail=1; }
done
exit $fail
