"""Entry point. Runs from the harness/ directory so src/ is importable.

  python run.py --smoke
  python run.py --method all --eval-n 200 --budget 5 --seeds 0
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from boost.runner import main  # noqa: E402

if __name__ == "__main__":
    main()
