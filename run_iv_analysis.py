"""Backward-compatible entry point for the instrumental-variable analysis.

The implementation lives in :mod:`analysis.iv.run_analysis`. Keeping this
wrapper preserves the original ``python run_iv_analysis.py`` command.
"""

from analysis.iv.run_analysis import main

if __name__ == "__main__":
    main()
