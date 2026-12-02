# -*- coding: utf-8 -*-
"""Download and convert datasets to prompt/label JSONL."""

import sys

from utils.download_assets import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "prepare-dataset"] + sys.argv[1:]
    main()
