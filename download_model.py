# -*- coding: utf-8 -*-
"""Download teacher or student models."""

import sys

from utils.download_assets import main


if __name__ == "__main__":
    sys.argv = [sys.argv[0], "download-model"] + sys.argv[1:]
    main()
