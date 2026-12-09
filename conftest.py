# 确保从仓库根目录运行 pytest 时可以导入 lexibeam 与 examples。
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
