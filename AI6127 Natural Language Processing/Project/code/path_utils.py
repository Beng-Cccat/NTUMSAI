import os

# 获取 path_utils.py 所在目录
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 常用路径
MODEL_DIR = os.path.join(ROOT_DIR, "Models")
DATA_DIR = os.path.join(ROOT_DIR, "data")
EVAL_DIR=os.path.join(ROOT_DIR,"eval")