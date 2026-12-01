import os
import os.path as op
from pathlib import Path

from Misc.config import WORK_DIR

def get_dir(dir):
    '''这个函数接收一个目录路径作为参数，
    检查该目录是否存在。如果不存在，则创建该目录（包括任何必要的中间目录）。
    最后返回该目录路径。'''
    if not os.path.exists(dir):
        os.makedirs(dir, exist_ok=True)
    return dir


DATA_DIR = get_dir(op.join(WORK_DIR, "data"))#获取当前工作目录的路径。在当前工作目录下创建一个名为 data 的子目录。
PROCESSED_DATA_DIR = get_dir(op.join(DATA_DIR, "processed_data"))#在 DATA_DIR 下创建一个名为 processed_data 的子目录。
STOCKS_SAVEPATH = os.path.join(DATA_DIR, "stocks_dataset")#在 DATA_DIR 下创建一个名为 stocks_dataset 的子目录。
RAW_DATA_DIR = op.join(STOCKS_SAVEPATH, "raw_data")#在 STOCKS_SAVEPATH 下创建一个名为 raw_data 的子目录


CACHE_DIR = Path("../worrrrk/CACHE_DIR")
PORTFOLIO = Path("../CACHE_DIR/PORTFOLIO")
if not os.path.isdir(PORTFOLIO):
    os.makedirs(PORTFOLIO, exist_ok=True)

BAR_WIDTH = 3
LINE_WIDTH = 1
IMAGE_WIDTH = {5: BAR_WIDTH * 5, 20: BAR_WIDTH * 20, 60: BAR_WIDTH * 60}
IMAGE_HEIGHT = {5: 32, 20: 64, 60: 96}
VOLUME_CHART_GAP = 1
BACKGROUND_COLOR = 0
CHART_COLOR = 255

FREQ_DICT = {5: "week", 20: "month", 60: "quarter", 65: "quarter", 260: "year"}

INTERNATIONAL_COUNTRIES = [
    "Japan",
    "UnitedKingdom",
    "China",
    "SouthKorea",
    "India",
    "Canada",
    "Germany",
    "Australia",
    "HongKong",
    "France",
    "Singapore",
    "Italy",
    "Sweden",
    "Switzerland",
    "Netherlands",
    "Norway",
    "Spain",
    "Belgium",
    "Greece",
    "Denmark",
    "Russia",
    "Finland",
    "NewZealand",
    "Austria",
    "Portugal",
    "Ireland",
]
