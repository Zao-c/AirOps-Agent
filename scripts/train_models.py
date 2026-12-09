import argparse
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.models.features import ARTIFACTS, DATA_PATH
from backend.models.training import train


def main():
    parser = argparse.ArgumentParser(description="用河南实测数据按时间切分训练 PM2.5 预测模型")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=ARTIFACTS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    train(args.data, args.output, args.jobs)


if __name__ == "__main__":
    main()
