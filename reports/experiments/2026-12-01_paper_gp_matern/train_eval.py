"""論文格式一步 GP，kernel 改為 Matérn ν=1.5（同論文程式的 MaternKernel(nu=1.5)）。

資料、切分、訓練樣本選取、14 輸入、4 輸出、標準化、尺度與雜訊範圍、優化器設定全部沿用
reports/experiments/2026-11-25_paper_format_gp/train_eval.py，只把 ARD RBF 換成 ARD Matérn ν=1.5。
完整 pkl 與逐筆預測存 models/gp/（.gitignore）。

執行：python reports/experiments/2026-12-01_paper_gp_matern/train_eval.py
模型已存在時沿用（核對訓練選取一致），只重做評估。
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_SCRIPT = HERE.parent / "2026-11-25_paper_format_gp/train_eval.py"

spec = importlib.util.spec_from_file_location("paper_format_train_eval", BASE_SCRIPT)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

MODEL_DIR = base.PROJECT_ROOT / "models/gp/paper_format_matern_20261201"
CONFIG = base.TrainingConfig(optimizer_restarts=0, seed=base.SEED, kernel="matern", matern_nu=1.5)
KERNEL_SETUP = ("StandardScaler + Constant x ARD Matern(nu=1.5) + White, normalize_y, no optimizer restart "
                "(same as paper_format v1 except the kernel)")
TITLE = "Front vehicle one-step (0.1 s) prediction on held-out episodes, Matérn ν=1.5"

if __name__ == "__main__":
    base.main(model_dir=MODEL_DIR, out_dir=HERE, config=CONFIG, kernel_setup=KERNEL_SETUP, title=TITLE)
