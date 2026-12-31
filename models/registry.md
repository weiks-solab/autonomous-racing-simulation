# 互動 GP 模型登記表

完整 pkl 含 n×n 分解矩陣，檔案很大且被 Git 忽略（`/models/gp/`），只在本機。
`models/compact/` 的精簡檔只存標準化參數、訓練輸入與答案、kernel 數值，可放進 Git。
載入時以固定超參數重新計算分解，預測與原 pkl 一致，而且讀取不經 pickle。

由 pkl 產生精簡檔，並自動比對預測（差異需 <1e-9，否則刪除輸出）：

```powershell
.\.venv\Scripts\python.exe interaction_gp.py export --model models/gp/<模型目錄>/model.pkl --output models/compact/<名稱>.npz
```

`main.py` 的 `INTERACTION_GP_MODEL_PATH` 可指向 `.npz` 或 `.pkl`，換版本只改這一行。

## v1：M1-30（Git tag `interaction-gp-v1`）

| 項目 | 內容 |
| --- | --- |
| 精簡檔 | `models/compact/interaction_gp_v1_m1_30.npz`（375 KB，SHA-256 `dbc983c1…95aa7e`） |
| 原 pkl（本機） | `models/gp/speed06_20261124_c_m1_30/model.pkl`（131 MB，SHA-256 `93f3c182…5068e9`） |
| 精簡檔核對 | 500 筆訓練輸入的預測差最大 1.0e-13 m；兩個閉迴路場景 8 s 內決策逐步相同 |
| 輸入／答案 | 13 維互動歷史特徵（`strategy/interaction_features.py`）→ 前車 0.5 s 後的 Δd（m） |
| 訓練資料 | `history_gp_20261124` 舊 12 場（1704 筆）＋ `history_speed06_20261124` 新訓練 8 場（2336 筆）；共 4040 筆 |
| 資料雜湊 | samples.csv：`48d2cd40…37ac5f9`（history_gp）、`ddd76542…2ec2ea`（speed06） |
| GP 設定 | StandardScaler＋Constant×ARD RBF＋WhiteKernel、normalize_y、無 restart；擬合 140 s、無警告 |
| 適用範圍 | 圓角矩形；車距約 1.6～6.8 m、前車約 1.4～6.9 m/s；d_target 只有 0、±0.3、±0.45、±0.6 |
| 主要指標 | 新測試 8 場的 0.6 m 試探 MAE 0.039／0.041 m（0～15 s／15～30 s），±2σ 涵蓋 79.6／77.0%；舊保留 8 場整體 MAE 0.0229 m |
| 重建 | 需本機兩份資料；執行 [compare.py](../reports/experiments/2026-11-24_speed_amplitude_probe/compare.py)（輸出目錄已存在時須先改名） |
| 紀錄 | [速度 × ±0.6 m 實驗](../reports/experiments/2026-11-24_speed_amplitude_probe/README.md)、[interaction_overtake 評估](../reports/experiments/2026-11-24_interaction_overtake/README.md) |

限制：並排與超越（車距 <1.6 m）不在訓練範圍，interaction_overtake 會退回定速等 d 預測。

## v2：加入近距離攻防資料（使用者已設為 main 預設；未打 tag）

| 項目 | 內容 |
| --- | --- |
| 精簡檔 | `models/compact/interaction_gp_v2_close.npz`（455 KB，SHA-256 `f9d3dd89…0add4`） |
| 原 pkl（本機） | `models/gp/close_range_20261124_v2/model.pkl`（201 MB，SHA-256 `71f8779f…31f`）；精簡檔預測差 0 |
| 訓練資料 | `close_range_20261124` 訓練 24 場中車距 −2～3 m 的 2416 筆，加 v1 訓練樣本隨機 2584 筆；共 5000 筆 |
| 適用範圍 | 車距約 −2～6.8 m（範圍由訓練輸入自動取得）；其餘同 v1 |
| 離線指標 | 近距離測試 12 場 MAE：0～0.8 m 0.036、0.8～1.6 m 0.030 m（v1 為 0.146、0.101）；舊保留 8 場 0.0238（v1 0.0229） |
| 閉迴路 | 20 組成對：v2 各候選只超車 1／20、平均換目標 87.7 次；v1 與無 GP 都 20／20（見紀錄） |
| 重建 | 需本機三份資料；執行 [train_compare.py](../reports/experiments/2026-11-24_close_range_gp/train_compare.py) |
| 紀錄 | [近距離資料與 v2](../reports/experiments/2026-11-24_close_range_gp/README.md) |

main.py 目前用 v2；要改回 v1，把 `INTERACTION_GP_MODEL_PATH` 改成 `models/compact/interaction_gp_v1_m1_30.npz`。

## 論文格式一步 GP v1（main 目前使用；未打 tag）

輸入輸出不同於上面的互動 GP，載入類別是 `strategy/paper_gp.py` 的 `PaperGpModel`，路徑在 `main.py` ⑤-4 的 `PAPER_GP_MODELS` 登記，以 `PAPER_GP_MODEL` 選用。

| 項目 | 內容 |
| --- | --- |
| 精簡檔 | `models/compact/paper_gp_v1.npz`（1.9 MB，SHA-256 `80b6c70c…743333`） |
| 原 pkl（本機） | `models/gp/paper_format_20261125/model.pkl`（803 MB，SHA-256 `60615c53…dfcc39`）；500 列訓練輸入的 4 個輸出預測差都是 0 |
| 輸入／答案 | 14 維（論文 z_k 10 維＋v2 歷史 4 欄，`PAPER_FEATURES`）→ 前車 0.1 s 後的 [Δs, Δd, Δe_ψ, Δv]，4 個獨立 GP；不含 d_target |
| 訓練資料 | 選取規則同 v2：`close_range_20261124` 訓練場車距 −2～3 m 的 2540 筆，加試探資料訓練場 2460 筆；共 5000 筆 |
| GP 設定 | 同 v2；擬合 Δs 331 s、Δd 346 s、Δe_ψ 473 s、Δv 212 s。Δs、Δe_ψ、Δv 有界限警告，未重新調整 |
| 適用範圍 | 圓角矩形、單一防守設定；車距 −1.99～6.79 m、前車 1.38～6.90 m/s、後車−前車速度 −1.79～1.47 m/s（由訓練輸入自動取得） |
| 離線指標（一步） | 近距離 0≤gap≤2 m（803 筆）：Δd MAE 0.0050 m（等速 0.0250）、Δs 0.0021 m、Δe_ψ 0.0131 rad；Δv 在所有測試集都比「車速不變」差 |
| 離線指標（多步，目前防守設定，12/31） | 100 組驗證、給定後車實際軌跡，+0.5 s 的 d MAE（GP／定速）：車距 ≥ 0.6 m 為 0.044～0.080／0.154～0.170 m；0～0.6 m 0.092／0.086 m；−0.6～0 m 0.060／0.040 m。車距 < 0.6 m 不比定速好，建議補近距離資料後重新訓練（[紀錄](../reports/experiments/2026-12-31_gp_defense_mismatch/README.md)） |
| 閉迴路 | 單場示範（rear 7／front 6 m/s，20 s）：k=2 未超車、換目標 184 次、碰撞重疊 122 步；只用平均（k=0）7.54 s 超車。k=2 決策時前車 d 的 ±2σ 涵蓋 +1 s 為 57%；每次決策平均 0.79 s。20 組成對（12/02，只用平均、換目標 0.3）：r_col 0.5 超車 20／20、碰撞框重疊 509 步，r_col 0.6 為 18／20、1147 步；r_col 0.5 的 relative_overtake 也是 20／20、622 步（[紀錄](../reports/experiments/2026-12-02_current_setup/README.md)） |
| 重建 | 需本機三份資料；執行 [train_eval.py](../reports/experiments/2026-11-25_paper_format_gp/train_eval.py)，再用上面的 export 命令產生精簡檔 |
| 紀錄 | [論文格式 GP 第一版](../reports/experiments/2026-11-25_paper_format_gp/README.md)、[paper_rollout_overtake 示範](../reports/experiments/2026-11-25_paper_rollout_overtake/README.md) |

## 論文格式一步 GP Matérn v1（未打 tag）

與上面的論文格式 v1 只差 kernel：ARD RBF 改為 ARD Matérn ν=1.5（同論文程式的 MaternKernel(nu=1.5)）。要使用時把 `PAPER_GP_MODEL` 設為 `"matern"`。

| 項目 | 內容 |
| --- | --- |
| 精簡檔 | `models/compact/paper_gp_matern_v1.npz`（1.9 MB，SHA-256 `2b456455…596c92`），多存 kernel_kind 與 nu |
| 原 pkl（本機） | `models/gp/paper_format_matern_20261201/model.pkl`（SHA-256 `ec69ad54…5664a2`）；500 列訓練輸入的 4 個輸出預測差都是 0 |
| 輸入／答案／訓練資料／適用範圍 | 同論文格式 v1 |
| GP 設定 | StandardScaler＋Constant × ARD Matérn(ν=1.5)＋White，normalize_y，不重啟；擬合 Δs 381 s、Δd 722 s、Δe_ψ 1161 s、Δv 674 s。4 個雜訊都在下界 1e-6，多個尺度在上界 20，未重新調整 |
| 離線指標（一步） | 近距離 0≤gap≤2 m：Δs MAE 0.0010 m（RBF 0.0021）、Δd 0.0035 m（0.0050）、Δe_ψ 0.0144 rad（0.0131）、Δv 0.0002 m/s（0.0070） |
| 離線指標（多步 +1.0 s，近距離） | s MAE 0.019 m（RBF 0.025）、d MAE 0.034 m（0.030）；σ_d 中位數 0.030 m（0.013） |
| 閉迴路 | 只用平均、換目標 0.3、進度 2，各一場：main 預設 11.88 s 超車、換目標 38 次、碰撞框重疊 43 步（RBF 7.20 s、24、24）；示範 16.44 s、52、57（RBF 11.40 s、23、21）。兩場都比 RBF 差（當時 main 預設為 7／6 m/s）。20 組成對（12/02）：超車 14／20，不用 GP 的 relative_overtake 19／20；碰撞框重疊 1829 對 348 步（[紀錄](../reports/experiments/2026-12-02_paper_vs_relative/README.md)）。r_col 改為 0.5 後 20／20、713 步，仍比 RBF 的 509 步多（[紀錄](../reports/experiments/2026-12-02_current_setup/README.md)） |
| 重建 | 需本機三份資料；執行 [train_eval.py](../reports/experiments/2026-12-01_paper_gp_matern/train_eval.py)，再用 README 中的 export 命令 |
| 紀錄 | [Matérn 版](../reports/experiments/2026-12-01_paper_gp_matern/README.md) |

## 論文格式一步 GP coverage v1（測試用，非正式實驗；未打 tag）

只用來確認 coverage 賽道的收集與訓練流程可行，不作為論文結果。

與論文格式 v1 的輸入、答案、kernel、選取規則相同，只換訓練資料：在 coverage 賽道正向＋鏡像上，用 main 當時的設定重新收集。要使用時把 `PAPER_GP_MODEL` 設為 `"coverage"`。

| 項目 | 內容 |
| --- | --- |
| 精簡檔 | `models/compact/paper_gp_coverage_v1.npz`（1.96 MB，SHA-256 `fce4dea3…2e02fd`） |
| 原 pkl（本機） | `models/gp/paper_format_coverage_20261207/model.pkl`（803 MB，SHA-256 `35497e48…c5ac96`）；500 列訓練輸入的 4 個輸出預測差都是 0 |
| 訓練資料 | coverage 正向／鏡像各：攻方 36 場（relative_overtake，main 的 `RELATIVE_OVERTAKING_CONFIG`，偏離權重 0／1／3）、試探 16 場（幅度 0.2／0.4／0.6）。攻方訓練場 gap −2～3 m 全部 2382 筆＋試探訓練場 2618 筆＝5000 筆（正向 2484、鏡像 2516） |
| 收集設定 | 路寬 1.5；defend 同 v1 的成本權重，避撞責任為橢圓 0.65／0.45、r_col 0.5；基於 `094c73f`，含未提交修改 |
| GP 設定 | 同 v1；4 個 GP 平行擬合，Δs 603 s、Δd 1414 s、Δe_ψ 740 s、Δv 470 s。Δs、Δd、Δv 的雜訊在下界 1e-6，多個尺度在上界 20，未重新調整 |
| 適用範圍 | 曲率 ±0.52 1/m（左右彎、S 彎）；車距 −2.00～5.86 m、前車 1.41～7.00 m/s（由訓練輸入自動取得） |
| 離線指標（kmdkl，兩版都沒看過） | 0≤gap≤2 m（304 筆）：Δd MAE 0.0121 m（v1 0.0144、等速 0.0269）、Δs 0.0138（v1 0.0133、等速 0.0276）。右彎 Δd 0.0061（v1 0.0153，且 v1 全部超出範圍）。Δs 在直道比等速差；Δv 整體略差於「車速不變」 |
| 閉迴路（kmdkl，20 組成對） | 超車 20／20（v1、relative 也是 20／20）；碰撞框重疊 670 步（v1 936、relative 896），逐場 10 場較少、8 場較多；因曲率退回定速 0 次（v1 515 次） |
| 重建 | 需本機六份資料；見 [GP_TRAINING.md](../GP_TRAINING.md#coverage-賽道版重新收集資料測試用) |
| 紀錄 | [coverage 版](../reports/experiments/2026-12-07_coverage_gp/README.md) |

限制：v1 的訓練資料來自圓角矩形、路寬 2.0 與舊的攻方設定，兩版的差異同時包含賽道、路寬與設定，不能只歸因於曲率涵蓋。
