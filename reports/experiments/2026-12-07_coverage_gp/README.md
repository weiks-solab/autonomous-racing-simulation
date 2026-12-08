# 論文格式一步 GP coverage 版（測試用）：coverage 賽道正向＋鏡像資料，kmdkl 測試

日期：2026-12-07；分支 `master`；基於 `094c73f`，含未提交修改。

**測試用，非正式實驗**：只用來確認 coverage 賽道的資料收集、訓練與 kmdkl 測試流程可行；設定未固定、各組只跑一次，數字不作為論文結果。

## 目的與範圍

用 main 目前的設定，在 [coverage 賽道](../2026-12-07_coverage_track/README.md)（正向＋鏡像）上重新收集資料，訓練一版論文格式一步 GP；再用兩版 GP 都沒看過的 kmdkl 測試離線預測與閉迴路。

- 輸入、答案、kernel、取樣、訓練樣本選取規則都同[論文格式 v1](../2026-11-25_paper_format_gp/README.md)，只換資料來源。
- main 預設的 `PAPER_GP_MODEL_PATH` 沒有改；main.py 加了一行註解，可切換到新模型。

## 資料收集（`collect.sh`）

設定一律取自 main 當下的值：路寬 1.5、500 點；defend 的 q_block 15、progress 2、smooth 1、deviation 3，避撞責任為橢圓 0.65／0.45、r_col 0.5；7 個橫向目標 {0, ±0.2, ±0.4, ±0.6}。

| 資料 | 賽道 | 後車 | 場數 × 秒 | 一步樣本 | 碰撞略過 | raw_states.csv SHA-256 |
| --- | --- | --- | --- | ---: | ---: | --- |
| `coverage_attack_fwd_20261207` | coverage | relative_overtake | 36 × 20 s | 6366 | 690 | `cac3de3878c1…` |
| `coverage_attack_mir_20261207` | coverage 鏡像 | relative_overtake | 36 × 20 s | 6175 | 881 | `9dda35663551…` |
| `coverage_probe_fwd_20261207` | coverage | probe_follow | 16 × 30 s | 4736 | 0 | `d71faede7d6e…` |
| `coverage_probe_mir_20261207` | coverage 鏡像 | probe_follow | 16 × 30 s | 4736 | 0 | `db09ceaf2d47…` |
| `kmdkl_attack_test_20261207` | kmdkl ×3 | relative_overtake | 12 × 20 s | 2108 | 244 | `a06aedc96246…` |
| `kmdkl_probe_test_20261207` | kmdkl ×3 | probe_follow | 16 × 15 s | 2336 | 0 | `080003eac6c8…` |

- 攻方：
  - 用 main 的 `RELATIVE_OVERTAKING_CONFIG`（`--attacker-base relative`，本次新增的選項；進度權重 4、安全距離成本 0）。
  - 依場次輪流偏離權重 0／1／3。前車 3～7 m/s 分 4 個速度區間，攻方快 0.5～1.5 m/s，初始相距 1.5～4 m。
  - 舊的近距離資料用的是 interaction_overtake 的訓練目標（±0.3、±0.45、±0.6）。
- 試探：幅度候選 0.2／0.4／0.6 m，速度區間 3～7 m/s 平衡分配，先行側與起步狀態依場次編號分配。
- kmdkl 兩份只用來測試：攻方每個設計格各 1 場，共 12 場；試探 16 場。
- 六份資料平行收集，約 50 分鐘。

## 訓練（`train_eval.py`）

- 切分：
  - 攻方資料：每個「速度區間 × 偏離權重」格的最後一場測試，其餘訓練。正向、鏡像各 24 場訓練、12 場測試。
  - 試探資料：`split_groups(seed=42)`。正向、鏡像各 10 場訓練、6 場保留（驗證＋測試）。
- 選取同 v1：
  - 攻方訓練場 gap −2～3 m 的樣本，上限 3000；實際只有 2382 筆，全部使用。
  - 再從試探訓練場（5920 筆）隨機補到 5000 筆。
  - 來源分布：正向 2484 筆（攻方 1154、試探 1330），鏡像 2516 筆（1228、1288）。
- 訓練樣本的曲率三元組：直道 30.4%、左彎 33.2%、右彎 31.4%、換向 5.0%；v1 為 52.3／47.7／0／0%。
- 模型：同 v1（StandardScaler＋Constant×ARD RBF＋White、normalize_y、無 restart）。
  - 4 個 GP 以 4 個行程平行擬合：Δs 603 s、Δd 1414 s、Δe_ψ 740 s、Δv 470 s。
  - 雜訊落在下界 1e-6：Δs、Δd、Δv。多個尺度落在上界 20：Δs 5 欄、Δd 1 欄、Δe_ψ 2 欄、Δv 10 欄。界限沒有重新調整。
- 適用範圍：車距 −2.00～5.86 m、前車 1.41～7.00 m/s、曲率 ±0.52 1/m（v1 為 0～0.337）。
- 預測耗時：4 個 GP 一次預測 1 列 27 ms、25 列 134 ms（5 次中位數；v1 紀錄為 19／80 ms，非同時量測）。
- 模型與精簡檔：
  - `models/gp/paper_format_coverage_20261207/model.pkl`（803 MB，SHA-256 `35497e48…c5ac96`，只在本機）。
  - `models/compact/paper_gp_coverage_v1.npz`（1.96 MB，SHA-256 `fce4dea3…2e02fd`）。500 列訓練輸入的 4 個輸出預測差都是 0（[export.log](logs/export.log)）。

## 離線結果（一步 0.1 s）

比較：等速外推（Δs=v·0.1、Δd 延續最近 0.2 s 的橫移、Δe_ψ=Δv=0）與 paper GP v1。所有列都直接用 GP 預測，不套用範圍檢查；「範圍內」是閉迴路中不會退回定速的比例。完整分組在 [summary.json](summary.json) 與 [訓練日誌](logs/train_eval.log)，逐場在 [per_episode.csv](per_episode.csv)。

### kmdkl（兩版都沒看過的賽道）

![kmdkl 各曲率類別的 MAE](evaluation.png)

| 分組 | n | Δd 等速／v1／coverage | Δs 等速／v1／coverage | Δe_ψ 等速／v1／coverage | 範圍內 v1／coverage |
| --- | ---: | --- | --- | --- | --- |
| 攻方 0≤gap≤2 m | 304 | 0.0269／0.0144／**0.0121** | 0.0276／**0.0133**／0.0138 | 0.0430／0.0246／**0.0240** | 86%／99% |
| 全部，直道 | 1531 | 0.0076／0.0045／**0.0035** | **0.0007**／0.0179／0.0053 | 0.0092／0.0091／**0.0063** | 64%／65% |
| 全部，左彎 | 2346 | 0.0121／**0.0068**／0.0077 | 0.0102／0.0099／**0.0087** | 0.0243／**0.0176**／0.0186 | 60%／65% |
| 全部，右彎 | 407 | 0.0112／0.0153／**0.0061** | **0.0075**／0.0704／0.0092 | 0.0208／0.0204／**0.0140** | 0%／70% |
| 全部，換向 | 160 | 0.0178／0.0206／**0.0131** | **0.0126**／0.0979／0.0160 | 0.0444／0.0360／**0.0303** | 0%／66% |

- 右彎與換向：v1 全部超出範圍；直接外推時 Δd 比等速還差，Δs 誤差約是等速的 8～9 倍。coverage 版的 Δd、Δe_ψ 都比等速好。
- 左彎：v1 與 coverage 相近，v1 的 Δd、Δe_ψ 略好。v1 的訓練資料全在左彎，路寬與設定卻與這次測試不同；這個差異的原因尚未拆開。
- Δd 的 ±2σ 涵蓋：kmdkl 全部 97.0%（v1 96.4%），右彎 94.3%。
- 不利結果：
  - **Δs 在直道與攻方超越後（gap < −2）比等速差**：例如 kmdkl 全部直道 0.0053 對 0.0007。gap < −2 的 1415 筆兩版都超出範圍，閉迴路會退回定速，不使用這些預測。
  - **Δv**：kmdkl 全部 0.0058，比「車速不變」的 0.0056 略差。攻方資料的前車速度不變，「車速不變」誤差為 0，GP 為 0.0025；試探資料則是 GP 較好（0.0088 對 0.0106）。kmdkl 試探的 Δv ±2σ 涵蓋只有 66.3%。v1 有相同的問題。

### coverage 保留場（同賽道、未參與訓練的場次）

| 測試集 | n | Δd 等速／v1／coverage | 範圍內 v1／coverage |
| --- | ---: | --- | --- |
| 攻方測試 24 場，0≤gap≤2 m | 724 | 0.0279／0.0250／**0.0164** | 50%／99% |
| 試探保留 12 場 | 3552 | 0.0096／0.0087／**0.0038** | 53%／100% |

## 閉迴路（kmdkl，20 組成對，`closed_loop.py`）

- 初始條件同 [2026-12-02 current_setup](../2026-12-02_current_setup/README.md) 的 20 組（seed 20261202；前車 3～6 m/s、攻方快 0.5～1.0 m/s、相距 2～5 m、起點隨機），各 21 s。
- 其餘設定讀 main 當下的值：paper_rollout_overtake 只用平均、換目標權重 0、進度權重 4；relative_overtake 不用 GP。
- 只覆寫賽道（kmdkl）與 GP 檔。

| | paper v1 | paper coverage | relative（不用 GP） |
| --- | ---: | ---: | ---: |
| 超車 | 20／20 | 20／20 | 20／20 |
| 首次領先中位數 | 7.94 s | 7.80 s | 7.84 s |
| 碰撞框重疊步數（有碰撞的場數） | 936（17） | 670（18） | 896（19） |
| 平均換目標次數 | 54.5 | 48.7 | 27.4 |
| no_feasible 決策 | 44 | 37 | 94 |
| GP 使用／決策 | 2695／7000 | 2981／7000 | — |
| 因曲率退回定速 | 515（18 場） | **0** | — |
| 因車距超出範圍退回 | 3523 | 3829 | — |

- 曲率造成的退回從 515 次降為 0；其餘退回主要是超車後車距 < −2 m。
- 逐場比較 coverage 與 v1（[逐場](closed_loop_per_episode.csv)、[配對統計](logs/closed_loop_paired.log)）：
  - 碰撞步數 10 場較少、8 場較多、2 場相同；
  - 首次領先 13 場較早、7 場較晚。
  - 合計碰撞較少，但逐場方向不一致，**不能說明 coverage 版的閉迴路一致較好**。
- 三者超車時間相近；paper 的換目標次數約為 relative 的 2 倍。

## 限制

- **v1 與 coverage 版的差異不只賽道**：v1 的資料來自圓角矩形、路寬 2.0，攻方用 interaction_overtake 的訓練目標；coverage 版是路寬 1.5、main 目前的攻方設定。兩版的比較同時包含賽道、路寬與設定，不能只歸因於曲率涵蓋。要拆開需要在圓角矩形上用相同設定重收一份，尚未量測。
- 測試賽道只有 kmdkl，曲率 ±0.337 1/m，都在 coverage 的範圍內。漸變半徑的彎道（例如 F1TENTH 地圖）尚未量測。
- 攻方超車很快：攻方測試資料中 gap −2～3 m 只有約 29%，近距離樣本不到 3000 的上限。
- 每組閉迴路只有 20 場、單一 seed；一步指標不能代表多步推演。多步離線評估尚未量測。
- 擬合界限警告沒有處理；Δv 的問題沿用 v1。

## 驗證與檔案

- `interaction_gp.py collect` 新增 `--attacker-base`（預設 interaction，行為不變）；新增 1 項測試，並在既有的參數檢查測試加入一例。全套 511 項，9 項失敗（[日誌](logs/unittest.log)），與 [coverage 賽道紀錄](../2026-12-07_coverage_track/README.md)中在乾淨 `094c73f` 上核對過的 9 項相同，都是既有失敗。
- `collect.sh`、`train_eval.py`、`closed_loop.py`：收集、訓練評估、閉迴路。
- `summary.json`、`per_episode.csv`、`evaluation.png`、`closed_loop_summary.json`、`closed_loop_per_episode.csv`、`runs/`、`logs/`。
- 只在本機：六份原始資料（`data/training/*_20261207/`）、完整 pkl 與逐筆預測 `predictions.csv`（13 MB）。

```powershell
$env:OPENBLAS_NUM_THREADS=1
bash reports/experiments/2026-12-07_coverage_gp/collect.sh
.\.venv\Scripts\python.exe reports/experiments/2026-12-07_coverage_gp/train_eval.py
.\.venv\Scripts\python.exe interaction_gp.py export --model models/gp/paper_format_coverage_20261207/model.pkl --output models/compact/paper_gp_coverage_v1.npz
.\.venv\Scripts\python.exe reports/experiments/2026-12-07_coverage_gp/closed_loop.py run paper_coverage --shard 0/4   # 另跑 1/4～3/4，以及 paper_v1、relative
.\.venv\Scripts\python.exe reports/experiments/2026-12-07_coverage_gp/closed_loop.py summarize
```

模型已存在時 `train_eval.py` 會核對訓練選取並沿用，只重做評估；要重新擬合，先把模型目錄改名。
