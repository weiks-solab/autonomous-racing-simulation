# 論文格式一步 GP：kernel 改為 Matérn ν=1.5

日期：2026-12-01；分支 `master`；基於 `41c4fa8`，含未提交修改。

## 目的與設定

把四輸出一步 GP 的 kernel 換成論文程式所用的 Matérn ν=1.5，其他設定不動，比較只換 kernel 的效果。論文程式的 kernel 是 `ScaleKernel(MaternKernel(nu=1.5))`，搭配 `ConstantMean`。

| 項目 | 第一版（RBF） | 本次（Matérn） |
| --- | --- | --- |
| kernel | Constant × ARD RBF ＋ White | Constant × ARD Matérn(ν=1.5) ＋ White |
| 其他 | 14 輸入、4 個獨立 GP、5000 筆訓練樣本、場次切分、StandardScaler、normalize_y、尺度範圍 (0.05, 20)、雜訊範圍 (1e-6, 1)、優化器不重啟、seed 42 | 同左 |

與論文的對應：
- Constant 對應 ScaleKernel，White 對應 Gaussian likelihood 的雜訊，normalize_y 對應常數平均。

與論文不同的部分：
- 這裡是 sklearn 的精確 GP，論文是 GPyTorch 的變分 GP（100 個誘導點、Adam、batch 1024、早停）。
- 這裡沒有 CNN encoder，Matérn 直接作用在 14 個標準化後的原始欄位上，且每欄有各自的尺度（ARD）。論文的 kernel 作用在 CNN 的 latent 上。

## 命令

```powershell
.\.venv\Scripts\python.exe reports/experiments/2026-12-01_paper_gp_matern/train_eval.py
.\.venv\Scripts\python.exe interaction_gp.py export --model models/gp/paper_format_matern_20261201/model.pkl --output models/compact/paper_gp_matern_v1.npz
.\.venv\Scripts\python.exe reports/experiments/2026-11-25_paper_multistep_offline/evaluate.py --model models/compact/paper_gp_matern_v1.npz --out reports/experiments/2026-12-01_paper_gp_matern/multistep
.\.venv\Scripts\python.exe reports/experiments/2026-12-01_paper_gp_matern/compare.py
```

- 訓練腳本沿用第一版的 [train_eval.py](../2026-11-25_paper_format_gp/train_eval.py)，只改 kernel 與模型位置。
  - 第一版腳本改成可傳參數後重跑過一次，`summary.json` 只有 commit 與預測耗時不同，`per_episode.csv` 完全相同。
- 輸出檔案：
  - [train.log](train.log)、[summary.json](summary.json)、[per_episode.csv](per_episode.csv)、[evaluation.png](evaluation.png)
  - [export.log](export.log)
  - [multistep/](multistep/summary.json)、[multistep.log](multistep.log)
  - [compare.md](compare.md)：完整比較表
- 多步評估的「25 分身」固定用 25 個分身，不受 main 的 `mean_only` 影響，與第一版的多步評估相同。

## 模型

- 精簡檔 `models/compact/paper_gp_matern_v1.npz`：1,892,765 bytes，SHA-256 `2b4564556856…596c92`。
  - 匯出檢查：500 列訓練輸入的 4 個輸出預測差都是 0，輸入範圍相同。
- 原 pkl 只在本機：`models/gp/paper_format_matern_20261201/model.pkl`，SHA-256 `ec69ad543e79…5664a2`。
- 擬合時間：Δs 381 s、Δd 722 s、Δe_ψ 1161 s、Δv 674 s，合計約 49 分鐘（RBF 合計約 23 分鐘）。
- 界限警告：
  - 4 個 GP 的雜訊都落在下界 1e-6。
  - 多個欄位的尺度落在上界 20，表示該欄位幾乎沒有被用到。
  - 未重新調整範圍。
- 預測耗時（4 個 GP，含 σ）：1 列 23.3 ms（RBF 18.7）、25 列 88.5 ms（RBF 80.2）。

## 單步（0.1 s）留出測試

MAE 與 ±2σ 涵蓋率。近距離為論文評估範圍 0≤gap≤2 m（803 筆），其餘為整個測試集。

| 輸出 | 測試集 | RBF MAE | Matérn MAE | RBF 涵蓋 | Matérn 涵蓋 |
| --- | --- | ---: | ---: | ---: | ---: |
| Δs (m) | 近距離 0～2 m | 0.00214 | 0.00103 | 93.4% | 97.4% |
| Δs | 近距離全部 | 0.02395 | 0.00980 | 63.6% | 97.4% |
| Δs | 試探保留 | 0.00374 | 0.00159 | 87.8% | 93.1% |
| Δd (m) | 近距離 0～2 m | 0.00502 | 0.00346 | 92.0% | 92.3% |
| Δd | 試探保留 | 0.00314 | 0.00225 | 94.4% | 96.2% |
| Δe_ψ (rad) | 近距離 0～2 m | 0.01309 | 0.01435 | 92.5% | 93.2% |
| Δe_ψ | 試探保留 | 0.00993 | 0.01120 | 94.4% | 93.2% |
| Δv (m/s) | 近距離 0～2 m | 0.00700 | 0.00020 | 98.3% | 100% |
| Δv | 試探保留 | 0.01813 | 0.00492 | 78.0% | 89.2% |

- Δs、Δd、Δv 在各測試集的 MAE 都下降；Δe_ψ 在近距離 0～2 m 與兩個試探測試集略差。
- 近距離全部（2304 筆）的 Δs，等速外推 MAE 0.00483 m，仍比 Matérn 的 0.00980 好。

## 多步（1.0 s）離線推演

自車未來取實際紀錄。近距離測試 719 個時刻、試探保留 224 個時刻，同第一版的多步評估。

| 項目（+1.0 s） | RBF | Matérn |
| --- | ---: | ---: |
| 近距離 s MAE，25 分身／只用平均 | 0.0246／0.0229 m | 0.0193／0.0159 m |
| 近距離 d MAE，25 分身／只用平均 | 0.0298／0.0240 m | 0.0342／0.0266 m |
| 近距離 σ_d 中位數 | 0.013 m | 0.030 m |
| 近距離 σ_s 中位數 | 0.035 m | 0.011 m |
| 近距離 ±2σ 涵蓋 s／d | 96.1%／98.6% | 99.2%／99.4% |
| 試探 s MAE（25 分身） | 0.0704 m | 0.0388 m |
| 試探 d MAE（25 分身） | 0.0186 m | 0.0262 m |
| 試探 ±2σ 涵蓋 s／d | 69.6%／96.0% | 83.0%／97.8% |

- 沿賽道方向（s）的誤差下降約 20～45%，σ_s 變小，涵蓋率仍上升。
- 橫向（d）的多步誤差變大約 5～40%，σ_d 中位數約大 2～3 倍。
  - 單步 Δd 較準，多步卻較差，原因尚未分析。

![多步誤差](multistep/multistep.png)

## 閉迴路（只用平均，12/01）

設定同當時的 main：paper_rollout_overtake、`mean_only=True`、換目標成本 0.3、進度權重 2；只換 `PAPER_GP_MODEL_PATH`。main 預設場景當時為 vehicle-1 7 m/s、vehicle-2 6 m/s（12/01 17:05 之後 `main.py` 改為 3.5／3.0 m/s）。對照組為同成本設定、前車用定速等 d 預測的 relative_overtake（不用 GP）。基於 `41c4fa8`，含未提交修改。

```powershell
.\.venv\Scripts\python.exe reports/experiments/2026-12-01_paper_gp_matern/closed_loop/run.py <matern|rbf|relative> <main|demo>
```

| 場景 | 預測 | 首次領先 >0.6 m | 換目標次數 | 碰撞框重疊步數 |
| --- | --- | ---: | ---: | ---: |
| main 預設（相距 4 m，21 s） | Matérn | 11.88 s | 38 | 43 |
| main 預設 | RBF | 7.20 s | 24 | 24 |
| main 預設 | 不用 GP（relative_overtake） | 18.24 s | 33 | 79 |
| 示範（相距 6 m，20 s） | Matérn | 16.44 s | 52 | 57 |
| 示範 | RBF | 11.40 s | 23 | 21 |
| 示範 | 不用 GP（relative_overtake） | 7.92 s | 6 | 8 |

- RBF 兩場的結果與 [11/30 紀錄](../2026-11-30_paper_mean_only/README.md) 完全相同，目前程式碼下可重現。
- Matérn 在兩個場景都比 RBF 晚超車，換目標與碰撞框重疊也較多：
  - main 預設：決策在 3.78 s（車距 1.39 m）第一次分歧，Matérn 選 d=0.4、巡航，RBF 選 d=0.6、限速 5.98 m/s。8 s 時車距 Matérn 0.56 m、RBF −1.81 m。
  - 示範：5.16 s（車距 1.59 m）第一次分歧，Matérn 選 d=−0.2，RBF 選 d=0.6。
  - 離線單步 Δd 較準，閉迴路卻較差；與離線多步 d 誤差變大一致，原因尚未分析。
- 不用 GP 的對照在兩場的排序相反：main 預設最慢、碰撞最多；示範最快、碰撞最少。GP 是否帶來好處，兩場無法下結論。
- log：[closed_loop/](closed_loop/run.py) 下的 `*_main.log`、`*_demo.log`。逐決策 json（`closed_loop/runs/`，每個約 1 MB）只在本機。

## 限制

- 同一份資料、同一組防守設定、單一賽道；未做重複切分。
- 閉迴路只有兩個場景、各跑一次，只量只用平均（k=0）；main 的 `PAPER_GP_MODEL_PATH` 已指向 Matérn 版。
  - 第一版閉迴路 k=2 卡住的原因是 σ_d 偏大。Matérn 的 σ_d 更大，用橢圓時可能更保守，尚未量測。
- 尺度與雜訊多處落在界限，未調整範圍。

## 驗證

- 新增 2 項測試（`tests/test_paper_gp.py`）：
  - Matérn 精簡檔來回：預測差 <1e-9，ν 正確；RBF 精簡檔不新增鍵；未知 kernel 種類會報錯。
  - `TrainingConfig` 的 kernel 選項與數值檢查。
- [全套測試](unittest.log)：475 項，5 個失敗。
  - `test_no_defense_for_ahead_alongside_far_or_unspecified_vehicle` 2 個，與基線同名。
  - `tests/test_visualizer.py` 3 個：在乾淨的 `41c4fa8` 工作樹單獨執行同樣失敗，不是本次改動造成。
