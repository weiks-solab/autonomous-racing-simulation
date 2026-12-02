# main 目前設定（RBF、r_col 0.5）的成對閉迴路與拆因素

日期：2026-12-02；分支 `master`；基於 `41c4fa8`，含未提交修改。

## 與上一輪的差別

[上一輪 20 組成對](../2026-12-02_paper_vs_relative/README.md)之後，main 改了三處：

| 項目 | 上一輪 | 本輪（main 目前） |
| --- | --- | --- |
| `PAPER_GP_MODEL_PATH` | `paper_gp_matern_v1.npz`（Matérn） | `paper_gp_v1.npz`（RBF） |
| `RESPONSIBILITY_CONFIG.collision_radius`（攻守共用） | 0.6 m | 0.5 m |
| 預設場景 `VEHICLE_SPECS` | 攻方 7／前車 6 m/s | 攻方 3.5／前車 3.0 m/s，相距 4 m |

其他設定不變：

- paper 只用 GP 平均，換目標成本 0.3、進度權重 2。
- 守方是 `defend`。

## 設定

[evaluate.py](evaluate.py) 由上一輪的腳本複製，20 組初始條件完全相同：

- seed 20261202，前車 3～6 m/s，攻方快 0.5～1.0 m/s，初始相距 2～5 m，每組 21 s。
- 設定一律讀 main 目前的值。
- 指標定義同上一輪：領先指攻方 s 超過前車 0.6 m；碰撞以 0.6×0.4 m 碰撞框重疊的步數計，每步 0.02 s。

比較 5 種攻方：

| 名稱 | 前車預測 | r_col（攻守） | 換目標成本 |
| --- | --- | --- | --- |
| paper | RBF GP 平均 | 0.5 | 0.3 |
| paper_matern | Matérn GP 平均 | 0.5 | 0.3 |
| paper_r06 | RBF GP 平均 | 0.6 | 0.3 |
| relative | 定速、等 d | 0.5 | 0 |
| relative_switch | 定速、等 d | 0.5 | 0.3 |

上一輪的 paper 就是「Matérn、r_col 0.6」，與上表一起構成 GP 種類 × r_col 的 2×2 比較。

另外在 main 預設場景各跑一場 paper 與 relative。

```powershell
$env:OPENBLAS_NUM_THREADS=1
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_current_setup/evaluate.py run paper --shard 0/8          # 0～7
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_current_setup/evaluate.py run paper_matern --shard 0/5   # 0～4，paper_r06 同
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_current_setup/evaluate.py run relative --shard 0/2       # 0～1，relative_switch 同
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_current_setup/evaluate.py main paper                     # 另跑 main relative
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_current_setup/evaluate.py summarize
```

24 個程序同時執行，總計 13 分鐘。

## 結果：20 組成對

| | paper | paper_matern | paper_r06 | relative | relative_switch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 超車場數 | **20／20** | 20／20 | 18／20 | 20／20 | 20／20 |
| 首次領先中位數 | 7.15 s | 6.75 s | 10.19 s | 5.98 s | 6.46 s |
| 碰撞框重疊步數合計 | 509 | 713 | 1147 | 622 | 312 |
| 有碰撞的場數 | 19／20 | 20／20 | 19／20 | 11／20 | 12／20 |
| 平均換目標次數 | 17.8 | 20.6 | 32.3 | 12.35 | 6.5 |
| no_feasible 決策合計 | 9 | 9 | 20 | 51 | 24 |
| GP 使用比例 | 39% | 39% | 58% | — | — |
| 每場牆鐘時間（平均） | 162 s | 145 s | 171 s | 32 s | 31 s |

![成對結果（paper、relative、relative_switch）](paired.png)

### 2×2：GP 種類 × r_col（paper 超車場數／碰撞步數／換目標次數）

| | r_col 0.6 | r_col 0.5 |
| --- | --- | --- |
| Matérn | 14／20、1829、44.8（上一輪） | 20／20、713、20.6 |
| RBF | 18／20、1147、32.3 | **20／20、509、17.8** |

- **r_col 是主要因素**：
  - 兩種 GP 從 0.6 降到 0.5，碰撞步數都減少 55～72%，換目標次數約減半。
  - RBF 從 18 場超車增為 20 場，Matérn 從 14 場增為 20 場。
- **RBF 比 Matérn 稍好**：
  - r_col 相同時，RBF 碰撞較少（509 對 713、1147 對 1829），換目標也較少。
  - 這和 11/30 那週兩場閉迴路的結果方向一致。
- **paper_r06 失敗的 2 場**：
  - pv-009、pv-012，碰撞分別 189、196 步。
  - 用 r_col 0.5 的 paper 在這兩場都超車，碰撞 34、3 步。

### 與不用 GP 的 relative 比較（r_col 都是 0.5）

- **超車率相同**：三者都是 20／20。
- **超車時間**：
  - paper 比 relative 早的有 9 場，時間差中位數 +0.05 s；比 relative_switch 早的有 8 場，中位數 +0.12 s。
  - 整體沒有一致的優勢。
- **攻方速度優勢小的場次**：優勢 < 0.65 m/s 的 5 場中，paper 的首次領先與碰撞步數如下。

  | 場次 | 優勢 | paper | relative | relative_switch |
  | --- | --- | --- | --- | --- |
  | pv-005 | 0.53 m/s | 9.78 s／0 步 | 14.00 s／97 步 | 9.74 s／25 步 |
  | pv-009 | 0.52 m/s | 7.86 s／34 步 | 11.52 s／103 步 | 7.98 s／0 步 |
  | pv-011 | 0.62 m/s | 6.42 s／16 步 | 8.90 s／17 步 | 9.16 s／14 步 |
  | pv-013 | 0.61 m/s | 10.48 s／64 步 | 11.62 s／122 步 | 8.54 s／5 步 |
  | pv-008 | 0.64 m/s | 7.24 s／29 步 | 5.34 s／0 步 | 5.22 s／0 步 |

  - 前 4 場 paper 都比 relative 早。
  - 和同樣有換目標成本的 relative_switch 比則互有先後。
  - 所以這幾場的提前，主要可歸因於換目標成本，不一定來自 GP。
- **碰撞的分布不同**：
  - paper 合計 509 步，分散在 19 場，每場中位數約 23 步。
  - relative 合計 622 步，其中 510 步集中在 pv-005、009、012、013 四場；有 9 場是 0 步。
  - relative_switch 只有 312 步。
- **r_col 0.5 也讓 relative 的碰撞變多**：上一輪 r_col 0.6 時 relative 為 348 步、11 場有碰撞，本輪為 622 步、11 場；relative_switch 則從 424 降到 312。

## 結果：main 預設場景（攻方 3.5／前車 3.0 m/s，相距 4 m，21 s）

| | paper | relative |
| --- | ---: | ---: |
| 首次領先 | 13.10 s | 14.54 s |
| 結束時領先 | 6.45 m | 5.11 m |
| 碰撞框重疊步數 | 10 | 127 |
| 換目標次數 | 5 | 20 |
| no_feasible 決策 | 1 | 7 |
| GP 使用 | 226／350 次決策 | — |

這個場景 paper 比 relative 早 1.4 s 超車，碰撞也少很多。但只有一場，速度優勢 0.5 m/s 也低於 20 組的範圍（0.52～0.99）。

## 待驗證的分析

- r_col 0.5 小於碰撞框長 0.6 m。兩車在同一條線上、中心相距 0.5～0.6 m 時，避撞約束允許，但碰撞框已經重疊。
  - 所以 r_col 0.5 是用「允許少量重疊」換取更積極的超車。
  - paper 19／20 場都有少量碰撞，可能與此有關，尚未逐步確認碰撞發生時兩車的相對位置。
- GP 使用比例從 58%（r_col 0.6）降到 39%，主要因為超車較早，之後車距超出訓練範圍，改用定速預測。
- paper 在多數場次的實際效果接近「relative＋換目標成本」，GP 本身的貢獻在這 20 組中尚未分離出來。

## 限制

- 單一賽道、單一防守設定，每組只跑一次。
- paper 只測只用平均，25 個樣本尚未量測。
- main 預設場景只有一場。

## 檔案

- `per_episode.csv`：每一場、每種策略的指標。
- `summary.json`：合計與成對比較。
- `main_scene.json`：預設場景。
- `summarize.log`：彙整輸出。
- `runs/`（4.8 MB）、`runs_main/`（100 KB）：原始結果，含每次決策的目標 d 與 GP 使用情形。
- `logs/`：各程序輸出、起訖時間與 commit。
