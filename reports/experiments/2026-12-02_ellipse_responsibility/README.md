# 避撞責任約束：圓 r=0.5 改為橢圓 0.6／0.45，以及多圓模型的評估

日期：2026-12-02；分支 `master`；基於 `41c4fa8`，含未提交修改。

## 目的與改動

避撞責任約束原本用圓形，要求兩車碰撞框中心距離 ≥ r_col（main 為 0.5 m）。
兩車碰撞框都是 0.6×0.4 m：同一條線上中心距 0.6 m 才相碰，並排時 0.4 m 就相碰。所以圓形的並排要求多出 0.1 m，側邊太寬。

`ResponsibilityConfig` 新增 `shape="ellipse"`，main 改用橢圓：
- 對方車身座標下，縱向半軸 0.6 m（沿對方 yaw）、橫向半軸 0.45 m（並排多留 5 cm）。
- 攻守雙方共用。
- 責任分配（overlap_rule）不變。
- 模擬實際的碰撞判定（SAT 矩形）不變。

## 形狀與計算量（[shapes.py](shapes.py)）

幾何設定：兩車車頭平行，以對方碰撞框中心為原點。

- 「漏判」：兩框重疊，約束卻允許。
- 「多擋」：兩框不重疊，約束卻剔除。
- 多圓模型：每車沿車長等分 n 段，每段放一個剛好蓋住該段的圓，任兩圓中心距 < 2r 即違反。

| 形狀 | 同一條線上要求 | 並排要求 | 漏判面積 | 漏判最深 | 多擋面積 | 每次候選檢查耗時 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 真正相碰 | 0.6 m | 0.4 m | — | — | — | — |
| 圓 r=0.5（原本） | 0.5 m | 0.5 m | 0.256 m² | 0.16 m | 0.082 m² | 22.8 µs |
| **橢圓 0.6／0.45** | 0.6 m | 0.45 m | 0.149 m² | 0.124 m | 0.037 m² | 28.0 µs |
| 2 圓（r=0.25，4 對） | 0.8 m | 0.5 m | 0 | 0 | 0.416 m² | 72.4 µs |
| 4 圓（r=0.214，16 對） | 0.877 m | 0.427 m | 0 | 0 | 0.379 m² | 105.0 µs |

![形狀比較](shapes.png)

- **橢圓**：漏判與多擋都比原本的圓少。並排要求從 0.5 降到 0.45 m，同一條線上從 0.5 增為 0.6 m。斜向角落仍有漏判，最深 0.124 m。
- **4 圓**：完全不漏判，並排要求 0.427 m 也最接近真實值。但端點的圓凸出車頭車尾，同一條線上要求 0.877 m，比真實的 0.6 m 多 0.28 m。
  - 碰撞框長寬比只有 1.5，圓的半徑主要由寬度決定，增加圓的數量也改善不了縱向。
  - 跟車時會被迫多留近 0.3 m，不適合這個問題。
- **計算量**：
  - 每個候選 × 每台其他車，對 51 個檢查點計時，取 7 次重複中的最小值。
  - 4 圓約為圓的 4.6 倍、橢圓的 3.8 倍。
  - 換算到單一候選評估（上次量測約 5.5 ms）的佔比：圓 0.4%、橢圓 0.5%、4 圓 1.9%。
  - 三者都不是瓶頸，瓶頸仍是推演本身。多圓的好處主要在需要平滑約束的梯度式 MPC，這裡用候選列舉，沒有這個需求。
  - 4 圓的計時用的是本檔的向量化實作，不是正式程式。

## 閉迴路：20 組成對（[evaluate.py](evaluate.py)）

- 初始條件與 [main 目前設定](../2026-12-02_current_setup/README.md) 完全相同：直接載入該目錄的 evaluate.py，seed 20261202，21 s。
- 比較基準：直接讀該目錄 `runs/` 的圓 r=0.5 結果。
- 其他設定都是 main 目前的值：RBF、只用平均、paper 換目標成本 0.3。
- 攻守雙方同時改成橢圓。

```powershell
$env:OPENBLAS_NUM_THREADS=1
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/evaluate.py run paper --shard 0/10      # 0～9
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/evaluate.py run relative --shard 0/4     # 0～3，relative_switch 同
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/evaluate.py main paper                   # 另跑 main relative
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/evaluate.py main relative --shape circle
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/evaluate.py check
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/evaluate.py summarize
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_ellipse_responsibility/shapes.py
```

### 圓形路徑沒變的核對

用新程式把 shape 設為 circle，重跑 main 場景的 relative。結果與修改前（current_setup 的 `runs_main/relative.json`）完全相同：350 次決策、1051 步 gap、碰撞步數都一致（[circle_check.json](circle_check.json)）。

### 結果

| | paper 圓 | paper 橢圓 | relative 圓 | relative 橢圓 | relative_switch 圓 | relative_switch 橢圓 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 超車場數 | 20／20 | 20／20 | 20／20 | **19／20** | 20／20 | 20／20 |
| 首次領先中位數 | 7.15 s | 7.76 s | 5.98 s | 6.04 s | 6.46 s | 5.66 s |
| 碰撞框重疊步數合計 | 509 | 585 | 622 | 486 | 312 | 282 |
| 有碰撞的場數 | 19 | 19 | 11 | 12 | 12 | 12 |
| 平均換目標次數 | 17.8 | 22.4 | 12.35 | 13.75 | 6.5 | 5.9 |
| no_feasible 決策合計 | 9 | 11 | 51 | 26 | 24 | 11 |

![圓 vs 橢圓，逐場](paired.png)

- **整體沒有一致的改善**。
- **每場碰撞步數，橢圓少／多**：paper 10／8 場，relative 5／6 場，relative_switch 7／7 場。
- **relative**：
  - 碰撞合計減少，主要來自原本碰撞最多的 3 場：pv-005 97→17、pv-012 188→47、pv-013 122→50。這 3 場的超車也提前 4.3～4.6 s。
  - 但 pv-009 沒有超車（碰撞 103→171 步、換目標 18→47 次），pv-003 也晚了 4.3 s。
- **paper**：
  - 碰撞 509→585 步，換目標 17.8→22.4 次。
  - 差最多的是 pv-004、006、018，碰撞 +61、+69、+43 步，換目標 +16～23 次。
  - 首次領先中位數晚 0.44 s（成對差的中位數）。
- **no_feasible 決策減少**：relative 51→26、relative_switch 24→11，符合「並排要求變窄、可行候選變多」的預期。

### main 預設場景（攻方 3.5／前車 3.0 m/s，相距 4 m）

| | paper 圓 | paper 橢圓 | relative 圓 | relative 橢圓 |
| --- | ---: | ---: | ---: | ---: |
| 首次領先 | 13.10 s | 13.66 s | 14.54 s | **8.90 s** |
| 碰撞框重疊步數 | 10 | 28 | 127 | 47 |
| 換目標次數 | 5 | 5 | 20 | 15 |

## 待驗證的分析

- **縱向半軸剛好是 0.6**：同一條線上、中心相距 0.6 m 時，兩框恰好接觸。只要預測稍有誤差就會重疊，所以縱向沒有餘裕；圓 r=0.5 時縱向本來就允許 0.1 m 重疊。兩種形狀碰撞都持續存在，可能與此有關。
- **攻守雙方同時改了形狀**：守方的並排要求也變窄，可以更貼近攻方去擋。這次沒有分開量測「只改攻方」與「只改守方」，所以無法判斷 paper 碰撞增加是哪一方造成的。
- **碰撞的型態還沒分**：沒有區分碰撞發生在追尾、並排還是斜向角落，也無法直接確認「側邊太寬」的問題是否改善。
- **形狀以外的成本未調整**：攻方的安全距離成本（0.5 m 矩形間隙，權重 10）沒有改，它對並排的影響可能蓋過約束形狀的差別。

## 限制

- 單一賽道、單一防守設定，每組只跑一次。
- 牆鐘時間不能拿來比較：relative 這輪每場約 70 s，上一輪約 32 s，但同一份程式用圓形重跑 main 場景也從 46 s 變成 86 s。差異來自同時執行的程序數，不是形狀。形狀本身的耗時見上方計時。

## 檔案

- `shapes.json`、`shapes.png`：形狀與計時。
- `circle_check.json`：圓形路徑核對。
- `summary.json`、`per_episode.csv`、`paired.png`、`summarize.log`：20 組結果。
- `runs/`（2.8 MB）、`runs_main/`（144 KB）：原始結果，只在本機、未提交。
- `logs/`：各程序輸出、起訖時間、commit、全套測試輸出（unittest.log）。
