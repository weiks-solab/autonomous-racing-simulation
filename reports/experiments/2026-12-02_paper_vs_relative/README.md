# paper_rollout_overtake 與不用 GP 的 relative_overtake：20 組成對閉迴路

日期：2026-12-02；分支 `master`；基於 `41c4fa8`，含未提交修改（含同日的幾何加速，模擬結果逐位元不變）。

## 設定

三種攻方策略在同一批 20 組初始條件下比較。守方都是 main 的 `defend`；其他設定（避撞責任、碰撞框、控制器）都用 main 目前的值。

| 名稱 | 攻方 | 前車預測 | 換目標成本 |
| --- | --- | --- | --- |
| paper | paper_rollout_overtake（main 目前設定） | Matérn GP、只用平均（`paper_gp_matern_v1.npz`） | 0.3 |
| relative | relative_overtake（main 的 `RELATIVE_OVERTAKING_CONFIG`） | 定速、等 d | 0 |
| relative_switch | 同 relative，只把換目標成本設為 0.3 | 定速、等 d | 0.3 |

relative_switch 的候選、成本與 paper 完全相同，兩者只差前車預測，用來分開「GP」與「換目標成本」各自的影響。

- 初始條件：seed 20261202，圓角矩形賽道，每組 21 s。
  - 前車 3～6 m/s，攻方快 0.5～1.0 m/s。
  - 初始相距 2～5 m，起點隨機，兩車從靜止起步。
  - 這些範圍都在論文格式 GP 的訓練範圍內。
- 指標：
  - 「首次領先」＝攻方 s 超過前車 0.6 m（碰撞框長）。
  - 碰撞以 0.6×0.4 m 碰撞框重疊的步數計，1 步＝0.02 s。
- `OPENBLAS_NUM_THREADS=1`，同時跑 12 個程序：paper 分 8 份，兩種 relative 各分 2 份。
  - 模擬不是即時運算，耗時不影響結果。

```powershell
$env:OPENBLAS_NUM_THREADS=1
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_paper_vs_relative/evaluate.py run paper --shard 0/8   # 0～7
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_paper_vs_relative/evaluate.py run relative --shard 0/2
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_paper_vs_relative/evaluate.py run relative_switch --shard 0/2
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_paper_vs_relative/evaluate.py summarize
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_paper_vs_relative/diagnose.py pv-006 paper
```

## 結果

| | paper | relative | relative_switch |
| --- | ---: | ---: | ---: |
| 超車場數 | **14／20** | 19／20 | 20／20 |
| 結束時仍領先 | 14／20 | 19／20 | 20／20 |
| 首次領先中位數 | 7.98 s | 7.30 s | 8.73 s |
| 碰撞框重疊步數合計 | **1829** | 348 | 424 |
| 有碰撞的場數 | 20／20 | 11／20 | 14／20 |
| 平均換目標次數 | **44.8** | 16.4 | 8.55 |
| no_feasible 決策合計 | 14 | 46 | 36 |
| 每場牆鐘時間（平均） | 118 s | 31 s | 30 s |

![成對結果](paired.png)

- **超車率**：paper 少 5～6 場。有 6 場（pv-005、006、008、009、011、013）paper 沒超車，relative 在其中 5 場、relative_switch 在 6 場都超車；沒有任何一場是只有 paper 超車。
- **雙方都超車的 14 場**：
  - paper 比 relative 早的有 7 場，時間差中位數 +0.27 s（paper 較晚）。
  - 對 relative_switch，paper 早的有 8 場，中位數 −0.40 s。
  - 超車時間沒有一致的優勢。
- **碰撞**：在雙方都超車的 14 場中，paper 合計 579 步，relative 224 步。不只失敗場，成功場的碰撞也較多。
- **攻方速度優勢小時最明顯**：優勢 < 0.65 m/s 的 5 場（0.52～0.64 m/s），paper 0／5，relative 4／5，relative_switch 5／5。其餘 15 場的優勢都 ≥ 0.74 m/s，其中 pv-006（0.86 m/s）paper 也失敗了。
- **GP 只用了 61% 的決策，主要因為超車後**：攻方領先超過 2 m 後超出訓練範圍，改用定速預測（2570 次）。其他是起步時歷史不足（120 次）。超車前幾乎每次都用 GP。
- per_episode.csv 有每一場的數字，summary.json 是合計。

## 失敗場的樣子（pv-006，單場診斷）

![pv-006 paper](diagnose_pv-006_paper.png)

![pv-006 relative](diagnose_pv-006_relative.png)

- **relative**：前車預測為定速等 d，選 d=+0.6 後一直維持，4.1 s 超車，0 碰撞。
- **paper**：約 3 s 後就停在前車後方約 0.6 m（剛好是碰撞框長），之後 18 s 一直如此。目標 d 在 ±0.6 間頻繁切換。
- 前車 d 的 +1 s 預測（只計車距 > −2 m 的決策）：
  - paper 的 GP 誤差 0.202 m，與 relative 定速等 d 的 0.208 m 相近。
  - 離線多步推演（自車未來用實際紀錄）是 0.03 m。
- paper 的 348 次決策中（攻方仍在後方、上一步目標 d≠0）：
  - 76% 時 GP 預測前車往攻方上一步目標那一側移動；
  - 42% 的相鄰決策換到另一側；
  - 預測的前車 1 s 橫移量中位數 0.34 m，實際為 0.22 m。
- 這與「GP 沿上一步計畫推演 → 預測前車去擋那一側 → 攻方改選另一側 → 下一步又預測前車擋過來」的來回一致。不過這只是單場觀察，尚未在其他場確認，也還沒分開量化各因素。

## 結論與限制

- 在這 20 組條件下，paper_rollout_overtake（Matérn、只用平均、換目標 0.3）比不用 GP 的 relative_overtake 更少超車、碰撞更多、換目標更頻繁。超車時間沒有優勢。
- 換目標成本本身不是原因：同樣成本、不用 GP 的 relative_switch 20／20 超車，換目標 8.55 次。
- 限制：
  - 只有單一賽道、單一防守設定，每組只跑一次；
  - 只測 Matérn 只用平均，RBF 與 25 分身尚未量測；
  - 診斷只看 1 場。
- 原始結果在 `runs/`（2.8 MB），各程序輸出在 `logs/`。
