# paper_rollout_overtake 只用 GP 平均推演（mean_only）

日期：2026-11-30；分支 `master`；基於 `1604c8e`，含未提交修改。

## 改動

`PaperRolloutOvertakingConfig.mean_only`（預設 False）：

- True 時只用 1 個分身、每步直接取 GP 平均（Δ＝μ），不抽亂數，亂數產生器也不前進。
- 推出的前車軌跡是確定的，σ_s、σ_d 全為 0；`samples`、`seed` 不使用。
- 不能搭配 `ellipse_sigma>0`，建立策略時會報錯。

程式在 `strategy/paper_rollout_overtaking.py`；main ⑤-4 新增 `mean_only=False`，預設行為不變。

## 閉迴路比較（單場）

- 設定：main 目前的值，k=0、換目標 0.3、進度權重 2。
- 命令：[why_switch.py](../2026-11-25_paper_switch_cost/why_switch.py)，例如 `run main 0.3 mean_only=1`。
- 4 個設定同時平行執行，輸出 log 複製在本目錄。逐決策的 json 只在本機。

| 場景 | 預測方式 | 首次領先 >0.6 m | 換目標次數 | 碰撞框重疊步數 |
| --- | --- | ---: | ---: | ---: |
| main 預設（相距 4 m，21 s） | 25 分身 | 8.16 s | 22 | 15 |
| main 預設 | 只用平均 | 7.20 s | 24 | 24 |
| 示範（相距 6 m，20 s） | 25 分身 | 11.10 s | 22 | 16 |
| 示範 | 只用平均 | 11.40 s | 23 | 21 |

- 碰撞框重疊指 0.6×0.4 m 的碰撞框；之前的檢查顯示這類重疊中，車身（0.55×0.30 m）不一定接觸。

推演耗時：
- 用離線評估的近距離時刻量，單一程序、40 個時刻的平均：25 分身每次 1281 ms，只用平均 326 ms，約 3.9 倍。
- 閉迴路整場的牆鐘時間只少約 25～30%（260 對 375 s、327 對 431 s）。4 個程序同時執行互相搶 CPU，整場也包含推演以外的計算。

## 結論與限制

- 只用平均在兩個場景都會超車，時間與 25 分身相近。
- 碰撞框重疊步數較多：24 對 15、21 對 16。
- 每個設定只跑一次；兩個場景都是相同的防守設定。差異是否穩定，尚未量測。

## 驗證

- 新增 1 項測試（`tests/test_paper_rollout_overtaking.py`）：
  - σ>0 的模型在只用平均時，仍等於一步平均的遞迴。
  - 分散為 0、亂數產生器不前進。
  - 搭配橢圓或非 bool 時報錯。
- [全套測試](unittest.log)：473 項，2 項失敗，與基線同名（`test_no_defense_for_ahead_alongside_far_or_unspecified_vehicle`）。
