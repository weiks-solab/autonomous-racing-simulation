# 候選推演的幾何計算加速（結果逐位元不變）

日期：2026-12-02；分支 `master`；基於 `41c4fa8`，含未提交修改。

## 目的

候選推演每 0.02 s 一步，每一步都要重建 4 m 臨時參考路徑、做 Pure Pursuit 找點，再把位置投影回賽道。一次決策共 28 個候選 × 50 步。目標是減少這段的耗時，模擬結果必須逐位元不變。

只改寫法、不改算法；預測與真車執行仍共用同一套函式，兩者保持一致。

## 改動

| 檔案 | 改動 | 為何結果不變 |
| --- | --- | --- |
| `core/track.py` | `TrackSegments` 多存 `squared_lengths`、`unit_tangents`、`left_normals` | 與各函式原本當場算的式子相同，逐元素計算 |
| `core/track.py` | `forward_point_index` 由逐段 Python 迴圈改為 cumsum＋searchsorted | 段長與逐段 `np.linalg.norm` 相同；cumsum 依序相加。另以舊迴圈核對 |
| `core/track.py` | 新增 `Track.open_path_from_points`：內部產生的臨時路徑不再複製與重複檢查 | 只略過一定成立的檢查（形狀、有限值、寬度）；「相鄰點不可重合」仍檢查 |
| `core/track.py` | 相鄰點檢查與段長改寫成 `sqrt(add.reduce(v*v, axis=1))` | 與 numpy 2.2 `norm(axis=1)` 的實作相同；重合檢查用平方和 == 0，與 norm == 0 等價 |
| `core/track_geometry.py` | `world_to_track` 用快取的平方長度與法向量 | 同上 |
| `core/track_geometry.py` | 新增 `track_to_world_points_unchecked`，公開版檢查後呼叫它 | 計算式不變，只把輸入檢查移到外層 |
| `strategy/offset_path.py` | 取樣距離依設定快取；改用無檢查轉換與快速建構 | 取樣距離每次都相同；s、d 由已驗證的位置、動作與設定算出 |
| 上述三檔 | `np.clip`／`np.any`／`np.argmin`／`np.searchsorted` 改用陣列方法；整數索引的 clip 改為 minimum／maximum | 陣列方法與 np 函式是同一實作；整數沒有 ±0 問題 |

浮點的 clip 仍用 `clip`。改成 `minimum(maximum(...))` 時，−0.0 的正負號可能不同，所以沒有改。

## 驗證

**等價比對（逐位元）：** 用 [verify_more.py](verify_more.py) 在修改前、後各跑一次，比較逐步狀態、最後畫面與終端輸出的 SHA-256。

- 場景：[2026-11-24 等價驗證](../2026-11-24_refactor_equivalence/README.md) 的 11 個，另加 3 個候選推演較重的場景：
  - relative_overtake 完整 21 s；
  - interaction_overtake 示範 6 s；
  - paper_rollout_overtake 的 25 分身抽樣版 4 s。
- main 預設場景：vehicle-1 3.5 m/s、vehicle-2 3.0 m/s（`main.py` 目前值），預設攻方為 paper_rollout_overtake 的 Matérn 只用平均版。
- 結果：**14 個場景全部相同**（[baseline.json](baseline.json)、[after.json](after.json)）。

**單元測試：** 新增 [tests/test_geometry_fast_paths.py](../../../tests/test_geometry_fast_paths.py)，6 項。

- 在 4 條隨機與橢圓賽道（含開放與封閉）上，用修改前的實作照抄作為基準，比較 `forward_point_index`、`world_to_track`、`track_to_world_points`（含無檢查版）與 `generate_offset_track`，要求完全相等。
- 另檢查臨時路徑唯讀、仍會拒絕重合點，以及快取欄位與當場計算的值相同。
- [全套](unittest.log)：481 項，2 項失敗，都是 `test_no_defense_for_ahead_alongside_far_or_unspecified_vehicle`，與修改前同名。

## 耗時（6 s 場景）

- 命令：`python ab_timing.py <專案根目錄> <relative|paper> <標籤>`（[ab_timing.py](ab_timing.py)）。
- 修改前的版本：把專案複製到暫存區，將上面三個檔案換成 `41c4fa8` 的版本。
- 順序為前、後、前、後，同一台機器、沒有其他實驗同時執行。原始輸出見 [ab_timing.jsonl](ab_timing.jsonl)。

| 場景 | 項目 | 修改前（兩輪） | 修改後（兩輪） |
| --- | --- | ---: | ---: |
| relative_overtake | 單一候選評估 | 8.74、9.65 ms | 5.53、5.53 ms |
| relative_overtake | 攻方合計 | 25.0、27.6 s | 15.8、15.8 s |
| relative_overtake | 守方合計 | 6.31、6.78 s | 4.06、4.03 s |
| relative_overtake | 整場牆鐘時間 | 31.5、34.6 s | 20.0、20.0 s |
| paper（Matérn、只用平均） | 單一候選評估 | 12.2、12.9 ms | 7.89、7.07 ms |
| paper | 候選評估合計 | 33.6、35.6 s | 21.8、19.5 s |
| paper | GP 推演合計 | 28.1、28.4 s | 28.9、28.3 s |
| paper | 攻方合計 | 62.9、65.3 s | 51.5、48.6 s |
| paper | 守方合計 | 8.65、8.86 s | 5.42、4.97 s |
| paper | 整場牆鐘時間（含載入模型約 18 s） | 88.7、91.2 s | 73.1、70.4 s |

- 候選評估與守方都快約 1.6～1.7 倍。
- paper 的 GP 推演沒有變，因為這次沒有改 GP。
- 6 s 場景共 100 次攻方決策（另計數確認），每次 27.6 個候選。
  - paper 攻方每次決策約 629～653 ms → 486～515 ms。
  - 其中候選評估 336～356 → 195～218 ms；GP 約 283～289 ms，不變。
- 決策週期是 50 ms，仍無法即時運算。

## 剩下的時間在哪裡

修改後，以 400 個實際候選推演做 cProfile：

- 投影回賽道（`world_to_track`，500 段全搜尋）約 25%；
- 產生臨時路徑約 36%；
- Pure Pursuit 約 29%；
- 自行車模型本身約 5%。

每一步仍有約 40 次 numpy 呼叫，每次的固定開銷約 1～3 µs，與陣列大小幾乎無關。在不改結果的前提下，單一推演的寫法已接近極限。要再大幅加速，需要減少呼叫次數，例如把 28 個候選放進同一個陣列一起推演。

修改前估計這部分可快約 2 倍，實測為 1.6～1.7 倍。

## 限制

- 等價只核對 14 個場景與上述時長，不保證所有參數組合都逐位元相同；realtime 畫面模式未比對。
- `forward_point_index` 的段長由逐段 `norm`（內部走 `dot`）改為整批乘加。這兩種寫法的相等性是實測得出（40 萬組向量與上述測試），不是由程式碼結構保證。
- 耗時是單機兩輪的量測，機器本身的波動約 10%。
