# kmdkl 賽道：論文賽道形狀放大 3 倍

日期：2026-12-02；分支 `master`；基於 `41c4fa8`，含未提交修改。

## 賽道

形狀取自 Lee et al., "Kernel-based Metrics Learning for Uncertain Opponent Vehicle Trajectory Prediction in Autonomous Racing", RA-L 2024 的公開程式：HMCL-UNIST/OpponentPredictionWithKMDKL 的 `racepkg/include/racepkg/path_generator.py`（MIT 授權標頭）。

原始碼以 [長度, 半徑] 定義一圈，共 8 段：

| 段 | 長度 | 半徑 |
| --- | --- | --- |
| 1 | 2.3 | 直線（原始碼以 r=999 近似） |
| 2 | π | 1，左轉 180° |
| 3 | 2.3 | 直線 |
| 4 | π/2 | −1，右轉 90°，形成中間的窄縫 |
| 5 | π | 1，左轉 180° |
| 6 | 2.0 | 直線 |
| 7 | π/2 | 1，左轉 90° |
| 8 | 2.0 | 直線 |

- 路寬 1.7，一圈 8.6+3π≈18.0。原始碼把這 8 段重複兩次，等於兩圈，這裡只取一圈。
- 手算驗證閉合：起點 (0,0) 朝 +x，依序經過 (2.3,0)、(2.3,2)、(0,2)、(−1,3)、(−3,3)、(−3,1)、(−2,0)，回到原點且方向回到 +x。

### 實作（`core/track_factory.py`）

- `KMDKL_SEGMENTS` 存上表；直線用真正的直線，不沿用 r=999，這樣才剛好閉合。
- `_segment_loop` 把直線與圓弧首尾相切地串起來，依弧長等距取 `TRACK_POINT_COUNT` 點，取樣方式和圓角矩形相同。
  - 終點沒有回到起點、或方向沒有轉滿 2π 時拋錯。
- 整體依 `TRACK_KMDKL_SCALE`（預設 3）放大，路寬用 `TRACK_WIDTH`（2.0 m）。
- 路寬必須小於兩條平行直線的中心距（2 × 倍數），保留中間的牆；倍數 1 時可設路寬 1.7，與原始尺寸相同。
- 以 `python main.py --track kmdkl` 或 `TRACK_NAME="kmdkl"` 使用；預設賽道不變。

![kmdkl ×3](track.png)

放大 3 倍後彎道半徑 3 m，與圓角矩形的彎相同，一圈 54.07 m。路寬沒有跟著放大，所以中間的島寬約 4 m，比論文圖粗；形狀的拓撲相同。

## 計算量（`run.py timing`）

- 場景：main 預設場景 6 s，攻方分別用 relative_overtake 與 paper_rollout_overtake，守方 defend。
- 兩條賽道都是 500 個中心線點，間距 0.108 m（kmdkl）與 0.118 m（圓角矩形）；投影與臨時路徑的計算量只和點數有關。
- 每種組合依序執行，不同時跑其他程序。

| 回合 | 攻方 | 賽道 | 每個候選評估 | 其中 bicycle 推演 | GP 推演（每次） | 守方合計 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | relative | 圓角矩形 | 3.35 ms | 3.22 ms | — | 2.47 s |
| 1 | relative | kmdkl | 3.05 ms | 2.92 ms | — | 2.20 s |
| 1 | paper | 圓角矩形 | 5.38 ms | 5.16 ms | 276 ms | 3.62 s |
| 1 | paper | kmdkl | 7.24 ms | 6.96 ms | 220 ms | 4.99 s |
| 2 | paper | kmdkl | 8.50 ms | 8.17 ms | 248 ms | 5.99 s |
| 2 | paper | 圓角矩形 | 8.35 ms | 8.02 ms | 325 ms | 5.79 s |

- 同一回合內，兩條賽道的差異在 −9%～+35%，而且方向不一致。
- 同一條圓角矩形在兩個回合之間就差了 55%（5.38 對 8.35 ms），所以這些差異是機器本身的變動，不是賽道造成的。
- 第 2 回合兩條賽道幾乎相同（8.50 對 8.35 ms）。
- 結論：kmdkl 與圓角矩形的計算量相當，沒有額外成本。
- 原始輸出在 `timing.jsonl`，第 1 回合 4 行、第 2 回合 2 行。

## 閉迴路冒煙測試（`run.py smoke`）

- 確認在新賽道上能完整執行，不做成對比較。
- 設定：main 預設場景（攻方 3.5／前車 3.0 m/s，相距 4 m，21 s）。避撞責任用 main 目前的橢圓 0.6／0.45；paper 用 RBF、只用平均。

| | relative | paper |
| --- | ---: | ---: |
| 首次領先 | 14.00 s | 19.70 s |
| 結束時領先 | 6.18 m | 2.31 m |
| 碰撞框重疊步數 | 148 | 98 |
| 換目標次數 | 24 | 15 |
| no_feasible 決策 | 0 | 4 |
| GP 使用 | — | 291／350 次決策 |

- 兩者都能跑完 21 s 並超車。
- 對照：同設定在圓角矩形上，relative 是 8.90 s、47 步，paper 是 13.66 s、28 步（[橢圓實驗](../2026-12-02_ellipse_responsibility/README.md)）。這條賽道對兩者都更難，碰撞也更多。
- paper 有 59 次決策沒用 GP：
  - 31 次是前車曲率特徵超出範圍，`front_curvature_0／1／2` 各 15、10、6 次；
  - 其餘是航向誤差、橫向位置、車距超出範圍，以及起步時沒有歷史或上一步計畫。
- GP 訓練資料只來自圓角矩形，只有左彎，右彎的負曲率不在範圍內，該處會退回定速預測。

### 路寬 1.5 m（之後 main 的 `TRACK_WIDTH` 改為 1.5）

其他設定與上面相同，結果存在 `smoke_<策略>_width1.5.json`，命令是 `run.py smoke <策略> width1.5`。

| | relative 2.0 m | relative 1.5 m | paper 2.0 m | paper 1.5 m |
| --- | ---: | ---: | ---: | ---: |
| 首次領先 | 14.00 s | 14.00 s | 19.70 s | **未超車**（結束時落後 0.95 m） |
| 碰撞框重疊步數 | 148 | 16 | 98 | 102 |
| 換目標次數 | 24 | 22 | 15 | 15 |
| GP 因曲率退回 | — | — | 31 | 46 |

- 每種只跑一場。
- 攻守雙方的橫向候選都經過 `strategy/common.py` 的 `lateral_targets`，只保留 |d| ≤ 路寬/2 − 半車寬 0.15 − `safety_margin` 的目標。
  - 這兩場執行時，攻守的 `safety_margin` 都是 0.1：
    - 路寬 2.0 時上限 0.75 m，±0.6 保留；
    - 路寬 1.5 時上限 0.5 m，±0.6 被移除，雙方最多只能橫移 ±0.4。
  - 實際選用的目標 d：
    - paper：2.0 m 時 {−0.6, −0.4, −0.2, 0, 0.4, 0.6}，1.5 m 時 {−0.4, 0, 0.2, 0.4}；
    - relative：1.5 m 時 {−0.4, −0.2, 0, 0.2, 0.4}。
- 這些差異與「雙方可用的橫移範圍縮小」一致，但每種只有一場，尚未逐步分析。
- 之後 main 的攻守 `safety_margin` 改為 0，路寬 1.5 時上限回到 0.6 m。
  - 改用依路寬等距的 7 個目標重跑 relative（`smoke_relative_count7.json`），目標集合同樣是 {0, ±0.2, ±0.4, ±0.6}。
  - 結果與路寬 2.0 那場逐項相同：決策序列、gap、碰撞步數都一致，14.00 s 超車、碰撞 148 步。

## 限制

- 每種策略只跑一場，結果只用來確認能執行。
- 放大倍數只做了 3；倍數 1（論文原尺寸）只做了建立與投影的單元測試，沒有跑閉迴路。
- GP 沒有用這條賽道的資料重新訓練。

## 驗證與檔案

- 新增 4 項測試（`tests/test_track_factory.py` 的 `KmdklTrackTests`）；`tests/test_track_switching.py` 的兩項測試加入 kmdkl，涵蓋兩圈控制器與資料匯出共用賽道。
- 全套 490 項，5 項失敗，都是既有的：2 項 defend 與基線同名，3 項視覺化測試在 `015134b` 同樣失敗（`logs/unittest.log`）。
- `run.py`：形狀圖、計時、冒煙測試。
- `track.png`、`timing.jsonl`、`smoke_relative.json`、`smoke_paper.json`、`logs/`。

```powershell
$env:OPENBLAS_NUM_THREADS=1
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_kmdkl_track/run.py plot
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_kmdkl_track/run.py timing kmdkl relative   # 另跑 rounded_rectangle 與 paper
.\.venv\Scripts\python.exe reports/experiments/2026-12-02_kmdkl_track/run.py smoke relative          # 另跑 paper
```
