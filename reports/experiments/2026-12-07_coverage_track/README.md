# 曲率涵蓋賽道 coverage 與曲率涵蓋率評估

日期：2026-12-07；分支 `master`；基於 `094c73f`，含未提交修改。

目的：讓日後 paper GP 的訓練資料涵蓋左右彎、不同半徑、S 彎與不同長度的直道，並能量化「測試賽道有多少位置落在訓練曲率範圍內」，作為論文中泛化論證的依據。
範圍：只建立賽道、鏡像選項與涵蓋率工具。沒有收集新資料，也沒有重新訓練 GP。

## 現況：現有訓練資料的曲率缺口

paper GP 的 14 維輸入含前車前方 0、1、2 m 的中心線曲率（`front_curvature_0／1／2`，ζ = 1.0 m，三點法、間距 0.5 m，左彎為正）。下文稱這三欄為曲率三元組 (κ0, κ1, κ2)。

paper GP v1（`models/compact/paper_gp_v1.npz`）的 5000 筆訓練輸入，反標準化後：

- κ 只有 0 與 +0.336 1/m 兩種值，也就是圓角矩形的直道與半徑 3 m 的左彎；
- 52.3% 三點都是直道，20.6% 三點都在左彎內，其餘 27% 是左彎的進彎與出彎；
- 右彎、其他半徑、左右換向（S 彎）都是 0 筆。

原因：`interaction_gp.py collect` 固定使用圓角矩形（四個同半徑的左彎）。

## 賽道設計

起點 (0, 0) 朝 +x、逆時針，16 段首尾相切的直線與圓弧（`core/track_factory.py` 的 `COVERAGE_SEGMENTS`）：

| # | 段 | 起點 | 用途 |
| --- | --- | --- | --- |
| 1 | 直線 12 m | (0, 0)，朝東 | 長直道 |
| 2 | 左 R5 90° | (12, 0) | 中彎 |
| 3 | 直線 4 m | (17, 5)，朝北 | |
| 4–5 | 右 R3 90° → 左 R3 90° | (17, 9) | S 彎（右→左），R3 與既有資料相同 |
| 6 | 直線 4+5√3 ≈ 12.66 m | (23, 15)，朝北 | 長直道，長度由閉合條件決定 |
| 7 | 左 R2 180° | (23, 27.66) | 髮夾彎 |
| 8 | 直線 2 m | (19, 27.66)，朝南 | |
| 9 | 右 R2 90° | (19, 25.66) | 急右彎 |
| 10 | 直線 17 m | (17, 23.66)，朝西 | 最長直道，長度由閉合條件決定 |
| 11 | 左 R8 90° | (0, 23.66) | 大半徑彎 |
| 12 | 直線 2 m | (−8, 15.66)，朝南 | |
| 13–14 | 左 R5 60° → 右 R5 60° | (−8, 13.66) | S 彎（左→右） |
| 15 | 直線 2 m | (−3, 5)，朝南 | |
| 16 | 左 R3 90° | (−3, 3) | 回到起點 |

![coverage 正向與鏡像](track.png)

圖中中心線依每點的三元組分類上色：灰為直道、藍為左彎、橘為右彎、紫為換向。

- 一圈 43+5√3 m 直線加 (52/3)π m 圓弧，共 106.11 m。左轉合計 600°、右轉 240°。
- 非相鄰路段（沿弧長相距 > 8 m）的中心線最近 4.0 m，位於髮夾兩側。
  - 路寬上限 3 m，保證中間至少留 1 m 的牆；`world_to_track` 用全域最近點投影，牆太薄時路緣的點可能投影到另一段。
  - 測試確認：路寬 1.5 時，髮夾兩側內緣的點都投影回自己那段。
- 鏡像（`TrackConfig.mirror`，y 取負）讓左右彎互換，S 彎順序也互換。正向＋鏡像合併後左右完全對稱。
  - 不用反向行駛：反向時 S 彎仍是右→左，只是進彎與出彎對調。
- 500 點時取樣間距約 0.21 m（圓角矩形與 kmdkl 約 0.11 m）。三點曲率在 R2 彎內有約 ±0.02 1/m 的起伏，見下圖。

![coverage 曲率剖面](curvature.png)

## 涵蓋率（`run.py coverage`）

設定：各賽道沿中心線每 0.1 m 取一組三元組；路寬用 main 目前的 1.5 m；Oschersleben 用 CSV 的 2.2 m 與 0.4 m 重取樣。|κ| < 0.05 1/m 視為直道。完整數字在 [coverage.json](coverage.json)。

![各來源的三元組分類](coverage.png)

| 來源 | 直道 | 左彎 | 右彎 | 換向 | κ 範圍（1/m） |
| --- | ---: | ---: | ---: | ---: | --- |
| paper GP v1 訓練樣本 | 52.3% | 47.7% | 0 | 0 | 0～0.337 |
| rounded_rectangle | 51.1% | 48.9% | 0 | 0 | 0～0.337 |
| kmdkl ×3 | 34.2% | 53.0% | 9.2% | 3.5% | ±0.337 |
| Oschersleben | 55.7% | 15.7% | 26.0% | 2.6% | −0.696～0.550 |
| coverage（正向） | 33.8% | 47.5% | 14.4% | 4.3% | ±0.52 |
| coverage＋鏡像 | 33.8% | 30.9% | 30.9% | 4.3% | ±0.52 |

細分類（進彎／彎內／出彎 × 左右 × |κ| 等級：緩 < 0.17、中 0.17～0.4、急 > 0.4）：

- 現有訓練樣本只出現 6 類：直道，以及左彎「中」的進彎、彎內、出彎，加上少量左彎「緩」的進出彎（R3 彎道的進出彎過渡處）。
- 全部共 20 類（直道、換向，加上 3 種位置 × 2 側 × 3 等級）；coverage＋鏡像 20 類都有，每一類至少 1.4%。
- coverage 正向單獨少了「右彎緩」的彎內（R8 只有左彎），由鏡像補上。

### 測試賽道被涵蓋的比例

「近鄰」：測試賽道的三元組與參考集合最近一點的歐氏距離 ≤ 0.05 1/m 的比例。
「逐欄範圍」：三欄都在參考集合逐欄 [min, max] 內的比例，與 `PaperGpModel` 判斷是否退回定速預測的規則相同（只看曲率三欄）。

| 測試賽道 | 參考集合 | 近鄰 | 逐欄範圍 |
| --- | --- | ---: | ---: |
| kmdkl ×3 | paper GP v1 訓練樣本 | 87.3% | 84.5% |
| kmdkl ×3 | rounded_rectangle 賽道 | 87.3% | 84.5% |
| kmdkl ×3 | coverage＋鏡像賽道 | **100%** | **100%** |
| Oschersleben | paper GP v1 訓練樣本 | 61.7% | 22.9% |
| Oschersleben | coverage＋鏡像賽道 | 76.5% | 98.5% |

- kmdkl：現有範圍外的 12.7% 是右彎與換向；coverage＋鏡像賽道完全涵蓋。
- kmdkl 冒煙測試（[2026-12-02](../2026-12-02_kmdkl_track/README.md)）中 31／350 次決策因前車曲率超出範圍而退回定速預測；這與上表的缺口一致。
- Oschersleben 仍有 23.6% 不在 0.05 的近鄰內（[分析日誌](logs/oschersleben_unsupported.log)）：
  - 1.0% 含 |κ| > 0.53，超出 coverage 的最大曲率；
  - 22.5% 的 κ 都在範圍內，但 2 m 內曲率變化大（三欄最大減最小的中位數 0.152，已涵蓋者為 0.002），主要是半徑漸變的彎道。coverage 的圓弧半徑固定，沒有這種形狀；
  - 門檻放寬到 0.10 時為 94.9%，0.15 時為 98.0%；
  - 下載圖的中心線曲率本身有取樣雜訊，這組數字只作參考。

### 限制

- 以上是**賽道層級**的涵蓋率：每 0.1 m 一點、各點權重相同。實際訓練樣本只來自兩車近距離互動的時段，分布會偏向超車發生的位置；收資料後需重算樣本層級的涵蓋率，**尚未量測**。
- 近鄰門檻 0.05 1/m 是人為選定的，GP 對近鄰外的輸入仍會內插；涵蓋率不等於預測誤差。
- 以 coverage 資料訓練後的離線誤差、kmdkl 上的閉迴路結果，**尚未量測**。
- 運動學模型沒有輪胎極限，前車在彎道不會因曲率減速（例如 7 m/s 過 R2 彎相當於 25 m/s² 側向加速度）；曲率主要透過幾何影響預測。

## 閉迴路冒煙測試（`run.py smoke`）

- 只確認新賽道能完整執行，不做成對比較。
- 設定：main 預設場景（攻方 3.5／前車 3.0 m/s，相距 4 m，起點 s=0，21 s），路寬 1.5，避撞責任 r_col 0.5。
- paper 用 `paper_gp_v1.npz`（只用圓角矩形資料訓練）、只用平均、換目標權重 0.3。

| | relative | paper |
| --- | ---: | ---: |
| 首次領先 | 13.10 s | 8.20 s |
| 結束時領先 | 7.14 m | 10.01 m |
| 碰撞框重疊步數 | 119 | 0 |
| 換目標次數 | 25 | 6 |
| no_feasible 決策 | 0 | 0 |
| GP 使用 | — | 108／350 次決策 |

- paper 有 242 次決策沒用 GP：
  - 182 次是車距超出範圍（訓練車距 −1.99～6.79 m），都發生在超車之後、攻方已領先超過 2 m；
  - 53 次是前車曲率超出範圍，`front_curvature_0／1／2` 各 34、11、8 次；
  - 其餘 7 次是起步時沒有歷史或上一步計畫。
- 每種只跑一場，兩者差異不能解讀為策略優劣。曲率造成的退回會在以 coverage 資料重訓後消失，屆時再比較，**尚未量測**。

## 驗證與檔案

- 新增 12 項測試：`tests/test_track_factory.py` 的 `CoverageTrackTests`（4）與 `MirrorTrackTests`（2），`tests/test_curvature_coverage.py`（6，含 `collect --track` 的賽道選擇）。
- `tests/test_track_switching.py` 的兩項測試加入 coverage；兩圈控制器測試的模擬秒數改為 max(21, 2 × 一圈 / 10 + 2)，coverage 一圈 106 m，21 s 跑不完兩圈。
- 全套 510 項，9 項失敗（[日誌](logs/unittest.log)）。在乾淨的 `094c73f` 工作樹上執行同 5 個模組，失敗的 9 項完全相同（[日誌](logs/baseline_094c73f_failing_modules.log)），都是既有失敗：
  - defend 相關 3 項測試，共 4 個失敗（cost_overtaking_integration、defending_integration 各 1，defending_strategy 2 個子案例）；
  - 視覺化 2 項測試，共 3 個失敗；
  - `test_lateral_paths_remain_trackable_through_all_four_corners` 2 個子案例，main 目前路寬 1.5 時失敗（測試假設 2.0 m）。

- `run.py`：形狀與曲率圖（`plot`）、涵蓋率（`coverage`）、冒煙測試（`smoke`）。
- `track.png`、`curvature.png`、`coverage.png`、`coverage.json`、`smoke_relative.json`、`smoke_paper.json`、`logs/`。

```powershell
$env:OPENBLAS_NUM_THREADS=1
.\.venv\Scripts\python.exe reports/experiments/2026-12-07_coverage_track/run.py plot
.\.venv\Scripts\python.exe reports/experiments/2026-12-07_coverage_track/run.py coverage
.\.venv\Scripts\python.exe reports/experiments/2026-12-07_coverage_track/run.py smoke relative   # 另跑 paper
.\.venv\Scripts\python.exe main.py --track coverage            # 加 --mirror 為鏡像
```

日後收集 coverage 資料的命令形式（本次未執行）：

```powershell
.\.venv\Scripts\python.exe interaction_gp.py collect --track coverage [--mirror] --features history --rear-strategy relative_overtake ...
```
