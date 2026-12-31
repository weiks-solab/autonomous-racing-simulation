# Racing Overtake Simulator

輕量的 Python 2D 賽車模擬器。每輛車各自使用運動學自行車模型與 Pure
Pursuit 控制器，車輛數量可自由增加。

車數、策略與各項參數集中在 `main.py` 開頭的參數區；目前示範的配置以該處為準
（撰寫時為 `vehicle-1` 以 `relative_overtake` 進攻、`vehicle-2` 以 `defend` 防守）。
未指派策略的車持續跟隨中心線。
策略決定橫向目標、平滑路徑與可選的速度上限。
方向盤角度及加減速度由 Pure Pursuit 控制器計算。

**目前進展：GP 資料收集 → 訓練 → 模型預測已串接，並已實際跑過預測。**
最新結果與限制見 [每週研究摘要](reports/research_log.md)，已有
[整圈 GP 路線圖](reports/experiments/2026-11-16_gp_visualization/gp_route.png) 與
[模擬預測畫面](reports/experiments/2026-11-16_gp_visualization/gp_live_preview.png)。

## 安裝與執行

基本模擬需要 Python 3.10 以上、NumPy 與 Matplotlib。
GP 訓練與載入 GP 模型需要 scikit-learn，相依清單見 `requirements-gp.txt`。
`main.py` 的 `GP_PREDICTION_ENABLED` 預設為 `False`；只安裝基本套件即可執行模擬。
要使用 GP 時，先準備模型並改為 `True`，見「在進攻策略使用 GP」。

```bash
python3 -m pip install -r requirements.txt
python3 main.py
```

依 `main.py` 的選圖與 `SIMULATION_SECONDS` 模擬，再顯示賽道邊界、各車軌跡與車身。

想看平順的動畫，用先算後播（見下一節）：

```bash
python3 main.py --replay
```

邊算邊畫、可逐步觀察每次決策（畫面會隨決策計算停頓）：

```bash
python3 main.py --realtime
```

停用防守時，所有指派 `defend` 的車改為跟隨中心線，其他策略保持原設定：

```bash
python3 main.py --replay --no-defense
```

只想暫時換圖或改時長，不必改檔：`--track Oschersleben`、`--seconds 10`。
若環境使用 `python` 指令，將上述 `python3` 換成 `python` 即可。

## 平順播放：`--replay`

`--realtime` 在同一執行緒邊算邊畫。重新決策的那一步要算數十到上百毫秒，
畫面因此「兩幀很快、停一下」反覆出現，整體也比實際時間慢。
`--replay` 先不開視窗把整場算完（終端每 10% 印一次進度），再依模擬時間播放：

- 預設以實際速度播放；`--speed 0.5` 為半速，`--speed 2` 為兩倍速。預設倍率在 `main.py` 參數區⑥的 `PLAYBACK_SPEED`。
- 畫面跟不上時跳過中間幀，維持速度；最後一幀一定顯示，播完後視窗保留。
- Windows 預設計時器刻度約 15.6 ms，播放期間會暫時改為 1 ms，讓幀間隔均勻。
- 播放內容與一般執行最後的畫面相同，不影響模擬結果；需等計算完成才開始播放。
- 不顯示候選路徑與 GP 預測時，不保存候選快照，以節省記憶體。

量測與限制見 [播放與快取紀錄](reports/experiments/2026-11-24_replay_and_track_cache/README.md)。

## 策略速度要求與離散速度候選

`StrategyDecision.speed_limit` 的單位為 m/s。`None` 沿用控制器的巡航目標，
非負有限數值將本次目標設為 `min(巡航目標, speed_limit)`。
實際車速透過加減速度與 kinematic bicycle 逐步更新，巡航設定會保留供取消限制後使用。
負值、NaN 與 infinity 會拋出 `ValueError`。

在策略的 `update()` 中，可以沿用目前路徑並回傳指定的速度要求。
以下例子假設 `decision` 是已有的決策。

```python
from dataclasses import replace

slower = replace(decision, speed_limit=2.0)    # 目標速度上限 2 m/s
stopping = replace(decision, speed_limit=0.0)  # 透過正常控制逐步停止
cruising = replace(decision, speed_limit=None) # 恢復原巡航目標
```

控制器共用 `core/pure_pursuit.py` 的 `compute_speed_acceleration()`，使用
`a_cmd = clip(speed_gain * (v_ref - v), -max_deceleration, max_acceleration)`。
加速與減速上限的單位均為 m/s²，設定值須為正且有限。
舊呼叫省略 `max_deceleration` 時，會沿用 `max_acceleration` 的對稱限制。
`main.py` 可分別調整 `MAX_ACCELERATION` 與 `MAX_DECELERATION`。

`predict_bicycle_trajectory(..., speed_limit=...)` 每一步使用相同控制器與模型。
相對進度策略將速度要求存進 `RelativeCandidate`，選中後連同 maneuver 放入
`StrategyDecision`，再由 `main.py` 或資料收集入口傳入 `SimulatedVehicle.step()`。
候選快照及其標籤也保留速度要求，方便辨識同一路徑的不同速度。

### 啟用相對進度策略的速度候選

在 `main.py` 的 `RELATIVE_OVERTAKING_CONFIG` 將 `speed_candidates_enabled` 設為 `True`，
並用 `speed_candidate_delta` 調整原本的速度差，預設為 1.0 m/s。策略類別的開關預設為 `False`。
`extra_speed_candidate_deltas` 可再增加較低速候選，目前 main 加入前車 −4 m/s：

```python
speed_candidates_enabled=True,
speed_candidate_delta=1.0,             # 保留前車 -1 m/s
extra_speed_candidate_deltas=(4.0,),  # 再加前車 -4 m/s
```

速度差填正值，`4.0` 表示減去 4 m/s；單一值的 tuple 也要保留逗號。
例如前車 9 m/s，每條橫向候選都會比較巡航、9、8、5 m/s。
改成 `(2.0, 4.0)` 可增加兩個速度差；填 `()` 則只有匹配與 −1 m/s。

- 有前方目標時，每條橫向候選都搭配巡航（`None`）、前車車速與
  `max(前車車速 - 各速度差, 0)`，展開成全組合；九條橫向 × 四種速度最多 36 條。
  與原目標相同的橫向候選保留進行中橫移的起點。
- 僅加入低於巡航目標且互不重複的速度要求，負的目標速度截為 0；速度差本身必須非負且有限。
- 全部候選共用初始狀態、預測視野及對手預測，經既有同時間矩形碰撞檢查後，
  以「終點相對間距＋安全距離成本」取最小值，見下方相對進度策略。
- 全部候選都被剔除時記錄 `no_feasible_path`，改選第一次預測碰撞最晚的候選；
  碰撞時間相同時選速度要求較低者，仍相同再選自車進度較多者。
  決策採用該候選的路徑與速度要求，候選圖仍標出被選中的不可行候選。

每次決策的 rollout 數量約為原本的 3 倍。11/23 在預設場景量到的每次決策平均
約 255 ms，原本約 76 ms，見
[量測紀錄](reports/experiments/2026-11-23_speed_cost_fallback_bicycle_defense/README.md)。

對手的 `constant_speed=True` 維持零加速度，GP 對手預測沿用原有假設。
目前功能提供速度要求與短視野候選比較，自動避碰、緊急煞車與完整 fallback 尚未實作。

執行速度要求的回歸測試與全部測試。

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_speed_requests -v
.\.venv\Scripts\python.exe -m unittest
```

固定決策測試透過正式 `main.py` 執行流程，逐步比較直線與彎道上的 x、y、yaw、velocity，
絕對容許誤差為 `1e-10`。停止測試以 `1e-6 m/s` 判斷接近停止。
本次案例與測試日誌保存於 [速度要求驗證](reports/experiments/2026-11-17_speed_requests/README.md)。

雙車閉迴路案例可執行 `reports/experiments/2026-11-17_speed_requests/verify_closed_loop.py`，
使用相同初始條件，在 1 秒內持續重規劃並記錄實際減速與碰撞結果。
命令與量測見 [閉迴路驗證紀錄](reports/experiments/2026-11-17_speed_requests/README.md#1117-追加的雙車閉迴路驗證)。

## 試探跟車策略 probe_follow

用圓角矩形賽道觀看新的雙車場景，使用基本 `requirements.txt` 即可執行。

```powershell
.\.venv\Scripts\python.exe main.py --probe-follow --realtime
```

省略 `--realtime` 會先計算，再顯示結果。
此場景從靜止起步，前車在前方 4 m，巡航目標為 3 m/s，後車巡航上限為 4 m/s。
後車使用 `probe_follow`，前車使用既有 `defend` 回應後車的實際橫向位置。

在 `main.py` 上方調整 `PROBE_VEHICLE_SPECS`、`PROBE_STRATEGY_ASSIGNMENTS` 與
`PROBE_FOLLOWING_CONFIG`。一般策略對照表也可指派 `StrategyAssignment("probe_follow")`，
每台車會建立自己的策略物件。

使用一般 `STRATEGY_ASSIGNMENTS` 配置時，執行 `python main.py --realtime`。
`--probe-follow` 會使用專用的 `PROBE_VEHICLE_SPECS` 與 `PROBE_STRATEGY_ASSIGNMENTS`。

策略在目前階段允許的可行候選中，以四項成本的總和取最小值。

- `gap` 追蹤目標後軸車距，`main.py` 明確設定前車 s 減後車 s 為 2.5 m，對預測期間的平方誤差取平均。
- `speed` 懲罰預測終點的沿賽道相對速度，減少到達目標時仍快速接近的情形。
- `probe` 鼓勵靠近本輪的左右試探位置。
- `switch` 懲罰相鄰決策的橫向目標變化。

車距接近目標的 ±1 m 後，依「左、回中、右、回中」循環試探。
開始一個階段後固定其橫向目標，首次實際到達目標的 ±0.1 m 內才開始計時，
繼續維持該目標 2 秒後進入下一階段；回中階段也使用相同保持時間。
在 `main.py` 的 `PROBE_FOLLOWING_CONFIG.hold_seconds` 可調整，例如改為 `3.0` 表示 3 秒。
保持期間的車距波動與追蹤誤差不重置計時，速度仍照常重規劃。
該目標有可行候選時，只比較同一目標的速度；全部不可行時中止保持，允許選其他可行路徑。
返回中心線後，下一次向側邊試探仍須車距進入上述範圍。
每輪比較回中、目前目標與本次試探目標，搭配前車速度 −1、0、+1 m/s，
並加入後車原巡航速度供追近；以原巡航目標為上限、以 0 為下限，去除重複值。
例如前車 10 m/s、後車巡航 12 m/s 時，比較 9、10、11、12 m/s，每條路徑最多四種速度。
因此後車可在落後時追近，接近後再由成本選擇匹配或減速。

所有候選沿用 Pure Pursuit 與 bicycle rollout，保留進行中的橫移起點。
既有車身碰撞檢查與整段預測的車頭／車尾縱向投影留距各自剔除候選，留距預設 0.3 m。
對手沿用定速、等 d 預測，實際防守由前車自己的策略執行。
全部候選被剔除時回報 `no_feasible_path` 並沿用前一個決策，此行為的限制仍須留意。

先前低速圓角場景完成 21 秒閉迴路測試；加入巡航候選後，另完成 10／12 m/s 的 15 秒前後比較。
延長保持後，當下 1 m 初距的 15 秒場景出現左、右、左，首次到達後分別維持目標約 2.06、2.08、2.02 秒。
目標車距是成本偏好，實際車距與橫向位置仍有波動，起步時將前車視為定速的限制仍存在。
逐步 CSV 保存決策當下的雙車狀態、試探目標、速度要求與執行加速度，可供後續 GP 互動資料處理。
GP 互動模型的離線資料收集及訓練入口為 `interaction_gp.py`，預測 0.5 秒後的前車橫向位移；
命令、輸入與限制見 [GP 訓練文件](GP_TRAINING.md#試探互動第一階段05-秒反應預測)。規劃器接入仍待實作。
另有 `train_action_gp.py` 沿用目前 main 設定，增加後車已執行候選的 `d_target` 作為第八項輸入，
固定 20 場按 12／4／4 分開，預設每場 25 秒並使用全部有效訓練樣本；
操作與欄位定義見 [八輸入 GP](GP_TRAINING.md#八輸入動作條件式互動-gp)。
設定、成本公式、量化結果與圖表見 [試探跟車驗證](reports/experiments/2026-11-17_probe_following/README.md)。

## 在進攻策略使用 GP

直接執行 `python main.py --realtime`。在 `main.py` 上方調整：

```python
GP_PREDICTION_ENABLED = True  # False：恢復原來的對手預測。
GP_MODEL_PATHS = {
    "vehicle-2": "models/gp/20261111T064250Z_dbc5bc95/model.pkl",
}
```

字典的 ID 是「要用 GP 預測的對手」，不是進攻車。新增其他 ID 可指定其他模型；
未指定的車沿用原本定速、等 d 的自行車預測。相同模型只載入一次，各進攻車仍持有獨立觀測歷史。
模型必須來自可信任的本機訓練，輸入為 `opponent_s`、答案為同時刻 `opponent_current_d`，
並用相同賽道。模型與 scikit-learn 不存在時會報錯，不會自動訓練或安裝。

決策邏輯：

1. 用相鄰決策觀測的 s 變化估計對手縱向速度，預測期間保持固定；首次觀測以車身速度近似。
2. 計算 `s(t) = s0 + 縱向速度 × t`，封閉賽道查 GP 時繞回一圈範圍。
3. 查 `d(t) = GP(s(t))`，轉成 x/y，從 GP 曲線前方 0.05 m 的方向估計航向。
4. 對手預測供所有候選共用；沿用原本同時間車身矩形重疊檢查，先剔除碰撞候選。
5. 其餘候選依原成本 `目前間距 + 對手前進量 - 自車前進量` 取最小值；Pure Pursuit 繼續控制自車。

預測的 t=0 保留實際位置與航向，縱向速度為零時維持原位。
目前直接使用 GP 平均值，未加入起步補償、平滑接續、標準差膨脹或異常回退；
第一個未來點可能與目前觀測不連續。全部候選被剔除時仍沿用原路徑，不保證無碰撞。
這次僅接入 `main.py` 的 `relative_overtake`；資料收集入口與其他進攻策略保留原行為。
原始模型被 Git 忽略，其他電腦需自行提供相容模型並修改路徑，或關閉 GP。

### 互動歷史 GP 超車：interaction_overtake

```powershell
.\.venv\Scripts\python.exe main.py --interaction-overtake --replay
```

示範場景是圓角矩形：rear 用 `interaction_overtake`（4 m/s），front 用 `defend`（3 m/s）。設定在 `main.py` 的 ⑤-2：

- `INTERACTION_GP_MODEL_PATH`：13 維互動歷史 GP，預設是 M1-30，只在本機。
- `INTERACTION_OVERTAKING_CONFIG`：
  - `conditioning="candidate"`：每個橫向候選用自己的目標 d 查 GP，與訓練時 d_target 的定義（當下採用的目標）一致。
  - `conditioning="previous"`：用上一次決策的目標查一次，所有候選共用。
  - `band_sigma`：另檢查前車在 平均 ± kσ 的邊界軌跡。

做法：

1. 每步記錄雙車 d，用 t−0.2、t−0.4 s 的歷史組成與訓練相同的 13 維特徵（`strategy/interaction_features.py`，訓練資料也呼叫同一套函式）。
2. GP 預測前車 0.5 s 後的 Δd（平均 μ、標準差 σ）。前車軌跡縱向定速，d 在 0.5 s 內線性移到 d0+μ，之後維持。
3. 候選、成本與避撞責任約束都沿用 `relative_overtake`，只換掉前車預測，另加 ±kσ 邊界檢查。
4. 以下情況退回定速等 d，此時行為與 `relative_overtake` 相同，決策說明會標示 `gp=off(原因)`：
   - 歷史不足 0.4 s。
   - 任一輸入超出模型訓練資料的最小～最大值。
   - 後車與前車速度差超出訓練範圍。
   - 目標 d 不是訓練過的值。

限制：模型只在圓角矩形、前車約 1.4～6.9 m/s、車距約 1.6～6.8 m 的資料上訓練。
並排超越（車距 <1.6 m）一定退回；候選只能用訓練過的 0、±0.3、±0.45、±0.6 m。
評估見 [互動 GP 超車評估](reports/experiments/2026-11-24_interaction_overtake/README.md)。

### 沿上一步軌跡推演對手：rollout_overtake

在 `STRATEGY_ASSIGNMENTS`（或 `INTERACTION_STRATEGY_ASSIGNMENTS`）指派 `StrategyAssignment("rollout_overtake")`。
它與 interaction_overtake 共用 `INTERACTION_GP_MODEL_PATH`，設定在 `main.py` ⑤-3 `ROLLOUT_OVERTAKING_CONFIG`。

1. 取上一次決策選中候選的預測軌跡（不從目前狀態重算），對齊到現在。
2. 沿這條軌跡每 `rollout_step` 秒查一次 GP，推出前車軌跡。
   - 自車位置用上一步軌跡，前車用推演值；每步增量＝0.5 s Δd × step／0.5。
3. 所有候選依這條前車軌跡選擇，不做選後複查。
4. 退回與維持：
   - 第一次決策、歷史不足或第一個節點超出範圍時退回定速等 d。
   - 後段超出範圍時維持最後的 d。

單場示範見 [rollout_overtake 示範](reports/experiments/2026-11-25_rollout_overtake/README.md)。

模型載入與預測在 `strategy/gp_prediction.py`，選路與成本仍在 `strategy/relative_overtaking.py`。

### 論文方式：paper_rollout_overtake

在 `STRATEGY_ASSIGNMENTS` 指派 `StrategyAssignment("paper_rollout_overtake")`。
它預設使用論文格式一步 GP，設定在 `main.py` ⑤-4：
- 前車模型：`OPPONENT_MODEL` 選 `"gp"`（預設）或 `"oracle"`（見下方[理想的前車預測](#理想的前車預測oracle)）。
- GP 模型：`PAPER_GP_MODEL` 填 `PAPER_GP_MODELS` 的名稱（`"rbf"`、`"matern"`、`"coverage"`），精簡檔已進 Git。
- `PAPER_ROLLOUT_OVERTAKING_CONFIG`：候選、成本與避撞責任沿用 ④ 的 `RELATIVE_OVERTAKING_CONFIG`，常調的項目（決策週期、分段避撞）在 `relative=replace(...)` 中列出，其餘改 ④。
- 前車推演方式：`OPPONENT_ROLLOUT` 選 `"shared"`（預設）或 `"per_candidate"`，GP 與 Oracle 都適用。
做法參照 Lee et al.（RA-L 2024），規劃器沿用候選＋Pure Pursuit，不是論文的 MPCC。

1. 取上一次決策選中候選的預測軌跡，對齊到現在（同 rollout_overtake）。
2. Q=25 個樣本從前車目前狀態出發，每 0.1 s 用 14 維特徵查 4 個 GP。
   - 每個樣本從 N(μ, σ²) 抽 [Δs, Δd, Δe_ψ, Δv]，更新自己的狀態。
   - 自車狀態：第 0 步用實際觀測，之後取上一步軌跡。
3. 樣本平均當作前車預測，用於成本與避撞檢查。避撞責任的圓 r_col 改成橢圓：沿賽道半軸 r_col＋kσ_s、橫向半軸 r_col＋kσ_d，k 預設 2。
4. 候選與成本同 `relative_overtake`。因為沒有 d_target，候選不必限定訓練過的目標。
   換目標成本 `switch_weight` 目前與 relative_overtake 相同為 0（0.5 與 0.3 的差別見 [換目標成本實驗](reports/experiments/2026-11-25_paper_switch_cost/README.md)）。
   可選的分段避撞見「避撞責任約束」下的[分段避撞](#分段避撞近期硬剔除遠期侵入成本)。
5. 退回：
   - 第一次決策、歷史不足或第 0 步超出 GP 訓練範圍時，退回定速等 d，此時決策與 `relative_overtake` 相同。
   - 後段超出範圍的樣本改為等速等 d 前進。
6. main 用 `mean_only=True`：只用 GP 平均推一條軌跡、不抽樣，推演約快 4 倍，但沒有 σ，不能開橢圓（`ellipse_sigma` 須為 0）。
   - 每次決策約 0.57 s；21 s 的場景在決策週期 0.05 s 約 3 分鐘、0.2 s 約 1.5 分鐘，建議用 `--replay`。
7. 前車推演 `OPPONENT_ROLLOUT`（⑤-4）：
   - `"shared"`（預設）：沿上一步計畫推一次，所有候選共用（上面 1～3 的作法）。
   - `"per_candidate"`：每條候選以自己的 1 s 軌跡當自車未來，一起批次推演前車，評分時用自己那份；選中候選的那份成為本步的前車預測與畫面顯示。GP 須 `mean_only=True`。
   - 可與分段避撞同時開啟。20 組比較見[逐條候選推演](reports/experiments/2026-12-09_per_candidate_rollout/README.md)與[逐條×分段](reports/experiments/2026-12-29_per_candidate_staged/README.md)。

模型載入在 `strategy/paper_gp.py`，策略在 `strategy/paper_rollout_overtaking.py`。
單場示範見 [paper_rollout_overtake 示範](reports/experiments/2026-11-25_paper_rollout_overtake/README.md)。

### 理想的前車預測：Oracle

`strategy/oracle_prediction.py` 直接執行前車真正的防守策略、Pure Pursuit 與自行車模型，用來排除 GP 誤差、單獨研究規劃架構。
把 `main.py` ⑤-4 的 `OPPONENT_MODEL` 改為 `"oracle"`，`paper_rollout_overtake` 就改用 Oracle，候選、成本與避撞設定不變，也不載入 GP。

每一步在所有車更新決策前複製前車狀態，再推演前車的反應。`main.py` ⑤-4 的三個開關：

| 開關 | 選項 |
|---|---|
| `OPPONENT_MODEL` | `"oracle"` 使用 Oracle；`"gp"` 使用 GP |
| `OPPONENT_ROLLOUT` | `"shared"`：沿自車上一步計畫推一次，所有候選共用，第一次決策退回定速。`"per_candidate"`：每條候選用自己的軌跡各推一次，第一次決策就能使用 |
| `ORACLE_BATCH` | `True`（預設）：所有候選同步推進，前車的自行車推演合併計算。`False`：逐條計算，只供核對。兩者結果相同 |

- 28 條候選逐條推演，每次決策約 1.2 s（`ORACLE_BATCH=False` 約 12 s）；21 s 的場景約 3～4 分鐘，共用推演約 1～1.5 分鐘。建議用 `--replay`。
- 預測時域（攻方與守方的 `prediction_horizon`）、`MODEL_CONFIG.time_step`、攻守雙方的 `decision_period` 與候選數都直接讀取設定，修改後不必改 Oracle。時域不是時間步的整數倍時，最後一步較短，與候選軌跡的時間格點一致。時間步越小或決策越密，計算時間越長。
- 沒有 σ，`ellipse_sigma` 須為 0。
- 與 GP、定速的比較見 [Oracle 共用推演](reports/experiments/2026-12-31_oracle_shared/README.md)。

也可以直接呼叫模型：

```python
snapshot = capture_opponent(manager.strategies["vehicle-2"], front_observation, time_seconds)
rollouts = OracleOpponentModel(prediction_configs).rollouts(snapshot, rear_observation, plans, track)
```

- `plans` 為 `[(後車預測軌跡, 該軌跡上對應現在的時間), ...]`：共用推演給一條上一步計畫，逐條推演給各候選與 `0.0`。
- 每條各自推演 `horizon` 秒（預設 1 s），不影響真實模擬；前車每步只看得到後車當下的狀態。
- `rollouts[i].prediction` 是 `BicyclePrediction`，可直接當作規劃器的前車預測。
- `OracleOpponentModel(prediction_configs, batch=False)` 改為逐條計算。
- 前車只支援 `defend` 與 `centerline`。驗證見 [Oracle 前車模型](reports/experiments/2026-12-31_oracle_opponent/README.md)。

### 顯示 GP 路線與即時預測

離線產生涵蓋整圈賽道的 GP 平均路線，不需要執行模擬：

```powershell
.\.venv\Scripts\python.exe plot_gp_route.py
```

預設讀取 `GP_MODEL_PATHS["vehicle-2"]`，在目前 `main.py` 的賽道等距取樣 1000 個 s。
輸出位於 `reports/experiments/<當天日期>_gp_visualization/gp_route.png`，同名 CSV 保存 s/d/x/y，
JSON 保存模型路徑、SHA-256 與實際賽道。圖片左側是賽道路線，右側是 s→d。
這是 GP 平均路線，沒有時間資訊，也不是實際行駛軌跡；請使用與模型訓練相同的賽道。
地圖為顯示整圈而接回起點，沒有替 GP 加上週期性或平滑修正。
重複輸出相同檔名會更新 PNG、CSV、JSON。

也可以指定另一個模型、取樣數或圖片路徑：

```powershell
.\.venv\Scripts\python.exe plot_gp_route.py --opponent vehicle-2 --points 2000 --output reports/experiments/my_gp_route/route.png
# 或使用 --model models/gp/你的資料夾/model.pkl
```

`GP_PREDICTION_ENABLED=True` 時，`DISPLAY_OPTIONS.show_gp_predictions` 預設會畫出 GP 預測：

```powershell
.\.venv\Scripts\python.exe main.py --replay
```

- 紫色點虛線：進攻車碰撞檢查實際使用的對手 GP 預測；圓點是預測終點。
- `GP vehicle-1 -> vehicle-2`：vehicle-1 對 vehicle-2 的預測。
- `@ 1.88s, +0.80s`：在模擬 1.88 秒評估，向前預測 0.80 秒。

預測依策略決策週期更新，兩次決策間保持快照；顯示端不重新查 GP，也不修改路徑、成本或控制。
在 `main.py` 參數區⑥的 `DISPLAY_OPTIONS` 用 `show_gp_predictions` 開關曲線、
`show_gp_prediction_labels` 開關標籤；與候選路徑顯示各自獨立。
圖片範例與驗證見 [GP 視覺化證據](reports/experiments/2026-11-16_gp_visualization/README.md)。

## 收集資料與訓練 GP

在專案根目錄使用既有 Python 環境，先生成資料，再指定輸出的資料夾訓練：

```bash
python3 generate_training_data.py --episodes 5 --seconds 20 --stride-steps 5
python3 train_gp.py --data data/training/生成的資料夾名稱
```

目前預設學習 progress 對手的同時刻 `s → d`，時間間隔為 0。
在 `training_data/fields.py` 選擇及註冊輸入、輸出；`--list-fields` 可列出可用欄位。
若選用未來答案，時間步長為 0.02 s，`--horizon-steps 5` 表示取 0.1 s 後的答案。
訓練依整場模擬切分資料，保存標準化器、GP、誤差報告與評估圖。
資料及模型保留在本機，不納入 Git；程式不會自動安裝套件。
詳細操作見 [資料生成說明](training_data/README.md) 與 [GP 訓練說明](GP_TRAINING.md)。
本次功能與設定調整記錄於 [CHANGELOG.md](CHANGELOG.md)。

## 研究紀錄與報告交接

給 ChatGPT 或報告撰寫者的入口是 [研究紀錄](reports/research_log.md)，
以每週 3～5 個主題摘要研究方法、量化結果與限制，最新有進展的一週置頂；
完整歷史見 [11/11 長版封存](reports/archive/2026-11-11_research_log_full.md)，詳細證據保留在 `reports/experiments/`。
[首次基線證據](reports/experiments/2026-11-11_baseline/summary.json) 保留三組既有 GP 結果的摘要；
同目錄另存原報告、實驗設定、逐筆測試預測、評估圖及本次檢查日誌。
原始資料與模型仍維持忽略規則；交接文件和小型證據須另行 commit、push 後，GitHub 才能讀取。
長期紀錄規則見 [AGENTS.md](AGENTS.md#研究紀錄與報告交接)。

2026-11-11 盤點時，既有 `.venv` 無法啟動，因為它指向已不存在的 Python 3.10 安裝。
本次檢查改用專案內現有的 Python 3.10.20 搭配 `.venv/Lib/site-packages`，
實際命令與版本見 [歷史紀錄的驗證段落](reports/archive/2026-11-11_research_log_full.md#本次實際驗證與未執行項目)。
這是此工作區的環境狀態，不代表其他環境也有相同問題；本次未重建環境。

## 想調整參數，先看 main.py 開頭

常用設定集中在 `main.py` 開頭的參數區，依序分為①場景、②車輛與控制器、③避撞責任約束、
④各策略參數、⑤GP、⑥畫面顯示、⑦probe 示範場景，開頭附目錄。
歷次實驗的固定參數與重現方式，另存於 [實驗參數紀錄](reports/experiments/parameter_records/README.md)。

設定值不合法時，錯誤訊息會寫出類別與欄位，例如
`RelativeOvertakingConfig.decision_period must be positive and finite (got 0.0)`；
策略名稱、車輛 ID、防守對象或地圖名稱打錯時，會列出可用的名稱。

| 設定 | 用途 |
| --- | --- |
| `VEHICLE_SPECS` | 每輛車寫成 `VehicleSpec(ID, start_s=..., target_speed=...)`；新增一列就能增加車輛 |
| `STRATEGY_ASSIGNMENTS` | 指定每台車使用什麼策略，以及防守誰 |
| `DEFENSE_ENABLED` | 是否啟用防守 |
| `SIMULATION_SECONDS` | 模擬多久 |
| `TRACK_*` | 地圖選擇、直道與彎道尺寸、點數與賽道寬度 |
| `MODEL_CONFIG` / `VEHICLE_GEOMETRY` | 時間步長、軸距、速度限制與車身尺寸 |
| `COLLISION_CONFIG` | 共用碰撞矩形的長、寬；只改碰撞判斷，不改車身繪圖與路寬限制 |
| `LOOKAHEAD_DISTANCE` | Pure Pursuit 的前視距離 |
| `SPEED_GAIN` / `MAX_ACCELERATION` / `MAX_DECELERATION` | 比例速度控制增益與加減速度上限 |
| `OVERTAKING_CONFIG` | 原本規則式 `overtake` 使用的超車參數 |
| `COST_OVERTAKING_CONFIG` | 新增 `cost_overtake` 的進度、超車獎勵與預測參數 |
| `PROGRESS_CONFIG` | `progress` 的候選目標、橫移長度、決策週期與自車預測時長 |
| `RELATIVE_OVERTAKING_CONFIG` | `relative_overtake` 的候選目標、對象偵測距離、預測參數與速度候選開關 |
| `DEFENSE_CONFIG` | 所有防守車使用的成本、觸發條件與路徑參數 |
| `RESPONSIBILITY_ENABLED` / `RESPONSIBILITY_CONFIG` | 避撞責任約束開關與 r_col、a、b、形狀（圓或橢圓）；`defend` 與 `relative_overtake` 共用，見「避撞責任約束」 |
| `OFFSET_PATH_CONFIG` | 臨時路徑的取樣間距與長度；短於被指派策略的 `transition_length` 時，執行時自動延長 |
| `DISPLAY_OPTIONS` | 畫面要顯示哪些元素 |

碰撞矩形在 `main.py` 設定，例如 `CollisionConfig(length=0.45, width=0.24)`。
未指定碰撞尺寸時沿用實體車身尺寸（示範車身為 0.55 × 0.30 m）。縮小或放大時保持原車身中心。
規劃器、終端與訓練資料的重疊紀錄仍使用碰撞矩形，訓練原始資料也會保存此尺寸。
畫面另外區分：實體車身重疊顯示紅色 `COLLISION`，只有判定矩形重疊顯示橘色 `ENVELOPE OVERLAP`；
實體碰撞優先顯示，離開後恢復原色。此標示不影響策略或車輛運動。
在 `main.py` 的 `DISPLAY_OPTIONS` 設 `show_envelope_overlap=False`，可隱藏橘色文字與車身變色，實體碰撞的紅色標示仍保留。

建議一次改一個防守參數，先從以下幾個開始：

| `DEFENSE_CONFIG` 參數 | 增大時的效果 |
| --- | --- |
| `q_block` | 更重視與 ego 的橫向位置對齊；設為 0 關閉對齊成本，碰撞開關獨立 |
| `progress_weight` | 更重視預估前進進度，設為 0 關閉進度獎勵 |
| `smooth_weight` | 更不喜歡預測路徑中突然的橫向變化 |
| `transition_length` | 橫移需要更長距離，動作較緩慢 |
| `detection_range` | 在更遠的後方範圍內啟用對齊成本 |
| `decision_period` | 更久才重新比較候選成本 |
| `path_sample_spacing` | 幾何路徑取樣較疏；單位為公尺，較小可提高距離換算精度 |
| `collision_horizon` | 防守碰撞條件檢查更長的未來時間；不改變成本評估時長 |

`collision_check_enabled=False` 可停用防守碰撞條件，回到原本只依成本選路徑。
設定 `responsibility` 時改用避撞責任約束檢查所有其他車，`collision_check_enabled` 不再生效。

固定候選由 `candidate_offsets` 設定，中心線 `0` 一定列入；策略不會額外加入
目前位置、目前目標或 ego 的位置。可用橫向範圍為
`|d| <= track.width / 2 - vehicle.width / 2 - safety_margin`，超出範圍的候選
會在評分前排除。賽道窄到無法容納車寬與邊界留距時，會回報設定錯誤。

也可以只給個數：`main.py` ④ 開頭的 `LATERAL_TARGET_COUNT`。
- 對應 `RelativeOvertakingConfig`、`DefenseConfig` 的 `lateral_target_count`。
- 設定後忽略 `candidate_offsets`，依當下路寬在上述可用範圍內含兩端等距取 N 個目標。
- 例如路寬 1.5、留距 0 時上限 0.6 m，N=7 即 0、±0.2、±0.4、±0.6。
- 中心線一定列入，所以偶數 N 共 N+1 個。
- relative_overtake、paper_rollout_overtake、defend 共用；interaction／rollout 仍用訓練過的固定目標；設 None 即回到 `candidate_offsets`。

參數區⑥的 `DISPLAY_OPTIONS` 可以切換軌跡、車身、控制目標、
策略狀態、臨時路徑與候選快照的顯示。

## 切換賽道與調整直道、彎道

在 `main.py` 頂端設定 `TRACK_NAME`：

```python
TRACK_NAME = "rounded_rectangle"  # 四段直道＋四個 90 度圓弧
# TRACK_NAME = "oval"             # 切回原本的橢圓
```

預設圓角矩形的中心線跨度為 20 × 12 m，彎道半徑 3 m，路寬 2 m。
水平直道各長 14 m、垂直直道各長 6 m，一圈約 58.85 m。
中心在原點，從下方直道左端出發，沿逆時針行駛。
可調整 `TRACK_RECTANGLE_LENGTH`、`TRACK_RECTANGLE_HEIGHT`、
`TRACK_CORNER_RADIUS`；長寬是中心線跨度，不包含兩側路寬。
彎道直徑必須小於兩個跨度，且半徑必須大於半個路寬，以保留四段直道及有效內側邊界。

兩種地圖共用 `TRACK_WIDTH` 與 `TRACK_POINT_COUNT`，預設 500 點。
圓角矩形沿幾何弧長等距取樣，直道與圓弧的切線方向連續；原本橢圓仍沿參數角取樣。
`oval` 尺寸由 `TRACK_SEMI_MAJOR_AXIS` 與 `TRACK_SEMI_MINOR_AXIS` 決定。

`kmdkl` 取自 Lee et al.（RA-L 2024）公開程式 `racepkg/path_generator.py` 的賽道形狀：
- 由四段直線與四個半徑 1 的圓弧組成，其中一個是右彎，在賽道中間形成一道窄縫。
- 原始尺寸路寬 1.7、一圈約 18.0。
- 整體依 `TRACK_KMDKL_SCALE` 放大，預設 3 倍：彎道半徑 3 m、一圈約 54.1 m，路寬用 `TRACK_WIDTH`。
- 路寬必須小於兩條平行直線的中心距（2 × 倍數），保留中間的牆。
  - 倍數 1 時，路寬要低於 2.0，例如論文的 1.7。
  - 倍數 3、路寬 2.0 時，中間的島約 4 m 寬，比論文圖粗。
- 取樣同樣用 `TRACK_POINT_COUNT`（500 點，間距約 0.108 m，與圓角矩形相近），所以投影與候選推演的計算量相當。
- 右彎的曲率不在 GP 訓練資料的範圍內（訓練只用圓角矩形，都是左彎），paper_rollout_overtake 在該處會退回定速預測。
- 預設賽道不變，用 `python main.py --track kmdkl` 或改 `TRACK_NAME` 切換。

`coverage` 是曲率涵蓋賽道，供 GP 訓練資料涵蓋各種彎道：
- 16 段首尾相切的直線與圓弧，一圈約 106.1 m，尺寸固定。
- 左右彎都有；半徑 2、3、5、8 m；含 180° 髮夾彎、右→左與左→右兩個 S 彎，直道長 2～17 m。
- 非相鄰路段中心線最近 4 m（髮夾兩側），路寬上限 3 m，保留至少 1 m 的牆。
- 單向行駛時左彎多於右彎；搭配鏡像（下方 `TRACK_MIRROR`）合併後左右對稱。
- 500 點時取樣間距約 0.21 m，三點曲率在 R2 彎上約有 ±0.02 1/m 的起伏。
- 用 `python main.py --track coverage` 切換。設計與涵蓋率比較見[紀錄](reports/experiments/2026-12-07_coverage_track/README.md)。

`TRACK_MIRROR = True`（或命令列 `--mirror`）把目前賽道沿 x 軸鏡像：
- 左右彎互換、改為順時針；起點與起始方向不變。
- 所有賽道都適用。下載圖鏡像後不顯示 PNG 底圖。
- 只影響未指定賽道名稱的 `create_demo_track()`；示範場景與資料收集固定的圓角矩形不受影響。

`interaction_gp.py collect` 可用 `--track <名稱>` 與 `--mirror` 指定收集賽道，預設仍是圓角矩形；賽道名稱、鏡像、路寬與長度寫入資料集 metadata。

賽道建立邏輯在 `core/track_factory.py`，未來新增形狀可統一從 `create_track()` 接入。

模擬與 `generate_training_data.py` 共用 `create_demo_track()`，切圖會同時套用至兩者；
資料匯出仍保存實際中心線、路寬與封閉設定。車輛位置更新、`s/d` 投影、Pure Pursuit
與每車策略介面沿用原有方式。改變彎道尺寸後仍應檢查追蹤誤差，必要時調整速度與前視距離。

## 接入下載的 F1TENTH 地圖與 PNG 背景

在 `main.py` 只改原有的地圖選項：

```python
TRACK_NAME = "Oschersleben"  # 或 "oval"、"rounded_rectangle"、其他下載圖的資料夾名稱。
```

執行原本的命令：

```powershell
.\.venv\Scripts\python.exe main.py --realtime
```

車數、起點、速度與策略繼續使用 `VEHICLE_SPECS`、`STRATEGY_ASSIGNMENTS`。
模擬和資料收集沿用 `create_demo_track()`；`Track`、策略／控制器介面與資料格式維持原樣。
前一版增加的單車入口、額外命令列選項及結果匯出功能已撤回，先前證據仍保留於 reports。

原始地圖須放在 `external/f1tenth_racetracks/<圖名>/`，包含 `*_centerline.csv`、
`*_map.yaml` 與對應 PNG；資料夾含空格時直接填入完整名稱，例如 `"Mexico City"`。
外部圖使用 CSV 的公尺座標及固定對稱路寬（本批共 2.2 m），依 `TRACK_SAMPLE_SPACING`
重採樣，預設 0.4 m；不套用內建圖的 `TRACK_WIDTH` 或 `TRACK_POINT_COUNT`。
下載資料本身已是 F1TENTH 尺度，不再次縮小。

PNG 依 YAML 解析度、原點與 yaw 疊加；可在 `DISPLAY_OPTIONS`
設定 `show_map_background=False` 關閉。影像只用於顯示，邊界仍採 CSV 路寬。
即時模式自動快取 PNG 與座標軸背景，縮放後重建；存圖仍完整繪製，不支援 blitting 的後端沿用原方式。
量測與限制見 [背景快取紀錄](reports/experiments/2026-11-16_background_cache/README.md)。
TkAgg 快取分支已改用 canvas 事件迴圈，避免 `plt.pause()` 再次 show。
前次 8.38 ms 是無 GUI 量測；本次修正與真實 Tk 視窗的驗證限制見 [修正紀錄](reports/experiments/2026-11-16_tk_cache_fix/README.md)。
下載圖停用舊賽道的 s→d GP，沿用原有幾何對手預測，避免跨圖誤用舊模型。

縮減後已重新驗證原有雙車配置在新圖執行；此場有偵測到兩車碰撞。
設定、結果圖與測試狀態見 [最小接入紀錄](reports/experiments/2026-11-16_map_minimal/README.md)。
原始地圖與本機環境被 Git 忽略，其他機器需另行取得；來源版本及雜湊見
[先前地圖盤點](reports/experiments/2026-11-16_map_import/map_inventory.json)。

## 查看攻防候選路徑

使用即時模式，可以看到進攻與防守決策的候選曲線：

```powershell
.\.venv\Scripts\python.exe main.py --realtime
```

在 `DISPLAY_OPTIONS` 設定 `show_candidate_paths` 可開關候選顯示，
`show_candidate_labels` 可開關候選文字與評估時間；`show_temporary_paths`
則控制目前交給 Pure Pursuit 追蹤的路徑。

| 圖上樣式 | 意義 |
| --- | --- |
| 車輛同色的細虛線 | 未選中的候選快照 |
| 車輛同色的粗實線 | 選中的候選／目前追蹤路徑 |
| 灰色點線 | 進攻車被既有可行性判斷排除的候選 |
| 淡色實線 | 車輛實際走過的軌跡 |

防守的可行候選標籤顯示 `d` 與總成本 `J`，選中者加上 `*`；既有策略文字顯示
選中路徑的 `race`、`block` 分項。進攻候選顯示 `LEFT`／`RIGHT`、`d` 與
可行性結果或排除原因，適用原本的規則式 `overtake`。
策略 `cost_overtake` 則顯示各條 bicycle model 預測軌跡，通過碰撞篩選的
候選標籤列出 `progress`、`pass` 成本與總成本 `J`。被剔除的候選畫成灰色點線，
標示碰撞對象與相對該次評估的未來秒數，不顯示成本或選中標記。

`candidates @ ...s` 表示評估時的模擬時間。候選曲線保留該時刻的位置與速度，
只畫各策略評估時間範圍內的候選。防守與原規則式進攻畫的是幾何參考路徑；
防守啟用碰撞條件且指定對象存在時，曲線使用 `collision_horizon` 的檢查範圍，
停用條件或對象不存在時則使用成本的 `prediction_horizon`。
`cost_overtake` 直接畫控制器與 bicycle model 推進出的狀態，不用理想橫移曲線
代替實際預測結果。防守與成本式進攻在重新評分時更新快照；規則式進攻則在
準備超車時更新左右候選，鎖定側邊後保留，返回或跟隨時清除。

目前追蹤路徑仍隨車輛前進，前方長度由 `OFFSET_PATH_CONFIG.path_length` 設定。
候選快照的座標與評估
結果保持固定，不會以新車位重畫舊決策。非即時模式只顯示模擬最後一幀，
已返回或跟隨中心線的規則式進攻車不會顯示先前超車候選。

候選資料由策略共用輸出單向送往視覺化，不會傳入其他車的觀測或控制器，
也不增加防守碰撞判斷或改變既有決策頻率。

## 替每台車指定策略

策略演算法分別放在 `strategy/`，此次模擬要如何分配，則在 `main.py` 設定：

```python
STRATEGY_ASSIGNMENTS = {
    "vehicle-1": StrategyAssignment("cost_overtake"),
    "vehicle-2": StrategyAssignment("defend", target_vehicle_id="vehicle-1"),
    "vehicle-3": StrategyAssignment("centerline"),
}
```

| 策略名稱 | 功能 | 演算法檔案 |
| --- | --- | --- |
| `centerline` | 跟隨中心線，不主動進攻或防守 | `strategy/centerline.py` |
| `overtake` | 找前方較慢的車，選擇左右超車路徑 | `strategy/overtaking.py` |
| `cost_overtake` | 固定候選 bicycle 預測，以進度與超車獎勵選路徑 | `strategy/cost_overtaking.py` |
| `progress` | 固定候選 bicycle 預測，只選最大進度，不預測其他車或篩選碰撞 | `strategy/progress.py` |
| `relative_overtake` | 最小化預測終點的對手 s 減自車 s，加上可選安全距離成本；保留碰撞篩選 | `strategy/relative_overtaking.py` |
| `interaction_overtake` | 同 `relative_overtake`，但前車改用互動歷史 GP 預測；超出 GP 訓練範圍時退回 | `strategy/interaction_overtaking.py` |
| `rollout_overtake` | 沿自車上一步的預測軌跡，每 0.1 s 用互動 GP 推演前車軌跡，再選候選 | `strategy/rollout_overtaking.py` |
| `paper_rollout_overtake` | 依論文方式，用一步 GP 推演前車（沿上一步軌跡共用，或每條候選各自推演），避撞半徑依 σ 放大成橢圓 | `strategy/paper_rollout_overtaking.py` |
| `defend` | 依成本選擇橫向防守位置 | `strategy/defending.py` |

例如想改成第二台車進攻，第三台車防守第二台，只需改成：

```python
STRATEGY_ASSIGNMENTS = {
    "vehicle-1": StrategyAssignment("centerline"),
    "vehicle-2": StrategyAssignment("overtake"),
    "vehicle-3": StrategyAssignment("defend", target_vehicle_id="vehicle-2"),
}
```

策略不會替你改速度或初始位置。若希望進攻車能追上防守車，也要在
`VEHICLE_SPECS` 調整相對位置及目標速度。

沒有列在對照表裡的車，預設使用 `centerline`。對照表中的車輛 ID 必須出現在
`VEHICLE_SPECS`；防守對象必須存在，且不能是自己。防守對象不必使用進攻策略，
只要它在後方且位於偵測距離內，就會啟用對齊成本，沒有速度差門檻。

同一種策略可以分配給多台車；每台車各自保有狀態，不會共用已選側邊、動作起點
等資料。目前同一種類的車共用設定參數，仍各自獨立決策，沒有聯合規劃。
多車同時進攻或防守也不代表能保證避免碰撞。

`StrategyManager` 讓所有車使用同一模擬步的觀測快照，更新結果不會在這一步
傳給其他車。防守車收到的其他車觀測會移除 `maneuver`，只提供當下狀態，
因此不會取得對方的候選目標、已選目標或規劃路徑。規則式進攻仍可讀取上一個
模擬步留下的其他車路徑；成本式進攻只依其他車的當下狀態預測，不讀取其路徑。

## 成本式進攻與自行車模型預測

`strategy/cost_overtaking.py` 的 `CostBasedOvertakingStrategy` 獨立實作共用
`update(vehicle, others, track, time_seconds)` 介面，沒有模擬器或 Matplotlib 依賴。
目前 `main.py` 的設定為每 0.1 秒評估九個橫向目標（-0.6～+0.6 m，間距 0.15 m），
依可用路寬篩選後，分別產生平滑參考線。此策略須在指派表選用才會執行。
目標相同時沿用原動作起點，切換目標時從目前位置建立新動作。
完成橫移後保留等偏移參考線，避免繞下一圈時重新開始過渡。

每條候選從實際 `(x, y, yaw, velocity)` 開始，用既有 Pure Pursuit 算出轉向與
加速度，再由 `KinematicBicycleModel` 以實際模型時間步長向前推進；目前示範參數預測
0.8 秒。每一步都依預測位置重建前方參考路徑，與實際模擬採用相同追蹤流程。
最後不足一個時間步時，僅縮短最後一步，使所有候選在同一預測時間終點評分。

前車選擇偵測範圍內最近的一台，不要求速度較慢。前車預測維持其**當下速度**，
令加速度為零，以當下的 `d` 作為等偏移參考線，再用該車自己的 Pure Pursuit、
軸距與模型限制預測轉向；不模擬前車將採取哪一個防守目標。所有其他車都採用
相同的定速、等偏移假設，每台每輪只預測一次，供各候選共用。各車的模型與
控制參數均由 `main.py` 明確傳入。

候選先進行碰撞硬性篩選，通過後才計算成本。檢查涵蓋所有其他車，
不受超車獎勵的 `detection_range` 限制。比較同一預測時間的旋轉車身矩形，
包含 `t=0` 與預測終點；車身接觸也視為碰撞。任一時間點重疊就整條剔除。
使用 `COLLISION_CONFIG` 指定的碰撞尺寸（未指定時用實體車身尺寸），
`safety_margin` 仍只作用於候選橫向目標的路寬限制。
如果車輛預測步長不同，使用雙方時間點的聯集，對缺少的狀態插值，
yaw 沿最短角度銜接後再比較，避免直接用相同陣列索引配對不同時間。

成本只有兩項：

```text
J_progress = -progress_weight × 預測終點累積進度
J_pass     = -overtaking_weight × 超車獎勵
J          = J_progress + J_pass
```

進度由相鄰預測狀態的縱向位移連續累積，跨越封閉賽道起終點不會跳變。
超車獎勵為 0 或 1：以本輪起點為共同基準，當進攻車終點進度大於
「前車初始縱向距離 + 前車預測進度」時給 1；沒有前車時為 0。
這是縱向位置超過的獎勵，不檢查完整車身是否通過。

每次只從通過碰撞篩選的候選中選總成本最低者。碰撞是剔除條件，
不作為額外成本，因此再高的超車獎勵也不能讓被剔除的候選重新入選。
沒有速度差門檻、側邊鎖定、中心線成本、平順成本或強制返回中心線。
`ATTACK` 表示本輪有前車，`PROGRESS` 表示只有進度項。

若全部候選被剔除，顯示 `NO_FEASIBLE_PATH`，沿用上一版的 `target_d`
與完整 `maneuver`，保留原動作起點，模擬繼續執行。首次尚未選過路徑時，
沿用原本的共同中心線。新一輪拒絕原因仍會更新到候選快照，各候選都不標為選中。
下一次評估有可行候選時，自動恢復成本選擇。

此時沿用的舊路徑也可能存在預測碰撞。碰撞檢查只涵蓋離散預測時間點，
其他車實際決策也可能偏離定速、等偏移假設，因此不保證實際模擬完全無碰撞。

調整 `COST_OVERTAKING_CONFIG` 的 `progress_weight`、`overtaking_weight`、
`candidate_offsets`、`prediction_horizon`、`decision_period` 與 `transition_length`
即可改變評分與預測範圍。預測模型使用 `MODEL_CONFIG`，控制器使用各車實際設定。

上述為 `main.py` 示範設定；直接建立 `CostOvertakingConfig()` 時，類別預設仍是
決策週期 0.2 s、預測 5 s、過渡長度 6 m，請勿與示範設定或歷史實驗混用。

### 純進度策略

在 `STRATEGY_ASSIGNMENTS` 使用 `StrategyAssignment("progress")`，即可只比較自車的
五條候選軌跡。例如保留後車超車、讓前車只爭取自己的進度：

```python
STRATEGY_ASSIGNMENTS = {
    "vehicle-1": StrategyAssignment("cost_overtake"),
    "vehicle-3": StrategyAssignment("progress"),
}
```

`progress` 使用各車自己的 Pure Pursuit、速度設定與自行車模型，選擇預測終點累積
縱向進度 `delta_s` 最大的候選，圖上成本為 `J = -delta_s`。不找超車對象、不計算
超車獎勵，也不預測其他車或剔除預測碰撞。其他車的位置、速度與已選路徑不影響決策。
候選目標仍受路寬、車寬與 `safety_margin` 限制；這只限制目標位置，不檢查整條軌跡出界。
主迴圈的實際碰撞偵測仍會記錄重疊，不改變車輛運動。

參數集中於 `PROGRESS_CONFIG`，現值見 `main.py` 參數區④。類別預設為候選 `(-0.6, -0.3, 0, 0.3, 0.6)` m、
過渡長度 3 m、決策週期 0.1 s、預測時長 1.5 s。預測步長沿用 `MODEL_CONFIG.time_step`。
相同目標沿用既有橫移動作；每台車保有獨立狀態。候選圖只列出 `progress` 成本。
無視窗訓練資料入口也支援此策略，並保存其設定至 metadata。

### 相對進度進攻策略

新增的 `relative_overtake` 保留原有策略，使用獨立設定與每車獨立狀態。例如：

```python
STRATEGY_ASSIGNMENTS = {
    "vehicle-1": StrategyAssignment("relative_overtake"),
    "vehicle-2": StrategyAssignment("progress"),
}
```

成本為預測終點的有號縱向間距，加上可選的安全距離與偏離中心線成本，沒有額外自車進度項或超車成功獎勵：

```text
J = progress_weight * gap_T + safety_weight * safety + deviation_weight * mean_k(d_k²)
gap_T = gap_now + delta_s_opponent - delta_s_self
clear_k = max(|Δs_k| - L̄, |Δd_k| - W̄)
safety = Σ_其他車 mean_k max(0, safety_distance - clear_k)²
```

`d_k` 是自車 rollout 在各預測時間點（不含 t=0）相對中心線的 d；
`deviation_weight` 單位 1/m，類別預設 0；main 現值見參數區④，尚未調參。
被碰撞剔除的候選不計任何成本。

`progress_weight`（無單位，類別預設 1）是進度權重：gap_T 等於「前車 s − 自車 s」，乘上它越大越重視自車進度。
main 在參數區④設定，paper_rollout_overtake 沿用同一值；尚未調參。
候選標籤的 relative_gap 顯示加權後的值；決策說明的 gap_T 仍是未加權的間距。

可選的換目標成本 `switch_weight`（m，類別預設 0）：
- 候選的目標 d 與目前決策不同時，J 加上這個固定值，不看換多遠。
- main 的 relative_overtake 與 paper_rollout_overtake 目前都是 0。

可選的首次並排獎勵 `alongside_weight`（m，類別預設 0）：
- 只看比較對象。決策當下自車在後方、碰撞框尚未縱向重疊時，取候選預測中第一次重疊的時間 t₁，J 加上 −w·(T−t₁)/T。
- 重疊判定同避撞責任的 overlap_rule：兩車碰撞框中心的縱向差小於碰撞框長的平均。
- 越早並排獎勵越大，落在時域末端時趨近 0；每個候選只給一次。已重疊、已領先或 T 內追不到時為 0。
- main 在參數區④設定（目前 0），paper_rollout_overtake 沿用；效果見[首次並排獎勵實驗](reports/experiments/2026-12-08_alongside_reward/README.md)。

`Δs_k`、`Δd_k` 為各預測時間點兩車的縱向、橫向距離，`L̄`、`W̄` 為兩車碰撞矩形
長、寬的半和。這是 Frenet 座標的矩形間隙近似，彎道會與實際 SAT 判定有差異；
碰撞預設以原本的矩形檢查剔除；設定 `responsibility` 時改用避撞責任約束（見下方「避撞責任約束」）。
`safety_weight=0`（類別預設）時恢復只比 `gap_T`。
main 的 `safety_weight`、`safety_distance` 現值見參數區④，尚未調參。

`gap_now` 是當下對手相對自車的有號間距，兩個 `delta_s` 為同一預測時長內累積的
縱向進度。用累積進度計算，避免跨起終點時跳變；不取絕對值或截斷負值。
正值表示自車落後，負值表示已領先，成本越小越好。

優先選偵測範圍內最近的前車；沒有新前車時保留原比較對象，超車後或原對象離開
偵測範圍仍沿用相同成本，不因對象落到後方就停止最佳化。
同一對象的當下間距也由兩車每次決策間的進度差持續累積，領先半圈或一圈時不會
跳回最短有號距離；若切換到新前車，才重新建立該對象的間距基準。
自車候選使用 Pure Pursuit 與自行車模型預測；
每台其他車每輪只預測一次。未指定 GP 時維持當下速度、追蹤當下 d 的等偏移參考線；
指定 GP 時改用定縱向速度與 GP 路線，設定方式見上方「在進攻策略使用 GP」。
碰撞硬性篩選涵蓋所有其他車，通過後才比較成本；全部被剔除時改選最晚碰撞的候選。
尚未選過對象，或原對象已不在觀測且沒有新前車時，相對成本才停用，不補回自車進度項。
此時仍篩選碰撞，同分優先沿用
原目標，原目標不可行時按候選順序選擇其他可行目標（中心線先列入）。

參數集中於 `RELATIVE_OVERTAKING_CONFIG`，現值見 `main.py` 參數區④。類別預設為九條候選由 -0.6 到 +0.6 m、
間距 0.15 m、偵測距離 6 m、過渡長度 3 m、決策週期 0.1 s、預測時長 0.8 s。
候選圖顯示 `relative_gap`，啟用時另顯示 `safety`、`deviation`，標籤的 J 為各項加總；
超車後仍顯示並比較負成本，沒有比較對象時不顯示 `relative_gap`。
同一次評估中，對手預測對所有候選相同，所以安全項關閉時與最大自車進度具有相同排序。
無視窗資料生成也支援此策略，並將獨立設定保存至 metadata。

### 隨時替換策略

在 `STRATEGY_ASSIGNMENTS` 將 `cost_overtake` 換成 `overtake`，即可回到原本的
左右規則式超車；改為 `centerline` 則只追蹤中心線。防守車配置可保持原設定。

新增其他策略時，將實作放在 `strategy/` 的獨立檔案，回傳 `StrategyDecision`，
再到 `strategy/assignment.py` 註冊。模擬與資料生成入口共用這份註冊表：

1. 在 `StrategyConfigs` 加入與策略同名的設定欄位，例如
   `my_attack: MyAttackConfig = field(default_factory=MyAttackConfig)`。
2. 在 `create_strategy_factories()` 加一行工廠：

   ```python
   "my_attack": lambda vehicle_id: MyAttackStrategy(
       configs.my_attack, prediction_configs[vehicle_id], prediction_configs,
   ),
   ```

3. 在 `main.py` 參數區④新增 `MY_ATTACK_CONFIG`，並加進 `_strategy_configs()`。
   無視窗資料生成也要使用時，在 `SimulationSettings` 加對應欄位與 `strategy_configs`。

再將某台車指派為 `StrategyAssignment("my_attack")`。工廠每次都應建立新物件，
各車才能保有獨立狀態；`vehicle_id` 可用於選擇該車的明確模型與控制參數。
策略名稱會在建立 `StrategyManager` 時檢查，未註冊名稱會在模擬前報錯並列出可用名稱。
設定有 `transition_length` 時，臨時參考路徑會自動延長到涵蓋完整橫移。
不需要修改模擬迴圈或策略管理器。

## 未來新增自己的策略

`strategy/base.py` 定義共用介面與 `StrategyDecision`：

```python
def update(self, vehicle, others, track, time_seconds) -> StrategyDecision:
    ...
```

輸入只有自己的觀測、其他車的觀測、賽道與目前時間。輸出包含狀態、`target_d`
及可選的 `LateralManeuver`，不包含方向盤或加速度命令。`maneuver=None` 代表
使用共同中心線；要追蹤非零橫向目標，必須同時提供對應的平滑動作。

新增策略時，把演算法放進 `strategy/` 的獨立檔案，依上一節在 `strategy/assignment.py`
註冊名稱與建構方式，再於對照表選用。模擬迴圈使用相同介面，
不需要增加車輛 ID 的特殊判斷。多個策略共用的小工具（輸入檢查、決策時機、
候選橫向目標、前車選擇、跨圈累積間距）放在 `strategy/common.py`，新策略可直接沿用。

進攻與防守演算法的輸出格式不同，因此 `assignment.py` 用兩個簡單的包裝類別
轉成共用格式。`sim/strategy_history.py` 負責記錄每台車的狀態
與橫向目標，讓執行結果也能跟著分配表改變。

## 防守策略怎麼判斷？

閱讀順序建議是 `strategy/defending.py` 的 `update()` →
`_candidate_targets()` → `_evaluate_candidate()`。

1. 指定 ego 在後方且位於偵測距離內時，啟用對齊成本；否則該項為零。
2. 從固定候選目標中，排除超出可用路寬的點。
3. 為各目標產生自身平滑橫移路徑並預測自身軌跡。`main.py` 與資料收集入口會傳入
   各車的 `BicyclePredictionConfig`，防守車以自己的 Pure Pursuit 與自行車模型
   rollout，速度依自己的巡航目標加減速，再插值到成本與碰撞取樣時間；
   未提供設定時（例如直接建立 `CostBasedDefenseStrategy`）沿用原本以目前速度走完路徑的幾何預測。
   後車預測、對齊成本與碰撞條件不變，仍只使用後車當下的 d。
4. 啟用碰撞條件時，先剔除與指定防守對象預測重疊的候選，再計算成本。
5. 選可行候選中總成本最低者，輸出 `target_d` 與 `LateralManeuver` 給 Pure Pursuit。

每隔 `decision_period` 重新比較成本，沒有近距離停止橫移、目標鎖定時間
或切換改善門檻。若最低成本目標相同，沿用原動作起點，
讓 Pure Pursuit 繼續追蹤已選的平滑路徑。

### 可開關、可替換的幾何碰撞條件

在 `main.py` 的 `DEFENSE_CONFIG` 調整：

```python
collision_check_enabled=True,
collision_horizon=1.0,
prediction_step=0.1,
```

防守車先將候選路徑轉成世界座標，累加相鄰取樣點的距離，再找出沿路徑走滿
`目前車身速度 × t` 的位置，插值取得對應的 `s`、`d`，車頭方向取路徑線段切線。
路徑長度不足時繼續取樣；跨越起終點時，縱向進度不繞回。
指定對象保持當下的 `d` 與車身速度，用相同方法預測；每輪只預測一次供五條
候選共用，不讀取它的候選或已選路徑。這些都是幾何近似，不執行 Pure Pursuit
或 bicycle rollout，沒有模擬追蹤誤差。

碰撞時間範圍由 `collision_horizon` 決定，取樣間隔不大於 `prediction_step`，
包含當下與終點。使用設定的旋轉碰撞矩形比較同一時間點（未覆寫時沿用實體尺寸），接觸也視為碰撞。
只檢查指派的防守對象，與啟用對齊成本的距離、前後位置與 `q_block` 條件分開。
即使已並排、對方已通過或對齊成本關閉，指定對象仍會接受碰撞檢查。

`strategy/defense_conditions.py` 的 `has_predicted_collision()` 是獨立條件：
回傳 `None` 表示通過，回傳碰撞資訊則剔除候選。修改此函式即可替換判斷方式，
不需要改成本公式或 Pure Pursuit；停用開關時不產生碰撞預測，也不呼叫此條件。

只有可行候選參與成本比較。若全部被剔除，保留上一版目標與完整路徑起點，
顯示 `NO_FEASIBLE_PATH` 並繼續模擬；首次尚未選過路徑時沿用共同中心線。
圖上五條候選都不標為新選中，灰色點線列出碰撞對象與未來秒數，
不顯示被剔除候選的成本。下一輪有可行候選時恢復正常選擇。

`collision_horizon` 與成本的 `prediction_horizon` 分開，調整碰撞時長不會改變
原本的成本取樣或權重。預設 1 秒、間隔 0.1 秒時，五條候選最多比較 55 次車身重疊。

防守成本對應：

```text
J_O = J_race + q_block × sum((d_opponent[k] - d_ego_now)²)

J_race = -progress_weight × estimated_progress
       + smooth_weight × sum((d_opponent[k] - d_opponent[k-1])²)
       + deviation_weight × sum(d_opponent[k]²)

estimated_progress = s_end - s_start
s_end = 沿候選路徑走滿 max(v, 0) × prediction_horizon 後的賽道位置
```

`deviation_weight` 是偏離中心線成本（類別預設 0 關閉），與對齊項使用相同取樣點；
main 現值見參數區④，尚未調參。
使用 bicycle 預測時，`estimated_progress` 與 `d_opponent[k]` 取自 rollout 插值。

`k=1..N` 是未來的預測時間點，`d_opponent[0]` 為對手車目前位置。
`N` 是預測步數，不是車輛數量。`d_ego_now` 在一次成本評估中固定，沒有預測
ego 未來意圖。`v` 是當下車身速度，不直接當成 `ds/dt`。幾何路徑依
`path_sample_spacing` 取樣（預設 0.2 公尺），以距離累加與線性插值取得各時間點
的位置。成本、碰撞檢查與候選圖使用同一套位置計算，不再使用 `D² / L` 的平均比例。
靜止時進度為 0；此處仍是理想沿路徑行駛的估計，不包含實際追蹤誤差。

對齊成本關閉時，只有進度獎勵與平順成本參與選擇，不再偏好或強制返回中心線。
平順與對齊項仍為取樣點的加總，進度獎勵只計算一次；改變 `prediction_step`
仍會影響成本的相對尺度，需要重新觀察權重效果。

狀態顯示為 `CRUISE`（跟隨共同中心線）、`DEFEND`（啟用對齊成本）
與 `RETURN`（沿用既有名稱，表示對齊成本關閉但仍在追蹤偏移路徑）；全部候選被剔除時顯示
`NO_FEASIBLE_PATH` 並保留舊路徑。其餘狀態只用於顯示，
不會覆蓋成本選出的目標。選中 `0` 且已接近中心線時，以 `return_tolerance`
判斷是否接回共同中心線。圖上也會顯示 `race` 與 `block` 成本；終端會列出
狀態轉換、橫向目標與碰撞紀錄。

## 避撞責任約束

依使用者提供的論文截圖實作，`defend` 與 `relative_overtake` 共用，程式在 `strategy/responsibility.py`。
對每台其他車、每個未來預測時間點（不含當下 t=0）：

```text
g = ‖c_自車 − c_對方‖² − r_col² − ℓ(Δs) ≥ 0      違反即剔除候選
ℓ(Δs) = 1/(1+e^b) − 1/(1+e^{aΔs+b})          Δs = 對方 s − 自車 s
```

- `c` 為碰撞矩形中心，距離為圓形（歐氏距離）。
- 自車在後時 ℓ 為小正值（約 0.011 m²），要保持 r_col。
- 並排時 ℓ≈0，兩車都要保持 r_col。
- 自車領先越多 ℓ 越負，約束越寬。
- 截圖印出的式子正負號與圖、內文相反；程式依 Fig. 2 與「後車負責」的語意實作。

在 `main.py` 開頭設定：

```python
RESPONSIBILITY_ENABLED = True
RESPONSIBILITY_CONFIG = ResponsibilityConfig(collision_radius=0.6, slope=40.0, offset=4.5)
```

- `offset`（b）決定後車的額外要求 1/(1+e^b)。
- `-b/a` 是前車開始被放寬的位置：
  - 論文值 a=5、b=4.5 時，前車要領先約 0.55 m 才完全免責。
  - main 目前依使用者要求設 a=40，前車領先超過約 0.1 m 就免責，只有完全並排時要負責。
- 守方的檢查時長沿用 `DEFENSE_CONFIG.collision_horizon`，現值見參數區④。
  - 11/23 曾設 0.2 s，避免守方因預測攻方會追上並排而提前讓路；代價是碰撞變多，見實驗紀錄。
- 類別預設仍是 a=5。

- `RESPONSIBILITY_ENABLED=False`：攻方恢復矩形重疊剔除，守方恢復依 `collision_check_enabled`。
- 啟用時：
  - 攻方以責任約束取代矩形剔除，全部不可行時仍選最晚違反的候選。
  - 守方對所有其他車做等 d、等速的幾何預測（`collision_horizon`、`prediction_step`），全部不可行時沿用前一路徑。
- 類別預設 `responsibility=None`，直接建立策略時維持原行為。
- r_col=0.6 m 等於碰撞框長。圓形與矩形不一致，斜向角落仍可能重疊；r_col≥0.72 m 才保證不重疊，但會讓同側並排不可行。
- r_col 與 b 未調參；a 與守方檢查時長依使用者描述的行為設定，只在單一場景量測過。

`ResponsibilityConfig(leader_soft=True)` 會改為「後車硬限制、前車成本懲罰」：
- 角色依決策當下的 Δs₀ 判定，整段預測不變。
- 當下在後或完全並排（Δs₀ ≥ 0）：仍是上式的硬約束。
- 當下在前（Δs₀ < 0）：不剔除，成本加上 `leader_penalty_weight × mean_k max(0, r_col − ‖Δc_k‖)²`。
  - `relative_overtake` 加入總成本，候選圖顯示 `leader`。
  - `defend` 併入 J_race。
- 預設場景量測中碰撞增加，沒有改善（見[實驗紀錄](reports/experiments/2026-11-23_responsibility_leader_penalty/README.md)）。

`ResponsibilityConfig(overlap_rule=True)`（main 目前使用）改為依「縱向重疊」分配責任，與 `leader_soft` 只能擇一：
- 依決策當下兩車碰撞框中心的縱向差 Δs₀ᶜ，與碰撞框長的平均 L̄ 判定。
- |Δs₀ᶜ| < L̄（重疊中）：兩車都負責。
- 對方完全在前：自車負責。
- 自車完全在前（已脫離重疊）：自車不負責，只計 `leader_penalty_weight` 懲罰（main 為 0，即不限制）。
- 負責時要求預測中心距離 ≥ r_col，違反就剔除，不套 ℓ，所以 `slope`、`offset` 在此模式不使用。
- 預測中才會發生的並排不會讓前車提前負責。量測見[實驗紀錄](reports/experiments/2026-11-23_overlap_responsibility/README.md)。

`ResponsibilityConfig(shape="ellipse")`（main 目前使用）把圓換成對方車身座標下的橢圓，責任分配規則不變：

```text
g = b²·[(Δt/a)² + (Δn/b)²] − b² − ℓ(Δs)     a=ellipse_longitudinal、b=ellipse_lateral
```

- Δt、Δn 是兩車碰撞框中心差在對方車頭方向與其法向的分量。
- main 設 a=0.6、b=0.45：
  - 0.6×0.4 m 的兩框在同一條線上，中心距 0.6 m 才相碰；並排時是 0.4 m。
  - 圓 r=0.5 的並排要求多出 0.1 m，同一條線上反而少 0.1 m；橢圓並排時只多留 5 cm。
  - 斜向角落仍會漏判少量重疊。
- 對方帶有不確定性橢圓時（paper_rollout_overtake 的 k>0），半軸改為 a＋kσ_s、b＋kσ_d，軸向沿賽道切線。
- leader 懲罰仍用 r_col 的圓。
- 類別預設 `shape="circle"`，維持原行為。
- 形狀與計算量比較見[實驗紀錄](reports/experiments/2026-12-02_ellipse_responsibility/README.md)。

候選圖中被剔除的候選顯示 `responsibility violation with <車輛> @ <秒>`。
量測與限制見 [實驗紀錄](reports/experiments/2026-11-23_collision_responsibility/README.md)。

### 分段避撞：近期硬剔除、遠期侵入成本

`RelativeOvertakingConfig.hard_horizon`（s，類別預設 None）與 `soft_violation_weight`（m，類別預設 0）。
relative_overtake 及繼承它的 interaction／rollout／paper_rollout_overtake 都可用，需要 `overlap_rule=True`。

```text
ρ_k = √(1 + g_k / c²)        c = ellipse_lateral（shape="ellipse"）或 r_col（circle）；g 不套 ℓ
e_k = max(0, 1 − ρ_k)         避撞範圍的侵入；橢圓 0.65／0.45 m 時 e≈0.1 起碰撞框重疊
0 < t_k ≤ hard_horizon：      負責的對象 g_k < 0 即剔除（同原本）
t_k > hard_horizon：          不剔除，J 加 soft_violation_weight · (1/N) Σ γ_k e_k²，N = 時域內 k≥1 的點數
γ_k = r^(−τ_k) / mean(r^(−τ))  r = soft_time_ratio，τ 由軟段第一點 0 到最後一點 1；r=1 時 γ=1
γ_k = r^(1−τ_k)                soft_time_normalized=False：最遠點 1、最近點 r
```

- `hard_horizon=None`：整個時域硬剔除，與原本完全相同。
- `soft_time_ratio`（預設 1）：軟段最近與最遠時間點的懲罰倍率，整段平均權重固定為 1。大於 1 時近期侵入加重、遠期減輕；20 組實驗（Oracle 逐條，r＝2～16）沒有使後車提前避讓，見[實驗紀錄](reports/experiments/2026-12-31_soft_time_weight/README.md)。
- `soft_time_normalized`（預設 `True`）：設為 `False` 時不固定平均，只加重近期、遠期維持原權重。20 組實驗（r＝4～16）與等平均的固定權重沒有可判定的差異，見[實驗紀錄](reports/experiments/2027-01-01_soft_time_unnormalized/README.md)。
- 不負責的對象（自車已完全領先）仍只計 leader 懲罰。interaction_overtake 的 ±kσ 邊界軌跡也只在硬段剔除。
- 候選圖的成本項顯示 `soft_violation`，決策說明多 `soft=`。
- main 在 ⑤-4 只給 paper_rollout_overtake 設定，預設 `hard_horizon=None`。改成 0.3 或 0.5 即啟用，權重見 `soft_violation_weight`。
- 20 組閉迴路（RBF、決策週期 0.05 s；0.3／0.5 s × 權重 50／300／3000 m）：首次領先前換邊一致減少（176 → 53～126 次），首次領先提前；車身接觸與零接觸成功率沒有一致變化。權重由原版閉迴路的單步臨界權重分佈選定，見[實驗紀錄](reports/experiments/2026-12-28_staged_responsibility/README.md)。

## 預測與限制

`strategy/prediction.py` 共用幾何預測：車輛保持目前速度，依照已選定的橫向
動作前進；未提供動作時保持目前 `d`。防守只取樣自己的候選路徑，對齊位置
固定為 ego 當下的 `d`。ego 評估超車候選時，仍能使用其他車上一個模擬步
留下的路徑做既有碰撞檢查。這是模擬器直接提供的資訊，沒有感測器或通訊模型。

防守的路寬限制只作用於候選目標，不逐點檢查車身是否越界或追蹤誤差。
其可關閉的碰撞條件採用幾何近似，只檢查指定對象，不能保證實際車輛完全不碰撞；
全部候選被剔除時沿用的舊路徑也可能存在碰撞。進攻策略仍保留既有的有限時間碰撞檢查
與超車側邊鎖定行為，僅適用 `overtake`；`cost_overtake` 使用上述 bicycle
前向預測、車身碰撞硬性篩選與兩項成本，沒有側邊鎖定判斷。

對手車維持固定的目標速度，不會故意煞車。碰撞偵測只回報矩形車身重疊，
不會改變車輛運動。沒有博弈、MPC、動態車輛物理或賽事規則。

## 賽道座標與程式分工

- `s` 從中心線第一點開始累積，沿點序增加，在封閉賽道上繞回起點。
- `d` 向行車方向的左側為正，右側為負。
- `core/`：車輛狀態、車輛模型、幾何與 Pure Pursuit，不依賴視覺化。
- `strategy/`：超車、防守與高階路徑，不接收整個模擬器物件。
- `sim/`：每輛車的執行狀態與 Matplotlib 視覺化。
- `main.py`：參數、組裝與執行模擬。

## 測試

```bash
python3 -m unittest
```

先前 `main.py` 指派規則式 `overtake` 時，過渡長度 6 m 超過參考路徑 4 m 會報錯；
2026-11-24 起改為執行時自動延長參考路徑。實際測試結果與限制見
[研究紀錄](reports/research_log.md) 與 [CHANGELOG](CHANGELOG.md)。

沒有圖形介面的環境可在專案內存放 Matplotlib 快取並執行：

```bash
MPLBACKEND=Agg MPLCONFIGDIR=.cache/matplotlib python3 -m unittest
MPLBACKEND=Agg MPLCONFIGDIR=.cache/matplotlib python3 main.py
MPLBACKEND=Agg MPLCONFIGDIR=.cache/matplotlib python3 main.py --no-defense
```
