# 攻方決策週期 0.05 與 0.2 s：relative_overtake 與 paper_rollout_overtake

日期：2026-12-08；分支 `master`；基於 `49a3661`，含未提交修改。main.py 當時為 `decision_period=0.2`、vehicle-1 指派 `relative_overtake`；實驗以 patch 覆寫週期與指派，不改檔案。

## 目的

paper 每次決策約 0.57 s，遠大於決策週期。比較兩種攻方在決策週期 0.05 與 0.2 s 下的超車、車身實際接觸、換邊，以及閉迴路中前車預測的準確度。

## 設定

[evaluate.py](evaluate.py) 沿用 [alongside_reward](../2026-12-08_alongside_reward/README.md) 的錄製與指標（再往上沿用 [12/02 current_setup](../2026-12-02_current_setup/README.md) 的初始條件），只覆寫攻方的 `decision_period`：

- relative：`RELATIVE_OVERTAKING_CONFIG.decision_period`；paper：`PAPER_ROLLOUT_OVERTAKING_CONFIG.relative.decision_period`。
- 實際決策間隔 0.06 與 0.20 s（決策只落在 0.02 s 模擬步上）。守方週期維持 0.05，`alongside_weight` 0。
- 其餘同 main：進度權重 4、安全 0、換目標 0、速度候選（巡航、前車速度、−1、−4 m/s）、時域 1.0 s、overlap_rule＋橢圓 0.65／0.45 m；paper 為 RBF `paper_gp_v1.npz`、只用平均、ellipse_sigma 0。
- 場景：12/02 同一批 20 組（seed 20261202，前車 3～6 m/s、攻方快 0.5～1.0 m/s、相距 2～5 m）＋ main 預設場景（4.5／4.0 m/s、相距 4 m），各 21 s。共 84 場。

新增的量測：

- **車身實際接觸**：模擬的碰撞判定用碰撞框 0.6×0.4 m。這裡另用車身尺寸 0.55×0.30 m、同一中心、同樣 SAT 判定，只量測、不影響模擬。
  - 手算核對：兩車並排、橫向中心距 0.35 m 時碰撞框重疊、車身不接觸；0.25 m 時兩者都重疊。
  - 每次接觸開始時，以守方車身座標取兩車中心差：橫向 |Δn| < 車寬 0.30 m 記為「前後接觸」，否則記為「側面接觸」。
- **前車 d 的閉迴路預測誤差**：每次決策時比較對象的預測 d（+0.5、+1.0 s），對照守方之後的實際 d。只計攻方仍在後方的決策。核對：決策當下預測 d 與實際 d 相差最多 5e-6 m（實際 d 以 1e-5 m 記錄）。

閉迴路核對：週期 0.05 的 40 場＋main 2 場，車距與碰撞框步數與 alongside_reward 的 w=0 逐項相同（[closed_loop_check.json](closed_loop_check.json)）。

命令（`OPENBLAS_NUM_THREADS=1`、`.venv` 的 python，22 程序並行，約 10 分鐘）：

```powershell
python evaluate.py run paper --period 0.05 --shard i/10      # i = 0..9
python evaluate.py run paper --period 0.2 --shard i/4        # i = 0..3
python evaluate.py run relative --period 0.05 --shard i/3    # i = 0..2
python evaluate.py run relative --period 0.2 --shard i/2     # i = 0..1
python evaluate.py main <paper|relative> --period <0.05|0.2>
python evaluate.py check
python evaluate.py summarize                                 # summary.json、per_episode.csv、decision_period.png
```

## 結果：20 組

| | paper 0.05 | paper 0.2 | relative 0.05 | relative 0.2 |
| --- | ---: | ---: | ---: | ---: |
| 超車場數 | 20／20 | 19／20 | 20／20 | 19／20 |
| 首次領先中位數 | 8.38 s | 8.60 s | 6.98 s | 7.64 s |
| **車身接觸步數合計** | **22** | **43** | **117** | **453** |
| 有車身接觸的場數 | 4 | 5 | 9 | 13 |
| 接觸次數（前後／側面） | 4（2／2） | 6（3／3） | 11（8／3） | 33（18／15） |
| 碰撞框重疊步數合計 | 697 | 1037 | 783 | 1232 |
| 有碰撞框重疊的場數 | 18 | 18 | 19 | 18 |
| no_feasible 次數 | 15 | 18 | 40 | 60 |
| 換目標（整場） | 809 | 357 | 318 | 310 |
| 首次領先前換邊 | 176 | 85 | 25 | 31 |
| 　每秒換邊（攻方在後的時間） | 1.03 | 0.43 | 0.17 | 0.16 |
| 　原側同速度被剔除／同速度仍可行／全剔除 | 149／24／3 | 69／15／1 | 8／15／2 | 13／14／4 |
| 前車 d 誤差 MAE +0.5／+1.0 s | 0.064／0.141 m | 0.071／0.149 m | 0.122／0.207 m | 0.144／0.247 m |
| paper 中 GP 啟用的決策 | 3151／7000 | 1051／2100 | – | – |
| 每場牆鐘時間（平均） | 187 s | 93 s | 68 s | 39 s |

- 接觸次數中，攻方在前的只有 paper 0.05 一次、relative 0.05 兩次、relative 0.2 一次，其餘都是攻方在後或並排時發生。
- 車身接觸集中在少數場：relative 0.2 最多的三場為 97、79、67 步；paper 0.2 最多為 29 步。
- 未超車的兩場：paper 0.2 的 pv-017（期末車距 0.68 m，無車身接觸）；relative 0.2 的 pv-019（期末 0.57 m，車身接觸 97 步）。
- 每場牆鐘時間包含守方與模擬本身，所以「牆鐘 ÷ 攻方決策次數」不是攻方每次決策的耗時，這裡不列。

逐場（0.2 相對 0.05，較少／相同／較多；首次領先為較早／相同／較晚）：

| | 車身接觸步數 | 碰撞框步數 | 首次領先 | 換目標 |
| --- | --- | --- | --- | --- |
| paper | 4／11／5 | 4／2／14 | 8／0／12 | 20／0／0 |
| relative | 3／5／12 | 7／1／12 | 9／0／11 | 11／0／9 |

同週期 paper 相對 relative（逐場）：車身接觸 0.05 時 9 場較少、8 場相同、3 場較多；0.2 時 12／6／2。首次領先 0.05 時 paper 有 15 場較晚；0.2 時 10 場較早、10 場較晚。

![決策週期對車身接觸與換邊的影響](decision_period.png)

## 結果：main 預設場景（單場）

| | paper 0.05 | paper 0.2 | relative 0.05 | relative 0.2 |
| --- | ---: | ---: | ---: | ---: |
| 首次領先 | 20.26 s | 12.66 s | 11.04 s | 未超車 |
| 車身接觸步數 | 10 | 0 | 15 | 66 |
| 碰撞框重疊步數 | 200 | 25 | 46 | 146 |
| 換目標 | 66 | 16 | 21 | 28 |

單場結果與 20 組的趨勢不一致（例如 paper 0.2 在這場明顯較好），不作為結論依據。

## 結論

- **relative 在週期 0.2 時明顯變差**：車身接觸 117→453 步（有接觸的場數 9→13），碰撞框重疊 783→1232 步；首次領先中位數 6.98→7.64 s，1 場未超車。換邊頻率幾乎不變（每秒 0.17→0.16）。
- **paper 在週期 0.2 時換邊減半，但碰撞框重疊增加**：每秒換邊 1.03→0.43，換目標 809→357（20 場全部減少）；車身接觸 22→43 步，逐場有增有減（4 少、5 多）；碰撞框重疊 697→1037（14 場較多）；1 場未超車。
- **兩種週期下，paper 的車身接觸都遠少於 relative**（22 對 117、43 對 453），碰撞框重疊則相近。paper 的碰撞框重疊多半沒有到車身接觸。
- **前車預測誤差只略增**：GP 的 +1 s MAE 0.141→0.149 m；relative 的定速等 d 為 0.207→0.247 m。GP 的預測本身沒有因週期拉長而明顯變差。
- 耗時：paper 每場 187→93 s，relative 68→39 s。

## 待驗證的分析

- relative 在 0.2 時接觸大增，可能是反應變慢：前車移動後最多 0.2 s 才重新選路與降速。接觸中「前後接觸」從 8 次增到 18 次、「側面接觸」從 3 次增到 15 次，兩種都增加。尚未逐次檢查接觸前的決策時序。
- paper 換邊減半，主要是每秒的決策次數變少；以每次決策計算的換邊比例反而從 6.2% 升到 8.6%（176／2848 對 85／985）。
- paper 在 0.2 時，推演查到上一步計畫的 1.1 s，最後 0.1 s 以末端速度、末端 d 外推。這對預測誤差的影響很小（+1 s MAE 只增 0.008 m），但沒有單獨拆開量測。
- 週期 0.2 時 paper 的 GP 啟用比例 50%（1051／2100），0.05 時 45%（3151／7000），相近。

## 限制

- 只比較兩個週期；0.1 等中間值尚未量測。
- 單一賽道、單一防守設定（守方週期 0.05），每組一場；模擬沒有計算延遲（決策耗時不影響閉迴路）。
- 接觸分類只看接觸開始時的相對位置，接觸後的過程未分類。
- 車身接觸以 0.02 s 一步計數，沒有計算穿透深度。

## 檔案

- 進 Git：[evaluate.py](evaluate.py)、[summary.json](summary.json)、[per_episode.csv](per_episode.csv)、[closed_loop_check.json](closed_loop_check.json)、[decision_period.png](decision_period.png)。
- 只在本機：`runs/`、`runs_main/`、`logs/`。

## 後續

- 12/09 以同條件補測 Matérn 版四輸出 GP，見 [Matérn 補測](../2026-12-09_decision_period_matern/README.md)。
