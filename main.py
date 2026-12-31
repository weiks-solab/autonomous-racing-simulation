"""Assemble vehicles and run their individually assigned driving strategies."""

import argparse
from dataclasses import replace
import math

from core.pure_pursuit import PurePursuitConfig, PurePursuitController
from core.track import Track
from core.track_factory import BUILTIN_TRACKS, TrackConfig, create_track
from core.track_loader import find_centerline
from core.track_geometry import (
    track_to_world,
    world_to_track,
)
from core.vehicle_geometry import CollisionConfig, VehicleGeometry
from core.vehicle_model import KinematicBicycleModel, VehicleModelConfig
from core.vehicle_state import VehicleState
from sim.simulated_vehicle import (
    SimulatedVehicle,
    VehicleSpec,
    find_vehicle_collisions,
    validate_unique_vehicle_ids,
)
from sim.visualizer import SimulationVisualizer, VisualizationConfig
from sim.strategy_history import StrategyHistory
from sim.map_background import MapBackground, load_map_background
from sim.replay import ReplayFrame, frame_kwargs, play_frames, precise_timer, record_frame
from strategy.assignment import (
    StrategyAssignment,
    StrategyConfigs,
    StrategyManager,
    create_strategy_factories,
)
from strategy.base import CandidateSnapshot
from strategy.bicycle_prediction import BicyclePredictionConfig
from strategy.cost_overtaking import CostOvertakingConfig
from strategy.observations import VehicleObservation, create_vehicle_observation
from strategy.defending import DefenseConfig
from strategy.offset_path import LateralManeuver, OffsetPathConfig, generate_offset_track
from strategy.oracle_prediction import OracleOpponentSource
from strategy.overtaking import OvertakingConfig
from strategy.progress import ProgressConfig
from strategy.probe_following import ProbeFollowingConfig
from strategy.relative_overtaking import RelativeOvertakingConfig
from strategy.responsibility import ResponsibilityConfig
from strategy.gp_prediction import GpRoute, load_gp_routes
from strategy.interaction_gp import InteractionGpModel
from strategy.interaction_overtaking import InteractionOvertakingConfig, TRAINED_OFFSETS
from strategy.rollout_overtaking import RolloutOvertakingConfig
from strategy.paper_gp import PaperGpModel
from strategy.paper_rollout_overtaking import PaperRolloutOvertakingConfig


# =====================================================================
# 參數區（距離 m、速度 m/s、時間 s）。常用設定都在這裡，下方函式只負責組裝與執行。
#   ① 場景：模擬時長、賽道、車輛、策略指派
#   ② 車輛與控制器：模型、車身與碰撞框、Pure Pursuit、臨時路徑
#   ③ 避撞責任約束：defend 與 relative_overtake 共用
#   ④ 各策略參數：relative_overtake、defend、cost_overtake、progress、overtake
#   ⑤ GP 對手預測；⑤-2 互動 GP 超車（interaction_overtake）；⑤-3 沿上一步軌跡推演（rollout_overtake）
#   ⑤-4 論文方式：一步 GP 取樣推演＋不確定性橢圓（paper_rollout_overtake）
#   ⑥ 畫面顯示
#   ⑦ --probe-follow 示範場景
#   ⑧ --interaction-overtake 示範場景
# =====================================================================

# ===== ① 場景 =====
SIMULATION_SECONDS = 21.0
DEFENSE_ENABLED = True  # False 時所有 defend 改為跟隨中心線；命令列 --no-defense 效果相同。

# 只改 TRACK_NAME 即可換圖；下載圖沿用原本的多車與策略設定。
TRACK_NAME = "rounded_rectangle"  # "rounded_rectangle"、"oval"、"kmdkl"、"coverage" 或 "Oschersleben" 等下載圖名。
# True 時把 TRACK_NAME 沿 x 軸鏡像（左右彎互換、順時針），起點與起始方向不變；下載圖鏡像後不顯示底圖。
TRACK_MIRROR = False
TRACK_MAP_ROOT = "external/f1tenth_racetracks"
TRACK_SAMPLE_SPACING = 0.4  # 外部圖以公尺間距取樣；內建圖仍使用 TRACK_POINT_COUNT。
TRACK_RECTANGLE_LENGTH = 20.0    # 中心線左右跨度，不含路寬
TRACK_RECTANGLE_HEIGHT = 12.0    # 中心線上下跨度，不含路寬
TRACK_CORNER_RADIUS = 3.0        # 四個 90 度彎的中心線半徑
TRACK_SEMI_MAJOR_AXIS = 10.0     # oval 專用
TRACK_SEMI_MINOR_AXIS = 5.0      # oval 專用
TRACK_POINT_COUNT = 500
# kmdkl：Lee et al. RA-L 2024（KMDKL）程式中的賽道形狀（中間有一道右彎形成的窄縫），整體放大此倍數；
# 3.0 時彎道半徑 3 m（同圓角矩形）、一圈約 54 m，路寬用 TRACK_WIDTH。右彎曲率不在 GP 訓練範圍內。
TRACK_KMDKL_SCALE = 3.0
# coverage：曲率涵蓋賽道，含左右彎、半徑 2／3／5／8 m、髮夾彎、兩種順序的 S 彎與 2～17 m 直道，一圈約 106 m，
# 尺寸固定、路寬上限 3 m；供 GP 訓練資料涵蓋各種彎道（搭配 TRACK_MIRROR 平衡左右）。500 點時取樣間距約 0.21 m。
TRACK_WIDTH = 1.5

# 每台車的 ID、起始 s 與巡航目標速度。可增加其他車；負 s 會繞回封閉賽道。
VEHICLE_SPECS = (
    VehicleSpec("vehicle-1", start_s=0.0, target_speed=4.5),
    VehicleSpec("vehicle-2", start_s=4.0, target_speed=4.0),
 ##   VehicleSpec("vehicle-3", start_s=4.0, target_speed=9.0),
)

# 此次模擬的策略對照表：只改這裡，就能把策略換到另一台車。每台車都有自己的策略物件。
# relative_overtake：比較預測終點的相對間距（可加安全距離與偏離中心線成本），保留碰撞篩選。
# interaction_overtake：同 relative_overtake，但前車改用互動 GP 預測（設定見 ⑤-2；只在 GP 訓練範圍內啟用）。
# rollout_overtake：沿自車上一步軌跡用互動 GP 逐步推演對手，再選候選（設定見 ⑤-3）。
# paper_rollout_overtake：依論文方式，沿上一步軌跡用一步 GP 取樣推演對手，避撞半徑依 σ 放大成橢圓（設定見 ⑤-4）。
# cost_overtake：固定候選的成本進攻（進度與超車獎勵）；overtake：原本的規則式進攻。
# progress：固定候選只比較自車進度，不預測其他車或篩選碰撞。
# probe_follow：追蹤目標車距，並輪流左右試探前車。
# defend：防守指定對象，例如 StrategyAssignment("defend", target_vehicle_id="vehicle-2")。
# centerline：跟隨中心線；未列出的車也會自動使用 centerline。
STRATEGY_ASSIGNMENTS = {
    "vehicle-1": StrategyAssignment("paper_rollout_overtake"),
    "vehicle-2": StrategyAssignment("defend", target_vehicle_id="vehicle-1"),
 ##   "vehicle-3": StrategyAssignment("progress"),
}

# ===== ② 車輛與控制器 =====
MODEL_CONFIG = VehicleModelConfig(
    wheelbase=0.33,
    time_step=0.02,  # 決策只在模擬步發生，實際決策間隔是此值的整數倍。
    max_steering_angle=math.radians(50.0),
    min_velocity=0.0,
    max_velocity=30.0,
)
COLLISION_CONFIG = CollisionConfig(length=0.6, width=0.4)  # 只調整碰撞判定矩形，單位 m。
VEHICLE_GEOMETRY = VehicleGeometry(
    length=0.55, width=0.30, rear_axle_to_center=0.12,
    collision=COLLISION_CONFIG,
)
LOOKAHEAD_DISTANCE = 1.0
SPEED_GAIN = 1.5
MAX_ACCELERATION = 5.0
MAX_DECELERATION = 5.0  # 正值，控制器輸出的減速度最多為此大小，單位 m/s²。
# 交給 Pure Pursuit 的臨時路徑；path_length 比被指派策略的 transition_length 短時，執行時會自動延長。
OFFSET_PATH_CONFIG = OffsetPathConfig(sample_spacing=0.2, path_length=4.0)

# ===== ③ 避撞責任約束（defend 與 relative_overtake 共用）=====
# g=‖Δc‖²−r²−ℓ(Δs)≥0，違反就剔除候選。
# 後車負責保持 r；並排時兩車都負責；領先越多越寬鬆（ℓ 依 Δs=對方 s−自車 s 的 sigmoid）。
# False：恢復原本設定（進攻車矩形重疊剔除、防守車依 collision_check_enabled）。
RESPONSIBILITY_ENABLED = True
RESPONSIBILITY_CONFIG = ResponsibilityConfig(
    collision_radius=0.5,  # r_col：shape="circle" 時兩車碰撞框中心的最小距離 m；leader 懲罰也用此值
    slope=40.0,            # a：1/m；前車領先超過 b/a≈0.11 m 即免責，只在完全並排時負責（論文為 5）
    offset=4.5,            # b：沿用論文；後車額外留距約 1/(1+e^b)≈0.011 m²
    # leader_soft=True：決策當下在前的車不剔除，改以 leader_penalty_weight×mean(max(0,r−‖Δc‖)²) 加入成本；
    # 後車與完全並排仍為硬約束。與 overlap_rule 只能擇一。
    leader_soft=False,
    # overlap_rule=True：依決策當下狀態，縱向重疊中（|Δs|<碰撞框長）兩車都負責，
    # 脫離重疊後只剩後車負責；負責者要保持 ‖Δc‖≥r_col，不負責者只計 leader 懲罰。此模式不使用 slope、offset。
    overlap_rule=True,
    # 避撞範圍形狀："circle" 用 r_col 的圓；"ellipse" 用對方車身座標下的橢圓（縱向沿對方車頭）。
    # 碰撞框 0.6×0.4 m 的兩車，同一條線上中心距 0.6 m、並排 0.4 m 才相碰；橢圓並排時多留 5 cm。
    shape="ellipse",
    ellipse_longitudinal=0.65,  # 縱向半軸 m（=碰撞框長）
    ellipse_lateral=0.45,      # 橫向半軸 m（=碰撞框寬＋0.05）
)
_RESPONSIBILITY = RESPONSIBILITY_CONFIG if RESPONSIBILITY_ENABLED else None

# ===== ④ 各策略參數：每種策略一組，指派到多台車時共用同一組參數 =====
# 橫向目標個數（relative_overtake、paper_rollout_overtake、defend 共用）：依當下路寬，
# 在 ±(路寬/2 − 半車寬 − safety_margin) 之間含兩端等距分配；偶數時中心線另外列入，共 N+1 個。
# 路寬 1.5、留距 0 時上限 0.6 m，7 個即 0、±0.2、±0.4、±0.6。None 改用各設定的 candidate_offsets。
LATERAL_TARGET_COUNT = 7
RELATIVE_OVERTAKING_CONFIG = RelativeOvertakingConfig(
    candidate_offsets=(-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6),  # LATERAL_TARGET_COUNT 為 None 時才使用
    lateral_target_count=LATERAL_TARGET_COUNT,
    detection_range=6.0,  # 新前車的選取範圍；超車後仍保留原比較對象。
    transition_length=3.0,
    decision_period=0.2,  # s；paper_rollout_overtake 在 ⑤-4 另設自己的週期
    prediction_horizon=1.0,
    safety_margin=0.0,
    # 啟用速度候選時，每條橫向路徑都搭配巡航與下列低速，一起比較成本。
    speed_candidates_enabled=True,
    speed_candidate_delta=1.0,       # 第二個速度要求為 max(前車速度 - 此差值, 0)，m/s。
    extra_speed_candidate_deltas=(4.0,),  # 再加前車 -4 m/s；可填 (2.0, 4.0)，最低為 0。
    progress_weight=4.0,   # 進度權重：乘在預測終點間距 gap_T（前車 s − 自車 s）上；越大越重視進度，1 為原本的成本。
    safety_weight=0.0,    # 安全距離成本權重（1/m）；0 關閉，只比預測終點間距。
    safety_distance=0.5,   # 碰撞矩形間隙小於 0.5 m 時開始懲罰，越近越大。
    deviation_weight=0.0,  # 偏離中心線成本 w×mean(d²)（1/m）；0 關閉，尚未調參。
    # 首次並排獎勵（m）：自車仍在前車後方時，預測中第一次碰撞框縱向重疊的時間 t₁ 越早，J 減去 w·(T−t₁)/T 越多；
    # 每個候選只給一次，已重疊或已領先時不給。0 關閉，paper_rollout_overtake 也沿用此值。
    # 20 組成對中 w=4 對換邊、碰撞與超車時間都沒有一致的影響，暫無建議值（reports/experiments/2026-12-08_alongside_reward）。
    alongside_weight=0.0,
    responsibility=_RESPONSIBILITY,  # 啟用時取代矩形重疊剔除
    leader_penalty_weight=0.0,  # leader_soft 或 overlap_rule 下攻方不負責時的避碰懲罰（1/m）；尚未調參
    # 分段避撞 hard_horizon、soft_violation_weight 也可加在這裡（說明見 ⑤-4）；目前只在 ⑤-4 給 paper 設定。
)
DEFENSE_CONFIG = DefenseConfig(
    q_block=15.0,                  # 越大越想與 ego 當下位置對齊；0 關閉對齊成本
    progress_weight=2.0,           # 越大越重視預估前進進度
    smooth_weight=1.0,             # 越大越不喜歡急促橫移
    detection_range=6.0,           # 後車在此範圍內才考慮防守
    return_tolerance=0.08,         # 接回共同中心線的橫向容許誤差
    transition_length=2.0,         # 越長，橫移越緩慢
    decision_period=0.05,          # 每隔多久比較一次候選路徑
    candidate_offsets=(-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6),  # 固定候選；LATERAL_TARGET_COUNT 為 None 時才使用
    lateral_target_count=LATERAL_TARGET_COUNT,  # 依路寬等距取目標，見 ④ 開頭
    prediction_horizon=1.0,        # 自身候選路徑的成本評估時間
    prediction_step=0.1,           # 成本取樣的時間間距
    path_sample_spacing=0.2,       # 幾何路徑的取樣距離；越小越細
    collision_check_enabled=False, # False 可停用獨立的碰撞條件
    collision_horizon=1.0,         # 碰撞／責任檢查時長；越長越會因預測被追上並排而提前避讓
    safety_margin=0.0,             # 限制候選目標與賽道邊界的留距
    deviation_weight=3.0,          # 偏離中心線成本 w×Σd²，併入 J_race；0 關閉，尚未調參
    responsibility=_RESPONSIBILITY,  # 啟用時檢查所有車，取代上方碰撞條件；時長沿用 collision_horizon
    leader_penalty_weight=0.0,     # leader_soft 或 overlap_rule 下守方不負責時的避碰懲罰；0 表示不避讓，尚未調參
)
COST_OVERTAKING_CONFIG = CostOvertakingConfig(
    progress_weight=2.0,           # 前進距離越多，成本越低
    overtaking_weight=10.0,        # 預測終點超過前車時給一次獎勵
    candidate_offsets=(-0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6),
    detection_range=6.0,           # 對此範圍內最近的前車預測
    transition_length=3.0,         # 候選參考路徑的橫移過渡長度
    decision_period=0.1,           # 每隔多久重新比較所有候選的預測軌跡
    prediction_horizon=0.8,        # 預測使用 MODEL_CONFIG 的時間步長
    safety_margin=0.1,             # 只依可用路寬篩選橫向目標
)
PROGRESS_CONFIG = ProgressConfig(
    candidate_offsets=(-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6),
    transition_length=3.0,
    decision_period=0.1,
    prediction_horizon=1.5,
    safety_margin=0.1,  # 只限制候選目標與路邊的距離，不是車間碰撞留距。
)
# 原本的規則式 overtake 專用。
OVERTAKING_CONFIG = OvertakingConfig(
    detection_range=5.0,          # 前方縱向距離 5 m 內，才考慮較慢車輛
    minimum_speed_advantage=0.5,  # 當下車速至少比前車快 0.5 m/s，才觸發超車
    lateral_offset=0.6,           # 左右超車目標為 d=±0.6 m，相對於中心線
    safety_margin=0.1,            # 篩選橫向候選時，車寬之外預留的賽道邊界距離（m）
    pass_clearance=1.0,           # 自車的 s 領先被超車輛超過 1 m 後，開始返回中心線
    return_tolerance=0.08,        # 回程時 |d|≤0.08 m，就判定已回到中心線
    transition_length=6.0,        # 以賽道縱向 6 m 完成平滑橫移；越長越平緩
    prediction_horizon=4.0,       # 左右候選的幾何碰撞檢查，向前預測 4 s
    prediction_step=0.25,         # 每 0.25 s 取樣檢查預測碰撞；不是決策更新週期
)

# ===== ⑤ GP 對手預測（只用於 relative_overtake；下載圖自動停用）=====
# 字典的 ID 是「要用 GP 預測的對手」；未列出的車沿用定速、等 d 的預測。
GP_PREDICTION_ENABLED = False
GP_MODEL_PATHS = {
    "vehicle-2": "models/gp/20261111T064250Z_dbc5bc95/model.pkl",
}

# ===== ⑤-2 互動 GP 超車（interaction_overtake）=====
# 以 0.4 s 互動歷史與自車目標 d，預測前車 0.5 s 後的橫移；只在 GP 訓練範圍內啟用，否則退回定速等 d。
# 訓練範圍只有圓角矩形、前車約 1.4～6.9 m/s、車距約 1.6～6.8 m；預設 10／9 m/s 場景不在範圍內，示範用 --interaction-overtake。
# 精簡檔已進 Git，其他電腦也能直接執行。v2＝加入近距離資料；v1＝models/compact/interaction_gp_v1_m1_30.npz。
# 各版本、雜湊與評估見 models/registry.md。
INTERACTION_GP_MODEL_PATH = "models/compact/interaction_gp_v2_close.npz"
INTERACTION_OVERTAKING_CONFIG = InteractionOvertakingConfig(
    # 成本與避撞設定沿用 relative_overtake；候選只用 GP 訓練過的目標 d，橫移距離與訓練資料相同（3.0 m）。
    relative=replace(RELATIVE_OVERTAKING_CONFIG, candidate_offsets=TRAINED_OFFSETS, lateral_target_count=None,
                     transition_length=3.0),
    conditioning="candidate",  # "candidate"：每個候選用自己的目標查 GP；"previous"：用上一次決策的目標查一次
    band_sigma=2.0,            # 另檢查前車在 平均 ± 2σ 的邊界軌跡；0 表示只用平均
)

# ===== ⑤-3 沿上一步軌跡推演對手（rollout_overtake，與 ⑤-2 共用同一個 GP）=====
# 取上一步選中候選的預測軌跡，沿它每 rollout_step 秒查一次 GP 推出對手軌跡，所有候選再依這條對手軌跡選擇。
ROLLOUT_OVERTAKING_CONFIG = RolloutOvertakingConfig(
    relative=replace(RELATIVE_OVERTAKING_CONFIG, candidate_offsets=TRAINED_OFFSETS, lateral_target_count=None,
                     transition_length=3.0),
    rollout_step=0.1,  # 推演步長 s；每步用 GP 的 0.5 s Δd 換算增量（Δd×step/0.5），不可超過 0.5
    band_sigma=2.0,    # 邊界軌跡＝平均 ± 2×累加 σ；0 表示只用平均
)

# ===== ⑤-4 論文方式：一步 GP 推演前車（paper_rollout_overtake）=====
# 沿上一步選中候選的軌跡，每 0.1 s 查一次論文格式 GP（14 維 → 前車 [Δs, Δd, Δe_ψ, Δv]）推演前車 1 s；
# 推演結果當作前車預測，供所有候選共用。第 0 步超出 GP 訓練範圍時退回定速等 d（同 relative_overtake）。
# 只用平均時每次決策約 0.57 s：21 s 的場景在決策週期 0.05 s 約 3 分鐘、0.2 s 約 1.5 分鐘，建議用 --replay。
#
# 前車預測模型："gp"＝下方選用的 GP；"oracle"＝直接執行前車真正的防守策略與車輛模型，沒有預測模型誤差，
# 只供研究規劃架構（實車無法取得）。候選、成本與避撞設定兩者相同；oracle 不載入 GP。
OPPONENT_MODEL = "gp"
# 前車推演方式（GP 與 Oracle 都適用）："shared"＝沿自車上一步計畫推一次，所有候選共用；
# "per_candidate"＝每條候選用自己的軌跡各推一次前車（GP 須 mean_only=True）。
OPPONENT_ROLLOUT = "shared"
# Oracle 的批次計算：True＝所有候選同步推進、前車的自行車推演合併計算；False＝逐條計算（慢，核對用）。
# 只影響計算時間，兩者結果相同。預測時域、MODEL_CONFIG.time_step 與攻守決策週期都直接讀取各自的設定，可任意修改。
ORACLE_BATCH = True
# GP 模型：只改 PAPER_GP_MODEL 的名稱即可切換。精簡檔已進 Git，版本見 models/registry.md。
PAPER_GP_MODELS = {
    "rbf": "models/compact/paper_gp_v1.npz",               # 12/08 決策週期、12/28 分段避撞等實驗所用
    "matern": "models/compact/paper_gp_matern_v1.npz",     # 只差 kernel（ν=1.5）；20 組零接觸成功率低於 RBF，差異不顯著
    "coverage": "models/compact/paper_gp_coverage_v1.npz",  # 測試用：coverage 賽道正向＋鏡像，含右彎與 S 彎
}
PAPER_GP_MODEL = "rbf"
PAPER_GP_MODEL_PATH = PAPER_GP_MODELS[PAPER_GP_MODEL]
PAPER_ROLLOUT_OVERTAKING_CONFIG = PaperRolloutOvertakingConfig(
    # 候選、成本與避撞責任沿用 ④ 的 relative_overtake；下面列出 paper 常調、與 ④ 不同的項目。
    relative=replace(
        RELATIVE_OVERTAKING_CONFIG,
        decision_period=0.05,   # s；實際決策間隔為 0.02 s 模擬步的整數倍（0.05 實為 0.06）。0.05／0.2 的比較見 12/08 決策週期實驗
        # 分段避撞：None＝整個 1 s 都硬剔除（原本的作法）。設 0.3 或 0.5：0～hard_horizon 硬剔除，
        # 之後不剔除，改加 soft_violation_weight·(1/N)Σe²（e＝避撞橢圓的侵入 1−ρ，e≈0.1 起碰撞框重疊）。
        # 20 組實驗（RBF、週期 0.05）：換邊一致減少、領先提前，接觸與成功率沒有一致變化；
        # 權重越小，換邊越少、但越常接受預測中的重疊（reports/experiments/2026-12-28_staged_responsibility）。
        hard_horizon=None,
        soft_violation_weight=300.0,  # m；只在 hard_horizon 不為 None 時使用；實驗測過 50、300、3000
        # 軟段的時間加權：最近與最遠時間點的懲罰倍率 r（≥1）。1.0＝不分遠近（原本的作法）。
        # 20 組實驗（Oracle 逐條，2～16，平均固定為 1）：沒有提前避讓，遠期侵入反而較常被接受（2026-12-31_soft_time_weight）。
        soft_time_ratio=1.0,
        # True：平均權重固定為 1（近期加重、遠期減輕）；False：最遠維持 1、最近為 r（只加重近期）。soft_time_ratio=1 時沒有差別。
        # 20 組實驗（False，r=4～16）：只在部分狀態提前避讓，與等平均的固定權重沒有可判定的差異（2027-01-01_soft_time_unnormalized）。
        soft_time_normalized=True,
    ),
    # 20 組 GP 實驗：per_candidate 單用時換邊增加、成功率略降（2026-12-09）；搭配分段避撞時首次領先最早，
    # 接觸與成功率依設定起伏、沒有一致差異（2026-12-29）。兩者執行時間相近。
    rollout=OPPONENT_ROLLOUT,
    mean_only=True,      # True：只用 GP 平均推一條前車軌跡（不抽樣，約快 4 倍）；此時 samples、seed 不使用，ellipse_sigma 須為 0
    samples=25,          # Q：mean_only=False 時每次決策的前車樣本數（論文 25）
    ellipse_sigma=0.0,   # k：避撞橢圓沿賽道、橫向各放大 k·σ；mean_only=True 時須為 0，尚未調參
    seed=0,              # 抽樣亂數種子，固定後結果可重現
    opponent_model=OPPONENT_MODEL,
)

# ===== ⑥ 畫面顯示：True 顯示、False 隱藏 =====
DISPLAY_OPTIONS = VisualizationConfig(
    # Track
    show_centerline=False,
    show_track_boundaries=True,
    show_map_background=True,       # 下載圖的 PNG 背景。

    # Vehicles
    show_vehicle_markers=False,
    show_vehicle_footprints=True,
    show_vehicle_heading=False,
    show_collision_status=True,
    show_envelope_overlap=False,  # False 隱藏橘色重疊提示，保留實體碰撞紅色標示。
    show_strategy_status=False,
    show_temporary_paths=True,
    show_candidate_paths=True,
    show_candidate_labels=False,
    show_gp_predictions=True,       # 紫色點虛線：進攻車估計的對手 GP 軌跡。
    show_gp_prediction_labels=True,

    # Controller and history information
    show_trajectories=True,
    show_pursuit_targets=True,
    show_track_positions=False,
)
# python main.py --replay：先算完整場，再依實際時間平順播放。1.0 為實際速度，0.5 為半速；--speed 可覆寫。
PLAYBACK_SPEED = 1.0

# ===== ⑦ python main.py --probe-follow：圓角矩形雙車場景 =====
PROBE_VEHICLE_SPECS = (
    VehicleSpec("rear", start_s=0.0, target_speed=4.0),
    VehicleSpec("front", start_s=4.0, target_speed=3.0),
)
PROBE_STRATEGY_ASSIGNMENTS = {
    "rear": StrategyAssignment("probe_follow"),
    "front": StrategyAssignment("defend", target_vehicle_id="rear"),
}
# 一般場景指派 probe_follow 時也使用這組參數。
PROBE_FOLLOWING_CONFIG = ProbeFollowingConfig(
    target_gap=2.5,          # 期望的後軸縱向車距，m。
    speed_step=1.0,          # 前車速度 ±1 m/s 與速度匹配，另比較原巡航速度。
    probe_offset=0.6,        # 左右試探偏移，m。
    hold_seconds=2.0,        # 首次到達目標後，維持該橫向目標 2 s；不可行時可中止。
    gap_weight=2.0, speed_weight=1.0, probe_weight=2.0, switch_weight=0.5,
)

# ===== ⑧ python main.py --interaction-overtake：互動 GP 超車示範（圓角矩形，速度在 GP 訓練範圍內）=====
INTERACTION_VEHICLE_SPECS = (
    VehicleSpec("rear", start_s=0.0, target_speed=7.0),
    VehicleSpec("front", start_s=6.0, target_speed=6.0),
)
INTERACTION_STRATEGY_ASSIGNMENTS = {
    "rear": StrategyAssignment("interaction_overtake"),
    "front": StrategyAssignment("defend", target_vehicle_id="rear"),
}


def create_demo_track(name: str | None = None, mirror: bool | None = None) -> Track:
    """Share the selected map with the simulation and training-data entry points.

    mirror 為 None 時：未指定 name 用 TRACK_MIRROR，指定 name（例如資料收集固定用圓角矩形）則不鏡像。
    """
    if mirror is None:
        mirror = TRACK_MIRROR if name is None else False
    return create_track(TrackConfig(
        name=TRACK_NAME if name is None else name,
        mirror=mirror,
        map_root=TRACK_MAP_ROOT,
        sample_spacing=TRACK_SAMPLE_SPACING,
        point_count=TRACK_POINT_COUNT,
        width=TRACK_WIDTH,
        rectangle_length=TRACK_RECTANGLE_LENGTH,
        rectangle_height=TRACK_RECTANGLE_HEIGHT,
        corner_radius=TRACK_CORNER_RADIUS,
        semi_major_axis=TRACK_SEMI_MAJOR_AXIS,
        semi_minor_axis=TRACK_SEMI_MINOR_AXIS,
        kmdkl_scale=TRACK_KMDKL_SCALE,
    ))


def create_demo_background() -> MapBackground | None:
    """Keep image metadata out of Track and the strategy interfaces."""
    if TRACK_NAME in BUILTIN_TRACKS or TRACK_MIRROR:
        return None
    path = find_centerline(TRACK_NAME, TRACK_MAP_ROOT)
    return load_map_background(path.with_name(path.name.replace("_centerline.csv", "_map.yaml")))


def create_display_options(realtime: bool) -> VisualizationConfig:
    """參數區的 DISPLAY_OPTIONS，加上這次是否即時播放。"""
    return replace(DISPLAY_OPTIONS, realtime=realtime)


def _strategy_configs() -> StrategyConfigs:
    """每次執行時才讀取上方常數，測試與量測腳本可直接覆寫 main 的設定。"""
    return StrategyConfigs(
        overtake=OVERTAKING_CONFIG,
        defend=DEFENSE_CONFIG,
        cost_overtake=COST_OVERTAKING_CONFIG,
        progress=PROGRESS_CONFIG,
        relative_overtake=RELATIVE_OVERTAKING_CONFIG,
        probe_follow=PROBE_FOLLOWING_CONFIG,
        interaction_overtake=INTERACTION_OVERTAKING_CONFIG,
        rollout_overtake=ROLLOUT_OVERTAKING_CONFIG,
        paper_rollout_overtake=PAPER_ROLLOUT_OVERTAKING_CONFIG,
    )


def _create_vehicle(
    vehicle_id: str,
    start_s: float,
    target_speed: float,
    model_config: VehicleModelConfig,
    track: Track,
) -> SimulatedVehicle:
    point = track_to_world(start_s, 0.0, track)
    point_ahead = track_to_world(start_s + 0.05, 0.0, track)
    tangent_yaw = math.atan2(
        point_ahead[1] - point[1],
        point_ahead[0] - point[0],
    )
    controller_config = PurePursuitConfig(
        lookahead_distance=LOOKAHEAD_DISTANCE,
        target_speed=target_speed,
        speed_gain=SPEED_GAIN,
        max_acceleration=MAX_ACCELERATION,
        max_steering_angle=model_config.max_steering_angle,
        max_deceleration=MAX_DECELERATION,
    )
    return SimulatedVehicle(
        vehicle_id=vehicle_id,
        state=VehicleState(
            x=float(point[0]),
            y=float(point[1]),
            yaw=tangent_yaw,
            velocity=0.0,
        ),
        model=KinematicBicycleModel(model_config),
        controller=PurePursuitController(controller_config),
        geometry=VEHICLE_GEOMETRY,
    )


def _load_gp_routes(
    vehicles: list[SimulatedVehicle],
    assignments: dict[str, StrategyAssignment],
    imported_track: bool,
) -> dict[str, GpRoute]:
    """只在內建賽道、啟用 GP 且有 relative_overtake 時載入模型；舊模型屬於內建賽道。"""
    if not GP_PREDICTION_ENABLED:
        return {}
    if imported_track:
        print("GP prediction disabled on imported tracks: the existing s-to-d model belongs to the old track.")
        return {}
    if not any(assignment.name == "relative_overtake" for assignment in assignments.values()):
        return {}
    vehicle_ids = {vehicle.vehicle_id for vehicle in vehicles}
    paths = {key: path for key, path in GP_MODEL_PATHS.items() if key in vehicle_ids}
    gp_routes = load_gp_routes(paths)
    for vehicle_id, path in paths.items():
        print(f"GP opponent prediction: {vehicle_id} ({path})")
    return gp_routes


def _load_interaction_model(
    assignments: dict[str, StrategyAssignment], imported_track: bool,
) -> InteractionGpModel | None:
    """有車指派 interaction_overtake 或 rollout_overtake 時才載入互動 GP（兩者共用同一模型）。"""
    names = {assignment.name for assignment in assignments.values()}
    if not names & {"interaction_overtake", "rollout_overtake"}:
        return None
    if imported_track:
        print("Interaction GP was trained on the rounded rectangle only; inputs outside its range fall back.")
    model = InteractionGpModel.load(INTERACTION_GP_MODEL_PATH)
    print(f"Interaction GP: {INTERACTION_GP_MODEL_PATH}")
    if "interaction_overtake" in names:
        print(f"  interaction_overtake: conditioning={INTERACTION_OVERTAKING_CONFIG.conditioning}, "
              f"band={INTERACTION_OVERTAKING_CONFIG.band_sigma:g} sigma")
    if "rollout_overtake" in names:
        print(f"  rollout_overtake: step={ROLLOUT_OVERTAKING_CONFIG.rollout_step:g} s, "
              f"band={ROLLOUT_OVERTAKING_CONFIG.band_sigma:g} sigma")
    return model


def _load_paper_model(
    assignments: dict[str, StrategyAssignment], imported_track: bool,
) -> PaperGpModel | None:
    """有車指派 paper_rollout_overtake 且前車模型為 GP 時才載入論文格式一步 GP。"""
    if not _uses_paper(assignments) or PAPER_ROLLOUT_OVERTAKING_CONFIG.opponent_model != "gp":
        return None
    if imported_track:
        print("Paper-format GP was trained on the rounded rectangle only; inputs outside its range fall back.")
    model = PaperGpModel.load(PAPER_GP_MODEL_PATH)
    print(f"Paper-format GP: {PAPER_GP_MODEL_PATH}")
    _print_paper_settings()
    return model


def _uses_paper(assignments: dict[str, StrategyAssignment]) -> bool:
    return any(assignment.name == "paper_rollout_overtake" for assignment in assignments.values())


def _create_oracle(
    assignments: dict[str, StrategyAssignment], prediction_configs: dict[str, BicyclePredictionConfig],
) -> OracleOpponentSource | None:
    """有車指派 paper_rollout_overtake 且前車模型為 oracle 時，建立供策略與 StrategyManager 共用的 Oracle。"""
    if not _uses_paper(assignments) or PAPER_ROLLOUT_OVERTAKING_CONFIG.opponent_model != "oracle":
        return None
    print("Opponent model: oracle (the front vehicle's real strategy and motion model; no GP)")
    _print_paper_settings()
    return OracleOpponentSource(prediction_configs, ORACLE_BATCH)


def _print_paper_settings() -> None:
    paper = PAPER_ROLLOUT_OVERTAKING_CONFIG
    rollout = ("oracle" if paper.opponent_model == "oracle" else "mean only" if paper.mean_only
               else f"Q={paper.samples}, seed={paper.seed}, ellipse={paper.ellipse_sigma:g} sigma")
    rollout += f", {paper.rollout} rollout"
    staged = ("hard over the whole horizon" if paper.relative.hard_horizon is None
              else f"hard 0-{paper.relative.hard_horizon:g} s, then soft w={paper.relative.soft_violation_weight:g}"
              + ("" if paper.relative.soft_time_ratio == 1.0 else f", time ratio {paper.relative.soft_time_ratio:g}"
                 + (" (mean 1)" if paper.relative.soft_time_normalized else " (far weight 1)")))
    print(f"  paper_rollout_overtake: {rollout}; period {paper.relative.decision_period:g} s; "
          f"collision avoidance {staged}")


def _print_replay_progress(done_steps: int, total_steps: int) -> None:
    """--replay 計算期間每 10% 印一次進度。"""
    if done_steps == total_steps or done_steps % max(1, total_steps // 10) == 0:
        print(f"Computing replay: {done_steps * 100 // total_steps}% "
              f"({done_steps}/{total_steps} steps)", flush=True)


def _create_observations(
    vehicles: list[SimulatedVehicle],
    track: Track,
    maneuvers: dict[str, LateralManeuver] | None = None,
) -> dict[str, VehicleObservation]:
    return {
        vehicle.vehicle_id: create_vehicle_observation(
            vehicle.vehicle_id,
            vehicle.state,
            vehicle.geometry,
            track,
            maneuver=None if maneuvers is None else maneuvers.get(vehicle.vehicle_id),
        )
        for vehicle in vehicles
    }


def _print_summary(
    vehicles: list[SimulatedVehicle],
    histories: dict[str, StrategyHistory],
    assignments: dict[str, StrategyAssignment],
    track: Track,
    detected_collisions: set[tuple[str, str]],
) -> None:
    for vehicle in vehicles:
        vehicle_id = vehicle.vehicle_id
        histories[vehicle_id].print_summary(vehicle_id, assignments[vehicle_id].name)
        final_position = world_to_track(vehicle.state, track)
        print(f"Final {vehicle_id} d: {final_position.d:+.3f} m")
    if detected_collisions:
        formatted_pairs = ", ".join(
            f"{first}/{second}" for first, second in sorted(detected_collisions)
        )
        print(f"Detected collision pairs: {formatted_pairs}")
    else:
        print("Detected collision pairs: none")


def run_simulation(
    realtime: bool = False,
    defense_enabled: bool = DEFENSE_ENABLED,
    probe_follow_demo: bool = False,
    replay: bool = False,
    interaction_demo: bool = False,
) -> None:
    """realtime：邊算邊畫。replay：先算完整場、不開視窗，再依實際時間平順播放（優先於 realtime）。"""
    if probe_follow_demo and interaction_demo:
        raise ValueError("choose either the probe-follow or the interaction-overtake demo")
    demo = probe_follow_demo or interaction_demo
    track = create_demo_track("rounded_rectangle") if demo else create_demo_track()
    if probe_follow_demo:
        vehicle_specs, assignments = PROBE_VEHICLE_SPECS, PROBE_STRATEGY_ASSIGNMENTS
    elif interaction_demo:
        vehicle_specs, assignments = INTERACTION_VEHICLE_SPECS, INTERACTION_STRATEGY_ASSIGNMENTS
    else:
        vehicle_specs, assignments = VEHICLE_SPECS, STRATEGY_ASSIGNMENTS
    model_config = MODEL_CONFIG
    vehicles = [
        _create_vehicle(vehicle_id, start_s, target_speed, model_config, track)
        for vehicle_id, start_s, target_speed in vehicle_specs
    ]
    validate_unique_vehicle_ids(vehicles)
    imported_track = not demo and TRACK_NAME not in BUILTIN_TRACKS
    gp_routes = _load_gp_routes(vehicles, assignments, imported_track)
    interaction_model = _load_interaction_model(assignments, imported_track)
    paper_model = _load_paper_model(assignments, imported_track)
    configs = _strategy_configs()
    # 參考路徑不夠涵蓋被指派策略的橫移時自動延長，例如規則式 overtake 的 6 m。
    path_config = configs.path_config_for(OFFSET_PATH_CONFIG, assignments.values())
    prediction_configs = {
        vehicle.vehicle_id: BicyclePredictionConfig(
            vehicle.model.config, vehicle.controller.config, path_config,
        )
        for vehicle in vehicles
    }
    oracle = _create_oracle(assignments, prediction_configs)
    # 策略名稱與建構方式集中在 strategy/assignment.py；新增策略不必修改這裡。
    manager = StrategyManager(
        [vehicle.vehicle_id for vehicle in vehicles],
        assignments,
        configs.overtake,
        configs.defend,
        defense_enabled=defense_enabled,
        strategy_factories=create_strategy_factories(configs, prediction_configs, gp_routes,
                                                     interaction_model, paper_model, oracle),
        prediction_configs=prediction_configs,  # defend 以 bicycle model 預測自車候選
        oracle=oracle,  # 每一步在各車更新前取得快照
    )
    live = realtime and not replay
    display_options = create_display_options(realtime or replay)
    if probe_follow_demo:
        display_options = replace(display_options, show_centerline=True,
                                  show_strategy_status=True, show_gp_predictions=False)
    if interaction_demo:
        display_options = replace(display_options, show_centerline=True,
                                  show_strategy_status=True, show_gp_predictions=True)
    if imported_track:
        display_options = replace(display_options, show_gp_predictions=False)
    # PNG 背景只屬於下載圖；--probe-follow 固定使用圓角矩形。
    background = (create_demo_background()
                  if imported_track and display_options.show_map_background else None)
    # --replay 算完才開視窗，計算期間不會出現「沒有回應」的視窗。
    visualizer = None if replay else SimulationVisualizer(track, display_options, background=background)
    replay_frames: list[ReplayFrame] = []
    # 候選路徑與 GP 預測都不顯示時，播放不必保存候選快照，以節省記憶體。
    keep_snapshots = display_options.show_candidate_paths or display_options.show_gp_predictions
    histories = {vehicle.vehicle_id: StrategyHistory() for vehicle in vehicles}
    maneuvers: dict[str, LateralManeuver] = {}
    temporary_tracks: dict[str, Track] = {}
    strategy_labels: dict[str, str] = {}
    candidate_snapshots: dict[str, CandidateSnapshot] = {}
    detected_collisions: set[tuple[str, str]] = set()
    current_collisions: set[tuple[str, str]] = set()

    step_count = int(SIMULATION_SECONDS / model_config.time_step)
    for step_index in range(step_count):
        time_seconds = step_index * model_config.time_step
        observations = _create_observations(vehicles, track, maneuvers)
        # 不必在這裡判斷哪台是進攻／防守車，統一交給策略管理器。
        decisions = manager.update(observations, track, time_seconds)
        maneuvers = {}
        strategy_labels = {}
        candidate_snapshots = {}
        for vehicle_id, decision in decisions.items():
            histories[vehicle_id].record(time_seconds, decision)
            if decision.maneuver is not None:
                maneuvers[vehicle_id] = decision.maneuver
            if decision.candidate_snapshot is not None:
                candidate_snapshots[vehicle_id] = decision.candidate_snapshot
            if manager.assignments[vehicle_id].name != "centerline":
                strategy_labels[vehicle_id] = decision.display_text

        temporary_tracks = {
            vehicle_id: generate_offset_track(
                track, observations[vehicle_id].track_position,
                maneuver, path_config,
            )
            for vehicle_id, maneuver in maneuvers.items()
        }
        for vehicle in vehicles:
            vehicle.step(
                temporary_tracks.get(vehicle.vehicle_id, track),
                speed_limit=decisions[vehicle.vehicle_id].speed_limit,
            )
        current_collisions = find_vehicle_collisions(vehicles)
        detected_collisions.update(current_collisions)
        if live or replay:
            # 即時、最後一幀與 --replay 共用同一份畫面資料。
            frame = record_frame(
                (step_index + 1) * model_config.time_step, vehicles, track, current_collisions,
                strategy_labels, temporary_tracks,
                candidate_snapshots if live or keep_snapshots else {},
            )
            if live:
                visualizer.update_vehicles(**frame_kwargs(frame, vehicles))
            else:
                replay_frames.append(frame)
                _print_replay_progress(step_index + 1, step_count)

    if not (realtime or replay):
        final_frame = record_frame(
            step_count * model_config.time_step, vehicles, track, current_collisions,
            strategy_labels, temporary_tracks, candidate_snapshots,
        )
        visualizer.update_vehicles(**frame_kwargs(final_frame, vehicles))
    _print_summary(vehicles, histories, manager.assignments, track, detected_collisions)
    if replay:
        visualizer = SimulationVisualizer(track, display_options, background=background)
        with precise_timer():
            play_frames(visualizer, replay_frames, vehicles, speed=PLAYBACK_SPEED)
    visualizer.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="animate the simulation as it runs",
    )
    parser.add_argument(
        "--probe-follow",
        action="store_true",
        help="run the rounded-rectangle probe-following and defense demo",
    )
    parser.add_argument(
        "--interaction-overtake",
        action="store_true",
        help="run the rounded-rectangle interaction-GP overtaking demo against a defender",
    )
    parser.add_argument(
        "--no-defense",
        action="store_true",
        help="replace every defend assignment with centerline following",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="compute the whole run first, then play it back smoothly at real-time speed",
    )
    parser.add_argument("--speed", type=float, help="playback speed for --replay (default: PLAYBACK_SPEED)")
    parser.add_argument("--track", help="track for this run only (default: TRACK_NAME)")
    parser.add_argument("--mirror", action="store_true", help="mirror the track for this run only (TRACK_MIRROR)")
    parser.add_argument("--seconds", type=float, help="simulated seconds for this run only (default: SIMULATION_SECONDS)")
    arguments = parser.parse_args()
    if arguments.probe_follow and arguments.interaction_overtake:
        parser.error("--probe-follow and --interaction-overtake cannot be combined")
    # 命令列只覆寫這次執行的設定，不修改檔案。
    for option in ("speed", "seconds"):
        value = getattr(arguments, option)
        if value is not None and (not math.isfinite(value) or value <= 0.0):
            parser.error(f"--{option} must be positive and finite")
    if arguments.speed is not None:
        PLAYBACK_SPEED = arguments.speed
    if arguments.seconds is not None:
        SIMULATION_SECONDS = arguments.seconds
    if arguments.track is not None:
        TRACK_NAME = arguments.track
    if arguments.mirror:
        TRACK_MIRROR = True
    run_simulation(
        realtime=arguments.realtime,
        defense_enabled=DEFENSE_ENABLED and not arguments.no_defense,
        probe_follow_demo=arguments.probe_follow,
        replay=arguments.replay,
        interaction_demo=arguments.interaction_overtake,
    )
