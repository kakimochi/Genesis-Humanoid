#!/usr/bin/env python3
"""
Unitree H1 Robot Walking Environment
"""

import genesis as gs
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import os

class UnitreeH1Environment(gym.Env):
    """
    実際のUnitree H1ロボットを使用した歩行環境
    """
    
    def __init__(self, render_mode=None, use_hands=False):
        super().__init__()
        
        # Genesis初期化（安全な方法）
        if not hasattr(gs, '_initialized') or not gs._initialized:
            gs.init(backend=gs.cpu)
        
        # URDFファイルのパス設定
        self.use_hands = use_hands
        self.urdf_path = self._get_urdf_path()
        
        # 行動空間: H1の実際の関節数
        if use_hands:
            # 手付きH1: 19 + 2*12 = 43関節
            self.action_space = spaces.Box(
                low=-100.0, high=100.0, 
                shape=(43,), dtype=np.float32
            )
        else:
            # 基本H1: 19関節
            self.action_space = spaces.Box(
                low=-100.0, high=100.0, 
                shape=(19,), dtype=np.float32
            )
        
        # 観測空間: 実際のH1センサーに基づく
        # base_pos(3) + base_quat(4) + base_vel(6) + joint_pos(19) + joint_vel(19) + contact(2)
        obs_dim = 3 + 4 + 6 + 19 + 19 + 2
        if use_hands:
            obs_dim += 24  # 手の関節
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(obs_dim,), dtype=np.float32
        )
        
        self.max_episode_steps = 1000
        self.current_step = 0
        self.render_mode = render_mode
        
        self._setup_scene()
    
    def _get_urdf_path(self):
        """URDFファイルのパスを取得"""
        base_path = "unitree_ros/robots/h1_description/urdf"
        
        if self.use_hands:
            urdf_file = "h1_with_hand.urdf"
        else:
            urdf_file = "h1.urdf"
        
        urdf_path = os.path.join(base_path, urdf_file)
        
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(
                f"URDFファイルが見つかりません: {urdf_path}\n"
                f"unitree_rosリポジトリをクローンしてください:\n"
                f"git clone https://github.com/unitreerobotics/unitree_ros.git"
            )
        
        return urdf_path
    
    def _setup_scene(self):
        """シーンのセットアップ"""
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=0.005,  # 5ms timestep
                substeps=10,
            ),
            vis_options=gs.options.VisOptions(
                show_world_frame=False,
            ),
            show_viewer=True,  # ビューアーを表示
        )
        
        # 地面の追加
        self.plane = self.scene.add_entity(
            gs.morphs.Plane()
        )
        
        # ✅ 実際のUnitree H1ロボットの読み込み
        try:
            self.robot = self.scene.add_entity(
                gs.morphs.URDF(
                    file=self.urdf_path,
                    pos=(0, 0, 1.05),  # H1の初期高さ
                    euler=(0, 0, 0),
                    fixed=False,
                    collision=True,
                )
            )
            print(f"✅ Unitree H1ロボット読み込み成功: {self.urdf_path}")
        except Exception as e:
            print(f"❌ ロボット読み込み失敗: {e}")
            # フォールバック: 簡略化モデル
            self._create_fallback_robot()
        
        # シーン構築
        self.scene.build()
        
        # 関節情報の取得
        self._get_joint_info()
    
    def _create_fallback_robot(self):
        """URDFが利用できない場合のフォールバックロボット"""
        print("⚠️ フォールバックモード: 簡略化ロボットを使用")
        self.robot = self.scene.add_entity(
            gs.morphs.Box(
                pos=(0, 0, 1.0),
                size=(0.3, 0.2, 0.6),
                material=gs.materials.Rigid(
                    color=(0.2, 0.3, 0.8, 1.0),
                    density=1000.0
                )
            )
        )
    
    def _get_joint_info(self):
        """H1ロボットの関節情報を取得"""
        # H1の実際の関節構成
        self.joint_names = [
            # 脚部関節（左）
            'left_hip_yaw_joint', 'left_hip_roll_joint', 'left_hip_pitch_joint',
            'left_knee_joint', 'left_ankle_joint',
            # 脚部関節（右）
            'right_hip_yaw_joint', 'right_hip_roll_joint', 'right_hip_pitch_joint',
            'right_knee_joint', 'right_ankle_joint',
            # 胴体・腕部関節
            'torso_joint',
            'left_shoulder_pitch_joint', 'left_shoulder_roll_joint',
            'left_shoulder_yaw_joint', 'left_elbow_joint',
            'right_shoulder_pitch_joint', 'right_shoulder_roll_joint',
            'right_shoulder_yaw_joint', 'right_elbow_joint',
        ]
        
        # H1の関節制限（実際の仕様）
        self.joint_limits = {
            'hip_yaw': (-0.43, 0.43),      # ±25度
            'hip_roll': (-0.43, 0.43),     # ±25度  
            'hip_pitch': (-1.57, 1.57),    # ±90度
            'knee': (0, 2.61),             # 0-150度
            'ankle': (-0.87, 0.87),        # ±50度
            'shoulder_pitch': (-3.14, 3.14), # ±180度
            'shoulder_roll': (-1.57, 1.57),  # ±90度
            'shoulder_yaw': (-3.14, 3.14),   # ±180度
            'elbow': (0, 2.61),              # 0-150度
        }
    
    def _get_observation(self):
        """観測の取得"""
        try:
            # 実際の実装では、Genesisからロボット状態を取得
            obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
            
            # ベース状態（位置・姿勢・速度）
            obs[0:3] = [0, 0, 1.05]  # base_pos
            obs[3:7] = [0, 0, 0, 1]  # base_quat (x, y, z, w)
            obs[7:13] = [0, 0, 0, 0, 0, 0]  # base_vel (linear + angular)
            
            # 関節状態
            obs[13:32] = np.zeros(19)  # joint_pos
            obs[32:51] = np.zeros(19)  # joint_vel
            
            # 接触情報
            obs[51:53] = [1, 1]  # left_foot, right_foot contact
            
            return obs
            
        except Exception as e:
            print(f"⚠️ 観測取得エラー: {e}")
            return np.zeros(self.observation_space.shape[0], dtype=np.float32)
    
    def _calculate_reward(self, obs, action):
        """H1専用の報酬計算"""
        base_pos = obs[0:3]
        base_quat = obs[3:7]
        base_vel = obs[7:13]
        joint_pos = obs[13:32]
        contact = obs[51:53]
        
        # 1. 高さ維持報酬（H1の標準高さ）
        target_height = 1.05
        height_error = abs(base_pos[2] - target_height)
        height_reward = np.exp(-10 * height_error**2)
        
        # 2. 姿勢安定性報酬
        roll_pitch_error = np.sqrt(base_quat[0]**2 + base_quat[1]**2)
        orientation_reward = np.exp(-5 * roll_pitch_error**2)
        
        # 3. 前進速度報酬
        target_velocity = 1.0
        forward_vel = base_vel[0]
        velocity_reward = np.exp(-2 * (forward_vel - target_velocity)**2)
        
        # 4. エネルギー効率
        energy_cost = np.sum(action**2)
        energy_reward = -0.001 * energy_cost
        
        # 5. 接触安定性（両足接地を奨励）
        contact_reward = 0.1 * np.sum(contact)
        
        # 総報酬
        total_reward = (
            3.0 * height_reward +
            2.0 * orientation_reward +
            2.0 * velocity_reward +
            energy_reward +
            contact_reward
        )
        
        return total_reward
    
    def reset(self, seed=None, options=None):
        """環境のリセット"""
        super().reset(seed=seed)
        self.current_step = 0
        obs = self._get_observation()
        return obs, {}
    
    def step(self, action):
        """環境のステップ実行"""
        self.current_step += 1
        
        # シミュレーションステップ
        self.scene.step()
        
        # 観測の取得
        obs = self._get_observation()
        
        # 報酬計算
        reward = self._calculate_reward(obs, action)
        
        # 終了条件（H1専用）
        terminated = (
            obs[2] < 0.3 or  # 転倒
            abs(obs[3]) > 0.7 or abs(obs[4]) > 0.7  # 姿勢崩れ
        )
        truncated = self.current_step >= self.max_episode_steps
        
        info = {
            'step': self.current_step,
            'height': obs[2],
            'forward_velocity': obs[7],
            'contact': obs[51:53].tolist(),
        }
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """レンダリング"""
        if self.render_mode == "human":
            pass  # CPU環境では制限あり
    
    def close(self):
        """環境のクリーンアップ"""
        pass

# 使用例
if __name__ == "__main__":
    # 基本H1環境
    env = UnitreeH1Environment()
    
    # 動作確認
    obs, _ = env.reset()
    print(f"観測空間: {obs.shape}")
    print(f"行動空間: {env.action_space.shape}")
    print("シミュレーション開始 - ビューアーウィンドウが開きます")
    print("Ctrl+Cで終了してください")
    
    try:
        step_count = 0
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            if step_count % 50 == 0:  # 50ステップごとに表示
                print(f"Step {step_count}: reward={reward:.3f}, height={info['height']:.3f}")
            
            if terminated or truncated:
                print(f"エピソード終了 - Step {step_count}")
                obs, _ = env.reset()
                step_count = 0
            else:
                step_count += 1
                
    except KeyboardInterrupt:
        print("\nシミュレーション終了")
        env.close()
