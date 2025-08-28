#!/usr/bin/env python3
"""
Unitree H1 Robot Training Script
H1ロボットの歩行学習用トレーニングスクリプト
"""

import argparse
import os
import pickle
import shutil
from importlib import metadata

try:
    try:
        if metadata.version("rsl-rl"):
            raise ImportError
    except metadata.PackageNotFoundError:
        if metadata.version("rsl-rl-lib") != "2.2.4":
            raise ImportError
except (metadata.PackageNotFoundError, ImportError) as e:
    raise ImportError("Please uninstall 'rsl_rl' and install 'rsl-rl-lib==2.2.4'.") from e
from rsl_rl.runners import OnPolicyRunner

import genesis as gs
import torch
import math
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, transform_quat_by_quat


def gs_rand_float(lower, upper, shape, device):
    """ランダムフロート値生成"""
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class H1Env:
    """Unitree H1ロボット用の強化学習環境"""
    
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=True):
        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device

        self.simulate_action_latency = True  # 実機では1ステップの遅延がある
        self.dt = 0.02  # 実機の制御周波数は50Hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        # シーン作成
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(3.0, 0.0, 2.0),
                camera_lookat=(0.0, 0.0, 1.0),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1))),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )

        # 地面追加
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

        # H1ロボット追加
        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=gs.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=gs.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        
        # H1のURDFファイルパス
        h1_urdf_path = "unitree_ros/robots/h1_description/urdf/h1.urdf"
        if not os.path.exists(h1_urdf_path):
            print(f"⚠️ H1 URDFファイルが見つかりません: {h1_urdf_path}")
            print("フォールバック: 簡略化モデルを使用")
            # 簡略化ロボットモデル
            self.robot = self.scene.add_entity(
                morph=gs.morphs.Box(
                    pos=self.base_init_pos.cpu().numpy(),
                    size=(0.3, 0.2, 1.0)
                ),
                material=gs.materials.Rigid()
            )
        else:
            self.robot = self.scene.add_entity(
                gs.morphs.URDF(
                    file=h1_urdf_path,
                    pos=self.base_init_pos.cpu().numpy(),
                    quat=self.base_init_quat.cpu().numpy(),
                ),
            )

        # シーン構築
        self.scene.build(n_envs=num_envs)

        # 関節インデックス
        self.motors_dof_idx = [self.robot.get_joint(name).dof_start for name in self.env_cfg["joint_names"]]

        # PD制御パラメータ
        self.robot.set_dofs_kp([self.env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)

        # 報酬関数の準備
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)

        # バッファ初期化
        self._initialize_buffers()

    def _initialize_buffers(self):
        """バッファの初期化"""
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=gs.device, dtype=gs.tc_float).repeat(
            self.num_envs, 1
        )
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=gs.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_int)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=gs.device, dtype=gs.tc_float)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=gs.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=gs.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=gs.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["joint_names"]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        self.extras = dict()
        self.extras["observations"] = dict()

    def _resample_commands(self, envs_idx):
        """コマンドの再サンプリング"""
        self.commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["lin_vel_x_range"], (len(envs_idx),), gs.device)
        self.commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["lin_vel_y_range"], (len(envs_idx),), gs.device)
        self.commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["ang_vel_range"], (len(envs_idx),), gs.device)

    def step(self, actions):
        """環境のステップ実行"""
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)
        self.scene.step()

        # バッファ更新
        self.episode_length_buf += 1
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat),
            rpy=True,
            degrees=True,
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motors_dof_idx)

        # コマンド再サンプリング
        envs_idx = (
            (self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)
            .nonzero(as_tuple=False)
            .reshape((-1,))
        )
        self._resample_commands(envs_idx)

        # 終了条件とリセット
        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        self.reset_buf |= self.base_pos[:, 2] < self.env_cfg["termination_if_height_lower_than"]

        time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).reshape((-1,))
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=gs.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).reshape((-1,)))

        # 報酬計算
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # 観測計算
        self.obs_buf = torch.cat(
            [
                self.base_ang_vel * self.obs_scales["ang_vel"],  # 3
                self.projected_gravity,  # 3
                self.commands * self.commands_scale,  # 3
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 19
                self.dof_vel * self.obs_scales["dof_vel"],  # 19
                self.actions,  # 19
            ],
            axis=-1,
        )

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]

        self.extras["observations"]["critic"] = self.obs_buf

        return self.obs_buf, self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        self.extras["observations"]["critic"] = self.obs_buf
        return self.obs_buf, self.extras

    def get_privileged_observations(self):
        return None

    def reset_idx(self, envs_idx):
        """指定された環境のリセット"""
        if len(envs_idx) == 0:
            return

        # 関節リセット
        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motors_dof_idx,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

        # ベースリセット
        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.robot.zero_all_dofs_velocity(envs_idx)

        # バッファリセット
        self.last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        # エピソード統計
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._resample_commands(envs_idx)

    def reset(self):
        """全環境のリセット"""
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=gs.device))
        return self.obs_buf, None

    # ------------ 報酬関数 ----------------
    def _reward_tracking_lin_vel(self):
        """線形速度追跡報酬"""
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        """角速度追跡報酬"""
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        """Z軸線形速度ペナルティ"""
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_action_rate(self):
        """行動変化ペナルティ"""
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        """デフォルト姿勢維持報酬"""
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_height(self):
        """ベース高さ維持報酬"""
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])

    def _reward_orientation(self):
        """姿勢安定性報酬"""
        return torch.sum(torch.square(self.base_euler[:, :2]), dim=1)

    def _reward_feet_contact_forces(self):
        """足接触力報酬 - 適切な接地を促進"""
        # 足首関節のインデックスを取得
        left_ankle_idx = 4   # left_ankle_joint
        right_ankle_idx = 9  # right_ankle_joint
        
        # 接触力の代替として足首の垂直位置を使用
        left_foot_height = self.base_pos[:, 2] - 0.1  # 簡易的な足の高さ
        right_foot_height = self.base_pos[:, 2] - 0.1
        
        # 両足が地面に近い時に報酬
        contact_reward = torch.exp(-torch.abs(left_foot_height)) + torch.exp(-torch.abs(right_foot_height))
        return contact_reward

    def _reward_foot_clearance(self):
        """足上げ報酬 - 歩行時の足の動きを促進"""
        # 足首関節の速度を使用して足の動きを評価
        left_ankle_vel = self.dof_vel[:, 4]   # left_ankle_joint velocity
        right_ankle_vel = self.dof_vel[:, 9]  # right_ankle_joint velocity
        
        # 足の動きがある時に報酬（歩行パターンを促進）
        foot_movement = torch.abs(left_ankle_vel) + torch.abs(right_ankle_vel)
        return torch.clamp(foot_movement, 0, 1.0)  # 0-1の範囲にクランプ

    def _reward_torques(self):
        """トルクペナルティ - エネルギー効率を促進"""
        # アクションの大きさをトルクの代替として使用
        return torch.sum(torch.square(self.actions), dim=1)

    def _reward_survival(self):
        """生存報酬 - エピソードが継続することに対する報酬"""
        # 毎ステップ生存していることに対して一定の報酬を与える
        return torch.ones(self.num_envs, device=gs.device, dtype=gs.tc_float)

    def _reward_forward_progress(self):
        """前進距離報酬 - 実際の前進移動を促進"""
        # X軸方向の位置変化を測定（前進距離）
        forward_distance = self.base_pos[:, 0]  # 初期位置からのX軸距離
        return torch.clamp(forward_distance, 0, 10.0)  # 0-10mの範囲で報酬

    def _reward_step_frequency(self):
        """ステップ頻度報酬 - 歩行リズムを促進"""
        # 膝関節の動きを使用してステップ頻度を評価
        left_knee_vel = torch.abs(self.dof_vel[:, 3])   # left_knee_joint velocity
        right_knee_vel = torch.abs(self.dof_vel[:, 8])  # right_knee_joint velocity
        
        # 膝の動きがある時に報酬（歩行リズムを促進）
        step_activity = left_knee_vel + right_knee_vel
        return torch.clamp(step_activity, 0, 2.0)  # 0-2の範囲にクランプ

    def _reward_alternating_contact(self):
        """交互接地報酬 - 左右の足の交互動作を促進"""
        # 左右の足首関節の位置差を使用して交互動作を評価
        left_ankle_pos = self.dof_pos[:, 4]   # left_ankle_joint position
        right_ankle_pos = self.dof_pos[:, 9]  # right_ankle_joint position
        
        # 左右の足の位置差が大きい時に報酬（交互動作を促進）
        alternating_motion = torch.abs(left_ankle_pos - right_ankle_pos)
        return torch.clamp(alternating_motion, 0, 1.0)  # 0-1の範囲にクランプ


def get_train_cfg(exp_name, max_iterations):
    """トレーニング設定"""
    train_cfg_dict = {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "elu",
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "init_noise_std": 1.0,
            "class_name": "ActorCritic",
        },
        "runner": {
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
        },
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": 24,
        "save_interval": 100,
        "empirical_normalization": None,
        "seed": 1,
    }
    return train_cfg_dict


def get_cfgs():
    """H1用の設定を取得"""
    env_cfg = {
        "num_actions": 19,  # H1の関節数
        # H1の関節名
        "joint_names": [
            "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint",
            "left_knee_joint", "left_ankle_joint",
            "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint", 
            "right_knee_joint", "right_ankle_joint",
            "torso_joint",
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
            "left_shoulder_yaw_joint", "left_elbow_joint",
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint", "right_elbow_joint",
        ],
        # H1のデフォルト関節角度
        "default_joint_angles": {
            "left_hip_yaw_joint": 0.0,
            "left_hip_roll_joint": 0.0,
            "left_hip_pitch_joint": -0.4,
            "left_knee_joint": 0.8,
            "left_ankle_joint": -0.4,
            "right_hip_yaw_joint": 0.0,
            "right_hip_roll_joint": 0.0,
            "right_hip_pitch_joint": -0.4,
            "right_knee_joint": 0.8,
            "right_ankle_joint": -0.4,
            "torso_joint": 0.0,
            "left_shoulder_pitch_joint": 0.0,
            "left_shoulder_roll_joint": 0.0,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.0,
            "right_shoulder_pitch_joint": 0.0,
            "right_shoulder_roll_joint": 0.0,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.0,
        },
        # PD制御
        "kp": 30.0,
        "kd": 1.0,
        # 終了条件
        "termination_if_roll_greater_than": 15,  # 度
        "termination_if_pitch_greater_than": 15,
        "termination_if_height_lower_than": 0.5,  # H1の最低高さ
        # ベース初期設定
        "base_init_pos": [0.0, 0.0, 1.05],  # H1の標準高さ
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }
    
    obs_cfg = {
        "num_obs": 66,  # 3+3+3+19+19+19 = 66
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }
    
    reward_cfg = {
        "tracking_sigma": 0.3,  # 0.5 → 0.3 追跡精度を向上（実際の歩行を促進）
        "base_height_target": 1.05,  # H1の目標高さ
        "reward_scales": {
            # 実際の歩行促進報酬（大幅強化）
            "tracking_lin_vel": 20.0,       # 10.0 → 20.0 前進報酬を最優先に
            "forward_progress": 15.0,       # 前進距離報酬（新規追加）
            "tracking_ang_vel": 1.0,        # 2.0 → 1.0 回転報酬を抑制（直進重視）
            
            # 歩行パターン報酬（歩行特化）
            "step_frequency": 5.0,          # ステップ頻度報酬（新規追加）
            "foot_clearance": 3.0,          # 2.0 → 3.0 足上げ報酬を強化
            "alternating_contact": 4.0,     # 交互接地報酬（新規追加）
            
            # 安定性報酬（最小限）
            "base_height": -1.0,            # -2.0 → -1.0 高さペナルティをさらに緩和
            "orientation": -0.5,            # -1.0 → -0.5 姿勢ペナルティを最小化
            
            # 生存報酬（調整）
            "survival": 0.5,                # 1.0 → 0.5 生存報酬を抑制（歩行重視）
            
            # エネルギー効率（最小限）
            "action_rate": -0.0005,         # -0.001 → -0.0005 さらに緩和
            "torques": -0.00001,            # -0.00005 → -0.00001 さらに緩和
            
            # その他（最小限）
            "lin_vel_z": -0.1,              # -0.5 → -0.1 Z軸速度ペナルティを最小化
            "similar_to_default": -0.001,   # -0.01 → -0.001 デフォルト姿勢ペナルティを最小化
        },
    }
    
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [0.5, 1.5],  # H1の歩行速度範囲
        "lin_vel_y_range": [-0.3, 0.3],
        "ang_vel_range": [-0.5, 0.5],
    }

    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="h1-walking")
    parser.add_argument("-B", "--num_envs", type=int, default=2048)
    parser.add_argument("--max_iterations", type=int, default=500)
    args = parser.parse_args()

    gs.init(backend=gs.cuda, logging_level="warning")

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name, args.max_iterations)

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    pickle.dump(
        [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg],
        open(f"{log_dir}/cfgs.pkl", "wb"),
    )

    print(f"🚀 H1ロボット学習開始")
    print(f"実験名: {args.exp_name}")
    print(f"環境数: {args.num_envs}")
    print(f"最大イテレーション: {args.max_iterations}")

    env = H1Env(
        num_envs=args.num_envs, 
        env_cfg=env_cfg, 
        obs_cfg=obs_cfg, 
        reward_cfg=reward_cfg, 
        command_cfg=command_cfg
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    
    print(f"✅ 学習完了: {log_dir}")


if __name__ == "__main__":
    main()

"""
使用例:
# 基本トレーニング
python 02_h1_train.py

# カスタム設定
python 02_h1_train.py -e h1-custom --num_envs 4096 --max_iterations 1000
"""
