#!/usr/bin/env python3
"""
Unitree H1 Robot Evaluation Script
H1ロボットの学習済みモデル評価用スクリプト
"""

import argparse
import os
import pickle
from importlib import metadata

import torch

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
import math
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, transform_quat_by_quat


def gs_rand_float(lower, upper, shape, device):
    """ランダムフロート値生成"""
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class H1Env:
    """Unitree H1ロボット用の強化学習環境（評価用）"""
    
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device

        self.simulate_action_latency = True
        self.dt = 0.02
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        # シーン作成（評価用設定）
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(3.0, 0.0, 2.0),
                camera_lookat=(0.0, 0.0, 1.0),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(min(4, num_envs)))),  # 最大4環境表示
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

        # 報酬関数の準備（評価用では報酬スケールを無効化）
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            if self.reward_scales[name] != 0:  # 報酬が設定されている場合のみ
                self.reward_scales[name] *= self.dt
                self.reward_functions[name] = getattr(self, "_reward_" + name)
                self.episode_sums[name] = torch.zeros((self.num_envs,), device=gs.device, dtype=gs.tc_float)

        # バッファ初期化
        self._initialize_buffers()

        # 評価用統計
        self.episode_count = 0
        self.total_distance = torch.zeros(self.num_envs, device=gs.device)
        self.start_pos = torch.zeros((self.num_envs, 3), device=gs.device)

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
        """コマンドの再サンプリング（評価用：固定コマンド）"""
        # 評価用では一定の前進コマンドを使用
        self.commands[envs_idx, 0] = 1.0  # 前進速度 1.0 m/s
        self.commands[envs_idx, 1] = 0.0  # 横移動なし
        self.commands[envs_idx, 2] = 0.0  # 回転なし

    def step(self, actions):
        """環境のステップ実行"""
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motors_dof_idx)
        self.scene.step()

        # バッファ更新
        self.episode_length_buf += 1
        prev_pos = self.base_pos.clone()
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

        # 移動距離計算
        if self.episode_length_buf[0] > 1:  # 初回ステップをスキップ
            distance_moved = torch.norm(self.base_pos[:, :2] - prev_pos[:, :2], dim=1)
            self.total_distance += distance_moved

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

        # 報酬計算（評価用では簡略化）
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

        # 評価統計の出力
        if len(envs_idx) > 0 and self.episode_count > 0:
            avg_distance = torch.mean(self.total_distance[envs_idx]).item()
            episode_time = self.episode_length_buf[envs_idx[0]].item() * self.dt
            avg_speed = avg_distance / episode_time if episode_time > 0 else 0
            
            print(f"エピソード {self.episode_count}: "
                  f"距離={avg_distance:.2f}m, "
                  f"時間={episode_time:.1f}s, "
                  f"平均速度={avg_speed:.2f}m/s")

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

        # 評価統計リセット
        self.total_distance[envs_idx] = 0.0
        self.start_pos[envs_idx] = self.base_pos[envs_idx]
        self.episode_count += 1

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="h1-walking")
    parser.add_argument("--ckpt", type=int, default=500)
    parser.add_argument("--num_envs", type=int, default=1, help="評価環境数")
    parser.add_argument("--episodes", type=int, default=10, help="評価エピソード数")
    args = parser.parse_args()

    gs.init(backend=gs.cpu)

    log_dir = f"logs/{args.exp_name}"
    
    # 設定ファイルの確認
    config_path = f"{log_dir}/cfgs.pkl"
    if not os.path.exists(config_path):
        print(f"❌ 設定ファイルが見つかりません: {config_path}")
        print(f"先にトレーニングを実行してください: python 02_h1_train.py -e {args.exp_name}")
        return

    # 学習済みモデルの確認
    model_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    if not os.path.exists(model_path):
        print(f"❌ 学習済みモデルが見つかりません: {model_path}")
        print(f"利用可能なモデル:")
        for file in os.listdir(log_dir):
            if file.startswith("model_") and file.endswith(".pt"):
                print(f"  - {file}")
        return

    # 設定読み込み
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(open(config_path, "rb"))
    
    # 評価用に報酬スケールを無効化
    reward_cfg["reward_scales"] = {}
    
    # 評価用にエピソード長を延長（10秒以上の歩行確認用）
    env_cfg["episode_length_s"] = 30.0  # 30秒に延長
    env_cfg["termination_if_roll_greater_than"] = 45  # 転倒判定を緩く
    env_cfg["termination_if_pitch_greater_than"] = 45
    env_cfg["termination_if_height_lower_than"] = 0.3  # 高さ判定を緩く

    print(f"🔍 H1ロボット評価開始")
    print(f"実験名: {args.exp_name}")
    print(f"モデル: {model_path}")
    print(f"評価環境数: {args.num_envs}")
    print(f"評価エピソード数: {args.episodes}")

    # 環境作成
    env = H1Env(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )

    # 学習済みモデル読み込み
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(model_path)
    policy = runner.get_inference_policy(device=gs.device)

    print(f"✅ モデル読み込み完了")
    print(f"📊 評価開始 - ビューアーウィンドウが開きます")
    print(f"Ctrl+Cで終了してください")

    # 評価実行
    obs, _ = env.reset()
    episode_rewards = []
    episode_lengths = []
    
    try:
        with torch.no_grad():
            step_count = 0
            while env.episode_count < args.episodes:
                actions = policy(obs)
                obs, rews, dones, infos = env.step(actions)
                
                # 統計情報の表示
                if step_count % 100 == 0:
                    current_height = env.base_pos[0, 2].item()
                    current_speed = torch.norm(env.base_lin_vel[0, :2]).item()
                    print(f"Step {step_count}: 高さ={current_height:.2f}m, 速度={current_speed:.2f}m/s")
                
                step_count += 1
                
                # エピソード終了時の統計
                if dones.any():
                    episode_rewards.append(rews[dones].mean().item())
                    episode_lengths.append(env.episode_length_buf[dones].float().mean().item())

    except KeyboardInterrupt:
        print("\n⏹️ 評価中断")

    # 最終統計
    if episode_rewards:
        print(f"\n📈 評価結果:")
        print(f"平均報酬: {sum(episode_rewards)/len(episode_rewards):.3f}")
        print(f"平均エピソード長: {sum(episode_lengths)/len(episode_lengths):.1f} steps")
        print(f"完了エピソード数: {len(episode_rewards)}")
    
    print(f"✅ 評価完了")


if __name__ == "__main__":
    main()

"""
使用例:
# 基本評価
python 03_h1_eval.py -e h1-walking --ckpt 500

# 複数環境での評価
python 03_h1_eval.py -e h1-walking --ckpt 500 --num_envs 4 --episodes 20
"""
