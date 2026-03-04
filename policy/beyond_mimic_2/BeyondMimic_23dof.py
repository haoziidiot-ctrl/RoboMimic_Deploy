from common.path_config import PROJECT_ROOT

from FSM.FSMState import FSMStateName, FSMState
from common.ctrlcomp import StateAndCmd, PolicyOutput
import numpy as np
import yaml
from common.utils import FSMCommand, progress_bar
import onnx
import onnxruntime
import os
import time


class BeyondMimic(FSMState):
    def __init__(self, state_cmd:StateAndCmd, policy_output:PolicyOutput):
        super().__init__()
        self.state_cmd = state_cmd
        self.policy_output = policy_output
        self.name = FSMStateName.SKILL_BEYOND_MIMIC2
        self.name_str = "beyond_mimic2"
        self.motion_phase = 0
        self.counter_step = 0
        self.ref_motion_phase = 0
        self.init_align_count = 0
        
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, "config", "BeyondMimic_23dof.yaml")
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)
            self.onnx_path = os.path.join(current_dir, "model", config["onnx_path"])
            self.kps_lab = np.array(config["kp_lab"], dtype=np.float32)
            self.kds_lab = np.array(config["kd_lab"], dtype=np.float32)
            self.default_angles_lab =  np.array(config["default_angles_lab"], dtype=np.float32)
            self.mj2lab =  np.array(config["mj2lab"], dtype=np.int32)
            # lab-order joints -> 29-DoF MuJoCo index mapping (g1_29dof_rev_1_0.xml)
            self.lab_to_mj_29 = np.array(config.get("lab_to_mj_29", []), dtype=np.int32)
            if self.lab_to_mj_29.size == 0:
                self.lab_to_mj_29 = np.array(
                    [0, 6, 12, 1, 7, 15, 22, 2, 8, 16, 23, 3, 9, 17, 24, 4, 10, 18, 25, 5, 11, 19, 26],
                    dtype=np.int32,
                )
            self.tau_limit =  np.array(config["tau_limit"], dtype=np.float32)
            self.num_actions = config["num_actions"]
            self.num_obs = config["num_obs"]
            self.action_scale_lab = np.array(config["action_scale_lab"], dtype=np.float32)
            self.motion_length = config["motion_length"]
            self.segment_start = int(config.get("segment_start", 0))
            self.segment_end = int(config.get("segment_end", self.motion_length))
            if not (0 <= self.segment_start < self.segment_end <= self.motion_length):
                raise ValueError(
                    f"Invalid segment range: start={self.segment_start}, "
                    f"end={self.segment_end}, motion_length={self.motion_length}"
                )
            self.segment_length = self.segment_end - self.segment_start
            self.qj_obs = np.zeros(self.num_actions, dtype=np.float32)
            self.dqj_obs = np.zeros(self.num_actions, dtype=np.float32)
            self.obs = np.zeros(self.num_obs, dtype=np.float32)
            self.action = np.zeros(self.num_actions)
            
            self.ref_joint_pos = np.zeros(self.num_actions, dtype=np.float32)
            self.ref_joint_vel = np.zeros(self.num_actions, dtype=np.float32)
            self.ref_body_pos_w = np.zeros((1, 14, 3), dtype=np.float32)
            self.ref_body_quat_w = np.zeros((1, 14, 4), dtype=np.float32)
            self.ref_body_lin_vel_w = np.zeros((1, 14, 3), dtype=np.float32)
            self.ref_body_ang_vel_w = np.zeros((1, 14, 3), dtype=np.float32)
            # load policy
            self.onnx_model = onnx.load(self.onnx_path)
            # Prefer CUDA on Jetson; fall back to CPU if unavailable.
            available_providers = onnxruntime.get_available_providers()
            if "CUDAExecutionProvider" in available_providers:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            sess_opts = onnxruntime.SessionOptions()
            sess_opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            self.ort_session = onnxruntime.InferenceSession(
                self.onnx_path, sess_options=sess_opts, providers=providers
            )
            input = self.ort_session.get_inputs()
            self.input_name = []
            for i, inpt in enumerate(input):
                self.input_name.append(inpt.name)
            self.output_names = [out.name for out in self.ort_session.get_outputs()]
            self._obs_batch = self.obs.reshape(1, -1)
            self._time_step = np.zeros((1, 1), dtype=np.float32)
            self._input_feed = {
                self.input_name[0]: self._obs_batch,
                self.input_name[1]: self._time_step,
            }

            print("BeyondMimic-like policy initializing ...")
    
    def enter(self):
        self.ref_motion_phase = 0.
        self.motion_time = 0
        self.counter_step = 0
        self.init_align_count = 0
        self.motion_start_time = time.perf_counter()

        self.obs.fill(0.0)
        self._time_step[0, 0] = float(self.segment_start)
        outputs_result = self.ort_session.run(None, self._input_feed)
        self._apply_outputs(outputs_result)

        self.qj_obs = np.zeros(self.num_actions, dtype=np.float32)
        self.dqj_obs = np.zeros(self.num_actions, dtype=np.float32)
        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self._obs_batch = self.obs.reshape(1, -1)
        self._input_feed[self.input_name[0]] = self._obs_batch

        # self.action = np.zeros(self.num_actions)

        pass
        
    def quat_mul(self, q1, q2):
        w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
        w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
        # perform multiplication
        ww = (z1 + x1) * (x2 + y2)
        yy = (w1 - y1) * (w2 + z2)
        zz = (w1 + y1) * (w2 - z2)
        xx = ww + yy + zz
        qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))
        w = qq - ww + (z1 - y1) * (y2 - z2)
        x = qq - xx + (x1 + w1) * (x2 + w2)
        y = qq - yy + (w1 - x1) * (y2 + z2)
        z = qq - zz + (z1 + y1) * (w2 - x2)
        return np.array([w, x, y, z])
        
    def matrix_from_quat(self, q):
        w, x, y, z = q
        return np.array([
            [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)]
        ])

    def yaw_quat(self, q):
        w, x, y, z = q
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
        return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    
    def euler_single_axis_to_quat(self, angle, axis, degrees=False):
        """
        将单个欧拉角转换为四元数
        
        参数:
            angle: 旋转角度
            axis: 旋转轴，可以是 'x', 'y', 'z' 或者单位向量 [x, y, z]
            degrees: 如果为True，输入角度为度数；如果为False，输入角度为弧度
        
        返回:
            四元数 (w, x, y, z)
        """
        # 转换角度为弧度
        if degrees:
            angle = np.radians(angle)
        
        # 计算半角
        half_angle = angle * 0.5
        cos_half = np.cos(half_angle)
        sin_half = np.sin(half_angle)
        
        # 根据旋转轴确定四元数分量
        if isinstance(axis, str):
            if axis.lower() == 'x':
                return np.array([cos_half, sin_half, 0.0, 0.0])
            elif axis.lower() == 'y':
                return np.array([cos_half, 0.0, sin_half, 0.0])
            elif axis.lower() == 'z':
                return np.array([cos_half, 0.0, 0.0, sin_half])
            else:
                raise ValueError("axis must be 'x', 'y', 'z' or a 3D unit vector")
        else:
            # 假设axis是一个3D向量 [x, y, z]
            axis = np.array(axis, dtype=np.float32)
            # 归一化轴向量
            axis_norm = np.linalg.norm(axis)
            if axis_norm == 0:
                raise ValueError("axis vector cannot be zero")
            axis = axis / axis_norm
            
            # 计算四元数分量
            w = cos_half
            x = sin_half * axis[0]
            y = sin_half * axis[1]
            z = sin_half * axis[2]
            
            return np.array([w, x, y, z])

    def run(self):
        robot_quat = self.state_cmd.base_quat

        if self.state_cmd.num_joints == 29:
            qj_lab = self.state_cmd.q[self.lab_to_mj_29]
            dqj_lab = self.state_cmd.dq[self.lab_to_mj_29]
        else:
            qj_lab = self.state_cmd.q[self.mj2lab]
            dqj_lab = self.state_cmd.dq[self.mj2lab]

        qj = (qj_lab - self.default_angles_lab)

        # 23dof model has only waist_yaw; roll/pitch are not present.
        base_troso_yaw = qj[2]
        base_troso_roll = 0.0
        base_troso_pitch = 0.0
        
        # beyond mimic使用torso姿态作为姿态输入，需要根据腰部位置将pelvis数据转到torso
        quat_yaw = self.euler_single_axis_to_quat(base_troso_yaw, 'z', degrees=False)
        quat_roll = self.euler_single_axis_to_quat(base_troso_roll, 'x', degrees=False)
        quat_pitch = self.euler_single_axis_to_quat(base_troso_pitch, 'y', degrees=False)
        temp1 = self.quat_mul(quat_roll, quat_pitch)
        temp2 = self.quat_mul(quat_yaw, temp1)
        robot_quat = self.quat_mul(robot_quat, temp2)
        ref_anchor_ori_w = self.ref_body_quat_w[:, 7].squeeze(0)

        # 在第一帧提取当前机器人yaw方向，与参考动作yaw方向做差（与beyond mimic一致）
        if self.init_align_count < 2:
            init_to_anchor = self.matrix_from_quat(self.yaw_quat(ref_anchor_ori_w))
            world_to_anchor = self.matrix_from_quat(self.yaw_quat(robot_quat))
            self.init_to_world = world_to_anchor @ init_to_anchor.T
            if self.init_align_count == 0:
                print("self.init_to_world: ", self.init_to_world)
            self.init_align_count += 1
            if self.init_align_count == 2:
                # Start motion timing after yaw alignment finishes.
                self.motion_start_time = time.perf_counter()
                self.counter_step = 0
            return

        motion_anchor_ori_b = self.matrix_from_quat(robot_quat).T @ self.init_to_world @ self.matrix_from_quat(ref_anchor_ori_w)

        ang_vel = self.state_cmd.ang_vel
        
        obs = self.obs
        idx = 0
        ref_joint_pos = self.ref_joint_pos.reshape(-1)
        n = ref_joint_pos.shape[0]
        obs[idx:idx + n] = ref_joint_pos
        idx += n
        ref_joint_vel = self.ref_joint_vel.reshape(-1)
        n = ref_joint_vel.shape[0]
        obs[idx:idx + n] = ref_joint_vel
        idx += n
        motion_anchor_flat = motion_anchor_ori_b[:, :2].reshape(-1)
        n = motion_anchor_flat.shape[0]
        obs[idx:idx + n] = motion_anchor_flat
        idx += n
        n = ang_vel.shape[0]
        obs[idx:idx + n] = ang_vel
        idx += n
        n = qj.shape[0]
        obs[idx:idx + n] = qj
        idx += n
        n = dqj_lab.shape[0]
        obs[idx:idx + n] = dqj_lab
        idx += n
        action_flat = self.action.reshape(-1)
        n = action_flat.shape[0]
        obs[idx:idx + n] = action_flat
        idx += n

        # obs0 是网络观测，obs1 是当前时间步，用于输出参考动作信息
        elapsed = time.perf_counter() - self.motion_start_time
        expected_step = int(elapsed / self.control_dt)
        if expected_step < self.counter_step:
            expected_step = self.counter_step
        step_idx = expected_step
        if step_idx < 0:
            step_idx = 0
        elif step_idx >= self.segment_length:
            step_idx = self.segment_length - 1
        self.counter_step = expected_step
        self._time_step[0, 0] = float(self.segment_start + step_idx)
        outputs_result = self.ort_session.run(None, self._input_feed)

        self._apply_outputs(outputs_result)
        target_dof_pos_lab = self.action * self.action_scale_lab + self.default_angles_lab
        if self.state_cmd.num_joints == 29:
            # Keep non-modeled joints at current positions.
            target_dof_pos_mj = self.state_cmd.q.copy()
            target_dof_pos_mj[self.lab_to_mj_29] = target_dof_pos_lab.squeeze(0)
            self.policy_output.actions[:] = target_dof_pos_mj
            self.policy_output.kps[self.lab_to_mj_29] = self.kps_lab
            self.policy_output.kds[self.lab_to_mj_29] = self.kds_lab
        else:
            target_dof_pos_mj = np.zeros(self.num_actions, dtype=np.float32)
            target_dof_pos_mj[self.mj2lab] = target_dof_pos_lab.squeeze(0)
            self.policy_output.actions[:] = target_dof_pos_mj
            self.policy_output.kps[self.mj2lab] = self.kps_lab
            self.policy_output.kds[self.mj2lab] = self.kds_lab
        
        # counter_step is driven by time to reduce drift

    def _apply_outputs(self, outputs_result):
        output_map = {name: outputs_result[i] for i, name in enumerate(self.output_names)}

        if "actions" not in output_map or "joint_pos" not in output_map or "joint_vel" not in output_map:
            raise ValueError(f"Unexpected ONNX outputs: {self.output_names}")

        self.action = output_map["actions"]
        self.ref_joint_pos = output_map["joint_pos"]
        self.ref_joint_vel = output_map["joint_vel"]

        if "body_quat_w" in output_map:
            self.ref_body_quat_w = output_map["body_quat_w"]
        elif "ref_quat_xyzw" in output_map:
            ref_quat_xyzw = output_map["ref_quat_xyzw"]
            ref_quat_wxyz = np.concatenate(
                [ref_quat_xyzw[..., 3:4], ref_quat_xyzw[..., 0:3]],
                axis=-1,
            )
            self.ref_body_quat_w = np.zeros((1, 14, 4), dtype=np.float32)
            self.ref_body_quat_w[:, 7, :] = ref_quat_wxyz
        else:
            raise ValueError(f"Missing reference quaternion output: {self.output_names}")

        if "body_pos_w" in output_map:
            self.ref_body_pos_w = output_map["body_pos_w"]
        elif "ref_pos_xyz" in output_map:
            ref_pos_xyz = output_map["ref_pos_xyz"]
            self.ref_body_pos_w = np.zeros((1, 14, 3), dtype=np.float32)
            self.ref_body_pos_w[:, 7, :] = ref_pos_xyz
        else:
            self.ref_body_pos_w = np.zeros((1, 14, 3), dtype=np.float32)

        if "body_lin_vel_w" in output_map:
            self.ref_body_lin_vel_w = output_map["body_lin_vel_w"]
        else:
            self.ref_body_lin_vel_w = np.zeros((1, 14, 3), dtype=np.float32)

        if "body_ang_vel_w" in output_map:
            self.ref_body_ang_vel_w = output_map["body_ang_vel_w"]
        else:
            self.ref_body_ang_vel_w = np.zeros((1, 14, 3), dtype=np.float32)

    def exit(self):
        self.action = np.zeros(23, dtype=np.float32)
        self.ref_motion_phase = 0.
        self.motion_time = 0
        self.counter_step = 0
        print("exited")

    def checkChange(self):
        # 策略完成截断，策略转换至LocoMode模式（基于时间步计数）
        if self.counter_step >= self.segment_length:
            self.state_cmd.skill_cmd = FSMCommand.INVALID
            return FSMStateName.LOCOMODE
        if self.state_cmd.skill_cmd == FSMCommand.LOCO:
            self.state_cmd.skill_cmd = FSMCommand.INVALID
            return FSMStateName.SKILL_COOLDOWN
        if self.state_cmd.skill_cmd == FSMCommand.PASSIVE:
            self.state_cmd.skill_cmd = FSMCommand.INVALID
            return FSMStateName.PASSIVE
        if self.state_cmd.skill_cmd == FSMCommand.POS_RESET:
            self.state_cmd.skill_cmd = FSMCommand.INVALID
            return FSMStateName.FIXEDPOSE

        self.state_cmd.skill_cmd = FSMCommand.INVALID
        return FSMStateName.SKILL_BEYOND_MIMIC2
