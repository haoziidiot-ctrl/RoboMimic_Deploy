import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.absolute()))

from common.path_config import PROJECT_ROOT
from common.ctrlcomp import *
from FSM.FSM import *
from typing import Union
import numpy as np
import time
import os
import yaml

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_, unitree_hg_msg_dds__LowState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_, unitree_go_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdHG
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo
from unitree_sdk2py.utils.crc import CRC

from common.command_helper import create_damping_cmd, create_zero_cmd, init_cmd_hg, init_cmd_go, MotorMode
from common.rotation_helper import get_gravity_orientation_real, transform_imu_data
from common.remote_controller import RemoteController, KeyMap
from config import Config


class Controller:
    def __init__(self, config: Config):
        self.config = config
        self.remote_controller = RemoteController()
        self.num_joints = config.num_joints
        self.control_dt = config.control_dt
        
        
        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_state = unitree_hg_msg_dds__LowState_()
        self.mode_pr_ = MotorMode.PR
        self.mode_machine_ = 0
        self.lowcmd_publisher_ = ChannelPublisher(config.lowcmd_topic, LowCmdHG)
        self.lowcmd_publisher_.Init()
        
        # inital connection
        self.lowstate_subscriber = ChannelSubscriber(config.lowstate_topic, LowStateHG)
        self.lowstate_subscriber.Init(self.LowStateHgHandler, 10)
        
        self.wait_for_low_state()
        
        init_cmd_hg(self.low_cmd, self.mode_machine_, self.mode_pr_)
        
        self.policy_output_action = np.zeros(self.num_joints, dtype=np.float32)
        self.kps = np.zeros(self.num_joints, dtype=np.float32)
        self.kds = np.zeros(self.num_joints, dtype=np.float32)
        self.qj = np.zeros(self.num_joints, dtype=np.float32)
        self.dqj = np.zeros(self.num_joints, dtype=np.float32)
        self.quat = np.zeros(4, dtype=np.float32)
        self.ang_vel = np.zeros(3, dtype=np.float32)
        self.gravity_orientation = np.array([0,0,-1], dtype=np.float32)
        
        self.state_cmd = StateAndCmd(self.num_joints)
        # Allow forcing BeyondMimic to use the 23-DoF policy while keeping 29-DoF elsewhere.
        self.state_cmd.force_beyond_mimic_23dof = getattr(config, "force_beyond_mimic_23dof", False)
        self.policy_output = PolicyOutput(self.num_joints)
        self.FSM_controller = FSM(self.state_cmd, self.policy_output)
        self._log_policy_devices()
        
        self.running = True
        self.counter_over_time = 0
        self.over_time_total = 0
        self.over_time_streak_max = 0
        self.overtime_log_every = 20
        self.loop_dt_accum = 0.0
        self.loop_dt_count = 0
        self.loop_dt_max = 0.0
        self.loop_dt_log_every = 50
        self.mem_log_interval_s = 5.0
        self.last_mem_log_time = time.time()
        
        
    def LowStateHgHandler(self, msg: LowStateHG):
        self.low_state = msg
        self.mode_machine_ = self.low_state.mode_machine
        self.remote_controller.set(self.low_state.wireless_remote)

    def LowStateGoHandler(self, msg: LowStateGo):
        self.low_state = msg
        self.remote_controller.set(self.low_state.wireless_remote)

    def send_cmd(self, cmd: Union[LowCmdGo, LowCmdHG]):
        cmd.crc = CRC().Crc(cmd)
        self.lowcmd_publisher_.Write(cmd)

    def wait_for_low_state(self):
        while self.low_state.tick == 0:
            time.sleep(self.config.control_dt)
        print("Successfully connected to the robot.")

    def _read_proc_kb(self, path, keys):
        data = {}
        try:
            with open(path, "r") as f:
                for line in f:
                    for key in keys:
                        if line.startswith(key + ":"):
                            parts = line.split()
                            if len(parts) >= 2:
                                try:
                                    data[key] = int(parts[1])
                                except ValueError:
                                    pass
            return data
        except FileNotFoundError:
            return {}
        except Exception:
            return {}

    def _log_memory(self):
        status = self._read_proc_kb("/proc/self/status", ["VmRSS", "VmSize", "VmSwap", "VmHWM"])
        meminfo = self._read_proc_kb("/proc/meminfo", ["MemAvailable", "SwapTotal", "SwapFree"])
        if not status:
            return
        rss = status.get("VmRSS", 0) / 1024.0
        vms = status.get("VmSize", 0) / 1024.0
        swap = status.get("VmSwap", 0) / 1024.0
        hwm = status.get("VmHWM", 0) / 1024.0
        msg = f"[MEM] rss={rss:.1f}MB vms={vms:.1f}MB swap={swap:.1f}MB hwm={hwm:.1f}MB"
        swap_total = meminfo.get("SwapTotal", 0) / 1024.0
        swap_free = meminfo.get("SwapFree", 0) / 1024.0
        mem_avail = meminfo.get("MemAvailable", 0) / 1024.0
        if swap_total > 0:
            swap_used = max(swap_total - swap_free, 0.0)
            msg += f" sys_swap={swap_used:.1f}/{swap_total:.1f}MB"
        if mem_avail > 0:
            msg += f" mem_avail={mem_avail:.1f}MB"
        print(msg)

    def _maybe_log_memory(self):
        now = time.time()
        if now - self.last_mem_log_time >= self.mem_log_interval_s:
            self.last_mem_log_time = now
            self._log_memory()

    def _log_policy_devices(self):
        policy_attrs = [
            "passive_mode",
            "fixed_pose_1",
            "loco_policy",
            "kungfu_policy",
            "dance_policy",
            "skill_cooldown_policy",
            "skill_cast_policy",
            "kick_policy",
            "kungfu2_policy",
            "beyond_mimic_policy",
            "beyond_mimic2_policy",
            "beyond_mimic3_policy",
        ]
        for attr in policy_attrs:
            policy = getattr(self.FSM_controller, attr, None)
            if policy is None:
                continue
            if hasattr(policy, "device"):
                print(f"[DEVICE] {attr}: torch device={policy.device}")
            if hasattr(policy, "ort_session"):
                try:
                    providers = policy.ort_session.get_providers()
                except Exception as exc:
                    providers = f"error: {exc}"
                print(f"[DEVICE] {attr}: onnx providers={providers}")

    def zero_torque_state(self):
        print("Enter zero torque state.")
        print("Waiting for the start signal...")
        while self.remote_controller.button[KeyMap.start] != 1:
            create_zero_cmd(self.low_cmd)
            self.send_cmd(self.low_cmd)
            time.sleep(self.config.control_dt)
        
    def run(self):
        try:
            # if(self.counter_over_time >= config.error_over_time):
            #     raise ValueError("counter_over_time >= error_over_time")
            
            loop_start_time = time.time()
            t_buttons = loop_start_time
            
            if self.remote_controller.is_button_pressed(KeyMap.F1):
                self.state_cmd.skill_cmd = FSMCommand.PASSIVE
            if self.remote_controller.is_button_pressed(KeyMap.start):
                self.state_cmd.skill_cmd = FSMCommand.POS_RESET
            if self.remote_controller.is_button_pressed(KeyMap.A) and self.remote_controller.is_button_pressed(KeyMap.R1):
                self.state_cmd.skill_cmd = FSMCommand.LOCO
            if self.remote_controller.is_button_pressed(KeyMap.X) and self.remote_controller.is_button_pressed(KeyMap.R1):
                self.state_cmd.skill_cmd = FSMCommand.SKILL_1
            if self.remote_controller.is_button_pressed(KeyMap.Y) and self.remote_controller.is_button_pressed(KeyMap.R1):
                self.state_cmd.skill_cmd = FSMCommand.SKILL_2
            if self.remote_controller.is_button_pressed(KeyMap.B) and self.remote_controller.is_button_pressed(KeyMap.R1):
                self.state_cmd.skill_cmd = FSMCommand.SKILL_3
            if self.remote_controller.is_button_pressed(KeyMap.Y) and self.remote_controller.is_button_pressed(KeyMap.L1):
                self.state_cmd.skill_cmd = FSMCommand.SKILL_4
            if self.remote_controller.is_button_pressed(KeyMap.X) and self.remote_controller.is_button_pressed(KeyMap.L1):
                self.state_cmd.skill_cmd = FSMCommand.SKILL_5
            if self.remote_controller.is_button_pressed(KeyMap.B) and self.remote_controller.is_button_pressed(KeyMap.L1):
                self.state_cmd.skill_cmd = FSMCommand.SKILL_6
            
            self.state_cmd.vel_cmd[0] =  self.remote_controller.ly
            self.state_cmd.vel_cmd[1] =  self.remote_controller.lx * -1
            self.state_cmd.vel_cmd[2] =  self.remote_controller.rx * -1
            t_buttons = time.time()

            for i in range(self.num_joints):
                self.qj[i] = self.low_state.motor_state[i].q
                self.dqj[i] = self.low_state.motor_state[i].dq

            # imu_state quaternion: w, x, y, z
            quat = self.low_state.imu_state.quaternion
            # gyroscope 原始数据是长度为 3 的向量，这里保持为一维 (3,) 以兼容策略观测拼接
            ang_vel = np.array(self.low_state.imu_state.gyroscope, dtype=np.float32)
            
            gravity_orientation = get_gravity_orientation_real(quat)
            
            self.state_cmd.q = self.qj.copy()
            self.state_cmd.dq = self.dqj.copy()
            self.state_cmd.gravity_ori = gravity_orientation.copy()
            self.state_cmd.ang_vel = ang_vel.copy()
            self.state_cmd.base_quat = quat
            t_state = time.time()
            
            self.FSM_controller.run()
            t_fsm = time.time()
            policy_output_action = self.policy_output.actions.copy()
            kps = self.policy_output.kps.copy()
            kds = self.policy_output.kds.copy()
            
            # Build low cmd
            for i in range(self.num_joints):
                self.low_cmd.motor_cmd[i].q = policy_output_action[i]
                self.low_cmd.motor_cmd[i].qd = 0
                self.low_cmd.motor_cmd[i].kp = kps[i]
                self.low_cmd.motor_cmd[i].kd = kds[i]
                self.low_cmd.motor_cmd[i].tau = 0
                
            # send the command
            # create_damping_cmd(controller.low_cmd) # only for debug
            self.send_cmd(self.low_cmd)
            t_send = time.time()
            
            loop_end_time = t_send
            delta_time = loop_end_time - loop_start_time
            self.loop_dt_accum += delta_time
            self.loop_dt_count += 1
            if delta_time > self.loop_dt_max:
                self.loop_dt_max = delta_time
            if self.loop_dt_count >= self.loop_dt_log_every:
                avg_dt = self.loop_dt_accum / self.loop_dt_count
                print(
                    f"[LOOP] avg_dt={avg_dt:.4f}s max_dt={self.loop_dt_max:.4f}s "
                    f"target_dt={self.control_dt:.4f}s"
                )
                self.loop_dt_accum = 0.0
                self.loop_dt_count = 0
                self.loop_dt_max = 0.0
            if(delta_time < self.control_dt):
                time.sleep(self.control_dt - delta_time)
                self.counter_over_time = 0
            else:
                cur_policy = getattr(self.FSM_controller, "cur_policy", None)
                policy_name = getattr(cur_policy, "name_str", None)
                if policy_name is None:
                    policy_name = cur_policy.__class__.__name__ if cur_policy else "unknown"
                self.counter_over_time += 1
                self.over_time_total += 1
                if self.counter_over_time > self.over_time_streak_max:
                    self.over_time_streak_max = self.counter_over_time
                should_log = (
                    self.counter_over_time == 1
                    or self.counter_over_time % self.overtime_log_every == 0
                )
                if should_log:
                    print(
                        "[OVERTIME] "
                        f"policy={policy_name} "
                        f"buttons={t_buttons - loop_start_time:.4f}s "
                        f"state={t_state - t_buttons:.4f}s "
                        f"fsm={t_fsm - t_state:.4f}s "
                        f"send={t_send - t_fsm:.4f}s "
                        f"total={delta_time:.4f}s "
                        f"streak={self.counter_over_time} "
                        f"max_streak={self.over_time_streak_max} "
                        f"total_ot={self.over_time_total}"
                    )
                    print("control loop over time.")
            self._maybe_log_memory()
            pass
        except ValueError as e:
            print(str(e))
            pass
        
        pass
        
        
if __name__ == "__main__":
    config = Config()
    # Initialize DDS communication
    ChannelFactoryInitialize(0, config.net)
    
    controller = Controller(config)

    # Turn off LED strip after the robot is connected
    audio_client = AudioClient()
    audio_client.SetTimeout(10.0)
    audio_client.Init()
    time.sleep(0.5)
    for i in range(3):
        ret = audio_client.LedControl(0, 0, 0)
        print(f"[LED] off try {i + 1}, ret={ret}")
        time.sleep(0.2)
    
    while True:
        try:
            controller.run()
            # Press the select key to exit
            if controller.remote_controller.is_button_pressed(KeyMap.select):
                break
        except KeyboardInterrupt:
            break
    
    create_damping_cmd(controller.low_cmd)
    controller.send_cmd(controller.low_cmd)
    print("Exit")
    
