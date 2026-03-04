import math
import os
import sys
import time
from dataclasses import dataclass

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

kTopicArmSDK = "rt/arm_sdk"
kTopicState = "rt/lowstate"
kPi_2 = math.pi / 2.0

TARGET_POS = [
    0.0,
    kPi_2,
    0.0,
    kPi_2,
    0.0,
    0.0,
    -kPi_2,
    0.0,
    kPi_2,
    0.0,
    0.0,
    0.0,
    0.0,
]


class G1JointIndex:
    # Left leg
    LeftHipPitch = 0
    LeftHipRoll = 1
    LeftHipYaw = 2
    LeftKnee = 3
    LeftAnklePitch = 4
    LeftAnkleB = 4
    LeftAnkleRoll = 5
    LeftAnkleA = 5

    # Right leg
    RightHipPitch = 6
    RightHipRoll = 7
    RightHipYaw = 8
    RightKnee = 9
    RightAnklePitch = 10
    RightAnkleB = 10
    RightAnkleRoll = 11
    RightAnkleA = 11

    WaistYaw = 12
    WaistRoll = 13
    WaistA = 13
    WaistPitch = 14
    WaistB = 14

    # Left arm (5-DoF)
    LeftShoulderPitch = 15
    LeftShoulderRoll = 16
    LeftShoulderYaw = 17
    LeftElbow = 18          # C++ kLeftElbowPitch
    LeftWristRoll = 19      # C++ kLeftElbowRoll

    # Right arm (5-DoF)
    RightShoulderPitch = 22
    RightShoulderRoll = 23
    RightShoulderYaw = 24
    RightElbow = 25         # C++ kRightElbowPitch
    RightWristRoll = 26     # C++ kRightElbowRoll

    kNotUsedJoint = 29      # Weight


@dataclass
class MotionData:
    num_frames: int
    fps: int
    joint_positions: list


def load_motion_from_csv(filename: str) -> MotionData | None:
    try:
        with open(filename, "r") as f:
            line = f.readline().strip()
            if not line or line[0] != "#":
                print("Error: Invalid CSV header")
                return None

            # Remove quotes if present
            if line.startswith('"') and line.endswith('"'):
                line = line[1:-1]

            frames_pos = line.find("frames=")
            fps_pos = line.find("fps=")
            if frames_pos == -1 or fps_pos == -1:
                print("Error: Invalid CSV header content")
                return None

            frames_pos += len("frames=")
            frames_end = line.find(",", frames_pos)
            frames_str = line[frames_pos:frames_end] if frames_end != -1 else line[frames_pos:]

            fps_pos += len("fps=")
            fps_str = line[fps_pos:]

            num_frames = int(frames_str)
            fps = int(fps_str)

            joint_positions: list[list[float]] = []

            for line in f:
                line = line.strip()
                if not line or line[0] == "#":
                    continue
                parts = line.split(",")
                if len(parts) < 13:
                    continue
                joints = [float(v) for v in parts[:13]]
                joint_positions.append(joints)

            num_frames = len(joint_positions)
            print(f"Loaded motion: {num_frames} frames at {fps} FPS")
            return MotionData(num_frames=num_frames, fps=fps, joint_positions=joint_positions)
    except OSError:
        print(f"Error: Cannot open file {filename}")
        return None
    except ValueError as e:
        print(f"Error parsing CSV: {e}")
        return None


class Custom:
    def __init__(self, motion: MotionData):
        self.motion = motion

        self.time_ = 0.0
        self.control_dt_ = 1.0 / float(self.motion.fps)
        self.weight = 0.0
        self.weight_rate = 0.2
        self.kp = 60.0
        self.kd = 1.5
        self.dq = 0.0
        self.tau_ff = 0.0

        self.max_joint_velocity = 0.5
        self.max_joint_delta = self.max_joint_velocity * self.control_dt_
        self.delta_weight = self.weight_rate * self.control_dt_

        frame_duration = 1.0 / float(self.motion.fps)
        self.control_steps_per_frame = int(math.ceil(frame_duration / self.control_dt_))
        if self.control_steps_per_frame < 1:
            self.control_steps_per_frame = 1

        self.init_time = 2.0
        self.init_steps = int(self.init_time / self.control_dt_)

        self.down_time_phase1 = 2.0
        self.down_steps_phase1 = int(self.down_time_phase1 / self.control_dt_)

        self.down_time_phase2 = 2.0
        self.down_steps_phase2 = int(self.down_time_phase2 / self.control_dt_)

        self.stop_time = 5.0
        self.stop_steps = int(self.stop_time / self.control_dt_)

        self.arm_joints = [
            G1JointIndex.LeftShoulderPitch,
            G1JointIndex.LeftShoulderRoll,
            G1JointIndex.LeftShoulderYaw,
            G1JointIndex.LeftElbow,
            G1JointIndex.LeftWristRoll,
            G1JointIndex.RightShoulderPitch,
            G1JointIndex.RightShoulderRoll,
            G1JointIndex.RightShoulderYaw,
            G1JointIndex.RightElbow,
            G1JointIndex.RightWristRoll,
            G1JointIndex.WaistYaw,
            G1JointIndex.WaistRoll,
            G1JointIndex.WaistPitch,
        ]

        self.init_pos = self.motion.joint_positions[0]
        self.finally_pos = [0.0] * 13

        self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        self.low_state: LowState_ | None = None
        self.first_update_low_state = False
        self.crc = CRC()

        self.current_jpos = [0.0] * 13
        self.current_jpos_des = [0.0] * 13

        self.frame_idx = 0
        self.step_in_frame = 0

        # stage: 0 init, 1 playback, 2 down->TARGET_POS, 3 TARGET_POS->zero, 4 ramp weight, 5 done
        self.stage = 0
        self.step_in_stage = 0
        self.start_motion = False

        self.done = False
        self.lowCmdWriteThreadPtr: RecurrentThread | None = None

        # 轨迹回放开始的时间戳，用来算各阶段结束的累计耗时
        self.playback_start_time: float | None = None

    def Init(self):
        self.arm_sdk_publisher = ChannelPublisher(kTopicArmSDK, LowCmd_)
        self.arm_sdk_publisher.Init()

        self.lowstate_subscriber = ChannelSubscriber(kTopicState, LowState_)
        self.lowstate_subscriber.Init(self.LowStateHandler, 1)

    def Start(self):
        self.lowCmdWriteThreadPtr = RecurrentThread(
            interval=self.control_dt_, target=self.LowCmdWrite, name="control"
        )

        print("Waiting for lowstate ...")
        while self.first_update_low_state is False:
            time.sleep(0.01)
        print("Lowstate received.")

        frame_duration = 1.0 / float(self.motion.fps)
        print(
            f"Control dt: {self.control_dt_:.6f}s ({1.0/self.control_dt_:.1f}Hz), "
            f"Frame duration: {frame_duration:.6f}s, "
            f"Control steps per frame: {self.control_steps_per_frame}"
        )

        # Get current joint position
        print("Current joint position: ", end="")
        for i, joint in enumerate(self.arm_joints):
            self.current_jpos[i] = self.low_state.motor_state[joint].q
            print(f"{self.current_jpos[i]:.6f} ", end="")
        print()

        input("Press ENTER to init arms ...")

        if self.lowCmdWriteThreadPtr is not None:
            self.lowCmdWriteThreadPtr.Start()

    def LowStateHandler(self, msg: LowState_):
        self.low_state = msg
        if self.first_update_low_state is False:
            self.first_update_low_state = True

    def LowCmdWrite(self):
        if self.done:
            return

        self.time_ += self.control_dt_

        if self.stage == 0:
            # Init: move from current posture to first frame of motion
            self.weight = 1.0
            self.low_cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = self.weight

            if self.init_steps > 0:
                phase = float(self.step_in_stage) / float(self.init_steps)
            else:
                phase = 1.0

            phase = max(0.0, min(1.0, phase))

            print(f"Init phase: {phase:.3f}")

            for j, joint in enumerate(self.arm_joints):
                target_q = self.init_pos[j] * phase + self.current_jpos[j] * (1.0 - phase)
                cmd = self.low_cmd.motor_cmd[joint]
                cmd.q = target_q
                cmd.dq = self.dq
                cmd.kp = self.kp
                cmd.kd = self.kd
                cmd.tau = self.tau_ff

            self.step_in_stage += 1
            if self.step_in_stage >= self.init_steps:
                print("Init done!")
                self.stage = 1
                self.step_in_stage = 0

        elif self.stage == 1:
            # CSV motion playback
            if not self.start_motion:
                # Hold last command until user confirms to start motion
                self.low_cmd.crc = self.crc.Crc(self.low_cmd)
                self.arm_sdk_publisher.Write(self.low_cmd)
                return

            if self.playback_start_time is None:
                self.playback_start_time = time.time()

            try:
                target_pos = self.motion.joint_positions[self.frame_idx]
            except IndexError:
                print("Motion playback done!")
                if self.playback_start_time is not None:
                    elapsed = time.time() - self.playback_start_time
                    print(f"轨迹回放结束时间：{elapsed:.3f}s（从轨迹开始起算）")
                self.stage = 2
                self.step_in_stage = 0
            else:
                self.weight = 1.0
                self.low_cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = self.weight

                for j, joint in enumerate(self.arm_joints):
                    cmd = self.low_cmd.motor_cmd[joint]
                    cmd.q = target_pos[j]
                    cmd.dq = self.dq
                    cmd.kp = self.kp
                    cmd.kd = self.kd
                    cmd.tau = self.tau_ff

                self.step_in_frame += 1
                if self.step_in_frame >= self.control_steps_per_frame:
                    self.step_in_frame = 0
                    self.frame_idx += 1
                    if self.frame_idx >= self.motion.num_frames:
                        print("Motion playback done!")
                        if self.playback_start_time is not None:
                            elapsed = time.time() - self.playback_start_time
                            print(f"轨迹回放结束时间：{elapsed:.3f}s（从轨迹开始起算）")
                        self.stage = 2
                        self.step_in_stage = 0

        elif self.stage == 2:
            # Phase 1: current posture -> TARGET_POS
            if self.step_in_stage == 0:
                print("Putting arms down (to TARGET_POS) ...")
                for i, joint in enumerate(self.arm_joints):
                    self.current_jpos_des[i] = self.low_state.motor_state[joint].q

            self.weight = 1.0
            self.low_cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = self.weight

            for j, joint in enumerate(self.arm_joints):
                delta = TARGET_POS[j] - self.current_jpos_des[j]
                delta_clamped = max(-self.max_joint_delta, min(self.max_joint_delta, delta))
                self.current_jpos_des[j] += delta_clamped

                cmd = self.low_cmd.motor_cmd[joint]
                cmd.q = self.current_jpos_des[j]
                cmd.dq = self.dq
                cmd.kp = self.kp
                cmd.kd = self.kd
                cmd.tau = self.tau_ff

            self.step_in_stage += 1
            if self.step_in_stage >= self.down_steps_phase1:
                if self.playback_start_time is not None:
                    elapsed = time.time() - self.playback_start_time
                    print(f"阶段结束（到TARGET_POS）：{elapsed:.3f}s（从轨迹开始起算）")
                self.stage = 3
                self.step_in_stage = 0

        elif self.stage == 3:
            # Phase 2: TARGET_POS -> zero posture
            if self.step_in_stage == 0:
                print("Putting arms down (to zero) ...")

            self.weight = 1.0
            self.low_cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = self.weight

            for j, joint in enumerate(self.arm_joints):
                delta = self.finally_pos[j] - self.current_jpos_des[j]
                delta_clamped = max(-self.max_joint_delta, min(self.max_joint_delta, delta))
                self.current_jpos_des[j] += delta_clamped

                cmd = self.low_cmd.motor_cmd[joint]
                cmd.q = self.current_jpos_des[j]
                cmd.dq = self.dq
                cmd.kp = self.kp
                cmd.kd = self.kd
                cmd.tau = self.tau_ff

            self.step_in_stage += 1
            if self.step_in_stage >= self.down_steps_phase2:
                if self.playback_start_time is not None:
                    elapsed = time.time() - self.playback_start_time
                    print(f"阶段结束（到零位）：{elapsed:.3f}s（从轨迹开始起算）")
                self.stage = 4
                self.step_in_stage = 0

        elif self.stage == 4:
            # Stop control: ramp down weight
            if self.step_in_stage == 0:
                print("Stoping arm ctrl ...")

            self.weight -= self.delta_weight
            if self.weight < 0.0:
                self.weight = 0.0
            if self.weight > 1.0:
                self.weight = 1.0

            self.low_cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = self.weight

            self.step_in_stage += 1
            if self.step_in_stage >= self.stop_steps:
                self.low_cmd.motor_cmd[G1JointIndex.kNotUsedJoint].q = 0.0
                self.stage = 5
                self.done = True
                if self.playback_start_time is not None:
                    elapsed = time.time() - self.playback_start_time
                    print(f"阶段结束（停止减权）：{elapsed:.3f}s（从轨迹开始起算）")
                print("Done!")

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.arm_sdk_publisher.Write(self.low_cmd)


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: python3 {sys.argv[0]} networkInterface [motion_file]")
        return -1

    print("WARNING: Please ensure there are no obstacles around the robot while running this example.")
    input("Press Enter to continue...")

    network_interface = sys.argv[1]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_motion_file = os.path.join(script_dir, "test_motion.csv")
    motion_file = sys.argv[2] if len(sys.argv) >= 3 else default_motion_file
    print(f"Motion file: {motion_file}")

    ChannelFactoryInitialize(0, network_interface)

    motion = load_motion_from_csv(motion_file)
    if motion is None:
        print("Failed to load motion file")
        return -1

    custom = Custom(motion)
    custom.Init()
    custom.Start()

    try:
        while True:
            if custom.stage == 1 and not custom.start_motion:
                input("Press ENTER to start arm ctrl ...")
                custom.start_motion = True

            if custom.done:
                return 0

            time.sleep(0.1)
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
