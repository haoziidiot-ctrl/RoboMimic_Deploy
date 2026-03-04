from common.path_config import PROJECT_ROOT

from policy.passive.PassiveMode import PassiveMode as PassiveModeReal
from policy.passive.PassiveMode_mujoco import PassiveMode as PassiveModeMujoco
from policy.fixedpose.FixedPose import FixedPose as FixedPoseReal
from policy.fixedpose.FixedPose_mujoco import FixedPose as FixedPoseMujoco
from policy.loco_mode.LocoMode import LocoMode as LocoModeReal
from policy.loco_mode.LocoMode_mujoco import LocoMode as LocoModeMujoco
from policy.kungfu.KungFu import KungFu
from policy.dance.Dance import Dance
from policy.skill_cooldown.SkillCooldown import SkillCooldown
from policy.skill_cast.SkillCast import SkillCast
from policy.kick.Kick import Kick
from policy.kungfu2.KungFu2 import KungFu2
from policy.beyond_mimic.BeyondMimic import BeyondMimic
from policy.beyond_mimic.BeyondMimic_23dof import BeyondMimic as BeyondMimic23dof
from policy.beyond_mimic_2.BeyondMimic import BeyondMimic as BeyondMimic2
from policy.beyond_mimic_2.BeyondMimic_23dof import BeyondMimic as BeyondMimic2_23dof
from policy.beyond_mimic_3.BeyondMimic import BeyondMimic as BeyondMimic3
from policy.beyond_mimic_3.BeyondMimic_23dof import BeyondMimic as BeyondMimic3_23dof
# from policy.BeyondMimic.BeyondMimic import BeyondMimic
from FSM.FSMState import *
import time
from common.ctrlcomp import *
from enum import Enum, unique

@unique
class FSMMode(Enum):
    CHANGE = 1
    NORMAL = 2

class FSM:
    def __init__(self, state_cmd:StateAndCmd, policy_output:PolicyOutput):
        self.state_cmd = state_cmd
        self.policy_output = policy_output
        self.cur_policy : FSMState
        self.next_policy : FSMState
        
        self.FSMmode = FSMMode.NORMAL
        
        use_mujoco_23 = state_cmd.num_joints == 23
        if use_mujoco_23:
            # 23-DoF MuJoCo needs 23-DoF configs/mappings.
            self.passive_mode = PassiveModeMujoco(state_cmd, policy_output)
            self.fixed_pose_1 = FixedPoseMujoco(state_cmd, policy_output)
            self.loco_policy = LocoModeMujoco(state_cmd, policy_output)
        else:
            self.passive_mode = PassiveModeReal(state_cmd, policy_output)
            self.fixed_pose_1 = FixedPoseReal(state_cmd, policy_output)
            self.loco_policy = LocoModeReal(state_cmd, policy_output)
        self.kungfu_policy = KungFu(state_cmd, policy_output)
        self.dance_policy = Dance(state_cmd, policy_output)
        self.skill_cooldown_policy = SkillCooldown(state_cmd, policy_output)
        self.skill_cast_policy = SkillCast(state_cmd, policy_output)
        self.kick_policy = Kick(state_cmd, policy_output)
        self.kungfu2_policy = KungFu2(state_cmd, policy_output)
        force_bm_23 = getattr(state_cmd, "force_beyond_mimic_23dof", False)
        if force_bm_23 or state_cmd.num_joints == 23:
            self.beyond_mimic_policy = BeyondMimic23dof(state_cmd, policy_output)
            self.beyond_mimic2_policy = BeyondMimic2_23dof(state_cmd, policy_output)
            self.beyond_mimic3_policy = BeyondMimic3_23dof(state_cmd, policy_output)
        else:
            self.beyond_mimic_policy = BeyondMimic(state_cmd, policy_output)
            self.beyond_mimic2_policy = BeyondMimic2(state_cmd, policy_output)
            self.beyond_mimic3_policy = BeyondMimic3(state_cmd, policy_output)
        
        print("initalized all policies!!!")
        
        self.cur_policy = self.passive_mode
        print("current policy is ", self.cur_policy.name_str)
        
        
        
    def run(self):
        start_time = time.time()
        if(self.FSMmode == FSMMode.NORMAL): 
            self.cur_policy.run()
            if self.state_cmd.skill_cmd == FSMCommand.POS_RESET:
                # Allow start key to force FixedPose from any state.
                self.state_cmd.skill_cmd = FSMCommand.INVALID
                nextPolicyName = FSMStateName.FIXEDPOSE
            else:
                nextPolicyName = self.cur_policy.checkChange()
            
            if(nextPolicyName != self.cur_policy.name):
                # change policy
                self.FSMmode = FSMMode.CHANGE
                self.cur_policy.exit()
                self.get_next_policy(nextPolicyName)
                print("Switched to ", self.cur_policy.name_str)
        
        elif(self.FSMmode == FSMMode.CHANGE):
            self.cur_policy.enter()
            self.FSMmode = FSMMode.NORMAL
            self.cur_policy.run()
            
        # self.absoluteWait(self.cur_policy.control_horzion,self.start_time)
        end_time = time.time()
        # print("time cusume: ", end_time - start_time)

    def absoluteWait(self, control_dt, start_time):
        end_time = time.time()
        delta_time = end_time - start_time
        if(delta_time < control_dt):
            time.sleep(control_dt - delta_time)
        else:
            print("inference time beyond control horzion!!!")
            
            
    def get_next_policy(self, policy_name:FSMStateName):
        if(policy_name == FSMStateName.PASSIVE):
            self.cur_policy = self.passive_mode
        elif((policy_name == FSMStateName.FIXEDPOSE)):
            self.cur_policy = self.fixed_pose_1
        elif((policy_name == FSMStateName.LOCOMODE)):
            self.cur_policy = self.loco_policy
        elif((policy_name == FSMStateName.SKILL_KungFu)):
            self.cur_policy = self.kungfu_policy
        elif((policy_name == FSMStateName.SKILL_Dance)):
            self.cur_policy = self.dance_policy
        elif((policy_name == FSMStateName.SKILL_COOLDOWN)):
            self.cur_policy = self.skill_cooldown_policy
        elif((policy_name == FSMStateName.SKILL_CAST)):
            self.cur_policy = self.skill_cast_policy
        elif((policy_name == FSMStateName.SKILL_KICK)):
            self.cur_policy = self.kick_policy
        elif((policy_name == FSMStateName.SKILL_KungFu2)):
            self.cur_policy = self.kungfu2_policy
        elif((policy_name == FSMStateName.SKILL_BEYOND_MIMIC)):
            self.cur_policy = self.beyond_mimic_policy
        elif((policy_name == FSMStateName.SKILL_BEYOND_MIMIC2)):
            self.cur_policy = self.beyond_mimic2_policy
        elif((policy_name == FSMStateName.SKILL_BEYOND_MIMIC3)):
            self.cur_policy = self.beyond_mimic3_policy
        else:
            pass
            
        
        
