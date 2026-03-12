<p align="center">
  🎮🚪 <strong>RoboMimic Deploy_23dof 是一个基于状态切换机制的机器人多策略部署框架，目前包含的策略适用于宇树G1机器人(23dof)，在原作者29dof基础上修改至23dof版本</strong> 🚪🎮
</p>

## 写在前面

- **实际机器人部署中出现的问题，十有八九是策略适应性不足所致，大家不必过度怀疑硬件层面的缺陷。**

## 安装配置

## 1. 创建虚拟环境

建议在虚拟环境中运行训练或部署程序，推荐使用 Conda 创建虚拟环境。

### 1.1 创建新环境

使用以下命令创建虚拟环境：

```bash
conda create -n robomimic python=3.8
```

### 1.2 激活虚拟环境

```bash
conda activate robomimic
```

---

## 2. 安装依赖

### 2.1 安装 PyTorch

PyTorch 是一个神经网络计算框架，用于模型训练和推理。使用以下命令安装：

```bash
conda install pytorch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 pytorch-cuda=12.1 -c pytorch -c nvidia
```

### 2.2 安装 RoboMimic_Deploy

#### 2.2.1 下载

通过 Git 克隆仓库：

```bash
git clone https://github.com/ccrpRepo/RoboMimic_Deploy.git
```

#### 2.2.2 安装组件

进入目录并安装：

```bash
cd RoboMimic_Deploy
pip install numpy==1.20.0
pip install onnx onnxruntime
```
#### 2.2.3 安装unitree_sdk2_python

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python
pip install -e .
```
---
## 运行代码

## 1. 运行Mujoco仿真代码
```bash
python deploy_mujoco/deploy_mujoco.py
```
---
## 2. Policy 说明
| 模式名称          | 描述                                                                 |
|------------------|----------------------------------------------------------------------|
| **PassiveMode**  | 阻尼保护模式                                                         |
| **FixedPose**    | 位控恢复至默认关节值                                                 |
| **LocoMode**     | 用于稳定行走的控制模式                                               |
| **Dance**        | 查尔斯顿舞蹈                                                         |
| **Beyondmimic**  | 用beyondmimic训练的舞蹈动作    |
| **KungFu**       | 武术动作                                                             |
| **KungFu2**      | 训练失败的武术动作                                                   |
| **Kick**         | 拿来凑数的动作                                                       |
| **SkillCast**    | 下肢+腰部稳定站立，上肢位控至特定关节角，一般在执行Mimic策略前执行   |
| **SkillCooldown**| 下肢+腰部持续平衡，上肢恢复至默认关节角，一般在执行Mimic策略后执行    |

---
## 3. 仿真操作说明

1. 连接Xbox手柄

2. 运行仿真程序：
```bash
python deploy_mujoco/deploy_mujoco.py
```
3. Start键进入位控模式

4. 同时按住R1+A，进入LocoMode，并按下`BACKSPACE`在仿真中使机器人站立，之后能通过摇杆控制机器人行走

5. 同时按住L1+Y让机器人进入Beyondmimic_表演舞蹈“护花使者”，该动作左右前后幅度较大注意安全，在该模式下，可以随时按下Select进入阻尼保护模式，也可以按住R1+A恢复行走模式（不推荐），或按Start进入位控模式（不推荐）

6. 同时按住L1+Y让机器人表演舞蹈“大花轿”
   
7. 终端会显示舞蹈的进度条，结束后可按下R1+A恢复至正常行走模式

7. 在LocoMode模式下，按R1+Y让机器人表演武术动作，**只推荐在仿真中使用**

---
## 4. 真机操作说明
1. 开机后将机器人吊起来，按L2+R2进入调试模式

2. 运行deploy_real程序：
```bash
python deploy_real/deploy_real.py
```
3. Start键进入位控模式

4. 后续操作与仿真中一致

---
## 5. 板载运行说明
1.提前将部署框架安装至板载计算机中并配置好环境

2.网线连接机器人
```
ssh unitree@192.168.123.164
```

展厅wifi 连接机器人
```
ssh unitree@192.168.10.200
```

3.开启后台保护（防止连接中断，不开启也影响不大）
```
screen -r train
```

4. 运行命令(这是已经安装在板载的部署框架的启动命令，因为安装时的环境配置问题导致启动命令比较复杂，逻辑其实与第4节实际运行相同）
```
### 1. 确保在目录里
cd ~/RoboMimic_Deploy

### 2. 杀掉背景噪音
sudo pkill -9 OTA_start.sh
sudo pkill -9 sport

### 3.将 Jetson 设置为最高性能
sudo nvpmodel -m 0
sudo jetson_clocks

### 4. 强力启动：注入路径并运行
sudo PYTHONPATH=/usr/local/lib/python3.8/dist-packages:/home/unitree/.local/lib/python3.8/site-packages:/home/unitree/unitree_sdk2_python /usr/bin/python3 deploy_real/deploy_real.py
```

---
## 注意事项
### 1. Mimic策略可靠性警告
Mimic策略不保证100%成功率，特别是在湿滑/沙地等复杂地面上。若出现机器人失控情况：
- 按下`F1`键激活**阻尼保护模式**(PassiveMode)
- 按下`Select`键立即终止控制程序

### 2. 强烈建议
**务必**先在仿真环境中熟练操作，再尝试真机部署。



