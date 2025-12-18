import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------- 基础残差块（ResNet18的BasicBlock） ---------------------------
class BasicBlock(nn.Module):
    """
    ResNet18的基础残差块，包含两层3×3卷积，步长1，残差连接
    """
    expansion = 1  # 通道扩展系数，BasicBlock为1，Bottleneck为4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        # 第一层卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # 第二层卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 下采样（用于匹配残差连接的通道/尺寸）
        self.downsample = downsample

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接：若有下采样则先对残差进行下采样
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out

# --------------------------- 适配麻将特征的ResNet18模型 ---------------------------
class MahjongResNet18(nn.Module):
    """
    适配输入112×6×4×9的ResNet18模型，输出235维动作和1维价值
    输入形状：(batch_size, 112, 6, 4, 9)
    输出：masked_logits (batch_size, 235), value (batch_size, 1)
    """
    def __init__(self):
        super(MahjongResNet18, self).__init__()
        # --------------------------- 第一步：处理5维输入，融合6维额外维度 ---------------------------
        # 3D卷积：输入(112,6,4,9) → 输出(256,1,4,9)，融合6这个维度（kernel_size=(6,1,1)覆盖整个6维）
        self.conv3d = nn.Conv3d(
            in_channels=112,
            out_channels=256,
            kernel_size=(6, 1, 1),  # 对6维的额外维度做卷积，融合为1维
            stride=(1, 1, 1),
            padding=(0, 1, 1),      # 保持4×9的尺寸不变
            bias=False
        )
        self.bn3d = nn.BatchNorm3d(256)
        self.relu3d = nn.ReLU(inplace=True)

        # --------------------------- 第二步：初始化ResNet18的2D特征提取部分 ---------------------------
        self.in_channels = 256  # 3D卷积输出的通道数作为ResNet18的输入通道

        # ResNet18的4个layer，每个layer包含2个BasicBlock（共8个块，16层卷积）
        self.layer1 = self._make_layer(BasicBlock, 256, blocks=2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 256, blocks=2, stride=1)
        self.layer3 = self._make_layer(BasicBlock, 256, blocks=2, stride=1)
        self.layer4 = self._make_layer(BasicBlock, 256, blocks=2, stride=1)

        # --------------------------- 第三步：计算展平后的特征维度 ---------------------------
        # 经过ResNet18后，特征图尺寸仍为4×9，通道数256×1（BasicBlock expansion=1）
        self.feature_dim = 256 * 4 * 9

        # --------------------------- 第四步：动作输出分支（235维） ---------------------------
        self.action_head = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),  # 防止过拟合
            nn.Linear(512, 235)
        )

        # --------------------------- 第五步：价值输出分支（1维） ---------------------------
        self.value_head = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, 1)
        )

        # --------------------------- 权重初始化 ---------------------------
        self._initialize_weights()

    def _make_layer(self, block, out_channels, blocks, stride):
        """
        构建ResNet的layer，包含多个BasicBlock
        :param block: 残差块类型（BasicBlock）
        :param out_channels: 输出通道数
        :param blocks: 该layer包含的残差块数量
        :param stride: 第一个残差块的步长
        :return: 由多个残差块组成的Sequential
        """
        downsample = None
        # 若步长不为1或输入通道≠输出通道×扩展系数，需要下采样匹配维度
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        # 第一个残差块（可能包含下采样）
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        # 剩余残差块
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """
        权重初始化：Conv层用Kaiming正态分布，BN层用常数初始化
        """
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, input_dict):
        """
        前向传播
        :param input_dict: 字典，包含"observation" (batch,112,6,4,9)和"action_mask" (batch,235)
        :return: masked_logits (batch,235), value (batch,1)
        """
        # 1. 提取输入特征并转换为浮点型
        obs = input_dict["observation"].float()  # shape: (batch, 112, 6, 4, 9)
        # 调整维度顺序：PyTorch的3D卷积要求输入为(N, C, D, H, W)，这里已经满足，无需调整

        # 2. 3D卷积融合6维额外维度
        x = self.conv3d(obs)  # shape: (batch, 256, 1, 4, 9)
        x = self.bn3d(x)
        x = self.relu3d(x)

        # 3. 去除维度为1的D维度，转换为4维张量供2D卷积使用
        x = x.squeeze(2)  # shape: (batch, 256, 4, 9)

        # 4. ResNet18特征提取
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)  # shape: (batch, 256, 4, 9)

        # 5. 展平特征
        x_flat = torch.flatten(x, 1)  # shape: (batch, 256*4*9)

        # 6. 动作输出分支
        logits = self.action_head(x_flat)  # shape: (batch, 235)

        # 7. 动作掩码处理：无效动作的logits置为负无穷
        mask = input_dict["action_mask"].float()  # shape: (batch, 235)
        inf_mask = torch.clamp(torch.log(mask), -1e38, 1e38)
        masked_logits = logits + inf_mask  # shape: (batch, 235)

        # 8. 价值输出分支
        value = self.value_head(x_flat)  # shape: (batch, 1)

        return masked_logits, value

# --------------------------- 测试代码 ---------------------------
if __name__ == "__main__":
    # 初始化模型
    model = MahjongResNet18()
    print("Model initialized successfully!")

    # 构造测试输入
    batch_size = 2
    test_input = {
        "observation": torch.randn(batch_size, 112, 6, 4, 9),  # 5维输入
        "action_mask": torch.ones(batch_size, 235)  # 动作掩码，1表示有效动作
    }

    # 前向传播
    masked_logits, value = model(test_input)

    # 输出形状验证
    print(f"Masked logits shape: {masked_logits.shape}")  # 预期: (2, 235)
    print(f"Value shape: {value.shape}")  # 预期: (2, 2)