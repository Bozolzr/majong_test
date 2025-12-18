import torch
import torch.nn as nn
import torch.nn.functional as F

class MahjongTransformer(nn.Module):
    """
    适配输入112×4×9的Transformer模型，参数量~19.6M（与ResNet18相当）
    输入形状：(batch_size, 112, 4, 9)
    输出：masked_logits (batch_size, 235)、value (batch_size, 1)
    """
    def __init__(self):
        super(MahjongTransformer, self).__init__()
        # --------------------------- 核心参数配置 ---------------------------
        self.d_model = 512          # 模型维度（控制特征表达能力）
        self.n_head = 16            # 多头注意力头数（d_model必须被n_head整除：512/16=32）
        self.n_layers = 6           # 编码器层数
        self.seq_len = 4 * 9 = 36   # 序列长度（4×9的空间位置）
        self.input_dim = 112        # 每个token的输入维度

        # --------------------------- 1. 输入嵌入层：112→512 ---------------------------
        self.embedding = nn.Linear(self.input_dim, self.d_model)  # 特征映射
        self.embedding_dropout = nn.Dropout(0.1)  # 嵌入层Dropout

        # --------------------------- 2. 可学习的2D位置编码 ---------------------------
        # 为4行9列的每个位置生成d_model维编码
        self.pos_embedding = nn.Parameter(torch.randn(self.seq_len, self.d_model))

        # --------------------------- 3. Transformer编码器层 ---------------------------
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_head,
            dim_feedforward=2048,  # FFN中间维度（d_model×4）
            dropout=0.1,
            activation='relu',
            batch_first=True,  # 输入格式为(batch, seq_len, d_model)，方便处理
            norm_first=True    # 先层归一化再注意力/FFN，提升训练稳定性
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.n_layers)

        # --------------------------- 4. 输出分支 ---------------------------
        # 动作分支（235维）
        self.action_head = nn.Sequential(
            nn.Linear(self.d_model, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, 235)
        )

        # 价值分支（1维）
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, 1)
        )

        # --------------------------- 权重初始化 ---------------------------
        self._initialize_weights()

    def _initialize_weights(self):
        """
        权重初始化：线性层用Kaiming正态分布，嵌入层用正态分布
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)

    def forward(self, input_dict):
        """
        前向传播
        :param input_dict: 字典，包含"observation" (batch,112,4,9)和"action_mask" (batch,235)
        :return: masked_logits (batch,235)、value (batch,1)
        """
        # 1. 提取输入并转换为token序列
        obs = input_dict["observation"].float()  # shape: (batch, 112, 4, 9)
        # 维度转换：(batch, 112, 4, 9) → (batch, 4, 9, 112) → (batch, 36, 112)
        x = obs.permute(0, 2, 3, 1).reshape(-1, self.seq_len, self.input_dim)

        # 2. 输入嵌入 + 位置编码
        x = self.embedding(x)  # shape: (batch, 36, 512)
        x = x + self.pos_embedding  # 加位置编码（广播：(36,512) → (batch,36,512)）
        x = self.embedding_dropout(x)

        # 3. Transformer编码器特征提取
        x = self.transformer_encoder(x)  # shape: (batch, 36, 512)

        # 4. 全局平均池化（聚合所有token的特征）
        x_pooled = torch.mean(x, dim=1)  # shape: (batch, 512)

        # 5. 动作分支输出
        logits = self.action_head(x_pooled)  # shape: (batch, 235)

        # 6. 动作掩码处理
        mask = input_dict["action_mask"].float()  # shape: (batch, 235)
        inf_mask = torch.clamp(torch.log(mask), -1e38, 1e38)
        masked_logits = logits + inf_mask

        # 7. 价值分支输出
        value = self.value_head(x_pooled)  # shape: (batch, 1)

        return masked_logits, value

# --------------------------- 测试代码：验证输入输出与参数量 ---------------------------
if __name__ == "__main__":
    # 初始化模型
    model = MahjongTransformer()
    print("Transformer model initialized successfully!")

    # 构造测试输入（batch_size=2）
    batch_size = 2
    test_input = {
        "observation": torch.randn(batch_size, 112, 4, 9),
        "action_mask": torch.ones(batch_size, 235)
    }

    # 前向传播
    masked_logits, value = model(test_input)

    # 验证输出维度
    print(f"Masked logits shape: {masked_logits.shape}")  # 预期：(2, 235)
    print(f"Value shape: {value.shape}")                  # 预期：(2, 1)

    # 计算总参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params / 1e6:.2f}M")  # 预期：~19.6M