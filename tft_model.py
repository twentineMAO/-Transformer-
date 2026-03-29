"""
TFT (Temporal Fusion Transformer) 完整复刻实现
参考论文：梁睿等, 基于多场景聚类和可解释时间融合Transformer网络的乡村地区净负荷区间预测
         电网技术, 2025, 49(12)

适配场景：电力交易机构业务日志合规风险时序预测
- 基于负面清单和检查标准手册构造模拟时序数据
- TFT网络实现分位数区间预测 + 可解释性分析

网络组件：
1. GRN (门控残差网络) - 基础模块
2. 变量筛选网络 (Variable Selection Network)
3. 静态协变量编码器 (Static Covariate Encoder)
4. LSTM 编码器-解码器 (Temporal Processing)
5. 可解释多头注意力 (Interpretable Multi-Head Attention)
6. 分位数输出层 (Quantile Output)
"""

import os
import math
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# Part 1: TFT 网络子模块
# ============================================================

class GLU(nn.Module):
    """门控线性单元 Gated Linear Unit"""
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, input_dim)
        self.fc2 = nn.Linear(input_dim, input_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.fc1(x) * self.sigmoid(self.fc2(x))


class GRN(nn.Module):
    """
    门控残差网络 (Gated Residual Network)
    论文公式(9): GRN(a,c) = LayerNorm(a + GLU(η1))
    η1 = W1*η2 + b1
    η2 = ELU(W2*a + W3*c + b2)
    """
    def __init__(self, input_dim, hidden_dim, output_dim=None, context_dim=None, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.context_dim = context_dim

        # η2 = ELU(W2*a + W3*c + b2)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        if context_dim is not None:
            self.fc_context = nn.Linear(context_dim, hidden_dim, bias=False)

        # η1 = W1*η2 + b1
        self.fc2 = nn.Linear(hidden_dim, self.output_dim)

        self.dropout = nn.Dropout(dropout)
        self.glu = GLU(self.output_dim)
        self.layer_norm = nn.LayerNorm(self.output_dim)

        # 如果输入和输出维度不同，需要投影
        if input_dim != self.output_dim:
            self.skip_proj = nn.Linear(input_dim, self.output_dim)
        else:
            self.skip_proj = None

    def forward(self, a, context=None):
        # η2 = ELU(W2*a + W3*c + b2)
        eta2 = self.fc1(a)
        if self.context_dim is not None and context is not None:
            eta2 = eta2 + self.fc_context(context)
        eta2 = F.elu(eta2)

        # η1 = W1*η2 + b1
        eta1 = self.dropout(self.fc2(eta2))

        # GRN(a,c) = LayerNorm(a + GLU(η1))
        gate_out = self.glu(eta1)
        if self.skip_proj is not None:
            residual = self.skip_proj(a)
        else:
            residual = a

        return self.layer_norm(residual + gate_out)


class VariableSelectionNetwork(nn.Module):
    """
    依赖变量筛选网络 (Variable Selection Network)
    论文公式(10-12):
    Ξt = (ξ(1)T, ξ(2)T, ..., ξ(m)T)T
    υt = Softmax(GRN(Ξt, cs))
    ξ̃t = Σ υ(i)_t * GRN(ξ(i)_t)
    """
    def __init__(self, num_vars, input_dim, hidden_dim, context_dim=None, dropout=0.1):
        super().__init__()
        self.num_vars = num_vars
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # 展平向量的GRN → Softmax权重
        self.flattened_grn = GRN(
            input_dim=num_vars * input_dim,
            hidden_dim=hidden_dim,
            output_dim=num_vars,
            context_dim=context_dim,
            dropout=dropout
        )

        # 每个变量单独的GRN
        self.var_grns = nn.ModuleList([
            GRN(input_dim, hidden_dim, output_dim=hidden_dim, dropout=dropout)
            for _ in range(num_vars)
        ])

    def forward(self, inputs, context=None):
        """
        inputs: (batch, time, num_vars, input_dim)
        context: (batch, context_dim) 或 None
        返回: (batch, time, hidden_dim), weights: (batch, time, num_vars)
        """
        batch_size, time_steps, num_vars, dim = inputs.shape

        # 展平所有变量
        flattened = inputs.reshape(batch_size, time_steps, -1)

        # 扩展context到时间维度
        if context is not None:
            context_expanded = context.unsqueeze(1).expand(-1, time_steps, -1)
            context_flat = context_expanded.reshape(batch_size * time_steps, -1)
        else:
            context_flat = None

        flat_input = flattened.reshape(batch_size * time_steps, -1)
        # 变量筛选权重: υt = Softmax(GRN(Ξt, cs))
        weights = self.flattened_grn(flat_input, context_flat)
        weights = F.softmax(weights, dim=-1)  # (batch*time, num_vars)
        weights = weights.reshape(batch_size, time_steps, num_vars)

        # 每个变量通过各自的GRN
        var_outputs = []
        for i in range(num_vars):
            var_input = inputs[:, :, i, :]  # (batch, time, dim)
            var_flat = var_input.reshape(batch_size * time_steps, -1)
            var_out = self.var_grns[i](var_flat)  # (batch*time, hidden_dim)
            var_out = var_out.reshape(batch_size, time_steps, -1)
            var_outputs.append(var_out)

        var_outputs = torch.stack(var_outputs, dim=2)  # (batch, time, num_vars, hidden_dim)

        # 加权组合: ξ̃t = Σ υ(i)_t * ξ̃(i)_t
        weights_expanded = weights.unsqueeze(-1)  # (batch, time, num_vars, 1)
        combined = (var_outputs * weights_expanded).sum(dim=2)  # (batch, time, hidden_dim)

        return combined, weights


class StaticCovariateEncoder(nn.Module):
    """
    静态协变量编码器
    生成4个上下文向量: cs, ce, cc, ch
    分别用于变量筛选、时间编码、cell state、hidden state
    """
    def __init__(self, static_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.grn_cs = GRN(static_dim, hidden_dim, output_dim=hidden_dim, dropout=dropout)
        self.grn_ce = GRN(static_dim, hidden_dim, output_dim=hidden_dim, dropout=dropout)
        self.grn_cc = GRN(static_dim, hidden_dim, output_dim=hidden_dim, dropout=dropout)
        self.grn_ch = GRN(static_dim, hidden_dim, output_dim=hidden_dim, dropout=dropout)

    def forward(self, static_input):
        """static_input: (batch, static_dim)"""
        cs = self.grn_cs(static_input)  # 变量筛选上下文
        ce = self.grn_ce(static_input)  # 时间编码上下文
        cc = self.grn_cc(static_input)  # LSTM cell初始化
        ch = self.grn_ch(static_input)  # LSTM hidden初始化
        return cs, ce, cc, ch


class InterpretableMultiHeadAttention(nn.Module):
    """
    可解释的多头注意力 (论文公式13-14)
    InterpretableMultiHead(Q,K,V) = H̃ * W_H
    H̃ = (1/H) * Σ Attention(Q*W_Q^h, K*W_K^h, V*W_V)
    关键：所有头共享值权重 W_V，使注意力权重可追踪
    """
    def __init__(self, hidden_dim, num_heads, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0

        # Q和K: 每个头单独的权重
        self.W_Q = nn.Linear(hidden_dim, hidden_dim)
        self.W_K = nn.Linear(hidden_dim, hidden_dim)
        # V: 所有头共享的权重（可解释性关键）
        self.W_V = nn.Linear(hidden_dim, self.head_dim)
        # 输出投影
        self.W_H = nn.Linear(self.head_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        """
        query, key, value: (batch, time, hidden_dim)
        mask: (batch, 1, time, time) 可选的因果mask
        返回: output, attention_weights
        """
        batch_size, seq_len, _ = query.shape

        # Q,K: 多头分割
        Q = self.W_Q(query).view(batch_size, seq_len, self.num_heads, self.head_dim)
        Q = Q.permute(0, 2, 1, 3)  # (batch, heads, time, head_dim)
        K = self.W_K(key).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = K.permute(0, 2, 1, 3)

        # V: 共享权重，不分头
        V = self.W_V(value)  # (batch, time, head_dim)

        # 注意力分数
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale  # (batch, heads, time, time)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 所有头共享V进行加权
        # attn_weights: (batch, heads, time, time)
        # V: (batch, time, head_dim)
        V_expanded = V.unsqueeze(1)  # (batch, 1, time, head_dim)
        head_outputs = torch.matmul(attn_weights, V_expanded)  # (batch, heads, time, head_dim)

        # 多头平均 (论文公式14)
        H_tilde = head_outputs.mean(dim=1)  # (batch, time, head_dim)

        # 输出投影
        output = self.W_H(H_tilde)  # (batch, time, hidden_dim)

        # 返回平均注意力权重（用于可解释性）
        avg_attn_weights = attn_weights.mean(dim=1)  # (batch, time, time)

        return output, avg_attn_weights


class TemporalFusionTransformer(nn.Module):
    """
    完整TFT网络
    结构（对应论文图3从下到上）：
    1. 输入嵌入层
    2. 静态协变量编码器
    3. 变量筛选网络 (历史/未来各一个)
    4. LSTM编码器-解码器
    5. 门控跳跃连接
    6. 可解释多头注意力
    7. 位置前馈 + 门控残差
    8. 分位数输出层
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_dim = config['hidden_dim']
        self.num_past_vars = config['num_past_vars']
        self.num_future_vars = config['num_future_vars']
        self.static_dim = config['static_dim']
        self.past_steps = config['past_steps']
        self.future_steps = config['future_steps']
        self.quantiles = config.get('quantiles', [0.1, 0.5, 0.9])
        self.input_dim = config.get('input_dim', 1)

        # ---- 1. 输入嵌入层 ----
        self.past_var_embeddings = nn.ModuleList([
            nn.Linear(self.input_dim, self.hidden_dim)
            for _ in range(self.num_past_vars)
        ])
        self.future_var_embeddings = nn.ModuleList([
            nn.Linear(self.input_dim, self.hidden_dim)
            for _ in range(self.num_future_vars)
        ])
        self.static_embedding = nn.Linear(self.static_dim, self.hidden_dim)

        # ---- 2. 静态协变量编码器 ----
        self.static_encoder = StaticCovariateEncoder(
            self.hidden_dim, self.hidden_dim, config.get('dropout', 0.1)
        )

        # ---- 3. 变量筛选网络 ----
        self.past_vsn = VariableSelectionNetwork(
            self.num_past_vars, self.hidden_dim, self.hidden_dim,
            context_dim=self.hidden_dim, dropout=config.get('dropout', 0.1)
        )
        self.future_vsn = VariableSelectionNetwork(
            self.num_future_vars, self.hidden_dim, self.hidden_dim,
            context_dim=self.hidden_dim, dropout=config.get('dropout', 0.1)
        )

        # ---- 4. LSTM 编码器-解码器 ----
        self.lstm_encoder = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            batch_first=True
        )
        self.lstm_decoder = nn.LSTM(
            input_size=self.hidden_dim,
            hidden_size=self.hidden_dim,
            batch_first=True
        )

        # ---- 5. 门控跳跃连接 (编码器输出) ----
        self.post_lstm_gate = GLU(self.hidden_dim)
        self.post_lstm_norm = nn.LayerNorm(self.hidden_dim)

        # ---- 6. 可解释多头注意力 ----
        self.multihead_attn = InterpretableMultiHeadAttention(
            self.hidden_dim, config.get('num_heads', 4),
            dropout=config.get('dropout', 0.1)
        )
        self.post_attn_gate = GLU(self.hidden_dim)
        self.post_attn_norm = nn.LayerNorm(self.hidden_dim)

        # ---- 7. 位置前馈 ----
        self.pos_ff_grn = GRN(
            self.hidden_dim, self.hidden_dim,
            dropout=config.get('dropout', 0.1)
        )
        self.pos_ff_gate = GLU(self.hidden_dim)
        self.pos_ff_norm = nn.LayerNorm(self.hidden_dim)

        # ---- 8. 分位数输出层 ----
        self.quantile_outputs = nn.ModuleList([
            nn.Linear(self.hidden_dim, 1) for _ in self.quantiles
        ])

    def forward(self, past_inputs, future_inputs, static_input):
        """
        past_inputs: (batch, past_steps, num_past_vars)
        future_inputs: (batch, future_steps, num_future_vars)
        static_input: (batch, static_dim)
        """
        batch_size = past_inputs.shape[0]

        # ---- 输入嵌入 ----
        past_embedded = []
        for i in range(self.num_past_vars):
            var = past_inputs[:, :, i:i+1]  # (batch, past_steps, 1)
            emb = self.past_var_embeddings[i](var)  # (batch, past_steps, hidden_dim)
            past_embedded.append(emb)
        past_embedded = torch.stack(past_embedded, dim=2)  # (batch, past_steps, num_past_vars, hidden_dim)

        future_embedded = []
        for i in range(self.num_future_vars):
            var = future_inputs[:, :, i:i+1]
            emb = self.future_var_embeddings[i](var)
            future_embedded.append(emb)
        future_embedded = torch.stack(future_embedded, dim=2)

        # 静态嵌入
        static_emb = self.static_embedding(static_input)  # (batch, hidden_dim)

        # ---- 静态协变量编码器 ----
        cs, ce, cc, ch = self.static_encoder(static_emb)

        # ---- 变量筛选 ----
        past_selected, past_weights = self.past_vsn(past_embedded, cs)
        future_selected, future_weights = self.future_vsn(future_embedded, cs)

        # ---- LSTM 编解码器 ----
        # 初始化LSTM状态
        h0 = ch.unsqueeze(0)  # (1, batch, hidden_dim)
        c0 = cc.unsqueeze(0)

        encoder_out, (hn, cn) = self.lstm_encoder(past_selected, (h0, c0))
        decoder_out, _ = self.lstm_decoder(future_selected, (hn, cn))

        # 拼接编码器和解码器输出
        lstm_out = torch.cat([encoder_out, decoder_out], dim=1)  # (batch, total_steps, hidden_dim)
        temporal_input = torch.cat([past_selected, future_selected], dim=1)

        # ---- 门控跳跃连接 ----
        gated = self.post_lstm_gate(lstm_out)
        temporal_features = self.post_lstm_norm(temporal_input + gated)

        # ---- 可解释多头注意力 ----
        total_steps = self.past_steps + self.future_steps
        # 因果mask：每个位置只能注意到自身及之前的位置
        mask = torch.tril(torch.ones(total_steps, total_steps, device=past_inputs.device))
        mask = mask.unsqueeze(0).unsqueeze(0)

        attn_out, attn_weights = self.multihead_attn(
            temporal_features, temporal_features, temporal_features, mask
        )

        # 注意力后的门控残差
        attn_gated = self.post_attn_gate(attn_out)
        attn_features = self.post_attn_norm(temporal_features + attn_gated)

        # ---- 位置前馈 ----
        ff_out = self.pos_ff_grn(
            attn_features.reshape(-1, self.hidden_dim)
        ).reshape(batch_size, total_steps, self.hidden_dim)
        ff_gated = self.pos_ff_gate(ff_out)
        final_features = self.pos_ff_norm(attn_features + ff_gated)

        # ---- 只取未来时间步的输出 ----
        future_features = final_features[:, self.past_steps:, :]  # (batch, future_steps, hidden_dim)

        # ---- 分位数输出 ----
        quantile_preds = []
        for q_layer in self.quantile_outputs:
            q_pred = q_layer(future_features).squeeze(-1)  # (batch, future_steps)
            quantile_preds.append(q_pred)
        quantile_preds = torch.stack(quantile_preds, dim=-1)  # (batch, future_steps, num_quantiles)

        return {
            'quantile_preds': quantile_preds,
            'attention_weights': attn_weights,
            'past_var_weights': past_weights,
            'future_var_weights': future_weights,
        }


# ============================================================
# Part 2: 分位数损失函数
# ============================================================

class QuantileLoss(nn.Module):
    """
    分位数损失 (论文公式15-16)
    L_q(y, ŷ) = q*(y - ŷ)_+ + (1-q)*(ŷ - y)_+
    """
    def __init__(self, quantiles):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, predictions, targets):
        """
        predictions: (batch, future_steps, num_quantiles)
        targets: (batch, future_steps)
        """
        losses = []
        for i, q in enumerate(self.quantiles):
            pred = predictions[:, :, i]
            diff = targets - pred
            loss = torch.max(q * diff, (q - 1) * diff)
            losses.append(loss.mean())
        return sum(losses) / len(losses)


# ============================================================
# Part 3: 模拟电力交易业务日志时序数据
# ============================================================

def generate_simulated_data(df_negative, df_manual, num_days=730, seed=42):
    """
    基于负面清单和检查标准手册构造模拟时序数据

    模拟场景：电力交易平台日运行日志
    时间粒度：按天，模拟2年(730天)
    目标变量：合规风险指数 (连续值，0-1)

    特征变量：
    [历史观测输入 - 7个变量]
    - 交易操作次数 (日)
    - 结算异常次数
    - 信息披露延迟率
    - 系统登录异常次数
    - 注册审核不合格率
    - 投诉工单数
    - 历史合规风险指数

    [未来已知输入 - 5个变量]
    - 是否节假日
    - 是否月末(结算高峰)
    - 是否政策发布窗口期
    - 是否系统升级期
    - 场景聚类类别

    [静态元数据 - 3维]
    - 台区类型编码 (独热: 省级/区域/国家级)
    """
    np.random.seed(seed)

    # 时间索引
    dates = pd.date_range('2023-01-01', periods=num_days, freq='D')

    # 基于负面清单提取各分类的问题频率权重
    cat_weights = df_negative['一级分类'].value_counts(normalize=True)

    # ---- 构造未来已知变量 ----
    is_holiday = np.array([1 if d.weekday() >= 5 else 0 for d in dates], dtype=float)
    # 春节、国庆等特殊假期
    for d_idx, d in enumerate(dates):
        if (d.month == 1 and d.day >= 25) or (d.month == 2 and d.day <= 10):
            is_holiday[d_idx] = 1
        if d.month == 10 and d.day <= 7:
            is_holiday[d_idx] = 1

    is_month_end = np.array([1 if d.day >= 25 else 0 for d in dates], dtype=float)

    # 政策发布窗口期 (每季度初的2周)
    is_policy_window = np.array([
        1 if d.month in [1, 4, 7, 10] and d.day <= 14 else 0
        for d in dates
    ], dtype=float)

    # 系统升级期 (每半年一次，持续1周)
    is_system_upgrade = np.zeros(num_days)
    for d_idx, d in enumerate(dates):
        if (d.month == 3 and 15 <= d.day <= 22) or (d.month == 9 and 15 <= d.day <= 22):
            is_system_upgrade[d_idx] = 1

    # 场景聚类类别 (DBSCAN: 0=常规, 1=月末高峰, 2=政策窗口, 3=系统升级, -1=非典型)
    scenario_labels = np.zeros(num_days)
    for i in range(num_days):
        if is_system_upgrade[i]:
            scenario_labels[i] = 3
        elif is_policy_window[i]:
            scenario_labels[i] = 2
        elif is_month_end[i]:
            scenario_labels[i] = 1
        else:
            scenario_labels[i] = 0
    # 随机5%非典型
    non_typical = np.random.choice(num_days, size=int(num_days * 0.05), replace=False)
    scenario_labels[non_typical] = -1

    # ---- 构造历史观测变量 ----
    # 交易操作次数 (基础量 + 季节波动 + 月末高峰 + 噪声)
    base_ops = 500
    seasonal = 80 * np.sin(2 * np.pi * np.arange(num_days) / 365)
    month_end_boost = 200 * is_month_end
    ops_count = base_ops + seasonal + month_end_boost + np.random.normal(0, 50, num_days)
    ops_count = np.clip(ops_count, 100, 1200)

    # 结算异常次数 (月末高、政策窗口高、系统升级最高)
    settle_anomaly = (
        2 + 3 * is_month_end + 5 * is_policy_window + 8 * is_system_upgrade
        + np.random.poisson(1, num_days)
    )

    # 信息披露延迟率 (0~1, 系统升级期升高)
    disclosure_delay = (
        0.05 + 0.15 * is_system_upgrade + 0.08 * is_policy_window
        + np.random.beta(2, 20, num_days)
    )
    disclosure_delay = np.clip(disclosure_delay, 0, 1)

    # 系统登录异常次数
    login_anomaly = (
        1 + 3 * is_system_upgrade + np.random.poisson(0.5, num_days)
    )

    # 注册审核不合格率
    register_fail_rate = (
        0.03 + 0.1 * is_policy_window + np.random.beta(1, 30, num_days)
    )
    register_fail_rate = np.clip(register_fail_rate, 0, 0.5)

    # 投诉工单数
    complaints = (
        1 + 2 * is_month_end + 4 * is_system_upgrade + np.random.poisson(1, num_days)
    )

    # ---- 目标变量: 合规风险指数 ----
    # 综合多因素加权得到风险指数
    risk_index = (
        0.15 * (settle_anomaly / settle_anomaly.max()) +
        0.20 * disclosure_delay +
        0.10 * (login_anomaly / login_anomaly.max()) +
        0.15 * register_fail_rate / 0.5 +
        0.10 * (complaints / complaints.max()) +
        0.15 * is_policy_window +
        0.10 * is_system_upgrade +
        0.05 * is_month_end
    )
    # 添加自相关性（风险有惯性）
    for i in range(1, num_days):
        risk_index[i] = 0.7 * risk_index[i] + 0.3 * risk_index[i - 1]
    risk_index = (risk_index - risk_index.min()) / (risk_index.max() - risk_index.min())

    # 打包数据
    data = pd.DataFrame({
        'date': dates,
        'ops_count': ops_count,
        'settle_anomaly': settle_anomaly,
        'disclosure_delay': disclosure_delay,
        'login_anomaly': login_anomaly,
        'register_fail_rate': register_fail_rate,
        'complaints': complaints,
        'risk_index': risk_index,
        'is_holiday': is_holiday,
        'is_month_end': is_month_end,
        'is_policy_window': is_policy_window,
        'is_system_upgrade': is_system_upgrade,
        'scenario_label': scenario_labels,
    })

    # 静态元数据 (模拟台区类型: 省级)
    static_data = np.array([1, 0, 0], dtype=np.float32)  # 省级交易中心

    var_names = {
        'past': ['交易操作次数', '结算异常次数', '信息披露延迟率',
                 '系统登录异常', '注册不合格率', '投诉工单数', '历史风险指数'],
        'future': ['是否节假日', '是否月末', '是否政策窗口期',
                   '是否系统升级期', '场景聚类类别'],
        'target': '合规风险指数',
    }

    print(f"  → 生成模拟时序数据: {num_days}天, {len(var_names['past'])}个历史变量, "
          f"{len(var_names['future'])}个未来变量")
    print(f"  → 风险指数范围: [{risk_index.min():.3f}, {risk_index.max():.3f}]")

    return data, static_data, var_names


# ============================================================
# Part 3B: 真实数据构造季度时序 (策略B)
# ============================================================

def construct_real_sequences(df_negative, n_bootstrap=5, seed=42):
    """
    基于真实负面清单数据构造季度时序
    从案例来源年份(2022-2025) × 4季度 = 16步
    按二级分类聚合，Bootstrap增广
    """
    import re
    np.random.seed(seed)

    quarters = []
    for year in [2022, 2023, 2024, 2025]:
        for q in range(1, 5):
            quarters.append((year, q))
    n_steps = len(quarters)  # 16

    # 解析每条记录涉及的年份
    def parse_years(text):
        return set(re.findall(r'20\d{2}', str(text)))

    df = df_negative.copy()
    df['涉及年份'] = df['案例来源'].apply(parse_years)
    df['政策引用数'] = df['政策文件依据'].apply(lambda x: len(re.findall(r'[《]', str(x))))
    df['文本长度'] = df['具体表现'].apply(len) + df['合规风险管控点'].apply(len)

    # 按二级分类聚合
    categories = df['二级分类'].unique()
    all_sequences = []

    for cat in categories:
        cat_df = df[df['二级分类'] == cat]
        parent_cat = cat_df['一级分类'].iloc[0]
        parent_code = cat_df['一级分类编码'].iloc[0]

        # 对每个季度计算特征
        seq_past = []  # 历史观测特征
        seq_future = []  # 未来已知特征
        seq_target = []  # 目标: 风险指数

        for year, q in quarters:
            year_str = str(year)
            # 该季度活跃的问题数
            active = cat_df[cat_df['涉及年份'].apply(lambda ys: year_str in ys)]
            n_active = len(active)
            # 平均风险等级
            avg_risk = active['风险等级'].mean() if n_active > 0 else 0
            # 平均政策引用数
            avg_policy = active['政策引用数'].mean() if n_active > 0 else 0
            # 文本复杂度
            avg_text_len = active['文本长度'].mean() if n_active > 0 else 0
            # 累计问题数
            cumulative = len(cat_df[cat_df['涉及年份'].apply(
                lambda ys: any(int(y) <= year for y in ys if y.isdigit())
            )])

            # 历史观测特征 (5个)
            seq_past.append([
                n_active,                    # 活跃问题数
                avg_risk,                    # 平均风险等级
                avg_policy,                  # 平均政策引用数
                avg_text_len / 100.0,        # 归一化文本复杂度
                cumulative,                  # 累计问题数
            ])

            # 未来已知特征 (3个)
            is_policy_quarter = 1 if q in [1, 3] else 0  # Q1/Q3是典型政策发布季
            seq_future.append([
                is_policy_quarter,
                q / 4.0,                     # 季度归一化
                year - 2022,                 # 年份偏移
            ])

            # 目标: 综合风险指数 (归一化到0-1)
            risk_index = (n_active * 0.3 + avg_risk * 0.4 + avg_policy * 0.05 + cumulative * 0.01)
            seq_target.append(risk_index)

        # 归一化目标到0-1
        target_arr = np.array(seq_target)
        t_max = target_arr.max() if target_arr.max() > 0 else 1
        target_arr = target_arr / t_max

        # 静态变量: 一级分类编码(one-hot 10维) + 二级分类序号
        static = np.zeros(11)
        static[min(int(parent_code), 9)] = 1.0
        static[10] = hash(cat) % 38 / 38.0

        record = {
            'category': cat,
            'parent_category': parent_cat,
            'past': np.array(seq_past),       # (16, 5)
            'future': np.array(seq_future),   # (16, 3)
            'target': target_arr,             # (16,)
            'static': static,                 # (11,)
        }
        all_sequences.append(record)

    # Bootstrap增广
    original_count = len(all_sequences)
    augmented = list(all_sequences)
    for _ in range(n_bootstrap - 1):
        for seq in all_sequences:
            new_seq = dict(seq)
            # 添加小噪声
            noise_past = np.random.normal(0, 0.05, seq['past'].shape)
            noise_target = np.random.normal(0, 0.03, seq['target'].shape)
            new_seq['past'] = np.clip(seq['past'] + noise_past, 0, None)
            new_seq['target'] = np.clip(seq['target'] + noise_target, 0, 1)
            new_seq['category'] = seq['category'] + f'_aug'
            augmented.append(new_seq)

    # 转为DataFrame格式（展平为长表）
    rows = []
    for seq in augmented:
        for t in range(n_steps):
            row = {
                'category': seq['category'],
                'time_step': t,
                'year': quarters[t][0],
                'quarter': quarters[t][1],
            }
            for j, name in enumerate(['活跃问题数', '平均风险', '平均政策引用', '文本复杂度', '累计问题数']):
                row[name] = seq['past'][t, j]
            for j, name in enumerate(['是否政策季', '季度归一化', '年份偏移']):
                row[name] = seq['future'][t, j]
            row['risk_index'] = seq['target'][t]
            rows.append(row)

    data_df = pd.DataFrame(rows)

    past_cols = ['活跃问题数', '平均风险', '平均政策引用', '文本复杂度', '累计问题数']
    future_cols = ['是否政策季', '季度归一化', '年份偏移']

    var_names = {
        'past': past_cols,
        'future': future_cols,
    }

    print(f"  → 真实数据构造: {original_count}个二级分类 × {n_steps}步 = {original_count * n_steps}条")
    print(f"  → Bootstrap增广后: {len(augmented)}条序列, 共{len(data_df)}行")

    return augmented, data_df, var_names


class RealSequenceDataset(Dataset):
    """真实季度序列数据集（整条序列而非滑窗）"""
    def __init__(self, sequences, past_steps, future_steps):
        self.sequences = sequences
        self.past_steps = past_steps
        self.future_steps = future_steps
        # 每条序列可以产生多个滑窗样本
        self.samples = []
        for seq in sequences:
            T = len(seq['target'])
            for start in range(T - past_steps - future_steps + 1):
                self.samples.append((seq, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, start = self.samples[idx]
        past = seq['past'][start:start + self.past_steps]
        future = seq['future'][start + self.past_steps:start + self.past_steps + self.future_steps]
        target = seq['target'][start + self.past_steps:start + self.past_steps + self.future_steps]
        static = seq['static']

        # z-score标准化past
        past = past.astype(np.float32)
        p_mean = past.mean(axis=0)
        p_std = past.std(axis=0) + 1e-8
        past = (past - p_mean) / p_std

        return (
            torch.FloatTensor(past),
            torch.FloatTensor(future.astype(np.float32)),
            torch.FloatTensor(static.astype(np.float32)),
            torch.FloatTensor(target.astype(np.float32)),
        )


# ============================================================
# Part 4: 数据集类
# ============================================================

class TimeSeriesDataset(Dataset):
    """时序滑窗数据集"""
    def __init__(self, data, static_data, past_steps, future_steps,
                 past_cols, future_cols, target_col):
        self.past_steps = past_steps
        self.future_steps = future_steps
        self.static = torch.FloatTensor(static_data)

        # 标准化
        self.past_data = data[past_cols].values.astype(np.float32)
        self.future_data = data[future_cols].values.astype(np.float32)
        self.target = data[target_col].values.astype(np.float32)

        # z-score标准化历史变量
        self.past_mean = self.past_data.mean(axis=0)
        self.past_std = self.past_data.std(axis=0) + 1e-8
        self.past_data = (self.past_data - self.past_mean) / self.past_std

        self.n_samples = len(data) - past_steps - future_steps + 1

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        past = self.past_data[idx:idx + self.past_steps]
        future = self.future_data[idx + self.past_steps:idx + self.past_steps + self.future_steps]
        target = self.target[idx + self.past_steps:idx + self.past_steps + self.future_steps]
        return (
            torch.FloatTensor(past),
            torch.FloatTensor(future),
            self.static,
            torch.FloatTensor(target),
        )


# ============================================================
# Part 5: 评价指标 (论文公式17-19)
# ============================================================

def compute_pinaw(upper, lower, y_range):
    """预测区间平均宽度 PINAW (公式17)"""
    widths = upper - lower
    return widths.mean() / y_range


def compute_mape(pred, actual):
    """平均绝对百分比误差 MAPE (公式18)"""
    mask = actual != 0
    if mask.sum() == 0:
        return 0
    return (np.abs(pred[mask] - actual[mask]) / np.abs(actual[mask])).mean() * 100


def compute_picp(upper, lower, actual):
    """预测区间覆盖概率 PICP"""
    covered = ((actual >= lower) & (actual <= upper)).mean()
    return covered * 100


# ============================================================
# Part 6: 训练与预测主流程
# ============================================================

def train_tft(model, train_loader, val_loader, config):
    """训练TFT模型"""
    device = torch.device('cpu')
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    criterion = QuantileLoss(config['quantiles'])

    best_val_loss = float('inf')
    best_state = None
    train_losses, val_losses = [], []

    print(f"\n  开始训练TFT模型 (epochs={config['epochs']})...")
    for epoch in range(config['epochs']):
        # 训练
        model.train()
        epoch_loss = 0
        for past, future, static, target in train_loader:
            past, future, static, target = (
                past.to(device), future.to(device),
                static.to(device), target.to(device)
            )
            optimizer.zero_grad()
            output = model(past, future, static)
            loss = criterion(output['quantile_preds'], target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / max(len(train_loader), 1)
        train_losses.append(avg_train_loss)

        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for past, future, static, target in val_loader:
                past, future, static, target = (
                    past.to(device), future.to(device),
                    static.to(device), target.to(device)
                )
                output = model(past, future, static)
                loss = criterion(output['quantile_preds'], target)
                val_loss += loss.item()
        avg_val_loss = val_loss / max(len(val_loader), 1)
        val_losses.append(avg_val_loss)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{config['epochs']}: "
                  f"train_loss={avg_train_loss:.6f}, val_loss={avg_val_loss:.6f}")

    model.load_state_dict(best_state)
    print(f"  → 训练完成, 最优验证loss={best_val_loss:.6f}")

    # 训练损失曲线
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label='训练损失', color='#e74c3c')
    ax.plot(val_losses, label='验证损失', color='#3498db')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('分位数损失', fontsize=12)
    ax.set_title('TFT模型训练过程', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, '10_tft_training_loss.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return model, train_losses, val_losses


def predict_and_evaluate(model, test_loader, config, data, past_steps):
    """TFT模型预测与评价"""
    device = torch.device('cpu')
    model.eval()

    all_preds = []
    all_targets = []
    all_attn_weights = []
    all_past_var_weights = []
    all_future_var_weights = []

    with torch.no_grad():
        for past, future, static, target in test_loader:
            past, future, static, target = (
                past.to(device), future.to(device),
                static.to(device), target.to(device)
            )
            output = model(past, future, static)
            all_preds.append(output['quantile_preds'].cpu().numpy())
            all_targets.append(target.cpu().numpy())
            all_attn_weights.append(output['attention_weights'].cpu().numpy())
            all_past_var_weights.append(output['past_var_weights'].cpu().numpy())
            all_future_var_weights.append(output['future_var_weights'].cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    attn_weights = np.concatenate(all_attn_weights, axis=0)
    past_var_weights = np.concatenate(all_past_var_weights, axis=0)
    future_var_weights = np.concatenate(all_future_var_weights, axis=0)

    # 取第一个预测步的结果
    p10 = preds[:, 0, 0]
    p50 = preds[:, 0, 1]
    p90 = preds[:, 0, 2]
    actual = targets[:, 0]

    # 确保分位数顺序 (P10 <= P50 <= P90)
    p10_sorted = np.minimum(p10, p50)
    p90_sorted = np.maximum(p90, p50)

    # 评价指标
    y_range = actual.max() - actual.min() + 1e-8
    pinaw = compute_pinaw(p90_sorted, p10_sorted, y_range)
    mape = compute_mape(p50, actual)
    picp = compute_picp(p90_sorted, p10_sorted, actual)

    print(f"\n  [TFT预测评价指标]")
    print(f"    PINAW (区间宽度): {pinaw:.4f}")
    print(f"    MAPE (点预测误差): {mape:.2f}%")
    print(f"    PICP (区间覆盖率): {picp:.1f}%")

    return {
        'p10': p10_sorted, 'p50': p50, 'p90': p90_sorted,
        'actual': actual,
        'pinaw': pinaw, 'mape': mape, 'picp': picp,
        'attn_weights': attn_weights,
        'past_var_weights': past_var_weights,
        'future_var_weights': future_var_weights,
        'all_preds': preds, 'all_targets': targets,
    }


# ============================================================
# Part 7: 可解释性分析与可视化
# ============================================================

def plot_results(results, var_names, config):
    """绘制完整的TFT结果可视化"""

    # --- 图10: 区间预测结果 ---
    n_show = min(200, len(results['actual']))
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(n_show)
    ax.fill_between(x, results['p10'][:n_show], results['p90'][:n_show],
                     alpha=0.3, color='#3498db', label='P10-P90预测区间')
    ax.plot(x, results['p50'][:n_show], color='#e74c3c', linewidth=1.5, label='P50点预测')
    ax.plot(x, results['actual'][:n_show], color='black', linewidth=1, alpha=0.7, label='真实值')
    ax.set_xlabel('时间步 (天)', fontsize=12)
    ax.set_ylabel('合规风险指数', fontsize=12)
    ax.set_title(f'TFT合规风险区间预测 (PINAW={results["pinaw"]:.4f}, '
                 f'MAPE={results["mape"]:.1f}%, PICP={results["picp"]:.1f}%)', fontsize=13)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.2)
    plt.savefig(os.path.join(RESULTS_DIR, '11_tft_interval_prediction.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # --- 图11: 变量贡献度分析 (论文图9/10) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 未来变量贡献度
    future_w = results['future_var_weights'].mean(axis=(0, 1))  # (num_future_vars,)
    future_names = var_names['future']
    colors_f = plt.cm.Set2(np.linspace(0, 1, len(future_names)))
    axes[0].barh(range(len(future_names)), future_w, color=colors_f)
    axes[0].set_yticks(range(len(future_names)))
    axes[0].set_yticklabels(future_names, fontsize=11)
    axes[0].set_xlabel('变量筛选权重', fontsize=12)
    axes[0].set_title('未来已知输入变量对输出的贡献度', fontsize=13)
    for i, v in enumerate(future_w):
        axes[0].text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=10)

    # 过去变量贡献度
    past_w = results['past_var_weights'].mean(axis=(0, 1))
    past_names = var_names['past']
    colors_p = plt.cm.Set3(np.linspace(0, 1, len(past_names)))
    axes[1].barh(range(len(past_names)), past_w, color=colors_p)
    axes[1].set_yticks(range(len(past_names)))
    axes[1].set_yticklabels(past_names, fontsize=11)
    axes[1].set_xlabel('变量筛选权重', fontsize=12)
    axes[1].set_title('过去输入变量对输出的贡献度', fontsize=13)
    for i, v in enumerate(past_w):
        axes[1].text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '12_tft_variable_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # --- 图12: 注意力权重热力图 ---
    avg_attn = results['attn_weights'].mean(axis=0)  # (total_steps, total_steps)
    past_steps = config['past_steps']
    future_steps = config['future_steps']
    total = past_steps + future_steps

    fig, ax = plt.subplots(figsize=(10, 8))
    import seaborn as sns
    sns.heatmap(avg_attn[:total, :total], cmap='YlOrRd', ax=ax)
    ax.axhline(y=past_steps, color='blue', linestyle='--', linewidth=1.5, label='历史|未来分界线')
    ax.axvline(x=past_steps, color='blue', linestyle='--', linewidth=1.5)
    ax.set_xlabel('Key 时间步', fontsize=12)
    ax.set_ylabel('Query 时间步', fontsize=12)
    ax.set_title('可解释多头注意力权重 (平均)', fontsize=14)
    ax.legend()
    plt.savefig(os.path.join(RESULTS_DIR, '13_tft_attention_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # --- 图13: 不同场景下的预测对比 ---
    fig, ax = plt.subplots(figsize=(10, 5))
    # 多步预测的MAPE随步长变化
    all_preds = results['all_preds']  # (n_samples, future_steps, 3)
    all_targets = results['all_targets']  # (n_samples, future_steps)
    steps = all_preds.shape[1]
    mape_by_step = []
    for s in range(steps):
        p50_s = all_preds[:, s, 1]
        actual_s = all_targets[:, s]
        mape_s = compute_mape(p50_s, actual_s)
        mape_by_step.append(mape_s)

    ax.plot(range(1, steps + 1), mape_by_step, 'ro-', linewidth=2, markersize=6)
    ax.set_xlabel('预测步长 (天)', fontsize=12)
    ax.set_ylabel('MAPE (%)', fontsize=12)
    ax.set_title('TFT多步预测精度变化', fontsize=14)
    ax.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, '14_tft_multistep_mape.png'), dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  → 已保存4张TFT可视化图表到 {RESULTS_DIR}/")


# ============================================================
# Part 8: 主函数
# ============================================================

def run_tft(df_negative=None, df_manual=None):
    """运行TFT完整流程：策略A(模拟时序) + 策略B(真实数据季度时序) 对比"""
    print("=" * 60)
    print("  TFT (Temporal Fusion Transformer) 合规风险预测")
    print("  复刻论文：基于多场景聚类和可解释TFT的净负荷区间预测")
    print("=" * 60)

    # 加载数据（如果没传入则自行加载）
    if df_negative is None or df_manual is None:
        from data_preprocessing import preprocess_all
        preprocessed = preprocess_all()
        df_negative = preprocessed['df_negative']
        df_manual = preprocessed['df_manual']

    all_results = {}

    # ===== 策略A: 模拟730天时序 =====
    print("\n" + "-" * 50)
    print("  【策略A】模拟电力交易业务日志时序 (730天)")
    print("-" * 50)

    print("\n[A-1/4] 构造模拟时序数据...")
    data_a, static_a, var_names_a = generate_simulated_data(df_negative, df_manual)

    config_a = {
        'hidden_dim': 32, 'num_past_vars': 7, 'num_future_vars': 5,
        'static_dim': 3, 'past_steps': 30, 'future_steps': 7,
        'input_dim': 1, 'num_heads': 4, 'dropout': 0.1,
        'quantiles': [0.1, 0.5, 0.9], 'lr': 0.001, 'epochs': 50, 'batch_size': 32,
    }

    past_cols_a = ['ops_count', 'settle_anomaly', 'disclosure_delay',
                   'login_anomaly', 'register_fail_rate', 'complaints', 'risk_index']
    future_cols_a = ['is_holiday', 'is_month_end', 'is_policy_window',
                     'is_system_upgrade', 'scenario_label']

    n = len(data_a)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train_ds_a = TimeSeriesDataset(data_a.iloc[:train_end].reset_index(drop=True), static_a,
                                    config_a['past_steps'], config_a['future_steps'],
                                    past_cols_a, future_cols_a, 'risk_index')
    val_ds_a = TimeSeriesDataset(data_a.iloc[:val_end].reset_index(drop=True), static_a,
                                  config_a['past_steps'], config_a['future_steps'],
                                  past_cols_a, future_cols_a, 'risk_index')
    test_ds_a = TimeSeriesDataset(data_a.reset_index(drop=True), static_a,
                                   config_a['past_steps'], config_a['future_steps'],
                                   past_cols_a, future_cols_a, 'risk_index')

    train_loader_a = DataLoader(train_ds_a, batch_size=config_a['batch_size'], shuffle=True)
    val_loader_a = DataLoader(val_ds_a, batch_size=config_a['batch_size'])
    test_loader_a = DataLoader(test_ds_a, batch_size=config_a['batch_size'])

    print(f"\n[A-2/4] 数据集: 训练{len(train_ds_a)}, 验证{len(val_ds_a)}, 测试{len(test_ds_a)}")

    print(f"\n[A-3/4] 构建TFT模型...")
    model_a = TemporalFusionTransformer(config_a)
    print(f"  → 参数量: {sum(p.numel() for p in model_a.parameters()):,}")

    model_a, train_losses_a, val_losses_a = train_tft(model_a, train_loader_a, val_loader_a, config_a)

    print(f"\n[A-4/4] 预测与评估...")
    results_a = predict_and_evaluate(model_a, test_loader_a, config_a, data_a, config_a['past_steps'])
    results_a['train_losses'] = train_losses_a
    results_a['val_losses'] = val_losses_a
    plot_results(results_a, var_names_a, config_a)

    all_results['策略A'] = {
        'PINAW': results_a['pinaw'], 'MAPE': results_a['mape'], 'PICP': results_a['picp']
    }
    print(f"\n  策略A: PINAW={results_a['pinaw']:.4f}, MAPE={results_a['mape']:.1f}%, PICP={results_a['picp']:.1f}%")

    # 保存策略A数据
    data_a.to_csv(os.path.join(RESULTS_DIR, 'tft_策略A_timeseries.csv'),
                  index=False, encoding='utf-8-sig')

    # ===== 策略B: 真实数据季度时序 =====
    print("\n" + "-" * 50)
    print("  【策略B】真实数据构造季度时序")
    print("-" * 50)

    print("\n[B-1/4] 构造真实数据季度序列...")
    sequences_b, data_df_b, var_names_b = construct_real_sequences(df_negative, n_bootstrap=8)

    config_b = {
        'hidden_dim': 16, 'num_past_vars': 5, 'num_future_vars': 3,
        'static_dim': 11, 'past_steps': 8, 'future_steps': 4,
        'input_dim': 1, 'num_heads': 2, 'dropout': 0.2,
        'quantiles': [0.1, 0.5, 0.9], 'lr': 0.005, 'epochs': 80, 'batch_size': 16,
    }

    # 划分序列 8:1:1
    np.random.seed(42)
    indices = np.random.permutation(len(sequences_b))
    n_train = int(len(indices) * 0.8)
    n_val = int(len(indices) * 0.9)

    train_seqs = [sequences_b[i] for i in indices[:n_train]]
    val_seqs = [sequences_b[i] for i in indices[:n_val]]
    test_seqs = [sequences_b[i] for i in indices]

    train_ds_b = RealSequenceDataset(train_seqs, config_b['past_steps'], config_b['future_steps'])
    val_ds_b = RealSequenceDataset(val_seqs, config_b['past_steps'], config_b['future_steps'])
    test_ds_b = RealSequenceDataset(test_seqs, config_b['past_steps'], config_b['future_steps'])

    print(f"\n[B-2/4] 数据集: 训练{len(train_ds_b)}, 验证{len(val_ds_b)}, 测试{len(test_ds_b)}")

    if len(train_ds_b) > 0 and len(test_ds_b) > 0:
        train_loader_b = DataLoader(train_ds_b, batch_size=config_b['batch_size'], shuffle=True)
        val_loader_b = DataLoader(val_ds_b, batch_size=config_b['batch_size'])
        test_loader_b = DataLoader(test_ds_b, batch_size=config_b['batch_size'])

        print(f"\n[B-3/4] 构建TFT模型 (小规模)...")
        model_b = TemporalFusionTransformer(config_b)
        print(f"  → 参数量: {sum(p.numel() for p in model_b.parameters()):,}")

        model_b, train_losses_b, val_losses_b = train_tft(model_b, train_loader_b, val_loader_b, config_b)

        print(f"\n[B-4/4] 预测与评估...")
        # 收集预测结果
        model_b.eval()
        all_preds_b, all_targets_b = [], []
        all_attn_b, all_past_w_b, all_future_w_b = [], [], []
        with torch.no_grad():
            for past, future, static, target in test_loader_b:
                output = model_b(past, future, static)
                all_preds_b.append(output['quantile_preds'].numpy())
                all_targets_b.append(target.numpy())
                if 'attention_weights' in output:
                    all_attn_b.append(output['attention_weights'].numpy())
                if 'past_var_weights' in output:
                    all_past_w_b.append(output['past_var_weights'].numpy())
                if 'future_var_weights' in output:
                    all_future_w_b.append(output['future_var_weights'].numpy())

        all_preds_b = np.concatenate(all_preds_b, axis=0)
        all_targets_b = np.concatenate(all_targets_b, axis=0)

        p10_b = all_preds_b[:, :, 0].flatten()
        p50_b = all_preds_b[:, :, 1].flatten()
        p90_b = all_preds_b[:, :, 2].flatten()
        actual_b = all_targets_b.flatten()
        y_range_b = actual_b.max() - actual_b.min() + 1e-8

        pinaw_b = compute_pinaw(p90_b, p10_b, y_range_b)
        mape_b = compute_mape(p50_b, actual_b)
        picp_b = compute_picp(p90_b, p10_b, actual_b)

        all_results['策略B'] = {'PINAW': pinaw_b, 'MAPE': mape_b, 'PICP': picp_b}
        print(f"\n  策略B: PINAW={pinaw_b:.4f}, MAPE={mape_b:.1f}%, PICP={picp_b:.1f}%")

        # 策略B可视化: 变量重要性
        if all_past_w_b:
            past_weights = np.concatenate(all_past_w_b, axis=0).mean(axis=(0, 1))
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(var_names_b['past'], past_weights[:len(var_names_b['past'])], color='teal')
            ax.set_xlabel('变量选择权重', fontsize=12)
            ax.set_title('策略B: 真实数据 - 历史变量重要性', fontsize=14)
            plt.tight_layout()
            plt.savefig(os.path.join(RESULTS_DIR, '15_tft_real_var_importance.png'), dpi=150, bbox_inches='tight')
            plt.close()
    else:
        print("  → 策略B数据量不足，跳过训练")
        all_results['策略B'] = {'PINAW': 0, 'MAPE': 0, 'PICP': 0}

    # 保存策略B数据
    data_df_b.to_csv(os.path.join(RESULTS_DIR, 'tft_策略B_timeseries.csv'),
                     index=False, encoding='utf-8-sig')

    # ===== 策略对比图 =====
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ['PINAW', 'MAPE(%)/10', 'PICP(%)']
    a_vals = [all_results['策略A']['PINAW'],
              all_results['策略A']['MAPE'] / 10,
              all_results['策略A']['PICP']]
    b_vals = [all_results['策略B']['PINAW'],
              all_results['策略B']['MAPE'] / 10,
              all_results['策略B']['PICP']]

    x = np.arange(len(metrics))
    w = 0.35
    bars1 = ax.bar(x - w / 2, a_vals, w, label='策略A: 模拟时序', color='#e74c3c')
    bars2 = ax.bar(x + w / 2, b_vals, w, label='策略B: 真实数据', color='#3498db')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel('指标值', fontsize=12)
    ax.set_title('TFT双策略对比', fontsize=14)
    ax.legend()
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '16_tft_strategy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ===== 保存CSV结果 =====
    # 策略A预测结果
    pred_df_a = pd.DataFrame({
        'actual': results_a['actual'],
        'p10': results_a['p10'],
        'p50': results_a['p50'],
        'p90': results_a['p90'],
    })
    pred_df_a.to_csv(os.path.join(RESULTS_DIR, 'tft_predictions_A.csv'),
                     index=False, encoding='utf-8-sig')

    # 变量重要性
    if 'past_var_weights' in results_a and results_a['past_var_weights'] is not None:
        past_w = results_a['past_var_weights']
        if isinstance(past_w, np.ndarray) and past_w.ndim >= 2:
            w_mean = past_w.reshape(-1, past_w.shape[-1]).mean(axis=0)
        else:
            w_mean = past_w
        n_vars = min(len(w_mean), len(var_names_a['past']))
        var_imp_df = pd.DataFrame({
            'variable': var_names_a['past'][:n_vars],
            'weight': w_mean[:n_vars],
        })
        var_imp_df.to_csv(os.path.join(RESULTS_DIR, 'tft_variable_importance.csv'),
                          index=False, encoding='utf-8-sig')

    # 对比表
    comparison_df = pd.DataFrame(all_results).T
    comparison_df.to_csv(os.path.join(RESULTS_DIR, 'tft_strategy_comparison.csv'),
                         encoding='utf-8-sig')

    print(f"\n  → CSV结果已保存到 {RESULTS_DIR}/")

    print("\n" + "=" * 60)
    print("  TFT分析完成！")
    print(f"  策略A: PINAW={all_results['策略A']['PINAW']:.4f}, "
          f"MAPE={all_results['策略A']['MAPE']:.1f}%, "
          f"PICP={all_results['策略A']['PICP']:.1f}%")
    print(f"  策略B: PINAW={all_results['策略B']['PINAW']:.4f}, "
          f"MAPE={all_results['策略B']['MAPE']:.1f}%, "
          f"PICP={all_results['策略B']['PICP']:.1f}%")
    print("=" * 60)

    return all_results


if __name__ == '__main__':
    run_tft()
