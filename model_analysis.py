"""
核心算法模型模块
包含：BERT语义编码、聚类分析、跨源盲区挖掘、XGBoost风险预测、
      Isolation Forest异常检测、SHAP可解释性分析、知识库动态更新
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, classification_report, confusion_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import IsolationForest, GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy.sparse import issparse, hstack, csr_matrix
import shap

warnings.filterwarnings('ignore')

# 中文字体设置
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

RESULTS_DIR = 'results'


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


# ===================== 1. BERT 语义编码 =====================

def bert_encode(texts, batch_size=16):
    """使用 bert-base-chinese 编码文本为768维语义向量"""
    from transformers import BertTokenizer, BertModel
    import torch

    print("  加载 bert-base-chinese 模型...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    model = BertModel.from_pretrained('bert-base-chinese', output_attentions=True)
    model.eval()

    all_embeddings = []
    all_attentions = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=True,
            max_length=256, return_tensors='pt'
        )
        with torch.no_grad():
            outputs = model(**encoded)

        # CLS token 作为句向量
        cls_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
        all_embeddings.append(cls_embeddings)

        # 保存最后一层注意力权重（用于关键词提取）
        last_attn = outputs.attentions[-1].mean(dim=1)  # 多头平均
        all_attentions.append((last_attn, encoded['input_ids'], tokenizer))

    embeddings = np.vstack(all_embeddings)
    print(f"  → BERT编码完成，向量维度: {embeddings.shape}")
    return embeddings, all_attentions


def extract_attention_keywords(texts, all_attentions, top_k=5):
    """基于Attention权重提取每条文本的关键风险词"""
    from transformers import BertTokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')

    keywords_list = []
    text_idx = 0
    for attn_batch, input_ids_batch, _ in all_attentions:
        for j in range(attn_batch.shape[0]):
            # CLS token 对其他token的注意力
            attn_weights = attn_batch[j, 0, :].numpy()
            tokens = tokenizer.convert_ids_to_tokens(input_ids_batch[j].tolist())

            # 过滤特殊token和标点符号
            import re as _re
            token_attn = []
            for k, (token, weight) in enumerate(zip(tokens, attn_weights)):
                if (token not in ['[CLS]', '[SEP]', '[PAD]']
                    and not token.startswith('##')
                    and _re.search(r'[\u4e00-\u9fff]{1,}', token)):  # 只保留含中文的token
                    token_attn.append((token, weight))

            # 取top_k
            token_attn.sort(key=lambda x: x[1], reverse=True)
            keywords = [t[0] for t in token_attn[:top_k]]
            keywords_list.append(keywords)
            text_idx += 1

    return keywords_list


# ===================== 2. 聚类分析 =====================

def clustering_analysis(embeddings, df, method='both'):
    """
    KMeans + DBSCAN 聚类分析
    通过轮廓系数确定最优K值
    """
    ensure_results_dir()
    print("\n  [聚类分析] KMeans最优K值搜索...")

    # KMeans: 轮廓系数选最优K
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    k_range = range(3, min(12, len(embeddings) // 5))
    silhouette_scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(embeddings_scaled)
        score = silhouette_score(embeddings_scaled, labels)
        silhouette_scores.append(score)
        print(f"    K={k}, 轮廓系数={score:.4f}")

    best_k = list(k_range)[np.argmax(silhouette_scores)]
    print(f"  → 最优K={best_k}, 轮廓系数={max(silhouette_scores):.4f}")

    # 用最优K重新聚类
    km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    km_labels = km_best.fit_predict(embeddings_scaled)

    # DBSCAN
    print("\n  [聚类分析] DBSCAN密度聚类...")
    dbscan = DBSCAN(eps=1.5, min_samples=3)
    db_labels = dbscan.fit_predict(embeddings_scaled)
    n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise = (db_labels == -1).sum()
    print(f"  → DBSCAN发现 {n_clusters_db} 个簇, {n_noise} 个噪声点（潜在异常）")

    # 可视化 - 用PCA降到2维
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # KMeans结果
    scatter1 = axes[0].scatter(coords[:, 0], coords[:, 1], c=km_labels,
                                cmap='tab10', alpha=0.7, s=50)
    axes[0].set_title(f'KMeans聚类 (K={best_k})', fontsize=14)
    axes[0].set_xlabel('PCA维度1')
    axes[0].set_ylabel('PCA维度2')
    plt.colorbar(scatter1, ax=axes[0], label='簇编号')

    # DBSCAN结果
    scatter2 = axes[1].scatter(coords[:, 0], coords[:, 1], c=db_labels,
                                cmap='tab10', alpha=0.7, s=50)
    axes[1].set_title(f'DBSCAN聚类 (簇数={n_clusters_db})', fontsize=14)
    axes[1].set_xlabel('PCA维度1')
    axes[1].set_ylabel('PCA维度2')
    plt.colorbar(scatter2, ax=axes[1], label='簇编号')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '1_clustering_results.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 轮廓系数曲线
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), silhouette_scores, 'bo-', linewidth=2)
    ax.axvline(x=best_k, color='r', linestyle='--', label=f'最优K={best_k}')
    ax.set_xlabel('聚类数K', fontsize=12)
    ax.set_ylabel('轮廓系数', fontsize=12)
    ax.set_title('KMeans轮廓系数随K值变化', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig(os.path.join(RESULTS_DIR, '2_silhouette_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 各聚类的分类分布分析
    print("\n  [聚类分析] 各簇合规问题分布:")
    df_cluster = df.copy()
    df_cluster['KMeans簇'] = km_labels
    for cluster_id in range(best_k):
        cluster_data = df_cluster[df_cluster['KMeans簇'] == cluster_id]
        top_categories = cluster_data['一级分类'].value_counts().head(3)
        cats_str = ', '.join([f"{cat}({cnt})" for cat, cnt in top_categories.items()])
        print(f"    簇{cluster_id} ({len(cluster_data)}条): {cats_str}")

    return {
        'km_labels': km_labels,
        'db_labels': db_labels,
        'best_k': best_k,
        'embeddings_scaled': embeddings_scaled,
        'pca_coords': coords,
    }


# ===================== 3. 跨源盲区挖掘 =====================

def cross_source_gap_analysis(df_negative, df_manual, embeddings_negative, tfidf_model):
    """
    负面清单 vs 检查标准手册 的语义匹配
    找出标准未覆盖的潜在风险点
    """
    ensure_results_dir()
    print("\n  [跨源盲区挖掘] 计算负面清单与检查标准的语义相似度...")

    # 用TF-IDF对检查标准编码
    manual_tfidf = tfidf_model.transform(df_manual['分词文本'])
    negative_tfidf = tfidf_model.transform(df_negative['分词文本'])

    # 计算相似度矩阵
    sim_matrix = cosine_similarity(negative_tfidf, manual_tfidf)

    # 每条负面清单与最匹配的检查标准的相似度
    max_sim = sim_matrix.max(axis=1)
    best_match_idx = sim_matrix.argmax(axis=1)

    # 找出低匹配度的项（潜在盲区）
    threshold = np.percentile(max_sim, 25)  # 低于25%分位
    gap_indices = np.where(max_sim < threshold)[0]

    print(f"  → 相似度阈值(25%分位): {threshold:.4f}")
    print(f"  → 发现 {len(gap_indices)} 个潜在覆盖盲区:")

    gap_items = []
    for idx in gap_indices[:10]:  # 展示前10个
        item = {
            '序号': df_negative.iloc[idx]['序号'],
            '一级分类': df_negative.iloc[idx]['一级分类'],
            '二级分类': df_negative.iloc[idx]['二级分类'],
            '具体表现': df_negative.iloc[idx]['具体表现'][:60] + '...',
            '最大匹配度': f"{max_sim[idx]:.4f}",
        }
        gap_items.append(item)
        print(f"    [{item['一级分类']}-{item['二级分类']}] 匹配度={item['最大匹配度']}")

    # 相似度热力图（取前20x20子集展示）
    n_show = min(20, sim_matrix.shape[0], sim_matrix.shape[1])
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(sim_matrix[:n_show, :n_show], cmap='YlOrRd', ax=ax,
                xticklabels=[f"检查{i+1}" for i in range(n_show)],
                yticklabels=[f"问题{i+1}" for i in range(n_show)])
    ax.set_title('负面清单与检查标准 语义相似度热力图', fontsize=14)
    ax.set_xlabel('检查标准手册事项')
    ax.set_ylabel('负面清单问题')
    plt.savefig(os.path.join(RESULTS_DIR, '3_cross_source_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 匹配度分布直方图
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(max_sim, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(x=threshold, color='red', linestyle='--', label=f'盲区阈值={threshold:.3f}')
    ax.set_xlabel('最大匹配度', fontsize=12)
    ax.set_ylabel('频数', fontsize=12)
    ax.set_title('负面清单与检查标准最大匹配度分布', fontsize=14)
    ax.legend()
    plt.savefig(os.path.join(RESULTS_DIR, '4_gap_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return {
        'sim_matrix': sim_matrix,
        'max_sim': max_sim,
        'gap_indices': gap_indices,
        'gap_items': gap_items,
        'threshold': threshold,
    }


# ===================== 4. GradientBoosting 风险预测 + SHAP =====================

def risk_prediction(df_negative, tfidf_matrix):
    """
    GradientBoosting + RandomForest + Logistic Regression 风险等级预测
    SHAP可解释性分析
    """
    ensure_results_dir()
    print("\n  [风险预测] 构建 GradientBoosting + RandomForest + 逻辑回归模型...")

    # 准备特征
    cat_features = df_negative[['一级分类编码', '二级分类编码']].values
    if issparse(tfidf_matrix):
        X = hstack([tfidf_matrix, csr_matrix(cat_features)])
    else:
        X = np.hstack([tfidf_matrix, cat_features])
    y = df_negative['风险等级'].values

    # 转换为密集矩阵（数据量小，可以接受）
    if issparse(X):
        X_dense = X.toarray()
    else:
        X_dense = X

    # 特征名
    feature_names = [f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])] + ['一级分类编码', '二级分类编码']

    # GradientBoosting
    gb_model = GradientBoostingClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.1,
        random_state=42
    )

    # RandomForest
    rf_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, random_state=42
    )

    # 交叉验证
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gb_scores = cross_val_score(gb_model, X_dense, y, cv=cv, scoring='accuracy')
    print(f"  → GradientBoosting 5折交叉验证准确率: {gb_scores.mean():.4f} ± {gb_scores.std():.4f}")

    rf_scores = cross_val_score(rf_model, X_dense, y, cv=cv, scoring='accuracy')
    print(f"  → RandomForest 5折交叉验证准确率: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")

    # 逻辑回归对比
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_scores = cross_val_score(lr_model, X_dense, y, cv=cv, scoring='accuracy')
    print(f"  → 逻辑回归 5折交叉验证准确率: {lr_scores.mean():.4f} ± {lr_scores.std():.4f}")

    # 全量训练用于SHAP分析
    gb_model.fit(X_dense, y)
    rf_model.fit(X_dense, y)
    lr_model.fit(X_dense, y)

    # SHAP分析（基于RandomForest，支持多分类）
    print("\n  [SHAP可解释性分析]...")
    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_dense)

    # SHAP特征重要性 - 取top20特征
    shap_arr = np.array(shap_values)
    if shap_arr.ndim == 3:
        # 多分类: shape=(n_classes, n_samples, n_features) → 平均绝对值
        shap_abs = np.mean(np.abs(shap_arr), axis=(0, 1))
    else:
        shap_abs = np.abs(shap_arr).mean(axis=0)
    top_indices = np.argsort(shap_abs)[-20:]
    top_features = [feature_names[i] for i in top_indices.tolist()]
    top_values = shap_abs[top_indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(top_features)), top_values, color='coral')
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=9)
    ax.set_xlabel('平均|SHAP值|', fontsize=12)
    ax.set_title('RandomForest风险预测 - SHAP特征重要性Top20', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '5_shap_importance.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # SHAP summary plot（使用高风险类别）
    fig, ax = plt.subplots(figsize=(10, 8))
    shap_arr = np.array(shap_values)
    # RandomForest返回 list of (n_samples, n_features)，取高风险类
    if shap_arr.ndim == 3:
        # 判断哪个维度是n_samples(129)
        if shap_arr.shape[0] == 3:  # (n_classes, n_samples, n_features)
            shap_to_plot = shap_arr[2]
        else:  # (n_samples, n_features, n_classes)
            shap_to_plot = shap_arr[:, :, 2]
    else:
        shap_to_plot = shap_arr
    top_idx_list = top_indices.tolist()
    for i, idx in enumerate(top_idx_list):
        vals = shap_to_plot[:, idx]
        feat_vals = X_dense[:, idx]
        ax.scatter(vals, np.full_like(vals, i), c=feat_vals, cmap='coolwarm',
                   alpha=0.5, s=10)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=9)
    ax.set_xlabel('SHAP值（对高风险类别的贡献）', fontsize=12)
    ax.set_title('SHAP Summary Plot - 高风险类别', fontsize=14)
    ax.axvline(x=0, color='gray', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '6_shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 模型对比柱状图
    fig, ax = plt.subplots(figsize=(8, 5))
    models = ['GradientBoosting', 'RandomForest', '逻辑回归']
    accs = [gb_scores.mean(), rf_scores.mean(), lr_scores.mean()]
    stds = [gb_scores.std(), rf_scores.std(), lr_scores.std()]
    bars = ax.bar(models, accs, yerr=stds, color=['#e74c3c', '#2ecc71', '#3498db'],
                  capsize=5, edgecolor='white', linewidth=2)
    ax.set_ylabel('准确率', fontsize=12)
    ax.set_title('风险等级预测 - 模型对比', fontsize=14)
    ax.set_ylim(0, 1.0)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{acc:.3f}', ha='center', fontsize=12)
    plt.savefig(os.path.join(RESULTS_DIR, '7_model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return {
        'gb_model': gb_model,
        'rf_model': rf_model,
        'lr_model': lr_model,
        'gb_accuracy': gb_scores.mean(),
        'rf_accuracy': rf_scores.mean(),
        'lr_accuracy': lr_scores.mean(),
        'shap_values': shap_values,
        'feature_names': feature_names,
    }


# ===================== 5. Isolation Forest 异常检测 =====================

def anomaly_detection(embeddings, df):
    """Isolation Forest 在语义空间中检测异常合规模式"""
    ensure_results_dir()
    print("\n  [异常检测] Isolation Forest 异常合规模式识别...")

    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    # Isolation Forest
    iso_forest = IsolationForest(
        n_estimators=200, contamination=0.1,
        random_state=42, max_features=0.8
    )
    anomaly_labels = iso_forest.fit_predict(embeddings_scaled)
    anomaly_scores = iso_forest.decision_function(embeddings_scaled)

    n_anomaly = (anomaly_labels == -1).sum()
    print(f"  → 检测到 {n_anomaly} 个异常合规模式 (contamination=0.1)")

    # 异常点详情
    anomaly_df = df[anomaly_labels == -1].copy()
    anomaly_df['异常得分'] = anomaly_scores[anomaly_labels == -1]
    anomaly_df = anomaly_df.sort_values('异常得分')

    print("\n  [异常检测] 最显著的异常合规点:")
    for _, row in anomaly_df.head(5).iterrows():
        print(f"    [{row['一级分类']}-{row['二级分类']}] 得分={row['异常得分']:.4f}")
        print(f"      {str(row['具体表现'])[:80]}...")

    # 可视化
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(embeddings_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 异常检测散点图
    colors = ['#e74c3c' if l == -1 else '#3498db' for l in anomaly_labels]
    sizes = [80 if l == -1 else 30 for l in anomaly_labels]
    axes[0].scatter(coords[:, 0], coords[:, 1], c=colors, s=sizes, alpha=0.7)
    axes[0].set_title('Isolation Forest 异常检测结果', fontsize=14)
    axes[0].set_xlabel('PCA维度1')
    axes[0].set_ylabel('PCA维度2')
    # 添加图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c',
               markersize=10, label=f'异常 ({n_anomaly})'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#3498db',
               markersize=8, label=f'正常 ({len(df) - n_anomaly})')
    ]
    axes[0].legend(handles=legend_elements, loc='upper right')

    # 异常得分分布
    axes[1].hist(anomaly_scores, bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    axes[1].axvline(x=0, color='red', linestyle='--', label='异常阈值')
    axes[1].set_xlabel('异常得分', fontsize=12)
    axes[1].set_ylabel('频数', fontsize=12)
    axes[1].set_title('异常得分分布', fontsize=14)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '8_anomaly_detection.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return {
        'anomaly_labels': anomaly_labels,
        'anomaly_scores': anomaly_scores,
        'anomaly_df': anomaly_df,
        'iso_forest': iso_forest,
    }


# ===================== 6. 知识库动态更新机制 =====================

class ComplianceKnowledgeBase:
    """合规知识库动态学习更新系统"""

    def __init__(self):
        self.entries = {}  # id -> entry
        self.version = 0
        self.update_log = []

    def initialize(self, df_negative, embeddings):
        """从负面清单初始化知识库"""
        for i, (_, row) in enumerate(df_negative.iterrows()):
            entry = {
                'id': int(row['序号']),
                '一级分类': row['一级分类'],
                '二级分类': row['二级分类'],
                '具体表现': row['具体表现'],
                '合规风险管控点': row['合规风险管控点'],
                'embedding': embeddings[i],
                '风险等级': int(row['风险等级']),
                'source': '负面清单',
                'version_added': self.version,
            }
            self.entries[entry['id']] = entry

        self.version += 1
        self.update_log.append({
            'version': self.version,
            'action': '初始化',
            'count': len(df_negative),
        })
        print(f"  → 知识库初始化完成，共 {len(self.entries)} 条记录")

    def quality_check(self, new_entry, similarity_threshold=0.85):
        """
        新监测点质量校验
        1. 完整性检查
        2. 相似度去重检查
        """
        # 完整性检查
        required_fields = ['具体表现', '合规风险管控点', '一级分类']
        for field in required_fields:
            if field not in new_entry or not new_entry[field]:
                return False, f"缺少必填字段: {field}"

        # 相似度去重
        if 'embedding' in new_entry:
            new_emb = new_entry['embedding'].reshape(1, -1)
            for eid, existing in self.entries.items():
                if 'embedding' in existing:
                    sim = cosine_similarity(new_emb, existing['embedding'].reshape(1, -1))[0, 0]
                    if sim > similarity_threshold:
                        return False, f"与已有条目{eid}高度相似(相似度={sim:.4f})，疑似重复"

        return True, "通过质量校验"

    def add_entry(self, new_entry):
        """添加新监测点到知识库"""
        passed, msg = self.quality_check(new_entry)
        if not passed:
            print(f"    ✗ 入库失败: {msg}")
            return False

        new_id = max(self.entries.keys()) + 1
        new_entry['id'] = new_id
        new_entry['version_added'] = self.version
        self.entries[new_id] = new_entry
        self.version += 1
        self.update_log.append({
            'version': self.version,
            'action': '新增',
            'entry_id': new_id,
        })
        print(f"    ✓ 入库成功: ID={new_id}, 分类={new_entry['一级分类']}")
        return True

    def get_statistics(self):
        """获取知识库统计信息"""
        categories = {}
        risk_dist = {0: 0, 1: 0, 2: 0}
        for entry in self.entries.values():
            cat = entry['一级分类']
            categories[cat] = categories.get(cat, 0) + 1
            risk = entry.get('风险等级', 0)
            risk_dist[risk] = risk_dist.get(risk, 0) + 1

        return {
            'total': len(self.entries),
            'version': self.version,
            'categories': categories,
            'risk_distribution': risk_dist,
            'update_count': len(self.update_log),
        }


def knowledge_base_demo(df_negative, embeddings):
    """知识库动态更新机制演示"""
    ensure_results_dir()
    print("\n  [知识库] 动态学习更新机制演示...")

    kb = ComplianceKnowledgeBase()
    kb.initialize(df_negative, embeddings)

    # 模拟新增监测点
    print("\n  [知识库] 模拟新增监测点入库:")

    # 测试1: 正常新增
    new_entry_1 = {
        '一级分类': '交易组织',
        '二级分类': '交易参数',
        '具体表现': '交易机构在组织月度交易时未及时更新交易参数导致结算偏差',
        '合规风险管控点': '应建立交易参数定期审核更新机制确保参数准确性',
        'embedding': embeddings[0] * 0.5 + np.random.randn(embeddings.shape[1]) * 0.3,
        '风险等级': 1,
        'source': '智能挖掘',
    }
    kb.add_entry(new_entry_1)

    # 测试2: 重复检测
    new_entry_2 = {
        '一级分类': df_negative.iloc[0]['一级分类'],
        '二级分类': df_negative.iloc[0]['二级分类'],
        '具体表现': df_negative.iloc[0]['具体表现'],
        '合规风险管控点': df_negative.iloc[0]['合规风险管控点'],
        'embedding': embeddings[0],  # 相同向量→应被去重
        '风险等级': 2,
        'source': '智能挖掘',
    }
    kb.add_entry(new_entry_2)

    # 测试3: 缺字段
    new_entry_3 = {
        '一级分类': '交易结算',
        '具体表现': '',
        '合规风险管控点': '',
    }
    kb.add_entry(new_entry_3)

    # 统计
    stats = kb.get_statistics()
    print(f"\n  [知识库统计]")
    print(f"    总条目: {stats['total']}")
    print(f"    版本号: {stats['version']}")
    print(f"    更新次数: {stats['update_count']}")

    # 知识库分类分布可视化
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    categories = stats['categories']
    cats = list(categories.keys())
    counts = list(categories.values())
    axes[0].barh(cats, counts, color='teal', edgecolor='white')
    axes[0].set_xlabel('条目数', fontsize=12)
    axes[0].set_title('知识库 - 一级分类分布', fontsize=14)

    risk_labels = ['低风险', '中风险', '高风险']
    risk_values = [stats['risk_distribution'].get(i, 0) for i in range(3)]
    colors = ['#2ecc71', '#f39c12', '#e74c3c']
    axes[1].pie(risk_values, labels=risk_labels, colors=colors,
                autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
    axes[1].set_title('知识库 - 风险等级分布', fontsize=14)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, '9_knowledge_base.png'), dpi=150, bbox_inches='tight')
    plt.close()

    return kb


# ===================== 7. 综合分析入口 =====================

def run_all_analysis(data):
    """运行全部分析模块"""
    ensure_results_dir()
    df_negative = data['df_negative']
    df_manual = data['df_manual']
    tfidf_matrix = data['tfidf_matrix']
    tfidf_model = data['tfidf_model']

    print("\n" + "=" * 60)
    print("【模块2】BERT语义编码")
    print("=" * 60)
    texts = df_negative['合并文本'].tolist()
    embeddings, all_attentions = bert_encode(texts)

    # Attention关键词
    print("\n  [Attention关键词提取]...")
    keywords_list = extract_attention_keywords(texts, all_attentions)
    df_negative['注意力关键词'] = keywords_list
    print(f"  → 前3条关键词示例:")
    for i in range(min(3, len(keywords_list))):
        print(f"    [{df_negative.iloc[i]['一级分类']}] {keywords_list[i]}")

    print("\n" + "=" * 60)
    print("【模块3】聚类分析 - 潜在风险模式发现")
    print("=" * 60)
    cluster_results = clustering_analysis(embeddings, df_negative)

    print("\n" + "=" * 60)
    print("【模块4】跨源盲区挖掘")
    print("=" * 60)
    gap_results = cross_source_gap_analysis(df_negative, df_manual, embeddings, tfidf_model)

    print("\n" + "=" * 60)
    print("【模块5】XGBoost风险预测 + SHAP可解释性")
    print("=" * 60)
    prediction_results = risk_prediction(df_negative, tfidf_matrix)

    print("\n" + "=" * 60)
    print("【模块6】Isolation Forest 异常检测")
    print("=" * 60)
    anomaly_results = anomaly_detection(embeddings, df_negative)

    print("\n" + "=" * 60)
    print("【模块7】知识库动态更新机制")
    print("=" * 60)
    kb = knowledge_base_demo(df_negative, embeddings)

    return {
        'embeddings': embeddings,
        'cluster_results': cluster_results,
        'gap_results': gap_results,
        'prediction_results': prediction_results,
        'anomaly_results': anomaly_results,
        'knowledge_base': kb,
        'keywords_list': keywords_list,
    }
