"""
数据预处理模块
负责读取和清洗两份数据源，提取特征，构造标签
"""
import os
import re
import pandas as pd
import numpy as np
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from docx import Document


# ===================== 1. 读取负面清单 xlsx =====================

def load_negative_list(filepath):
    """读取电力交易合规问题负面清单，清洗并结构化"""
    df = pd.read_excel(filepath, header=None)
    # 跳过前两行标题行
    df = df.iloc[2:].reset_index(drop=True)
    df.columns = ['序号', '一级分类', '二级分类', '具体表现', '合规风险管控点',
                   '政策文件依据', '相关案例', '案例来源']

    # 前向填充合并单元格（一级分类、二级分类）
    df['一级分类'] = df['一级分类'].ffill()
    df['二级分类'] = df['二级分类'].ffill()

    # 去除全空行
    df = df.dropna(subset=['具体表现', '合规风险管控点'], how='all').reset_index(drop=True)

    # 填充空文本为空字符串
    text_cols = ['具体表现', '合规风险管控点', '政策文件依据', '相关案例', '案例来源']
    for col in text_cols:
        df[col] = df[col].fillna('')

    # 重新编号
    df['序号'] = range(1, len(df) + 1)

    return df


# ===================== 2. 读取检查标准手册 docx =====================

def load_inspection_manual(filepath):
    """读取电力交易合规检查标准手册，提取检查事项表格"""
    doc = Document(filepath)

    # 第一个表格是检查事项清单（76行，5列）
    table = doc.tables[0]
    rows_data = []
    for row_idx, row in enumerate(table.rows):
        if row_idx < 2:  # 跳过表头
            continue
        cells = [cell.text.strip() for cell in row.cells]
        if len(cells) >= 5 and cells[0]:
            rows_data.append({
                '序号': cells[0],
                '一级检查事项': cells[1],
                '二级检查事项': cells[2],
                '检查内容': cells[3],
                '检查标准': cells[4],
            })

    df_manual = pd.DataFrame(rows_data)
    # 前向填充
    df_manual['一级检查事项'] = df_manual['一级检查事项'].replace('', np.nan).ffill()
    df_manual['二级检查事项'] = df_manual['二级检查事项'].replace('', np.nan).ffill()

    return df_manual


# ===================== 3. 文本预处理 =====================

# 停用词
STOPWORDS = set([
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一',
    '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着',
    '没有', '看', '好', '自己', '这', '他', '她', '它', '们', '那', '些',
    '为', '与', '对', '等', '及', '或', '中', '以', '从', '被', '将',
    '其', '之', '而', '但', '如', '则', '各', '应', '可', '该', '由',
    '按', '于', '向', '经', '已', '并', '把', '所', '关于', '通过',
    '进行', '开展', '做好', '加强', '完善', '建立', '推进', '实施',
    '相关', '有关', '根据', '按照', '依据', '遵循', '符合', '满足',
])


def clean_text(text):
    """清洗文本：去除特殊字符、多余空格"""
    if not isinstance(text, str):
        return ''
    text = re.sub(r'[（）()【】\[\]{}《》<>""''\"\'、，。；：！？\n\r\t]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text):
    """jieba分词并去停用词"""
    text = clean_text(text)
    words = jieba.lcut(text)
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]


def tokenize_join(text):
    """分词后用空格连接，供TF-IDF使用"""
    return ' '.join(tokenize(text))


# ===================== 4. 特征工程 =====================

def extract_features(df_negative):
    """从负面清单提取特征"""
    # 合并文本列作为主要分析文本
    df_negative['合并文本'] = (
        df_negative['具体表现'] + ' ' +
        df_negative['合规风险管控点']
    )
    df_negative['分词文本'] = df_negative['合并文本'].apply(tokenize_join)

    # TF-IDF特征
    tfidf = TfidfVectorizer(max_features=500, token_pattern=r'(?u)\b\w+\b')
    tfidf_matrix = tfidf.fit_transform(df_negative['分词文本'])

    # 分类编码特征
    df_negative['一级分类编码'] = pd.Categorical(df_negative['一级分类']).codes
    df_negative['二级分类编码'] = pd.Categorical(df_negative['二级分类']).codes

    # 构造风险等级标签（基于多维度综合评估）
    df_negative['风险等级'] = compute_risk_level(df_negative)

    return df_negative, tfidf_matrix, tfidf


def _safe_qcut(series, q=3):
    """安全的分位数分箱，处理重复值过多的情况"""
    try:
        result = pd.qcut(series, q=q, labels=list(range(q)), duplicates='drop')
        # 如果实际分箱数少于q，用rank代替
        if result.isna().all():
            raise ValueError
        return result.astype(float).fillna(0)
    except (ValueError, IndexError):
        # 用rank百分位代替
        ranks = series.rank(method='average', pct=True)
        return (ranks * (q - 1)).round().clip(0, q - 1)


def compute_risk_level(df):
    """
    基于多个维度构建风险等级标签（0=低, 1=中, 2=高）
    维度：案例数量、涉及年份跨度、政策文件引用数、案例来源多样性
    """
    scores = pd.Series(0.0, index=df.index)

    # 维度1：相关案例文本长度（越长说明案例越多越严重）
    case_len = df['相关案例'].apply(len)
    scores += _safe_qcut(case_len, 3)

    # 维度2：政策文件引用数量
    policy_count = df['政策文件依据'].apply(lambda x: len(re.findall(r'[《]', str(x))))
    scores += _safe_qcut(policy_count, 3)

    # 维度3：案例来源涉及年份数
    def count_years(text):
        years = re.findall(r'20\d{2}', str(text))
        return len(set(years))

    year_count = df['案例来源'].apply(count_years)
    scores += (year_count >= 2).astype(float) + (year_count >= 3).astype(float)

    # 维度4：具体表现文本长度（复杂程度）
    desc_len = df['具体表现'].apply(len)
    scores += _safe_qcut(desc_len, 3)

    # 综合评分 → 三级风险
    risk = pd.cut(scores, bins=3, labels=[0, 1, 2]).astype(int)
    return risk


# ===================== 5. 数据预处理主函数 =====================

def preprocess_all(data_dir='.'):
    """执行全部数据预处理，返回处理后的数据"""
    print("=" * 60)
    print("【模块1】数据预处理与特征工程")
    print("=" * 60)

    # 加载负面清单
    xlsx_path = os.path.join(data_dir, '电力交易合规问题负面清单汇总20260120.xlsx')
    print(f"\n[1/4] 加载负面清单: {xlsx_path}")
    df_negative = load_negative_list(xlsx_path)
    print(f"  → 共 {len(df_negative)} 条合规问题")
    print(f"  → 一级分类: {df_negative['一级分类'].nunique()} 类")
    print(f"  → 二级分类: {df_negative['二级分类'].nunique()} 类")

    # 加载检查标准手册
    docx_path = os.path.join(data_dir, '电力交易合规检查标准手册（2026年版）定稿.docx')
    print(f"\n[2/4] 加载检查标准手册: {docx_path}")
    df_manual = load_inspection_manual(docx_path)
    print(f"  → 共 {len(df_manual)} 条检查事项")
    print(f"  → 一级检查事项: {df_manual['一级检查事项'].nunique()} 类")

    # 文本预处理与分词
    print("\n[3/4] 文本预处理: jieba分词 + TF-IDF特征提取...")
    df_negative, tfidf_matrix, tfidf_model = extract_features(df_negative)
    print(f"  → TF-IDF特征维度: {tfidf_matrix.shape[1]}")

    # 检查标准手册也做分词
    df_manual['合并文本'] = df_manual['检查内容'] + ' ' + df_manual['检查标准']
    df_manual['分词文本'] = df_manual['合并文本'].apply(tokenize_join)

    # 风险等级分布
    print("\n[4/4] 风险等级标签构建完成:")
    risk_dist = df_negative['风险等级'].value_counts().sort_index()
    labels_map = {0: '低风险', 1: '中风险', 2: '高风险'}
    for level, count in risk_dist.items():
        print(f"  → {labels_map[level]}: {count} 条")

    # ---- 保存清洗后数据到CSV ----
    results_dir = os.path.join(data_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    # 保存负面清单（去掉不便存CSV的列）
    save_cols = ['序号', '一级分类', '二级分类', '具体表现', '合规风险管控点',
                 '政策文件依据', '相关案例', '案例来源', '一级分类编码', '二级分类编码', '风险等级']
    df_negative[save_cols].to_csv(
        os.path.join(results_dir, '负面清单_cleaned.csv'),
        index=False, encoding='utf-8-sig'
    )
    print(f"\n  → 已保存: results/负面清单_cleaned.csv")

    # 保存检查标准
    df_manual[['序号', '一级检查事项', '二级检查事项', '检查内容', '检查标准']].to_csv(
        os.path.join(results_dir, '检查标准_cleaned.csv'),
        index=False, encoding='utf-8-sig'
    )
    print(f"  → 已保存: results/检查标准_cleaned.csv")

    # 保存TF-IDF特征（取前50维+特征名）
    feature_names = tfidf_model.get_feature_names_out()
    n_save = min(50, len(feature_names))
    tfidf_dense = tfidf_matrix[:, :n_save].toarray() if hasattr(tfidf_matrix, 'toarray') else tfidf_matrix[:, :n_save]
    df_tfidf = pd.DataFrame(tfidf_dense, columns=feature_names[:n_save])
    df_tfidf.insert(0, '序号', df_negative['序号'].values)
    df_tfidf.to_csv(
        os.path.join(results_dir, 'tfidf_features.csv'),
        index=False, encoding='utf-8-sig'
    )
    print(f"  → 已保存: results/tfidf_features.csv ({n_save}维)")

    return {
        'df_negative': df_negative,
        'df_manual': df_manual,
        'tfidf_matrix': tfidf_matrix,
        'tfidf_model': tfidf_model,
    }


if __name__ == '__main__':
    data = preprocess_all()
    print("\n数据预处理完成！")
