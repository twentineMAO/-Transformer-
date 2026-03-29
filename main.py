"""
课题3：潜在合规监测点智能挖掘技术研究
主程序入口 - 串联全部模块，生成分析报告
"""
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# 切换到脚本所在目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from data_preprocessing import preprocess_all
from model_analysis import run_all_analysis


def print_banner():
    print("=" * 70)
    print("  课题3：潜在合规监测点智能挖掘技术研究")
    print("  基于 Transformer + 可解释性机器学习")
    print("=" * 70)
    print(f"  数据源1: 电力交易合规问题负面清单 (xlsx)")
    print(f"  数据源2: 电力交易合规检查标准手册 (docx)")
    print("=" * 70)


def print_summary(data, results, tft_results=None):
    """打印最终分析报告摘要"""
    df = data['df_negative']
    cluster = results['cluster_results']
    gap = results['gap_results']
    pred = results['prediction_results']
    anomaly = results['anomaly_results']
    kb = results['knowledge_base']

    print("\n")
    print("=" * 70)
    print("  分析报告摘要")
    print("=" * 70)

    print(f"\n【数据概况】")
    print(f"  负面清单: {len(df)} 条合规问题, {df['一级分类'].nunique()} 个一级分类")
    print(f"  检查标准: {len(data['df_manual'])} 条检查事项")

    print(f"\n【BERT语义编码】")
    print(f"  编码维度: 768维 (bert-base-chinese)")
    print(f"  Attention关键词提取: 每条提取Top5关键风险词")

    print(f"\n【聚类分析】")
    print(f"  KMeans最优K: {cluster['best_k']} 簇")
    print(f"  DBSCAN噪声点: {(cluster['db_labels'] == -1).sum()} 个")

    print(f"\n【跨源盲区挖掘】")
    print(f"  检测阈值: {gap['threshold']:.4f}")
    print(f"  潜在覆盖盲区: {len(gap['gap_indices'])} 个")
    if gap['gap_items']:
        print(f"  最大盲区示例:")
        for item in gap['gap_items'][:3]:
            print(f"    - [{item['一级分类']}-{item['二级分类']}] 匹配度={item['最大匹配度']}")

    print(f"\n【风险预测模型】")
    print(f"  GradientBoosting准确率: {pred['gb_accuracy']:.4f}")
    print(f"  RandomForest准确率: {pred['rf_accuracy']:.4f}")
    print(f"  逻辑回归准确率: {pred['lr_accuracy']:.4f}")
    print(f"  SHAP可解释性分析: 已生成特征重要性图")

    print(f"\n【异常检测】")
    n_anomaly = (anomaly['anomaly_labels'] == -1).sum()
    print(f"  Isolation Forest检测异常: {n_anomaly} 个")
    print(f"  最显著异常点:")
    for _, row in anomaly['anomaly_df'].head(3).iterrows():
        print(f"    - [{row['一级分类']}-{row['二级分类']}] 得分={row['异常得分']:.4f}")

    print(f"\n【知识库】")
    stats = kb.get_statistics()
    print(f"  总条目: {stats['total']}")
    print(f"  版本号: {stats['version']}")
    print(f"  更新日志: {stats['update_count']} 次操作")

    if tft_results:
        print(f"\n【TFT时间融合Transformer】")
        for strategy, metrics in tft_results.items():
            print(f"  {strategy}: PINAW={metrics['PINAW']:.4f}, "
                  f"MAPE={metrics['MAPE']:.1f}%, PICP={metrics['PICP']:.1f}%")

    print(f"\n【输出文件】")
    results_dir = 'results'
    if os.path.exists(results_dir):
        files = sorted(os.listdir(results_dir))
        for f in files:
            filepath = os.path.join(results_dir, f)
            size = os.path.getsize(filepath)
            print(f"  {f} ({size // 1024}KB)")

    print("\n" + "=" * 70)
    print("  分析完成！所有结果已保存至 results/ 目录")
    print("=" * 70)


def main():
    start_time = time.time()
    print_banner()

    # 模块1: 数据预处理
    data = preprocess_all()

    # 模块2-7: 核心算法分析
    results = run_all_analysis(data)

    # 模块8: TFT时间融合Transformer
    from tft_model import run_tft
    tft_results = run_tft(data['df_negative'], data['df_manual'])

    # 输出报告
    print_summary(data, results, tft_results)

    elapsed = time.time() - start_time
    print(f"\n总耗时: {elapsed:.1f}秒")


if __name__ == '__main__':
    main()
