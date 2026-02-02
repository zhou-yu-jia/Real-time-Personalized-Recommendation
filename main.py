import torch
from src.train.trainer import DIA_DRRM_Trainer
from src.train.baseline_models import run_baseline_comparison

if __name__ == "__main__":
    # 配置参数
    config = {
        'embedding_dim': 64,
        'hidden_dim': 128,
        'max_recommendation_length': 10,
        'learning_rate': 1e-3,
        'batch_size': 32
    }
    
    print("Initializing DIA-DRRM Model with Real Dataset...")
    # 初始化训练器，使用真实数据集
    trainer = DIA_DRRM_Trainer(config, dataset_name='alibaba')
    
    print("Training DIA-DRRM Model...")
    # 训练模型
    trainer.train(epochs=50)
    
    print("Evaluating DIA-DRRM Model...")
    # 评估模型
    dia_drrm_results = trainer.evaluate(top_k=10)
    print(f"DIA-DRRM Results: Precision={dia_drrm_results['precision']:.4f}, NDCG={dia_drrm_results['ndcg']:.4f}")
    
    print("Running Baseline Models...")
    # 运行基线模型比较
    baseline_results = run_baseline_comparison(trainer.dataset)
    
    print("\nPerformance Comparison:")
    print("Model		Precision	NDCG")
    print("DIA-DRRM	{:.4f}		{:.4f}".format(dia_drrm_results['precision'], dia_drrm_results['ndcg']))
    for model_name, results in baseline_results.items():
        print("{}		{:.4f}		{:.4f}".format(model_name, results['precision'], results['ndcg']))
    
    print("\nTraining completed successfully!")