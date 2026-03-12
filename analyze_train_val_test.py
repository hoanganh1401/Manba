"""
Script để load và phân tích results từ Train, Validation và Test predictions
"""
import pandas as pd
import numpy as np
import os

def load_and_analyze():
    """Load và phân tích train/validation/test predictions"""
    
    print("📊 MambaTS Train-Validation-Test Analysis")
    print("=" * 70)
    
    # Load data
    files = {
        'train': "output/output_train.csv",
        'validation': "output/output_validation.csv", 
        'test': "output/output_test.csv"
    }
    
    datasets = {}
    for name, filepath in files.items():
        if not os.path.exists(filepath):
            print(f"❌ Không tìm thấy {filepath}")
            return None
        datasets[name] = pd.read_csv(filepath)
    
    print(f"✅ Load data thành công!")
    for name, df in datasets.items():
        print(f"   📁 {name.capitalize()}: {len(df):,} rows, {df['sample_id'].nunique()} samples")
    
    # Performance Summary
    print(f"\n🎯 Performance Summary:")
    print(f"{'Dataset':<12} {'Samples':<8} {'Steps':<6} {'Features':<9} {'MAE':<12} {'MSE':<12}")
    print("-" * 75)
    
    stats = {}
    for name, df in datasets.items():
        mae = df['absolute_error'].mean()
        mse = (df['absolute_error'] ** 2).mean()
        stats[name] = {'mae': mae, 'mse': mse}
        
        print(f"{name.capitalize():<12} {df['sample_id'].nunique():<8} {df['prediction_step'].max():<6} {df['feature'].nunique():<9} {mae:<12.6f} {mse:<12.6f}")
    
    # Performance comparisons
    print(f"\n🔍 Performance Comparisons:")
    print(f"{'Comparison':<20} {'MAE Diff':<12} {'% Change':<12} {'Interpretation':<25}")
    print("-" * 80)
    
    # Val vs Train
    val_vs_train_diff = stats['validation']['mae'] - stats['train']['mae']
    val_vs_train_pct = (val_vs_train_diff / stats['train']['mae']) * 100
    val_status = "🟢 Good" if abs(val_vs_train_pct) < 5 else "🟡 Acceptable" if abs(val_vs_train_pct) < 10 else "🔴 Concerning"
    print(f"{'Val vs Train':<20} {val_vs_train_diff:>+.6f} {val_vs_train_pct:>+7.2f}% {val_status:<25}")
    
    # Test vs Train  
    test_vs_train_diff = stats['test']['mae'] - stats['train']['mae']
    test_vs_train_pct = (test_vs_train_diff / stats['train']['mae']) * 100
    test_status = "🟢 Good" if abs(test_vs_train_pct) < 10 else "🟡 Acceptable" if abs(test_vs_train_pct) < 20 else "🔴 Overfitting"
    print(f"{'Test vs Train':<20} {test_vs_train_diff:>+.6f} {test_vs_train_pct:>+7.2f}% {test_status:<25}")
    
    # Test vs Val
    test_vs_val_diff = stats['test']['mae'] - stats['validation']['mae']
    test_vs_val_pct = (test_vs_val_diff / stats['validation']['mae']) * 100
    test_val_status = "🟢 Good" if abs(test_vs_val_pct) < 5 else "🟡 Acceptable" if abs(test_vs_val_pct) < 15 else "🔴 Poor generalization"
    print(f"{'Test vs Val':<20} {test_vs_val_diff:>+.6f} {test_vs_val_pct:>+7.2f}% {test_val_status:<25}")
    
    # Performance by feature
    print(f"\n🔍 Performance by Feature:")
    print(f"{'Feature':<8} {'Train MAE':<12} {'Val MAE':<12} {'Test MAE':<12} {'Val-Train':<12} {'Test-Val':<12}")
    print("-" * 85)
    
    train_by_feat = datasets['train'].groupby('feature')['absolute_error'].mean()
    val_by_feat = datasets['validation'].groupby('feature')['absolute_error'].mean()
    test_by_feat = datasets['test'].groupby('feature')['absolute_error'].mean()
    
    for feature in sorted(train_by_feat.index):
        train_val = train_by_feat[feature]
        val_val = val_by_feat[feature]
        test_val = test_by_feat[feature]
        val_delta = val_val - train_val
        test_delta = test_val - val_val
        
        print(f"{feature:<8} {train_val:<12.6f} {val_val:<12.6f} {test_val:<12.6f} {val_delta:>+.6f} {test_delta:>+.6f}")
    
    # Performance over time (prediction steps)
    print(f"\n⏰ Performance over Prediction Steps:")
    
    # Group by steps (show every 12 steps)
    steps_to_show = [12, 24, 36, 48, 60, 72, 84, 96]
    
    print(f"{'Step':<6} {'Train MAE':<12} {'Val MAE':<12} {'Test MAE':<12} {'Val-Train':<12} {'Test-Val':<12}")
    print("-" * 85)
    
    for step in steps_to_show:
        train_step_mae = datasets['train'][datasets['train']['prediction_step'] == step]['absolute_error'].mean()
        val_step_mae = datasets['validation'][datasets['validation']['prediction_step'] == step]['absolute_error'].mean()
        test_step_mae = datasets['test'][datasets['test']['prediction_step'] == step]['absolute_error'].mean()
        
        val_diff = val_step_mae - train_step_mae
        test_diff = test_step_mae - val_step_mae
        
        print(f"{step:<6} {train_step_mae:<12.6f} {val_step_mae:<12.6f} {test_step_mae:<12.6f} {val_diff:>+.6f} {test_diff:>+.6f}")
    
    # Best và worst predictions by dataset
    print(f"\n🏆 Best & Worst Samples by Dataset:")
    
    for name, df in datasets.items():
        sample_mae = df.groupby('sample_id')['absolute_error'].mean()
        best_sample = sample_mae.idxmin()
        worst_sample = sample_mae.idxmax()
        
        print(f"{name.capitalize():<12} - Best:  Sample #{best_sample} (MAE: {sample_mae[best_sample]:.6f})")
        print(f"{name.capitalize():<12} - Worst: Sample #{worst_sample} (MAE: {sample_mae[worst_sample]:.6f})")
    
    # Data ranges comparison
    print(f"\n📏 Data Ranges by Dataset:")
    features = sorted(datasets['train']['feature'].unique())
    
    print(f"{'Feature':<8} {'Train Min':<10} {'Train Max':<10} {'Val Min':<10} {'Val Max':<10} {'Test Min':<10} {'Test Max':<10}")
    print("-" * 85)
    
    for feature in features:
        train_feat = datasets['train'][datasets['train']['feature'] == feature]
        val_feat = datasets['validation'][datasets['validation']['feature'] == feature]
        test_feat = datasets['test'][datasets['test']['feature'] == feature]
        
        train_min, train_max = train_feat['predicted_value'].min(), train_feat['predicted_value'].max()
        val_min, val_max = val_feat['predicted_value'].min(), val_feat['predicted_value'].max()
        test_min, test_max = test_feat['predicted_value'].min(), test_feat['predicted_value'].max()
        
        print(f"{feature:<8} {train_min:<10.3f} {train_max:<10.3f} {val_min:<10.3f} {val_max:<10.3f} {test_min:<10.3f} {test_max:<10.3f}")
    
    # Model assessment
    print(f"\n🎯 Model Assessment:")
    
    # Overfitting analysis
    if test_vs_train_pct > 15:
        print(f"   🔴 High overfitting detected (Test MAE +{test_vs_train_pct:.1f}% vs Train)")
    elif test_vs_train_pct > 10:
        print(f"   🟡 Moderate overfitting (Test MAE +{test_vs_train_pct:.1f}% vs Train)")
    else:
        print(f"   🟢 Good generalization (Test MAE +{test_vs_train_pct:.1f}% vs Train)")
    
    # Validation consistency
    if abs(test_vs_val_pct) < 5:
        print(f"   🟢 Validation is good predictor of test performance")
    elif abs(test_vs_val_pct) < 15:
        print(f"   🟡 Validation somewhat predicts test performance")
    else:
        print(f"   🔴 Validation poorly predicts test performance")
    
    # Overall stats
    print(f"\n📊 Dataset Summary:")
    total_samples = sum(df['sample_id'].nunique() for df in datasets.values())
    total_records = sum(len(df) for df in datasets.values())
    
    print(f"   • Total samples: {total_samples} (Train: 70, Val: 10, Test: 20)")
    print(f"   • Total records: {total_records:,}")
    print(f"   • Prediction horizon: 96 steps")
    print(f"   • Features: {len(features)} (ETTm2 dataset)")
    print(f"   • Distribution: 70% Train, 10% Val, 20% Test")
    
    return datasets['train'], datasets['validation'], datasets['test']

if __name__ == "__main__":
    df_train, df_val, df_test = load_and_analyze()
    
    print(f"\n🎯 Usage trong Python:")
    print(f"   from analyze_train_val_test import load_and_analyze")
    print(f"   df_train, df_val, df_test = load_and_analyze()")
    print(f"   # Hoặc load trực tiếp:")
    print(f"   df_train = pd.read_csv('output/output_train.csv')")
    print(f"   df_val = pd.read_csv('output/output_validation.csv')")
    print(f"   df_test = pd.read_csv('output/output_test.csv')")