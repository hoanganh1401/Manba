import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_validation_dataset():
    """
    Tạo ETTm2_validation.csv cho validation set riêng biệt
    """
    
    print("🔄 Tạo ETTm2 Validation Dataset...")
    
    # Đảm bảo thư mục tồn tại
    import os
    os.makedirs("./Dataset/ETT-Validation", exist_ok=True)
    
    # Load ETTm2 gốc để lấy statistics
    try:
        ett_original = pd.read_csv("./Dataset/ETT-small/ETTm2.csv")
        print(f"✅ Load ETTm2 gốc: {len(ett_original):,} rows")
        
        # Statistics từ data gốc
        stats = {}
        feature_cols = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
        for col in feature_cols:
            stats[col] = {
                'mean': ett_original[col].mean(),
                'std': ett_original[col].std(),
                'min': ett_original[col].min(),
                'max': ett_original[col].max()
            }
        
    except FileNotFoundError:
        print("⚠️ Không tìm thấy ETTm2.csv, sử dụng default statistics")
        # Default stats cho ETTm2
        stats = {
            'HUFL': {'mean': 5.83, 'std': 5.27, 'min': 0.0, 'max': 60.0},
            'HULL': {'mean': 10.75, 'std': 4.38, 'min': -5.0, 'max': 25.0},
            'MUFL': {'mean': 4.58, 'std': 6.63, 'min': 15.0, 'max': 75.0},
            'MULL': {'mean': 4.87, 'std': 2.83, 'min': -2.0, 'max': 18.0},
            'LUFL': {'mean': -8.80, 'std': 2.89, 'min': -15.0, 'max': 10.0},
            'LULL': {'mean': -6.06, 'std': 2.82, 'min': -15.0, 'max': 8.0},
            'OT': {'mean': 11.55, 'std': 9.94, 'min': 0.0, 'max': 55.0}
        }
    
    # Tạo validation data (tương đương 10% của ETTm2)
    # ETTm2 có ~69k rows → validation ~7k rows 
    num_records = 7000
    
    # Tạo timestamp sequence (15 phút interval như ETTm2)
    start_date = datetime(2018, 7, 1, 0, 0)  # Khác với train/test dates
    timestamps = []
    
    for i in range(num_records):
        timestamps.append(start_date + timedelta(minutes=15*i))
    
    # Generate synthetic data với ETTm2 statistics
    np.random.seed(456)  # Seed khác cho validation
    
    data = {'date': [ts.strftime('%Y-%m-%d %H:%M:%S') for ts in timestamps]}
    
    for feature in feature_cols:
        stat = stats[feature]
        
        # Base trend
        base_trend = np.linspace(stat['mean'] * 0.9, stat['mean'] * 1.1, num_records)
        
        # Seasonal components
        daily_cycle = stat['std'] * 0.3 * np.sin(2 * np.pi * np.arange(num_records) / 96)  # 24h cycle
        weekly_cycle = stat['std'] * 0.2 * np.sin(2 * np.pi * np.arange(num_records) / (96 * 7))  # 7 day cycle
        
        # Random noise
        noise = np.random.normal(0, stat['std'] * 0.4, num_records)
        
        # Combine components
        values = base_trend + daily_cycle + weekly_cycle + noise
        
        # Clip to realistic ranges
        values = np.clip(values, stat['min'], stat['max'])
        
        data[feature] = values.round(6)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save validation dataset
    val_file = "./Dataset/ETT-Validation/ETTm2_validation.csv"
    df.to_csv(val_file, index=False)
    
    print(f"✅ Lưu Validation dataset: {val_file}")
    print(f"   Records: {len(df):,}")
    print(f"   Features: {len(feature_cols)}")
    print(f"   Date range: {df['date'].iloc[0]} to {df['date'].iloc[-1]}")
    
    # Statistics comparison
    print(f"\n📊 Statistics Comparison:")
    print(f"{'Feature':<8} {'Val Mean':<12} {'Val Std':<12} {'Val Min':<12} {'Val Max':<12}")
    print("-" * 60)
    
    for feature in feature_cols:
        val_mean = df[feature].mean()
        val_std = df[feature].std()
        val_min = df[feature].min()
        val_max = df[feature].max()
        
        print(f"{feature:<8} {val_mean:<12.6f} {val_std:<12.6f} {val_min:<12.6f} {val_max:<12.6f}")
    
    # Sample preview
    print(f"\n🔍 Sample Preview (first 5 rows):")
    print(df.head().to_string(index=False))
    
    print(f"\n💾 Dataset sẵn sàng tại: {val_file}")
    print(f"🎯 Sử dụng: df_val = pd.read_csv('{val_file}')")
    
    return df

if __name__ == "__main__":
    validation_df = create_validation_dataset()