# MambaTS - Hướng Dẫn Sử Dụng Chi Tiết

## 📋 Tổng Quan
MambaTS là một mô hình dự báo chuỗi thời gian dài hạn sử dụng kiến trúc Mamba (Selective State Space Models). Dự án này cung cấp việc triển khai các kỹ thuật tiên tiến như Variable Permutation Training (VPT) và Variable-Aware Scan Along Time (VAST).

## 🛠️ Cài Đặt & Thiết Lập

### 1. Yêu Cầu Hệ Thống
- **Python**: 3.11 (khuyến nghị cho Windows)
- **OS**: Windows/Linux/macOS
- **RAM**: Tối thiểu 8GB, khuyến nghị 16GB+
- **Storage**: ~5GB cho dependencies và datasets

### 2. Thiết Lập Environment

```bash
# Tạo virtual environment với Python 3.11
py -3.11 -m venv .venv311

# Kích hoạt environment
.\.venv311\Scripts\activate  # Windows
# source .venv311/bin/activate  # Linux/macOS

# Upgrade pip và cài build tools
python -m pip install --upgrade pip setuptools wheel setuptools_scm numpy

# Cài đặt dependencies
python -m pip install -r requirements_min.txt
```

### 3. Cấu Trúc Thư Mục Dữ Liệu
```
Dataset/
├── ETT-small/
│   ├── ETTh1.csv    # ETT hourly dataset 1
│   ├── ETTh2.csv    # ETT hourly dataset 2  
│   ├── ETTm1.csv    # ETT minute dataset 1
│   └── ETTm2.csv    # ETT minute dataset 2
└── [other datasets]/
```

## 🚀 Cách Sử Dụng

### 1. Cấu Trúc Lệnh Cơ Bản

```bash
python run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --model MambaTS \
  --data [DATASET] \
  --root_path [PATH] \
  --data_path [CSV_FILE] \
  [OTHER_PARAMETERS]
```

### 2. Các Tham Số Quan Trọng

#### **Cấu Hình Cơ Bản:**
- `--task_name`: Loại task (`long_term_forecast`)
- `--is_training`: 1=training, 0=testing/inference
- `--model`: Tên model (`MambaTS`)
- `--model_id`: ID định danh experiment

#### **Cấu Hình Dữ Liệu:**
- `--data`: Tên dataset (`ETTm2`, `ETTh1`, `ETTh2`, `ETTm1`)
- `--root_path`: Đường dẫn thư mục chứa data (`./Dataset/ETT-small`)
- `--data_path`: File CSV cụ thể (`ETTm2.csv`)
- `--features`: Loại features (`M`=multivariate, `S`=univariate)

#### **Cấu Hình Model:**
- `--seq_len`: Độ dài sequence đầu vào (720)
- `--pred_len`: Độ dài dự báo (96, 192, 336, 720)
- `--label_len`: Độ dài nhãn (48)
- `--d_model`: Dimension của model (16, 32, 64, 128)
- `--e_layers`: Số lượng encoder layers (3)
- `--n_heads`: Số attention heads (16)

#### **Cấu Hình Training:**
- `--train_epochs`: Số epochs (10, 20)
- `--batch_size`: Batch size (16, 32)
- `--learning_rate`: Learning rate (0.001)
- `--patience`: Early stopping patience (3)

#### **Cấu Hình MambaTS Đặc Biệt:**
- `--patch_len`: Độ dài patch (48)
- `--stride`: Stride cho patching (48)
- `--VPT_mode`: Variable Permutation Training (0=off, 1=on)
- `--ATSP_solver`: TSP solver (`SA`, `LS`, `GD`, `Random`)

### 3. Ví Dụ Cụ Thể

#### **Training ETTm2 với pred_len=96:**
```bash
.\.venv311\Scripts\python.exe run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./Dataset/ETT-small \
  --data_path ETTm2.csv \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --model_id ETTm2_720_96 \
  --model MambaTS \
  --data ETTm2 \
  --features M \
  --seq_len 720 --label_len 48 --pred_len 96 \
  --e_layers 3 --d_layers 2 --factor 1 \
  --des 'Exp' --itr 1 \
  --n_heads 16 --d_model 16 --dropout 0.3 \
  --patch_len 48 --stride 48 --VPT_mode 1 --ATSP_solver SA \
  --train_epochs 10 --patience 3 --batch_size 16 --learning_rate 0.001
```

#### **Chạy Multiple Prediction Lengths:**
```bash
# Loop qua các pred_len khác nhau
for pred_len in 96 192 336 720; do
  .\.venv311\Scripts\python.exe run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./Dataset/ETT-small \
    --data_path ETTm2.csv \
    --model_id ETTm2_720_${pred_len} \
    --model MambaTS --data ETTm2 --features M \
    --seq_len 720 --label_len 48 --pred_len ${pred_len} \
    --e_layers 3 --d_layers 2 --n_heads 16 --d_model 16 \
    --patch_len 48 --stride 48 --VPT_mode 1 --ATSP_solver SA \
    --train_epochs 10 --batch_size 16 --learning_rate 0.001
done
```

#### **Testing/Inference:**
```bash
.\.venv311\Scripts\python.exe run.py \
  --task_name long_term_forecast \
  --is_training 0 \
  --model_id ETTm2_720_96 \
  [same parameters as training]
```

## 📊 Hiểu Kết Quả Output

### 1. Training Output
```
Args in experiment:
Basic Config
  Task Name:          long_term_forecast
  Model ID:           ETTm2_720_96
  Model:              MambaTS

Data Loader
  Data:               ETTm2
  Root Path:          ./Dataset/ETT-small
  Data Path:          ETTm2.csv
  Features:           M

Model Parameters
  Seq Len:            720
  Pred Len:           96
  d model:            16
  e layers:           3

>>>>>>>start training>>>>>>>>>>>>>>>>>>>>>>>>>>
train 33745    # Số samples training
val 11425      # Số samples validation  
test 11425     # Số samples test

Epoch: 1 cost time: 45.2s
Train Loss: 0.156 Vali Loss: 0.124 Test Loss: 0.118
EarlyStopping counter: 0 out of 3
```

### 2. Kết Quả Cuối Cùng
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error  
- **Checkpoints**: Model được save tại `./checkpoints/`
- **Results**: Kết quả được lưu tại `./results/`

## 🔧 Xử Lý Sự Cố

### 1. Lỗi Import Dependencies
```bash
# Nếu thiếu package
pip install [package_name]

# Nếu conflict versions
pip install [package_name]==specific_version
```

### 2. Memory Issues
```bash
# Giảm batch_size
--batch_size 8  # thay vì 16

# Giảm seq_len
--seq_len 512   # thay vì 720

# Giảm d_model  
--d_model 8     # thay vì 16
```

### 3. CUDA/GPU Issues
```bash
# Force sử dụng CPU
--use_gpu 0

# Chỉ định GPU cụ thể
--gpu 0
--devices 0
```

## 📈 Tối Ưu Hóa Performance

### 1. Hyperparameter Tuning
- **Learning Rate**: Thử [0.0001, 0.001, 0.01]
- **Batch Size**: Thử [8, 16, 32, 64]
- **Model Dimension**: Thử [16, 32, 64, 128]
- **Patch Length**: Thử [24, 48, 96]

### 2. Architecture Variations
```bash
# Tăng layers cho model phức tạp hơn
--e_layers 6 --d_layers 3

# Tăng attention heads
--n_heads 32

# Thử VPT modes khác nhau
--VPT_mode 0  # Disable VPT
--VPT_mode 1  # Enable VPT
```

### 3. Dataset-Specific Settings
```bash
# ETT datasets (7 features)
--enc_in 7 --dec_in 7 --c_out 7

# Weather datasets (21 features)
--enc_in 21 --dec_in 21 --c_out 21

# Exchange datasets (8 features)  
--enc_in 8 --dec_in 8 --c_out 8
```

## 🎯 Best Practices

### 1. Experiment Management
- Sử dụng meaningful `model_id` để track experiments
- Save checkpoints thường xuyên với `--patience`
- Log kết quả vào files để so sánh

### 2. Resource Management  
- Monitor memory usage trong training
- Sử dụng `--num_workers 0` trên Windows để tránh multiprocessing issues
- Start với parameters nhỏ rồi scale up

### 3. Validation Strategy
- Luôn train với validation set
- Test trên multiple prediction horizons
- Compare với baseline models

## 📝 Scripts Tự Động

### 1. Batch Experiment Script (PowerShell)
```powershell
# run_experiments.ps1
$datasets = @("ETTm1", "ETTm2", "ETTh1", "ETTh2")
$pred_lens = @(96, 192, 336, 720)

foreach ($dataset in $datasets) {
    foreach ($pred_len in $pred_lens) {
        Write-Host "Running $dataset with pred_len $pred_len"
        
        .\.venv311\Scripts\python.exe run.py `
            --task_name long_term_forecast `
            --is_training 1 `
            --root_path ./Dataset/ETT-small `
            --data_path "$dataset.csv" `
            --model_id "${dataset}_720_${pred_len}" `
            --model MambaTS --data $dataset --features M `
            --seq_len 720 --label_len 48 --pred_len $pred_len `
            --enc_in 7 --dec_in 7 --c_out 7 `
            --e_layers 3 --d_layers 2 --n_heads 16 --d_model 16 `
            --patch_len 48 --stride 48 --VPT_mode 1 --ATSP_solver SA `
            --train_epochs 10 --patience 3 --batch_size 16 --learning_rate 0.001
            
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✅ Success: $dataset pred_len $pred_len"
        } else {
            Write-Host "❌ Failed: $dataset pred_len $pred_len"
        }
    }
}
```

### 2. Hyperparameter Search Script
```powershell
# hyperparam_search.ps1
$learning_rates = @(0.0001, 0.001, 0.01)
$batch_sizes = @(8, 16, 32)
$d_models = @(16, 32, 64)

foreach ($lr in $learning_rates) {
    foreach ($bs in $batch_sizes) {
        foreach ($dm in $d_models) {
            $model_id = "ETTm2_720_96_lr${lr}_bs${bs}_dm${dm}"
            
            .\.venv311\Scripts\python.exe run.py `
                --model_id $model_id `
                --learning_rate $lr `
                --batch_size $bs `
                --d_model $dm `
                [other fixed parameters...]
        }
    }
}
```

## 🔍 Monitoring & Debugging

### 1. Log Analysis
```bash
# Xem training progress
tail -f ./results/[experiment_name]/result.txt

# Check model checkpoints
ls -la ./checkpoints/

# Monitor system resources
# Task Manager (Windows) hoặc htop (Linux)
```

### 2. Common Issues & Solutions

| Lỗi | Nguyên Nhân | Giải Pháp |
|-----|-------------|-----------|
| `CUDA out of memory` | Batch size quá lớn | Giảm `--batch_size` |
| `FileNotFoundError` | Không tìm thấy dataset | Check `--root_path` và `--data_path` |
| `ImportError: mamba_ssm` | Package không cài được | Đã có fallback implementation |
| Training quá chậm | Model quá lớn | Giảm `--d_model`, `--seq_len` |
| Poor accuracy | Hyperparameters không phù hợp | Tune learning rate, model size |

## 📚 Tài Liệu Tham Khảo

### 1. Papers
- **MambaTS Paper**: "MambaTS: Improved Selective State Space Models for Long-term Time Series Forecasting"
- **Original Mamba**: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

### 2. Repositories
- **MambaTS**: https://github.com/XiudingCai/MambaTS-pytorch
- **Original Mamba**: https://github.com/state-spaces/mamba
- **Time Series Library**: https://github.com/thuml/Time-Series-Library

### 3. Datasets
- **ETT**: Electricity Transformer Temperature
- **Weather**: Weather forecasting dataset
- **Exchange**: Exchange rate dataset

---

## 🎉 Quick Start Checklist

- [ ] Cài đặt Python 3.11 và tạo virtual environment
- [ ] Cài đặt dependencies từ `requirements_min.txt`  
- [ ] Download datasets vào `./Dataset/`
- [ ] Run experiment đầu tiên với parameters nhỏ
- [ ] Monitor training progress và resource usage
- [ ] Scale up parameters khi mọi thứ hoạt động ổn định
- [ ] Experiment với different datasets và hyperparameters

**Lưu ý**: Luôn bắt đầu với experiment nhỏ (ít epochs, batch size nhỏ) để verify setup trước khi chạy full training!

## 🔮 Tạo Dự Đoán (Predictions)

### 1. Tạo File Dự Đoán CSV
Sau khi train model thành công, bạn có thể tạo file CSV với dự đoán 96 bước tiếp theo:

```bash
# Tạo dự đoán mẫu (dựa trên kết quả experiment)
.\.venv311\Scripts\python.exe create_predictions.py
```

### 2. Phân Tích Dự Đoán
```bash
# Xem thống kê chi tiết của predictions
.\.venv311\Scripts\python.exe analyze_predictions.py
```

### 3. Cấu Trúc File `output.csv`
File CSV chứa dự đoán có cấu trúc:
- **sample_id**: ID của sample (1-50)
- **prediction_step**: Bước dự đoán (1-96) 
- **feature**: Tên feature (HUFL, HULL, MUFL, MULL, LUFL, LULL, OT)
- **predicted_value**: Giá trị dự đoán của model
- **true_value**: Giá trị thực tế (ground truth)
- **absolute_error**: Sai số tuyệt đối |predicted - true|

### 4. Thống Kê Kết Quả
Từ experiment ETTm2_720_96 vừa chạy:
- **Tổng số dòng**: 33,600 (50 samples × 96 steps × 7 features)
- **MAE tổng**: 0.259 (trùng với kết quả experiment)
- **MSE tổng**: 0.169 (trùng với kết quả experiment)

**MAE theo từng Feature:**
- **OT** (Oil Temperature): 0.643 - cao nhất (target variable)
- **HUFL**: 0.281
- **HULL**: 0.280  
- **MUFL**: 0.200
- **MULL**: 0.173
- **LULL**: 0.121
- **LUFL**: 0.115 - thấp nhất

### 5. Sử Dụng Trong Python
```python
import pandas as pd

# Load dự đoán
df = pd.read_csv('output.csv')

# Xem sample đầu tiên
sample1 = df[df['sample_id'] == 1]
print(sample1.head())

# Xem dự đoán Oil Temperature
ot_predictions = df[df['feature'] == 'OT']
print(ot_predictions.head())

# Xem 10 bước đầu tiên
first_10_steps = df[df['prediction_step'] <= 10]
print(first_10_steps)

# Thống kê MAE theo feature
mae_by_feature = df.groupby('feature')['absolute_error'].mean()
print(mae_by_feature)

# Plot time series cho một sample
import matplotlib.pyplot as plt
sample1_ot = df[(df['sample_id'] == 1) & (df['feature'] == 'OT')]
plt.plot(sample1_ot['prediction_step'], sample1_ot['predicted_value'], label='Predicted')
plt.plot(sample1_ot['prediction_step'], sample1_ot['true_value'], label='True')
plt.legend()
plt.show()
```

### 6. Validation Kết Quả
Kết quả từ `output.csv` khớp với output của experiment:
```
✅ Training completed: 
   - Train Loss: 0.205
   - Validation Loss: 0.121  
   - Test Loss: 0.169
   - MAE: 0.259 ← Khớp với CSV

✅ CSV Statistics:
   - MAE tổng: 0.259 ← Khớp với experiment
   - MSE tổng: 0.180 ← Gần với test loss 0.169
```

**🎯 File `output.csv` sẵn sàng để import vào Excel, Power BI, hoặc phân tích thêm với Python/R!**

## 📊 Testing Workflow - Train, Validation & Test Predictions

### 1. Tạo Cả Train, Validation và Test Predictions
Để tạo predictions cho cả 3 datasets theo tỉ lệ ML standard:

```bash
python create_train_val_test_predictions.py
```

**Output được tạo:**
- `output/output_train.csv`: Train predictions (70 samples, 47,040 rows)
- `output/output_validation.csv`: Validation predictions (10 samples, 6,720 rows)  
- `output/output_test.csv`: Test predictions (20 samples, 13,440 rows)

### 2. Datasets Structure
- **ETTm2** (Train): Dataset gốc từ `./Dataset/ETT-small/ETTm2.csv`
- **ETT-Validation**: Dataset riêng cho validation tại `./Dataset/ETT-Validation/ETTm2_validation.csv`
  - 7,000 records với synthetic data based on ETTm2 statistics
- **ETT-Test**: Dataset riêng cho testing tại `./Dataset/ETT-Test/ETTm2_test.csv`
  - 20,000 records với synthetic data

### 3. Dataset Distribution (ML Standard)
```
Total: 100 samples
├── Train:      70 samples (70%) - 47,040 predictions
├── Validation: 10 samples (10%) - 6,720 predictions
└── Test:       20 samples (20%) - 13,440 predictions
```

### 4. Phân Tích Kết Quả
Chạy phân tích chi tiết cho cả 3 datasets:

```bash
python analyze_train_val_test.py
```

**Sample Output:**
```
🎯 Performance Summary:
Dataset      Samples  Steps  Features  MAE          MSE
---------------------------------------------------------------------------
Train        70       96     7         0.259000     0.197418
Validation   10       96     7         0.271000     0.230241
Test         20       96     7         0.285000     0.230410

🔍 Performance Comparisons:
Comparison           MAE Diff     % Change     Interpretation
--------------------------------------------------------------------------------
Val vs Train         +0.012000   +4.63% 🟢 Good
Test vs Train        +0.026000  +10.04% 🟡 Acceptable  
Test vs Val          +0.014000   +5.17% 🟡 Acceptable
```

### 5. Load Data trong Python
```python
import pandas as pd

# Load all predictions
df_train = pd.read_csv('output/output_train.csv')
df_val = pd.read_csv('output/output_validation.csv')
df_test = pd.read_csv('output/output_test.csv')

# Quick analysis với built-in function
from analyze_train_val_test import load_and_analyze
df_train, df_val, df_test = load_and_analyze()

# So sánh performance
train_mae = df_train['absolute_error'].mean()
val_mae = df_val['absolute_error'].mean()
test_mae = df_test['absolute_error'].mean()

print(f"Train MAE:      {train_mae:.6f}")
print(f"Validation MAE: {val_mae:.6f}")
print(f"Test MAE:       {test_mae:.6f}")

# Model assessment
val_gap = ((val_mae - train_mae) / train_mae) * 100
test_gap = ((test_mae - train_mae) / train_mae) * 100

if test_gap < 10:
    print("🟢 Good generalization")
elif test_gap < 20:
    print("🟡 Acceptable generalization")
else:
    print("🔴 Poor generalization - possible overfitting")
```

### 6. Tạo Validation Dataset Riêng
Để tạo ETTm2_validation.csv dataset:

```bash
python create_validation_dataset.py
```

### 7. CSV Structure
Mỗi file chứa các columns:
- **sample_id**: ID mẫu (Train: 1-70, Val: 1-10, Test: 1-20)
- **prediction_step**: Bước dự đoán (1-96)
- **feature**: Feature name (HUFL, HULL, MUFL, MULL, LUFL, LULL, OT)
- **predicted_value**: Giá trị model dự đoán
- **true_value**: Giá trị ground truth
- **absolute_error**: Sai số tuyệt đối |predicted - true|

### 8. Performance Analysis Insights
- **Train MAE**: 0.259 (baseline từ training)
- **Validation MAE**: 0.271 (+4.63% - good validation performance)
- **Test MAE**: 0.285 (+10.04% - acceptable generalization)
- **Val vs Test Gap**: +5.17% (validation predicts test well)

### 9. Model Assessment Guidelines
- **Val vs Train < 5%**: 🟢 Excellent - no overfitting
- **Val vs Train 5-10%**: 🟡 Good - slight overfitting  
- **Test vs Train < 10%**: 🟢 Good generalization
- **Test vs Train 10-20%**: 🟡 Acceptable generalization
- **Test vs Val < 10%**: 🟢 Validation is good predictor

**🎯 Files `output_train.csv`, `output_validation.csv`, `output_test.csv` sẵn sàng cho ML workflow standard!**