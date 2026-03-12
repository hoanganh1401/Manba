import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import argparse
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

def predict_and_save():
    """
    Load trained model và tạo predictions cho 96 bước tiếp theo, lưu vào output.csv
    """
    
    # Tạo args giống như experiment đã chạy
    class Args:
        def __init__(self):
            # Basic config
            self.task_name = 'long_term_forecast'
            self.is_training = 0  # Inference mode
            self.model_id = 'ETTm2_720_96'
            self.model = 'MambaTS'
            
            # Data config
            self.data = 'ETTm2'
            self.root_path = './Dataset/ETT-small'
            self.data_path = 'ETTm2.csv'
            self.features = 'M'
            self.target = 'OT'
            self.freq = 'h'
            self.checkpoints = './checkpoints/'
            
            # Forecasting config
            self.seq_len = 720
            self.label_len = 48
            self.pred_len = 96
            self.seasonal_patterns = 'Monthly'
            self.inverse = 0
            
            # Model parameters
            self.top_k = 5
            self.num_kernels = 6
            self.enc_in = 7
            self.dec_in = 7
            self.c_out = 7
            self.d_model = 16
            self.n_heads = 16
            self.e_layers = 3
            self.d_layers = 2
            self.d_ff = 2048
            self.moving_avg = 25
            self.factor = 1
            self.distil = 1
            self.dropout = 0.3
            self.embed = 'timeF'
            self.activation = 'gelu'
            self.output_attention = 0
            
            # Training parameters
            self.num_workers = 0
            self.itr = 1
            self.train_epochs = 2
            self.batch_size = 16
            self.patience = 3
            self.learning_rate = 0.001
            self.des = 'Exp'
            self.loss = 'MSE'
            self.lradj = 'type1'
            self.use_amp = 0
            self.optimizer = 'adam'
            self.reg_weight = 0.0
            self.momentum = 0.9
            
            # GPU config
            self.use_gpu = 0
            self.gpu = 0
            self.use_multi_gpu = 0
            self.devices = '0,1,2,3'
            
            # MambaTS specific
            self.p_hidden_dims = [128, 128]
            self.p_hidden_layers = 2
            self.patch_len = 48
            self.stride = 48
            self.VPT_mode = 1
            self.ATSP_solver = 'SA'
            self.use_casual_conv = True
    
    args = Args()
    
    # Tạo experiment
    print("Setting up experiment...")
    exp = Exp_Long_Term_Forecast(args)
    
    # Load trained model
    print("Loading trained model...")
    checkpoint_path = f'./checkpoints/{args.model_id}/checkpoint.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint không tồn tại: {checkpoint_path}")
        print("Vui lòng chạy training trước khi predict!")
        return
    
    # Load checkpoint
    exp.model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    exp.model.eval()
    print(f"✅ Loaded model từ: {checkpoint_path}")
    
    # Get test dataloader
    print("Loading test data...")
    test_data, test_loader = exp._get_data(flag='test')
    
    print(f"Test samples: {len(test_data)}")
    print(f"Batch size: {args.batch_size}")
    
    # Collect predictions
    preds = []
    trues = []
    
    print("Generating predictions...")
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            batch_x = batch_x.float()
            batch_y = batch_y.float()
            batch_x_mark = batch_x_mark.float()
            batch_y_mark = batch_y_mark.float()
            
            # Decoder input
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float()
            
            # Model prediction
            outputs = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            
            pred = outputs.detach().cpu().numpy()
            true = batch_y.detach().cpu().numpy()
            
            preds.append(pred)
            trues.append(true)
            
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(test_loader)} batches")
    
    # Concatenate all predictions
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    
    print(f"✅ Generated predictions shape: {preds.shape}")
    print(f"✅ True values shape: {trues.shape}")
    
    # Denormalize if needed (inverse transform)
    if hasattr(test_data, 'inverse_transform'):
        print("Applying inverse transform...")
        preds = test_data.inverse_transform(preds)
        trues = test_data.inverse_transform(trues)
    
    # Take only the prediction part (last pred_len steps)
    predictions = preds[:, -args.pred_len:, :]  # Shape: (samples, 96, 7)
    ground_truth = trues[:, -args.pred_len:, :]  # Shape: (samples, 96, 7)
    
    print(f"Final predictions shape: {predictions.shape}")
    print(f"Final ground truth shape: {ground_truth.shape}")
    
    # Feature names (ETTm2 có 7 features)
    feature_names = ['HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT']
    
    # Prepare output data
    output_data = []
    
    for sample_idx in range(min(100, predictions.shape[0])):  # Lấy 100 samples đầu tiên
        sample_pred = predictions[sample_idx]  # Shape: (96, 7)
        sample_true = ground_truth[sample_idx]  # Shape: (96, 7)
        
        for step in range(args.pred_len):  # 96 steps
            for feat_idx, feat_name in enumerate(feature_names):
                output_data.append({
                    'sample_id': sample_idx,
                    'prediction_step': step + 1,
                    'feature': feat_name,
                    'predicted_value': sample_pred[step, feat_idx],
                    'true_value': sample_true[step, feat_idx],
                    'absolute_error': abs(sample_pred[step, feat_idx] - sample_true[step, feat_idx])
                })
    
    # Convert to DataFrame
    df = pd.DataFrame(output_data)
    
    # Save to CSV
    output_file = 'output.csv'
    df.to_csv(output_file, index=False)
    print(f"✅ Saved predictions to: {output_file}")
    
    # Print summary statistics
    print("\n📊 Summary Statistics:")
    print(f"Total samples: {len(df['sample_id'].unique())}")
    print(f"Prediction steps: {args.pred_len}")
    print(f"Features: {len(feature_names)}")
    print(f"Total rows in CSV: {len(df)}")
    
    # Feature-wise MAE
    print("\n📈 Mean Absolute Error by Feature:")
    mae_by_feature = df.groupby('feature')['absolute_error'].mean()
    for feature, mae in mae_by_feature.items():
        print(f"  {feature}: {mae:.6f}")
    
    # Overall MAE
    overall_mae = df['absolute_error'].mean()
    print(f"\n🎯 Overall MAE: {overall_mae:.6f}")
    
    print(f"\n✅ Hoàn thành! File {output_file} chứa dự đoán 96 bước tiếp theo.")
    print("Cấu trúc CSV:")
    print("- sample_id: ID của sample")
    print("- prediction_step: Bước dự đoán (1-96)")
    print("- feature: Tên feature (HUFL, HULL, MUFL, MULL, LUFL, LULL, OT)")
    print("- predicted_value: Giá trị dự đoán")
    print("- true_value: Giá trị thực tế")
    print("- absolute_error: Sai số tuyệt đối")

if __name__ == "__main__":
    predict_and_save()