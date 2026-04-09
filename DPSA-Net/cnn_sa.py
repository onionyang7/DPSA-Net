import torch
import torch.nn as nn
import numpy as np
from sklearn import metrics
from custom_data10 import bpdata_train, bpdata_test
import os

# =================== 数据加载 ===================
bp_train_dataset = bpdata_train(
    csv_file='D:/github/Cuff_less_BP_Prediction1/cleaned9/bp_train.csv',
    root_dir='D:/github/Cuff_less_BP_Prediction1/cleaned9/cleaned/train')

bp_test_dataset = bpdata_test(
    csv_file='D:/github/Cuff_less_BP_Prediction1/cleaned12/bp_test.csv',
    root_dir='D:/github/Cuff_less_BP_Prediction1/cleaned12/cleaned/test')

batch_size = 100
train_loader = torch.utils.data.DataLoader(dataset=bp_train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(dataset=bp_test_dataset, batch_size=1, shuffle=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =================== 单卷积空间注意力模块 ===================
class SpatialAttention2D(nn.Module):
    def __init__(self):
        super(SpatialAttention2D, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=5, padding=2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        combined = torch.cat([max_out, avg_out], dim=1)
        att = self.sigmoid(self.conv(combined))
        return x * att

# =================== 模型定义 ===================
class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 3, kernel_size=2, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.attention = SpatialAttention2D()
        self.layer2 = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=2, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.flatten_size = 750  # 根据输入实际调整
        self.fc1 = nn.Linear(self.flatten_size, 150)
        self.fc2 = nn.Linear(150, 2)

    def forward(self, x):
        out = self.layer1(x)
        out = self.attention(out)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.fc2(out)
        return out

# =================== 评估函数 ===================
def evaluate_model(model, test_loader, device):
    model.eval()
    sbp_pred, sbp_true = [], []
    dbp_pred, dbp_true = [], []

    with torch.no_grad():
        for idx, (data, label) in enumerate(test_loader):
            data = data.float().unsqueeze(1).to(device)
            label = label.float().to(device)
            outputs = model(data).squeeze(0)
            sbp_true.append(label[0, 0].cpu().item())
            sbp_pred.append(outputs[0].cpu().item())
            dbp_true.append(label[0, 1].cpu().item())
            dbp_pred.append(outputs[1].cpu().item())
            print(f"{idx}: Predicted: {outputs.cpu().numpy()}, True: {label.cpu().numpy()}")

    mae_sbp = metrics.mean_absolute_error(sbp_true, sbp_pred)
    mae_dbp = metrics.mean_absolute_error(dbp_true, dbp_pred)
    me_sbp = np.mean(np.array(sbp_pred) - np.array(sbp_true))
    me_dbp = np.mean(np.array(dbp_pred) - np.array(dbp_true))
    sd_sbp = np.std(np.array(sbp_pred) - np.array(sbp_true))
    sd_dbp = np.std(np.array(dbp_pred) - np.array(dbp_true))
    return mae_sbp, mae_dbp, me_sbp, me_dbp, sd_sbp, sd_dbp

# =================== 训练函数 ===================
def train_model(model, train_loader, test_loader, num_epochs=1000, lr=1e-3, weight_decay=1e-3, save_dir='saved_models'):
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    os.makedirs(save_dir, exist_ok=True)
    best_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        for data, label in train_loader:
            data = data.float().unsqueeze(1).to(device)
            label = label.float().to(device)
            outputs = model(data)
            loss = criterion(outputs, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_path = os.path.join(save_dir, f'best_model_epoch{epoch+1}_loss{best_loss:.4f}.ckpt')
            torch.save(model.state_dict(), save_path)
            mae_sbp, mae_dbp, me_sbp, me_dbp, sd_sbp, sd_dbp = evaluate_model(model, test_loader, device)
            print(f'✅ Epoch {epoch+1}: Saved best model with loss {best_loss:.4f}')
            print(f'   SBP MAE: {mae_sbp:.4f} | DBP MAE: {mae_dbp:.4f}')
            print(f'   SBP ME: {me_sbp:.4f}  | DBP ME: {me_dbp:.4f}')
            print(f'   SBP SD: {sd_sbp:.4f}  | DBP SD: {sd_dbp:.4f}')
        else:
            print(f'Epoch {epoch+1}: Avg Loss = {avg_loss:.4f}')

# =================== 主执行入口 ===================
if __name__ == '__main__':
    model = ConvNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📦 模型总参数量：{total_params:,}")
    print(f"🧠 可训练参数量：{trainable_params:,}")
    train_model(model, train_loader, test_loader, num_epochs=200, save_dir='D:/github/Cuff_less_BP_Prediction1/model_save')
