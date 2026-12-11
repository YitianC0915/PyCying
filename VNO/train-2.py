import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchinfo import summary
from tqdm import tqdm

sys.path.append('..')
import cying.nn as cynn

# ================= 配置区 =================
DATA_ROOT = '/root/autodl-tmp/imagenet'
BATCH_SIZE = 1024
EPOCHS = 300
LR = 0.001
NUM_WORKERS = 8
SAVE_DIR = './checkpoints'
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ================= 模型（你给的 params） =================
size = (224, 224)
params = [
    {
        'size': size,
        'in_channels': 3,
        'out_channels': 8,
        'history_channels': [0, ],
        'hidden_width': 32,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    },
    {
        'size': (128, 128),
        'in_channels': 8,
        'out_channels': 16,
        'history_channels': [3, 0],
        'hidden_width': 32,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    },
    {
        'size': (64, 64),
        'in_channels': 16,
        'out_channels': 32,
        'history_channels': [3, 8, 0],
        'hidden_width': 64,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    },
    {
        'size': (32, 32),
        'in_channels': 32,
        'out_channels': 64,
        'history_channels': [3, 8, 16, 0],
        'hidden_width': 128,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    },
    {
        'size': (16, 16),
        'in_channels': 64,
        'out_channels': 128,
        'history_channels': [3, 8, 16, 32, 0],
        'hidden_width': 256,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    },
    {
        'size': (8, 8),
        'in_channels': 128,
        'out_channels': 256,
        'history_channels': [3, 8, 16, 32, 64, 0],
        'hidden_width': 512,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    },
    {
        'size': (4, 4),
        'in_channels': 256,
        'out_channels': 512,
        'history_channels': [3, 8, 16, 32, 64, 128, 0],
        'hidden_width': 1024,
        'spe_opt_size': None,
        'spa_opt_size': 5,
        'num_heads': None,
        'd_head': None,
        'att_residual': True
    }
]

class ImageNetModel(nn.Module):
    def __init__(self, params, num_classes=1000):
        super().__init__()
        self.backbone = cynn.OperatorModel2d(params)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

model = ImageNetModel(params, num_classes=1000).to(device)
print(summary(model))

# ================= 数据加载 =================
IMG_SIZE = 224
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, 'train'), train_transform)
val_dataset = datasets.ImageFolder(os.path.join(DATA_ROOT, 'val'), val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)

print(f'Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}')

# ================= 损失与优化器 =================
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR)

# ================= 训练循环 =================
def train_one_epoch(epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]', ncols=120)
    for batch_idx, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.2f}%',
            'lr': f'{optimizer.param_groups[0]["lr"]:.2e}',
        })

    return running_loss / total, 100. * correct / total

@torch.no_grad()
def evaluate(epoch):
    model.eval()
    correct = 0
    total = 0
    pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]  ', ncols=120)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        pbar.set_postfix({'acc': f'{100. * correct / total:.2f}%'})
    return 100. * correct / total

# ================= 主循环 =================
best_acc = 0.0
for epoch in range(EPOCHS):
    start = time.time()
    train_loss, train_acc = train_one_epoch(epoch)
    val_acc = evaluate(epoch)
    elapsed = time.time() - start
    print(f'--- Epoch {epoch+1} | Train Loss: {train_loss:.4f} | '
          f'Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | Time: {elapsed:.1f}s ---')

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc,
        }, os.path.join(SAVE_DIR, 'best_model.pth'))
        print(f'  -> Saved new best model (acc={best_acc:.2f}%)')

print(f'Training done. Best Val Acc: {best_acc:.2f}%')