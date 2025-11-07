import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

# 超参数
batch_size_train = 1000
batch_size_test = 1000

class Reshape(nn.Module):
    def forward(self, x):
        output = x.view(-1, 1, 28, 28)
        return output

class PrintShape(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name  # 给打印层起个名字，方便区分
    def forward(self, x):
        # print(f"{self.name}形状: {x.shape}")
        return x  # 不改变数据，仅打印形状



# 数据加载
def data_loader():
    test_data = pd.read_csv('digit-recognizer/test.csv')
    test_data = torch.from_numpy(test_data.values).to(dtype=torch.float32)
    test_tensor = test_data.view(-1, 1, 28, 28)
    test_dataset = TensorDataset(test_data)

    full_train_dataset = datasets.MNIST(root='./data',download=True,train=True,transform=transforms.ToTensor())
    # 将总训练集划分为训练集、验证集
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(full_train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size_train, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size_train, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size_test, shuffle=False)

    # images, labels = next(iter(train_loader))
    # print(images[0].shape)
    return test_data, train_loader, test_loader, val_loader

# 模型构建
class LeNet5(nn.Module):
    def __init__(self):
        super(LeNet5, self).__init__()
        self.net = nn.Sequential(
            Reshape(),
            PrintShape(name="Reshape之后"),

            nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2),
            PrintShape(name="第一层卷积后"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            PrintShape(name="第一层池化后"),

            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            PrintShape(name="第二层池化后"),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            PrintShape(name="第二层池化后"),

            nn.Flatten(),
            PrintShape(name="展平后"),

            nn.Linear(in_features=16 * 5 * 5, out_features=120),
            nn.ReLU(),
            nn.Linear(in_features=120, out_features=84),
            nn.ReLU(),
            nn.Linear(in_features=84, out_features=10)
        )
    def forward(self, x):
        return self.net(x)

# 测试
def test_model(test_loader, model):
    predictions = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # test_tensor = torch.from_numpy(test_data).to(dtype=torch.float32)
    # test_tensor = test_tensor.view(-1, 1, 28, 28) # 补充维度：从[N, 784] → [N, 1, 28, 28]（适配卷积层输入）
    # test_dataset = TensorDataset(test_data)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size_test, shuffle=False)

    model.eval()
    with torch.no_grad():
        for batch_idx, (data,) in enumerate(test_loader):
            data = data.to(device)
            output = model(data)
            # predictions.append(output.argmax(dim=1).item())
            batch_preds = output.argmax(dim=1).cpu().numpy()
            predictions.extend(batch_preds)
    return predictions


# 训练
def train_model(model, train_loader, val_loader):
    best_acc = 0
    best_model_wts = None
    train_losses = []
    val_losses = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # model = LeNet5()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    model.train()
    for epoch in range(100):
        loss_sum = 0.0
        total_batches = 0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss_sum += loss.item()
            total_batches += 1
            loss.backward()
            optimizer.step()

            print(f'Train batch: {batch_idx}, Loss: {loss.item():>7f}')

        avg_loss = loss_sum / total_batches
        train_losses.append(avg_loss)
        print(f'Train epoch: {epoch + 1}, Loss: {avg_loss:>7f}')

        # 验证阶段
        print('在验证集上进行验证：')
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        avg_loss = val_loss / len(val_loader.dataset)
        val_losses.append(avg_loss)
        val_acc = correct / len(val_loader.dataset)
        print(f'Validation loss: {avg_loss:>7f}')
        print(f'Validation accuracy: {val_acc:>7f}')

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = model.state_dict()
            print(f'→ 保存最佳模型（验证准确率：{best_acc:.4f}）')

    torch.save(model.state_dict(), 'final_model.pth')
    model.load_state_dict(best_model_wts)
    torch.save(best_model_wts, 'best_model.pth')  # 保存最佳模型

    return model, train_losses, val_losses

# 画图
def draw(train_losses, val_losses):
    plt.figure(figsize=(10, 10))
    plt.plot(
        range(1, len(train_losses) + 1),
        train_losses,
        label="Train Loss",
    )
    plt.plot(
        range(1, len(val_losses) + 1),
        val_losses,
        label="Validation Loss",
    )
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss Curve')
    plt.legend()
    plt.show()

# 结果可视化
def result_look(test_data, predictions):
    test_img = test_data.view(-1, 28, 28)
    n_rows = 5  # 行数
    n_cols = 5  # 列数
    total_images = n_rows * n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 20))
    axes = axes.ravel()
    for i in range(total_images):
        idx = np.random.randint(0, len(test_data))
        img = test_img[idx]
        label = predictions[idx]
        axes[i].imshow(img)
        axes[i].set_title(f"label:{int(label)}", color='white')
        axes[i].axis('off')
    plt.subplots_adjust(hspace=0.5)
    fig.patch.set_facecolor('#1e293b')
    plt.show()



# main
def main():
    model = LeNet5() # 初始化
    test_data, train_loader, test_loader, val_loader= data_loader() # test_data用于结果可视化
    model, train_losses, val_losses=train_model(model, train_loader, val_loader)
    draw(train_losses, val_losses)
    model.load_state_dict(torch.load('best_model.pth'))
    predictions = test_model(test_loader, model)
    result_look(test_data, predictions)
    sub = pd.read_csv('digit-recognizer/sample_submission.csv')
    sub['Label'] = predictions
    sub.to_csv('submission.csv', index=False)


if __name__ == '__main__':
    main()