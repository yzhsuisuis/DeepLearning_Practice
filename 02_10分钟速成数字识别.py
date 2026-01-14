import matplotlib
import numpy as np

matplotlib.use("TkAgg")  # 必须在 import pyplot 之前
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt


class Net(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(28 * 28, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, 64)
        self.fc4 = torch.nn.Linear(64, 10)

    def forward(self, x):
        x = torch.nn.functional.relu(self.fc1(x))
        x = torch.nn.functional.relu(self.fc2(x))
        x = torch.nn.functional.relu(self.fc3(x))
        x = torch.nn.functional.log_softmax(self.fc4(x), dim=1)
        return x


def get_data_loader(is_train):
    to_tensor = transforms.Compose([transforms.ToTensor()])
    data_set = MNIST("", is_train, transform=to_tensor, download=True)
    return DataLoader(data_set, batch_size=15, shuffle=True)


def evaluate(test_data, net):
    n_correct = 0
    n_total = 0
    with torch.no_grad():
        for (x, y) in test_data:
            outputs = net.forward(x.view(-1, 28 * 28))
            for i, output in enumerate(outputs):
                if torch.argmax(output) == y[i]:
                    n_correct += 1
                n_total += 1
    return n_correct / n_total


def main():
    train_data = get_data_loader(is_train=True)
    test_data = get_data_loader(is_train=False)
    net = Net()

    print("initial accuracy:", evaluate(test_data, net))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    for epoch in range(2):
        for (x, y) in train_data:
            net.zero_grad()
            output = net.forward(x.view(-1, 28 * 28))
            loss = torch.nn.functional.nll_loss(output, y)
            loss.backward()
            optimizer.step()
        print("epoch", epoch, "accuracy:", evaluate(test_data, net))

    for (n, (x, _)) in enumerate(test_data):
        if n > 3:
            break
        predict = torch.argmax(net.forward(x[0].view(-1, 28 * 28)))
        plt.figure(n)
        plt.imshow(x[0].view(28, 28))
        plt.title("prediction: " + str(int(predict)))
    # plt.show()

    # ② 识别同目录 number.png（反色 + 概率）
    from PIL import Image
    import torchvision.transforms as T

    def predict_file_prob(net, path):
        net.eval()
        transform = T.Compose([
            T.Grayscale(num_output_channels=1),
            T.Resize((28, 28)),
            T.ToTensor(),                      # 0-1
        ])
        x = transform(Image.open(path))  # 0-1 白底黑字
        x = T.functional.invert(x)  # 黑底白字
        # 粗化 + 二值化：去掉灰边，线宽≥3 px
        x[x < 0.5] = 0
        x[x >= 0.5] = 1
        x = x.unsqueeze(0)
        with torch.no_grad():
            logit = net(x.view(-1, 28 * 28))
            prob  = torch.exp(logit)           # log_softmax → 概率
        pred = prob.argmax().item()
        img = Image.open(path).convert('L')
        arr = np.array(img)
        print("最小灰度", arr.min(), "最大灰度", arr.max())
        print("预测数字：", pred)
        print("10 类概率：", " ".join(f"{p:.4f}" for p in prob.squeeze()))
        print("总和校验：", prob.sum().item())
        return pred

    predict_file_prob(net, "number.png")

if __name__ == "__main__":
    main()
