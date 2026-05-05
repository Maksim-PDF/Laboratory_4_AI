import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings('ignore')

# 1. Загрузка и подготовка данных
data = pd.read_csv(r"B:\Учёба\2 курс\4 Семестр\Введение в ИИ\Лабораторная 4\min_water.csv")

# Целевые переменные
y_binary = data['BINARY'].values.astype(np.float32)          # бинарная метка
y_multiclass_raw = data['MULTICLASS'].values                 # метки 1..5A

# Признаки (VAR1...VAR23)
feature_cols = [f'VAR{i}' for i in range(1, 24)]
X = data[feature_cols].values.astype(np.float32)

# 1.1 Корреляционный анализ и отбор признаков
corr_matrix = pd.DataFrame(X, columns=feature_cols).corr() # Считаем матрицу корреляции Пирсона размером 23×23

# Тепловая карта корреляций
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
            square=True, linewidths=0.5)
plt.title('Корреляционная матрица признаков')
plt.tight_layout()
plt.show()

# Исключаем признаки с |r| > 0.75
upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)) # верхний треугольник 
to_drop = set()
threshold = 0.75
for col in upper_tri.columns:
    for row in upper_tri.index:
        if abs(upper_tri.loc[row, col]) > threshold:
            to_drop.add(col)   # удаляем второй признак из пары

print(f'Признаки к удалению: {to_drop}')
selected_features = list(set(feature_cols) - to_drop)
print(f'Отобрано признаков: {len(selected_features)} ')
X_selected = data[selected_features].values.astype(np.float32) # ормируем новую матрицу признаков X_selected только с отобранными столбцами.

# 1.2 Разделение выборки 
X_train_val, X_test, y_train_val, y_test, y_multi_train_val, y_multi_test = train_test_split(
    X_selected, y_binary, y_multiclass_raw, test_size=0.2, random_state=42,
    stratify=y_multiclass_raw
)

X_train, X_val, y_train, y_val, y_multi_train, y_multi_val = train_test_split(
    X_train_val, y_train_val, y_multi_train_val, test_size=0.25, random_state=42,
    stratify=y_multi_train_val
)
print(f'Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}')

# 1.3 Стандартизация
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Преобразуем в тензоры
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)   # для BCELoss
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# 2. Бинарная классификация (один нейрон, сигмоида)
class BinaryMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

model_bin = BinaryMLP(X_train.shape[1])
criterion_bin = nn.BCELoss()
optimizer_bin = optim.Adam(model_bin.parameters(), lr=0.001)

dataset_train = TensorDataset(X_train_t, y_train_t)
dataset_val = TensorDataset(X_val_t, y_val_t)
loader_train = DataLoader(dataset_train, batch_size=8, shuffle=True)
loader_val = DataLoader(dataset_val, batch_size=8)

epochs = 300
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(epochs):
    model_bin.train()
    running_loss = 0.0
    correct, total = 0, 0
    for xb, yb in loader_train:
        optimizer_bin.zero_grad() #обнуляем градиенты из предыдущего шага
        out = model_bin(xb)
        loss = criterion_bin(out, yb)
        loss.backward() #обратное распространение ошибки
        optimizer_bin.step() #Обновляет веса модели,
        running_loss += loss.item() * xb.size(0)
        pred = (out > 0.5).float()
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    train_loss = running_loss / total
    train_acc = correct / total
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # Валидация
    model_bin.eval()
    val_loss = 0.0
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in loader_val:
            out = model_bin(xb)
            loss = criterion_bin(out, yb)
            val_loss += loss.item() * xb.size(0)
            pred = (out > 0.5).float()
            correct += (pred == yb).sum().item()
            total += yb.size(0)
    val_losses.append(val_loss / total)
    val_accs.append(correct / total)

    if (epoch+1) % 50 == 0:
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_accs[-1]:.4f}')

# Графики для бинарной классификации
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.title('Бинарная классификация: Функция потерь')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Acc')
plt.plot(val_accs, label='Val Acc')
plt.title('Бинарная классификация: Accuracy')
plt.xlabel('Эпоха')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('binary_training.png')
plt.show()

# Оценка на тесте
model_bin.eval()
with torch.no_grad():
    out_test = model_bin(X_test_t)
    test_acc_bin = ((out_test > 0.5).float() == y_test_t).float().mean().item()
print(f'Binary Test Accuracy: {test_acc_bin:.4f}')


# 3. Многоклассовая классификация (5 классов)
y_multi_train_adj = y_multi_train - 1
y_multi_val_adj = y_multi_val - 1
y_multi_test_adj = y_multi_test - 1

y_mtrain_t = torch.tensor(y_multi_train_adj, dtype=torch.long)
y_mval_t = torch.tensor(y_multi_val_adj, dtype=torch.long)
y_mtest_t = torch.tensor(y_multi_test_adj, dtype=torch.long)

class MultiMLP(nn.Module):
    def __init__(self, input_dim, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes)
        )

    def forward(self, x):
        return self.net(x)   # логиты

model_multi = MultiMLP(X_train.shape[1], num_classes=5)
criterion_multi = nn.CrossEntropyLoss()
optimizer_multi = optim.Adam(model_multi.parameters(), lr=0.001)

dataset_train_multi = TensorDataset(X_train_t, y_mtrain_t)
dataset_val_multi = TensorDataset(X_val_t, y_mval_t)
loader_train_multi = DataLoader(dataset_train_multi, batch_size=8, shuffle=True)
loader_val_multi = DataLoader(dataset_val_multi, batch_size=8)

epochs = 300
train_losses_m, val_losses_m = [], []
train_accs_m, val_accs_m = [], []

for epoch in range(epochs):
    model_multi.train()
    running_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader_train_multi:
        optimizer_multi.zero_grad()
        out = model_multi(xb)
        loss = criterion_multi(out, yb)
        loss.backward()
        optimizer_multi.step()
        running_loss += loss.item() * xb.size(0)
        _, preds = torch.max(out, 1)
        correct += (preds == yb).sum().item()
        total += yb.size(0)
    train_loss = running_loss / total
    train_acc = correct / total
    train_losses_m.append(train_loss)
    train_accs_m.append(train_acc)

    model_multi.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader_val_multi:
            out = model_multi(xb)
            loss = criterion_multi(out, yb)
            val_loss += loss.item() * xb.size(0)
            _, preds = torch.max(out, 1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)
    val_losses_m.append(val_loss / total)
    val_accs_m.append(correct / total)

    if (epoch+1) % 50 == 0:
        print(f'Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_losses_m[-1]:.4f}, Val Acc: {val_accs_m[-1]:.4f}')

# Графики многоклассовой классификации
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(train_losses_m, label='Train Loss')
plt.plot(val_losses_m, label='Val Loss')
plt.title('Multiclass: Функция потерь')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accs_m, label='Train Acc')
plt.plot(val_accs_m, label='Val Acc')
plt.title('Multiclass: Accuracy')
plt.xlabel('Эпоха')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig('multiclass_training.png')
plt.show()

# Тест
model_multi.eval()
with torch.no_grad():
    out_test_m = model_multi(X_test_t)
    test_acc_multi = (torch.argmax(out_test_m, 1) == y_mtest_t).float().mean().item()
print(f'Multiclass Test Accuracy: {test_acc_multi:.4f}')

print(f'\nСравнение точности на тесте: Бинарная = {test_acc_bin:.4f}, Многоклассовая = {test_acc_multi:.4f}')


# 4. Классификация с исключением одного класса
X_full = X_selected
y_full = y_multiclass_raw   # 1..5

results_exclusion = {}

for excl_class in range(1, 6):
    print(f'\n=== Исключаем класс {excl_class} ===')

    # Маски для исключения
    mask_train = (y_full != excl_class)
    X_sub = X_full[mask_train]
    y_sub = y_full[mask_train]

    # Перенумерация в 0..3
    unique = np.unique(y_sub)
    mapping = {old: new for new, old in enumerate(sorted(unique))}
    y_sub_remapped = np.array([mapping[y] for y in y_sub])

    # Split train/val/test
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sub, y_sub_remapped, test_size=0.2, random_state=42, stratify=y_sub_remapped
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=0.25, random_state=42, stratify=y_tr
    )

    # Стандартизация
    scaler_ex = StandardScaler()
    X_tr = scaler_ex.fit_transform(X_tr)
    X_va = scaler_ex.transform(X_va)
    X_te = scaler_ex.transform(X_te)

    # Тензоры
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    # Модель для 4 классов
    class ExclMLP(nn.Module):
        def __init__(self, input_dim, num_classes=4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, num_classes)
            )

        def forward(self, x):
            return self.net(x)

    model_ex = ExclMLP(X_tr.shape[1], num_classes=4)
    criterion_ex = nn.CrossEntropyLoss()
    optimizer_ex = optim.Adam(model_ex.parameters(), lr=0.001)

    loader_tr = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=8, shuffle=True)
    loader_va = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=8)

    # Обучение
    for epoch in range(200): 
        model_ex.train()
        for xb, yb in loader_tr:
            optimizer_ex.zero_grad()
            loss = criterion_ex(model_ex(xb), yb)
            loss.backward()
            optimizer_ex.step()

    # Точность на тесте (для оставшихся классов)
    model_ex.eval()
    with torch.no_grad():
        out_te = model_ex(X_te_t)
        test_acc = (torch.argmax(out_te, 1) == y_te_t).float().mean().item()
    print(f'Точность на тесте (без класса {excl_class}): {test_acc:.4f}')

    # Анализ предсказаний для исключённого класса
    X_excl = X_full[~mask_train]   # образцы исключённого класса
    if len(X_excl) == 0:
        print('Нет образцов исключённого класса.')
        continue
    X_excl_scaled = scaler_ex.transform(X_excl)
    X_excl_t = torch.tensor(X_excl_scaled, dtype=torch.float32)
    with torch.no_grad():
        preds_excl = torch.argmax(model_ex(X_excl_t), 1).numpy()

    # Подсчёт распределения предсказаний
    unique_preds, counts = np.unique(preds_excl, return_counts=True)
    print('Распределение предсказаний для исключённого класса:')
    for pred, cnt in zip(unique_preds, counts):
        # pred – это номер 0..3, узнаем исходный класс по обратному маппингу
        orig_class = [k for k, v in mapping.items() if v == pred][0]
        print(f'  Предсказанный класс {pred} (исходный класс {orig_class}): {cnt} образцов')

    results_exclusion[excl_class] = {
        'test_acc': test_acc,
        'pred_dist': dict(zip(unique_preds, counts)),
        'mapping': mapping
    }

# Вывод сводной таблицы
print('\n=== Сводка по исключению классов ===')
for c in range(1, 6):
    print(f"Класс {c}: точность на оставшихся = {results_exclusion[c]['test_acc']:.4f}")