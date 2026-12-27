"""
Evcil Hayvan Irk Siniflandirma - ResNet-152 (Oxford-IIIT Pet, 37 sinif)

Kullanim:
    python pet_siniflandirma.py                      # egitim
    python pet_siniflandirma.py --tahmin resim.jpg   # tek resim tahmini

Colab: once drive.mount('/content/drive') calistirin, sonra
    !python pet_siniflandirma.py
"""
import argparse
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

SEED = 42
START_EPOCH, TOPLAM_EPOCH = 20, 80
BATCH_SIZE, LR = 16, 1e-4

KLASOR = "/content/drive/MyDrive" if os.path.isdir("/content/drive/MyDrive") else "."
BASLANGIC_AGIRLIK = os.path.join(KLASOR, "resnet152_224px_20epoch.pth")
FINAL_AGIRLIK = os.path.join(KLASOR, "resnet152_final_autosave.pth")
GRAFIK = os.path.join(KLASOR, "egitim_grafikleri.png")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    normalize,
])
transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize,
])


def veri_yukle():
    # Iki ayri nesne: egitimde augmentation var, validasyonda yok
    train_data = datasets.OxfordIIITPet(root="./data", split="trainval",
                                        download=True, transform=transform_train)
    val_data = datasets.OxfordIIITPet(root="./data", split="trainval",
                                      download=True, transform=transform_val)
    idx = torch.randperm(len(train_data),
                         generator=torch.Generator().manual_seed(SEED)).tolist()
    n = int(0.80 * len(idx))
    train_loader = DataLoader(Subset(train_data, idx[:n]), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(Subset(val_data, idx[n:]), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, val_loader


def model_olustur(weights=None):
    model = models.resnet152(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 37)
    return model


def baslangic_modeli():
    """20 epoch agirligini yukler; yoksa/bozuksa ImageNet agirligina doner."""
    model = model_olustur()
    try:
        lokal = "baslangic_lokal.pth"
        shutil.copy(BASLANGIC_AGIRLIK, lokal)
        model.load_state_dict(torch.load(lokal, map_location=device))
        print("20 epoch agirliklari yuklendi.")
    except Exception as e:
        print(f"Agirlik yuklenemedi ({e}). ImageNet agirliklari kullaniliyor.")
        model = model_olustur(models.ResNet152_Weights.DEFAULT)
    return model.to(device)


def bir_epoch(model, loader, criterion, optimizer=None):
    egitim = optimizer is not None
    model.train(egitim)
    kayip, dogru, toplam, cpu = 0.0, 0, 0, []
    with torch.set_grad_enabled(egitim):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if egitim:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            kayip += loss.item() * labels.size(0)
            dogru += (outputs.argmax(1) == labels).sum().item()
            toplam += labels.size(0)
            cpu.append(psutil.cpu_percent())
    return kayip / toplam, 100 * dogru / toplam, float(np.mean(cpu))


def grafik_ciz(g):
    x = g["epoch"]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    ax[0, 0].plot(x, g["train_acc"], label="Train Acc")
    ax[0, 0].plot(x, g["val_acc"], label="Val Acc")
    ax[0, 0].set_title("Dogruluk (%)")
    ax[0, 0].legend()
    ax[0, 1].plot(x, g["train_loss"], label="Train Loss")
    ax[0, 1].plot(x, g["val_loss"], label="Val Loss")
    ax[0, 1].set_title("Kayip")
    ax[0, 1].legend()
    ax[1, 0].plot(x, g["cpu"], marker="o")
    ax[1, 0].set_title("CPU Yuku (%)")
    ax[1, 1].bar(x, g["vram"])
    ax[1, 1].set_title("GPU VRAM (MB)")
    fig.tight_layout()
    fig.savefig(GRAFIK, dpi=150)
    plt.close(fig)


def egit():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print("Cihaz:", device)
    train_loader, val_loader = veri_yukle()
    model = baslangic_modeli()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    g = {k: [] for k in ["epoch", "train_acc", "val_acc",
                         "train_loss", "val_loss", "cpu", "vram"]}

    for epoch in range(START_EPOCH, TOPLAM_EPOCH):
        tr_loss, tr_acc, cpu = bir_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc, _ = bir_epoch(model, val_loader, criterion)
        vram = (torch.cuda.memory_reserved(device) / 1024**2
                if torch.cuda.is_available() else 0.0)
        for k, v in zip(g, [epoch + 1, tr_acc, va_acc, tr_loss, va_loss, cpu, vram]):
            g[k].append(v)
        print(f"Epoch [{epoch + 1}/{TOPLAM_EPOCH}] | Train Acc: %{tr_acc:.2f} | "
              f"Val Acc: %{va_acc:.2f} | CPU: %{cpu:.1f} | VRAM: {vram:.0f} MB")
        torch.save(model.state_dict(), FINAL_AGIRLIK)
        grafik_ciz(g)


def tahmin(resim_yolu):
    siniflar = datasets.OxfordIIITPet(root="./data", split="trainval",
                                      download=True).classes
    model = model_olustur()
    model.load_state_dict(torch.load(FINAL_AGIRLIK, map_location=device))
    model.to(device).eval()
    resim = transform_val(Image.open(resim_yolu).convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        olasilik = torch.softmax(model(resim), 1)
    skor, i = olasilik.max(1)
    print(f"Tahmin: {siniflar[i.item()].replace('_', ' ').title()} (%{skor.item() * 100:.1f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tahmin", help="tahmin edilecek resmin yolu")
    args, _ = parser.parse_known_args()
    if args.tahmin:
        tahmin(args.tahmin)
    else:
        egit()
