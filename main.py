import argparse
import copy
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from tqdm import tqdm

SEED = 63839
EPISODE_SEED = sum(map(int, str(SEED)))
CLASSES = 10
QUERY_PER_CLASS = 10
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
NORMAL = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
AUGMENT = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=15, translate=(0.10, 0.10), shear=10),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.2)], p=0.4),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.5, scale=(0.02, 0.12)),
])


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_data(root):
    a = datasets.OxfordIIITPet(root=root, split='trainval', target_types='category', download=True)
    b = datasets.OxfordIIITPet(root=root, split='test', target_types='category', download=True)
    records = []
    for split_name, ds in [('trainval', a), ('test', b)]:
        for i in range(len(ds)):
            path = str(ds._images[i])
            label = int(ds._labels[i]) - 1 if min(ds._labels) == 1 else int(ds._labels[i])
            records.append((path, label, f'{split_name}:{i}'))
    by_class = {}
    for rec in records:
        by_class.setdefault(rec[1], []).append(rec)
    if len(by_class) != 37:
        raise ValueError(f'Expected 37 breeds, got {len(by_class)}')
    return by_class


def episodes(by_class, count):
    rng = np.random.default_rng(EPISODE_SEED)
    labels = sorted(by_class)
    for e in range(count):
        chosen = rng.choice(labels, size=CLASSES, replace=False)
        support, query = [], []
        for local_label, breed in enumerate(chosen):
            items = by_class[int(breed)]
            ix = rng.choice(len(items), size=20, replace=False)
            support.extend((items[int(j)][0], local_label, items[int(j)][2], False) for j in ix[:10])
            query.extend((items[int(j)][0], local_label, items[int(j)][2], False) for j in ix[10:])
        assert_no_leak_in_episode(support, query)
        yield e, support, query


def make_support(base, shots, episode_index):
    if shots == 1:
        out = [base[i * 10] for i in range(CLASSES)]
    elif shots == 10:
        out = list(base)
    elif shots in (20, 30):
        out = list(base) + [(p, y, src, True) for p, y, src, _ in base]
        if shots == 30:
            rng = np.random.default_rng(EPISODE_SEED + episode_index + 1000)
            for label in range(CLASSES):
                choices = [r for r in base if r[1] == label]
                for j in rng.integers(0, len(choices), size=10):
                    p, y, src, _ = choices[int(j)]
                    out.append((p, y, src, True))
    else:
        raise ValueError(shots)
    return out


def assert_no_leak_in_episode(support, query):
    s = [r[2] for r in support]
    q = [r[2] for r in query]
    assert set(s).isdisjoint(q), 'Data leakage: support and query share a source image'
    assert len(q) == len(set(q)), 'Duplicate query source'
    assert all(not r[3] for r in query), 'Query cannot be augmented'


class PetEpisodeDataset(Dataset):
    def __init__(self, records):
        self.records = records
    def __len__(self):
        return len(self.records)
    def __getitem__(self, i):
        path, label, source_id, augmented = self.records[i]
        with Image.open(path) as im:
            img = im.convert('RGB')
            x = AUGMENT(img) if augmented else NORMAL(img)
        return x, label


def loader(records, batch_size, shuffle=False):
    return DataLoader(PetEpisodeDataset(records), batch_size=batch_size, shuffle=shuffle, num_workers=0)


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        ch = 3
        for nxt in [32, 64, 128, 128]:
            layers += [nn.Conv2d(ch, nxt, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
            ch = nxt
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(128, 128), nn.Dropout(0.3), nn.Linear(128, CLASSES))
    def forward(self, x):
        return self.head(self.features(x))


class TransferNet(nn.Module):
    def __init__(self, architecture, pretrained=True):
        super().__init__()
        if architecture == 'resnet18':
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            backbone.fc = nn.Identity()
            dim = 512
            self.encoder = backbone
        elif architecture == 'vgg16':
            backbone = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
            self.encoder = nn.Sequential(backbone.features, backbone.avgpool, nn.Flatten())
            dim = 25088
        else:
            raise ValueError(architecture)
        self.head = nn.Linear(dim, CLASSES)
        self.dim = dim
    def forward(self, x):
        return self.head(self.encoder(x))


def freeze_encoder(model):
    model.encoder.requires_grad_(False)
    model.encoder.eval()


def set_bn_mode(model, mode):
    for m in model.encoder.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if mode == 'frozen':
                m.eval()
                m.requires_grad_(False)
            elif mode == 'batch':
                m.train()
                m.requires_grad_(False)
                m.track_running_stats = False
            elif mode == 'adapt':
                m.train()
                m.requires_grad_(False)
            elif mode == 'full':
                m.train()
                m.requires_grad_(True)
            else:
                raise ValueError(mode)


def evaluate(model, records, device, batch_size, bn_mode=None):
    model.eval()
    if bn_mode == "batch":
        set_bn_mode(model, "batch")
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader(records, batch_size):
            pred = model(x.to(device)).argmax(1).cpu().tolist()
            ps.extend(pred)
            ys.extend(y.tolist())
    return accuracy_score(ys, ps), f1_score(ys, ps, average='macro', zero_division=0)


def train_model(model, support, query, device, epochs, lr, batch_size, bn_mode=None):
    model.to(device)
    if bn_mode:
        set_bn_mode(model, bn_mode)
    opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        if isinstance(model, TransferNet) and not any(p.requires_grad for p in model.encoder.parameters()):
            model.encoder.eval()
        if bn_mode:
            set_bn_mode(model, bn_mode)
        losses = []
        for x, y in loader(support, batch_size, shuffle=True):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        acc, f1 = evaluate(model, query, device, batch_size, bn_mode)
        history.append((epoch + 1, float(np.mean(losses)), acc, f1))
    return time.perf_counter() - start, history


def extract(model, records, device, batch_size):
    model.encoder.eval()
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader(records, batch_size):
            xs.append(model.encoder(x.to(device)).cpu().numpy())
            ys.extend(y.tolist())
    return np.concatenate(xs), np.array(ys)


def prototype_predict(xs, ys, xq, metric='cosine', pca=False):
    if pca:
        n = min(128, len(xs) - 1, xs.shape[1])
        if n < 1:
            raise ValueError('Not enough support samples for PCA')
        reducer = PCA(n_components=n, svd_solver='randomized', random_state=SEED)
        xs = reducer.fit_transform(xs)
        xq = reducer.transform(xq)
    prototypes = np.stack([xs[ys == k].mean(axis=0) for k in range(CLASSES)])
    if metric == 'cosine':
        a = xq / np.maximum(np.linalg.norm(xq, axis=1, keepdims=True), 1e-12)
        b = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
        return (a @ b.T).argmax(axis=1)
    return ((xq[:, None] - prototypes[None]) ** 2).sum(axis=-1).argmin(axis=1)


def counts(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


def add_result(rows, episode, shots, method, architecture, acc, f1, seconds, model=None, bn=''):
    total, trainable = counts(model) if model is not None else (0, 0)
    if method.startswith("prototype") and model is not None:
        total = sum(p.numel() for p in model.encoder.parameters())
        trainable = 0
    rows.append(dict(episode=episode, shots=shots, method=method, architecture=architecture,
                     accuracy=float(acc), f1=float(f1), seconds=float(seconds),
                     parameters=total, trainable=trainable,
                     trainable_pct=100 * trainable / total if total else 0, batchnorm=bn))


def plot_history(histories, out):
    if not histories:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history in histories.items():
        epochs, losses, accs, _ = zip(*history)
        axes[0].plot(epochs, losses, label=name)
        axes[1].plot(epochs, accs, label=name)
    axes[0].set(xlabel='Epoka', ylabel='Loss support', title='Przebieg uczenia')
    axes[1].set(xlabel='Epoka', ylabel='Accuracy query', title='Diagnostyczna dokładność query')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / 'training_curves.png', dpi=160)
    plt.close(fig)


def save_outputs(rows, histories, histogram, out):
    df = pd.DataFrame(rows)
    df.to_csv(out / 'results.csv', index=False)
    group = ['method', 'architecture', 'shots', 'batchnorm']
    summary = df.groupby(group, dropna=False).agg(
        accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'),
        accuracy_min=('accuracy', 'min'), accuracy_max=('accuracy', 'max'),
        f1_mean=('f1', 'mean'), f1_std=('f1', 'std'),
        f1_min=('f1', 'min'), f1_max=('f1', 'max'),
        time_mean=('seconds', 'mean'), time_std=('seconds','std'), time_min=('seconds','min'), time_max=('seconds','max'), episodes=('episode', 'nunique')
    ).reset_index()
    summary['time_range'] = summary.time_max - summary.time_min
    summary['accuracy_range'] = summary.accuracy_max - summary.accuracy_min
    summary['f1_range'] = summary.f1_max - summary.f1_min
    summary.to_csv(out / 'summary.csv', index=False)
    df[['method','architecture','shots','parameters','trainable','trainable_pct']].drop_duplicates().to_csv(out/'parameters.csv',index=False)
    df[df.batchnorm != ''][['episode','shots','batchnorm','accuracy','f1','seconds']].to_csv(out/'batchnorm.csv',index=False)
    df[df.method.isin(['frozen','finetune_1e-04','finetune_1e-03'])].to_csv(out/'transfer.csv',index=False)
    tab = summary.copy()
    tab['value'] = tab.apply(lambda r: f"{r.accuracy_mean:.3f} ± {r.accuracy_std:.3f}" if pd.notna(r.accuracy_std) else f"{r.accuracy_mean:.3f} ± n/a", axis=1)
    tab.pivot_table(index=['method','architecture','batchnorm'], columns='shots', values='value', aggfunc='first').to_csv(out/'accuracy_table.csv')
    plot_history(histories, out)
    if histogram:
        fig, ax = plt.subplots(figsize=(8,4))
        ax.hist(histogram, bins=np.arange(-0.5, max(histogram)+1.5, 1), edgecolor='black')
        ax.set(xlabel='Liczba kopii augmentowanych na oryginał', ylabel='Liczba obrazów źródłowych', title='30-shot: rozkład augmentacji')
        fig.tight_layout(); fig.savefig(out/'augmentation_histogram.png', dpi=160); plt.close(fig)
    subset = summary[(summary.architecture == 'resnet18') & (summary.method == 'frozen')]
    if not subset.empty:
        fig, ax = plt.subplots(figsize=(8,4))
        vals = subset.sort_values('shots')
        ax.plot(vals.shots * CLASSES, vals.accuracy_mean, 'o-', label='Wszystkie przykłady support')
        unique = np.where(vals.shots == 1, CLASSES, 10 * CLASSES)
        ax.plot(unique, vals.accuracy_mean, 's--', label='Unikalne obrazy źródłowe')
        ax.set(xlabel='Liczba obrazów (łącznie / unikalnych)', ylabel='Średnia accuracy query', title='Wpływ liczby przykładów support')
        ax.legend(); ax.grid(alpha=.2)
        fig.tight_layout(); fig.savefig(out/'support_effect.png', dpi=160); plt.close(fig)
    from analysis_report import write_report
    write_report(summary, df, out)


def run_bn(rows, ep, support, query, device, epochs, batch_size):
    assert_no_leak_in_episode(support, query)
    for bn in ['frozen','batch','adapt','full']:
        seed_everything(SEED + ep)
        model = TransferNet('resnet18').to(device)
        freeze_encoder(model)
        set_bn_mode(model, bn)
        seconds, _ = train_model(model, support, query, device, epochs, 1e-3, batch_size, bn_mode=bn)
        acc, f1 = evaluate(model, query, device, batch_size, bn_mode=bn)
        add_result(rows, ep, 10, 'batchnorm', 'resnet18', acc, f1, seconds, model, bn)
        del model
        if torch.cuda.is_available(): torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--quick', action='store_true')
    mode.add_argument('--full', action='store_true')
    mode.add_argument('--bn-only', action='store_true')
    parser.add_argument('--data', default='data')
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    seed_everything(SEED)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, '| seed:', SEED, '| episode_seed:', EPISODE_SEED)
    if args.bn_only:
        previous = pd.read_csv(out / 'results.csv', keep_default_na=False)
        rows = previous[previous.method != 'batchnorm'].to_dict('records')
        if len(rows) != 245 or set(previous.episode) != set(range(5)):
            raise ValueError('Expected complete original five-episode results')
        by_class = get_data(args.data)
        for ep, support, query in tqdm(episodes(by_class, 5), total=5):
            run_bn(rows, ep, support, query, device, args.epochs or 12, args.batch_size)
        save_outputs(rows, {}, [], out)
        return
    by_class = get_data(args.data)
    n_episodes = 1 if args.quick else 5
    epochs = args.epochs or (2 if args.quick else 12)
    rows, histories, histogram = [], {}, []
    for ep, base, query in tqdm(episodes(by_class, n_episodes), total=n_episodes, desc='Episodes'):
        for shots in ([1, 10] if args.quick else [1, 10, 20, 30]):
            support = make_support(base, shots, ep)
            assert_no_leak_in_episode(support, query)
            if shots == 30 and ep == 0:
                c = Counter(r[2] for r in support if r[3])
                histogram = [c[r[2]] for r in base]
            print(f'Episode {ep}, {shots}-shot: support={len(support)}, unique={len(set(r[2] for r in support))}, query={len(query)}')
            if shots == 10:
                seed_everything(SEED + ep)
                model = SmallCNN()
                seconds, hist = train_model(model, support, query, device, epochs, 1e-3, args.batch_size)
                acc, f1 = evaluate(model, query, device, args.batch_size)
                add_result(rows, ep, shots, 'cnn_baseline', 'cnn', acc, f1, seconds, model)
                if ep == 0: histories['CNN baseline'] = hist
                del model
            for arch in (['resnet18'] if args.quick else ['resnet18','vgg16']):
                seed_everything(SEED + ep)
                model = TransferNet(arch).to(device)
                freeze_encoder(model)
                start = time.perf_counter()
                xs, ys = extract(model, support, device, args.batch_size)
                xq, yq = extract(model, query, device, args.batch_size)
                extract_time = time.perf_counter() - start
                for metric in ['euclidean','cosine']:
                    start = time.perf_counter()
                    pred = prototype_predict(xs, ys, xq, metric)
                    elapsed = time.perf_counter() - start + extract_time
                    add_result(rows, ep, shots, 'prototype_'+metric, arch,
                               accuracy_score(yq,pred), f1_score(yq,pred,average='macro',zero_division=0), elapsed, model)
                    if arch == 'vgg16':
                        start = time.perf_counter()
                        pred = prototype_predict(xs, ys, xq, metric, pca=True)
                        add_result(rows, ep, shots, 'prototype_'+metric+'_pca', arch,
                                   accuracy_score(yq,pred), f1_score(yq,pred,average='macro',zero_division=0),
                                   time.perf_counter()-start+extract_time, model)
                seed_everything(SEED + ep)
                head = nn.Linear(model.dim, CLASSES).to(device)
                opt = torch.optim.Adam(head.parameters(), lr=1e-3)
                start = time.perf_counter()
                xt = torch.from_numpy(xs).float().to(device)
                yt = torch.from_numpy(ys).long().to(device)
                xqt = torch.from_numpy(xq).float().to(device)
                head_hist = []
                for epoch in range(epochs):
                    head.train()
                    perm = torch.randperm(len(xt), device=device)
                    losses = []
                    for ix in perm.split(args.batch_size):
                        opt.zero_grad(set_to_none=True)
                        loss = nn.functional.cross_entropy(head(xt[ix]), yt[ix])
                        loss.backward(); opt.step()
                        losses.append(loss.item())
                    head.eval()
                    with torch.no_grad():
                        pred = head(xqt).argmax(1).cpu().numpy()
                    head_hist.append((epoch+1, np.mean(losses), accuracy_score(yq,pred), f1_score(yq,pred,average='macro',zero_division=0)))
                elapsed = time.perf_counter() - start + extract_time
                with torch.no_grad():
                    pred = head(xqt).argmax(1).cpu().numpy()
                add_result(rows, ep, shots, 'frozen', arch, accuracy_score(yq,pred),
                           f1_score(yq,pred,average='macro',zero_division=0), elapsed, model)
                if ep == 0 and shots == 10 and arch == 'resnet18':
                    histories['ResNet-18 frozen'] = head_hist
                del model, head, xt, yt, xqt
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                if args.full:
                    for lr in [1e-4, 1e-3]:
                        seed_everything(SEED + ep)
                        fine = TransferNet(arch).to(device)
                        seconds, hist = train_model(fine, support, query, device, epochs, lr, args.batch_size,
                                                    bn_mode='frozen' if arch == 'resnet18' else None)
                        acc, f1 = evaluate(fine, query, device, args.batch_size)
                        add_result(rows, ep, shots, f'finetune_{lr:.0e}', arch, acc, f1, seconds, fine)
                        del fine
                        if torch.cuda.is_available(): torch.cuda.empty_cache()
            if args.full and shots == 10:
                run_bn(rows, ep, support, query, device, epochs, args.batch_size)
        save_outputs(rows, histories, histogram, out)
    print('Saved outputs to', out.resolve())

if __name__ == '__main__':
    main()
