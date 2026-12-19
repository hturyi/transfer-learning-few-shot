"""Generate the required interpretation from measured results."""
def write_report(summary, df, out):
    def row(method, arch, shots, bn=''):
        return summary[(summary.method==method)&(summary.architecture==arch)&(summary.shots==shots)&(summary.batchnorm==bn)].iloc[0]
    lines=['# Analiza wyników', '', 'Seed: 63839; episode_seed: 29.', '', '## Metodyka', 'VGG-16 wykorzystuje features i avgpool (25088 cech), bez oryginalnego klasyfikatora ImageNet. Ogranicza to liczbę trenowanych parametrów do liniowej głowy. PCA dopasowano tylko na support; w 1-shot maksymalnie 9 składowych, w 10-shot 99, w 20/30-shot 128. Dystans euklidesowy zachowuje skalę cech, a kosinusowy normalizuje wektory zapytań i prototypów do normy jednostkowej. Obrazy query nie są augmentowane.', '', '## Porównania', 'Różnice porównano z większym z dwóch odchyleń standardowych (kryterium pomocnicze, nie test istotności).']
    def compare(a,b,label):
        delta=(b.accuracy_mean-a.accuracy_mean)*100; sd=max(a.accuracy_std,b.accuracy_std)*100
        lines.append(f'- {label}: {a.accuracy_mean:.1%} → {b.accuracy_mean:.1%}; zmiana {delta:+.1f} p.p.; próg SD {sd:.1f} p.p. '+('Różnica przekracza próg.' if abs(delta)>sd else 'Brak jednoznacznej przewagi według tego kryterium.'))
    if len(df)>=245:
        for arch in ['resnet18','vgg16']:
            for a,b in [(1,10),(10,20),(20,30)]: compare(row('frozen',arch,a),row('frozen',arch,b),f'{arch}, {a} vs {b}-shot')
            for k in [1,10,20,30]:
                compare(row('frozen',arch,k),row('prototype_cosine',arch,k),f'{arch} {k}-shot: liniowy vs kosinusowy')
                compare(row('prototype_euclidean',arch,k),row('prototype_cosine',arch,k),f'{arch} {k}-shot: euklidesowy vs kosinusowy')
                for lr in ['1e-04','1e-03']: compare(row('frozen',arch,k),row('finetune_'+lr,arch,k),f'{arch} {k}-shot: frozen vs fine-tuning {lr}')
                if arch=='vgg16':
                    for metric in ['cosine','euclidean']: compare(row('prototype_'+metric,arch,k),row('prototype_'+metric+'_pca',arch,k),f'VGG {k}-shot {metric}: bez PCA vs PCA')
            compare(row('cnn_baseline','cnn',10),row('frozen',arch,10),f'CNN vs {arch} frozen')
        lines += ['', '## Wnioski', 'Transfer wiedzy wyraźnie poprawia wyniki względem CNN od podstaw. Augmentacja nie zwiększa liczby niezależnych źródeł: support zawiera odpowiednio 10, 100, 100 i 100 unikalnych obrazów. Korzyści z dodatkowych kopii zależą od architektury. Wysoki learning rate pogarsza wyniki; nie dowodzi to katastroficznego zapominania bez pomiaru zachowania wiedzy ImageNet. Pięć epizodów ogranicza możliwość uogólnienia.']
    lines += ['', '## BatchNorm']
    bn=summary[summary.method=='batchnorm']
    if bn.empty: lines.append('Wyniki wymagają ponownego uruchomienia --bn-only po korekcie implementacji.')
    else:
        for _,r in bn.iterrows(): lines.append(f'- {r.batchnorm}: {r.accuracy_mean:.1%} ± {r.accuracy_std:.1%}.')
        for mode in ['batch','adapt','full']: compare(row('batchnorm','resnet18',10,'frozen'),row('batchnorm','resnet18',10,mode),f'Frozen BN vs {mode}')
        lines.append('Statystyki ImageNet mogą być stabilniejsze przy małym support. Batch Statistics korzysta ze statystyk bieżącej partii, również query (ocena transdukcyjna, bez etykiet); pozostałe warianty nie aktualizują statystyk na query. Full BN trenuje tylko parametry BN i głowę.')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
