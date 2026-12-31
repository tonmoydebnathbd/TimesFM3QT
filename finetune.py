"""Fine-tune TimesFM-3 or Chronos-2 on QT beats and compare with the frozen model and templates.

Records are split into folds, so a test record is never used for training or early stopping.
Methods: head (output layer only), lora and dora (PEFT library), full (every weight), and
scratch (a small MLP trained from random weights: what pretraining is worth). Every method
trains on the same records with the same pinball loss, computed in mV.

The defaults are the full study: all 5 folds (every record is tested once), up to 30 epochs with
early stopping, and three learning rates per method. The rate is chosen on the fold's validation
records only; test records play no part. Finished fold and method pairs are skipped on a rerun.

--backend chronos writes to <out>/chronos/ with _chronos in every file name. Its frozen run also
scores the templates. scratch does not depend on the backend, so run it once, with timesfm.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb

import qt_context as q

METHODS = ['head', 'lora', 'dora', 'full', 'scratch']
SCRATCH_CONTEXT = 4096          # samples (16 s), enough for 12 beats
QUANTILES = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
RATES = dict(head=[3e-4, 1e-4, 3e-5], lora=[3e-4, 1e-4, 3e-5], dora=[3e-4, 1e-4, 3e-5],
             full=[3e-5, 1e-5, 3e-6], scratch=[3e-3, 1e-3, 3e-4])


def load_records(data):
    out = {}
    for path in sorted(data.glob('*.q1c')):
        name = path.stem
        record = wfdb.rdrecord(str(data / name))
        ann = wfdb.rdann(str(data / name), 'q1c')
        items = list(q.targets(record.p_signal[:, 0], q.beats_from_annotation(ann.sample, ann.symbol)))
        if items:
            out[name] = items
    return out


def split(names, fold, folds, seed):
    """Record-level train, validation and test names."""
    order = np.random.default_rng(seed).permutation(sorted(names))
    test = list(order[fold::folds])
    rest = [n for n in order if n not in test]
    nval = max(1, round(.15 * len(rest)))
    return rest[nval:], rest[:nval], test


def batch_tensors(items, ks, device):
    """Left-pad contexts to a shared multiple of the 32-sample patch, as inference does."""
    contexts = [t['past'][t['starts'][k]:] for t, k in zip(items, ks)]
    length = -(-max(map(len, contexts)) // 32) * 32
    x = np.zeros((len(items), 1, length), 'float32')
    mask = np.ones((len(items), length), bool)
    for i, c in enumerate(contexts):
        x[i, 0, -len(c):] = c
        mask[i, -len(c):] = False
    y = np.stack([t['y'] for t in items]).astype('float32')
    return (torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device),
            torch.from_numpy(y).to(device))


class Scratch(torch.nn.Module):
    """Two hidden layers from the last 16 s straight to every quantile of the next 2 s."""
    quantiles = QUANTILES

    def __init__(self, width=256):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(SCRATCH_CONTEXT, width), torch.nn.GELU(),
            torch.nn.Linear(width, width), torch.nn.GELU(),
            torch.nn.Linear(width, q.H * len(QUANTILES)))

    def forward(self, contexts):
        device = next(self.parameters()).device
        x = np.zeros((len(contexts), SCRATCH_CONTEXT), 'float32')
        level, scale = np.zeros((len(contexts), 1, 1), 'float32'), np.ones((len(contexts), 1, 1), 'float32')
        for i, c in enumerate(contexts):
            c = c[-SCRATCH_CONTEXT:]
            level[i], scale[i] = np.median(c), c.std() + 1e-6      # from this context only
            x[i, -len(c):] = (c - level[i, 0, 0]) / scale[i, 0, 0]
        out = self.net(torch.from_numpy(x).to(device)).view(len(contexts), q.H, len(QUANTILES))
        return out * torch.from_numpy(scale).to(device) + torch.from_numpy(level).to(device)


def quantile_forecast(model, items, ks, device):
    """(batch, horizon, quantiles) in mV, with gradients, for any of the three model kinds."""
    contexts = [t['past'][t['starts'][k]:].astype('float32') for t, k in zip(items, ks)]
    if isinstance(model, Scratch):
        return model(contexts)
    if hasattr(model, 'chronos_config'):                           # Chronos-2: left padding is NaN
        length = max(map(len, contexts))
        x = np.full((len(items), length), np.nan, 'float32')
        for i, c in enumerate(contexts):
            x[i, -len(c):] = c
        patches = -(-q.H // model.chronos_config.output_patch_size)
        out = model(context=torch.from_numpy(x).to(device), num_output_patches=patches).quantile_preds
        return out[:, :, :q.H].transpose(1, 2)
    x, mask, _ = batch_tensors(items, ks, device)                  # TimesFM
    decode = type(model).decode.__wrapped__                        # decode() without its no_grad wrapper
    return decode(model, x, horizon=q.H, mask=mask)[:, 0, :q.H]


def pinball(model, items, ks, device):
    out = quantile_forecast(model, items, ks, device)
    y = torch.from_numpy(np.stack([t['y'] for t in items]).astype('float32')).to(device)
    levels = torch.as_tensor(model.quantiles, device=device, dtype=out.dtype)
    error = y[..., None] - out
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def prepare(model, method, rank):
    """Set which weights train. Returns the module to call and to save."""
    if method in ('full', 'scratch'):
        model.requires_grad_(True)
        return model
    chronos = hasattr(model, 'chronos_config')
    model.requires_grad_(False)
    if method == 'head':
        (model.output_patch_embedding if chronos else model.output_head).requires_grad_(True)
        return model
    from peft import LoraConfig, get_peft_model
    targets = (['q', 'k', 'v', 'o', 'wi', 'wo'] if chronos else
               ['query_proj', 'key_proj', 'value_proj', 'out_proj', 'ff0', 'ff1'])
    config = LoraConfig(r=rank, lora_alpha=rank, use_dora=method == 'dora', target_modules=targets)
    return get_peft_model(model, config)


def load(args):
    """The pretrained model and a function that forecasts a list of contexts with it."""
    if args.backend == 'chronos':
        from chronos import Chronos2Pipeline
        pipeline = Chronos2Pipeline.from_pretrained(args.model or 'amazon/chronos-2', device_map=args.device)

        def predict(model, contexts):
            pipeline.model = model
            _, median = pipeline.predict_quantiles([torch.tensor(c) for c in contexts],
                                                   prediction_length=q.H, quantile_levels=[.5])
            return [m.cpu().numpy().reshape(-1)[:q.H] for m in median]
        return pipeline.model, predict
    from timesfm3 import TimesFM3Forecaster
    forecaster = TimesFM3Forecaster.from_pretrained(args.model or 'google/timesfm-3.0-pytorch',
                                                    device=args.device)

    def predict(model, contexts):
        forecaster.model = model
        return [r.forecast[:q.H] for r in forecaster.predict_batch(contexts, horizon=q.H)]
    return forecaster.model, predict


def load_scratch(args):
    def predict(model, contexts):
        with torch.no_grad():
            out = [model(contexts[i:i + 64]) for i in range(0, len(contexts), 64)]
        return list(torch.cat(out)[..., QUANTILES.index(.5)].cpu().numpy())
    return Scratch().to(args.device), predict


def train(wrapped, data, train_names, val_names, args, lr, epochs, patience):
    base = wrapped.get_base_model() if hasattr(wrapped, 'get_base_model') else wrapped
    params = [p for p in wrapped.parameters() if p.requires_grad]
    print(f'  trainable parameters: {sum(p.numel() for p in params):,}')
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=.01)
    items = [t for n in train_names for t in data[n]]
    val = [t for n in val_names for t in data[n]]
    val_ks = [q.CONTEXT_BEATS[i % len(q.CONTEXT_BEATS)] for i in range(len(val))]
    rng = np.random.default_rng(args.seed)

    def validate():
        wrapped.eval()
        with torch.no_grad():
            total = sum(pinball(base, val[i:i + args.batch], val_ks[i:i + args.batch], args.device).item()
                        * len(val[i:i + args.batch]) for i in range(0, len(val), args.batch))
        return total / len(val)

    def snapshot():
        return {n: p.detach().cpu().clone() for n, p in wrapped.named_parameters() if p.requires_grad}

    best, state, history, stale = validate(), snapshot(), [], 0      # epoch 0 = the starting model
    history.append(dict(epoch=0, train_loss=np.nan, val_loss=best))
    for epoch in range(1, epochs + 1):
        wrapped.train()
        order, losses, start = rng.permutation(len(items)), [], time.time()
        steps = -(-len(items) // args.batch)
        for step in range(steps):
            chunk = [items[i] for i in order[step * args.batch:(step + 1) * args.batch]]
            k = int(rng.choice(q.CONTEXT_BEATS))          # one model serves every context length
            optimiser.zero_grad()
            loss = pinball(base, chunk, [k] * len(chunk), args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimiser.step()
            losses.append(loss.item())
            if step == 4:
                print(f'  about {(time.time() - start) / 5 * steps / 60:.0f} min per epoch', flush=True)
        score = validate()
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=score))
        print(f'  epoch {epoch}: train {np.mean(losses):.5f}  val {score:.5f}', flush=True)
        if score < best:
            best, state, stale = score, snapshot(), 0
        else:
            stale += 1
            if stale >= patience:
                break
    with torch.no_grad():
        for n, p in wrapped.named_parameters():
            if n in state:
                p.copy_(state[n])
    wrapped.eval()
    return history


def best_of_rates(method, data, train_names, val_names, args, log):
    """Train once per learning rate from the same start; keep the lowest validation loss."""
    best, kept, histories = np.inf, None, []
    for lr in args.lrs or RATES[method]:
        print(f'  learning rate {lr:g}', flush=True)
        torch.manual_seed(args.seed)
        model, predict = load_scratch(args) if method == 'scratch' else load(args)
        wrapped = prepare(model, method, args.rank)
        epochs, patience = ((args.scratch_epochs, args.scratch_patience) if method == 'scratch'
                            else (args.epochs, args.patience))
        history = train(wrapped, data, train_names, val_names, args, lr, epochs, patience)
        histories += [dict(lr=lr, **row) for row in history]
        score = min(row['val_loss'] for row in history)
        if score < best:
            model = wrapped.merge_and_unload() if hasattr(wrapped, 'merge_and_unload') else wrapped
            best, kept = score, (model.cpu().eval(), predict, lr)
        del wrapped, model
    model, predict, lr = kept
    print(f'  chosen learning rate {lr:g}, validation {best:.5f}', flush=True)
    pd.DataFrame(histories).assign(chosen=lambda h: h.lr == lr).to_csv(log, index=False)
    return model.to(args.device), predict


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--data', type=Path, default=Path('data/qtdb'))
    a.add_argument('--out', type=Path, default=Path('results_finetune_full'))
    a.add_argument('--backend', choices=['timesfm', 'chronos'], default='timesfm')
    a.add_argument('--model', help='default: TimesFM 3.0 or Chronos-2, matching --backend')
    a.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a.add_argument('--methods', nargs='+', default=METHODS, choices=METHODS)
    a.add_argument('--folds', type=int, default=5)
    a.add_argument('--run-folds', type=int, nargs='+', help='which folds to run; default: all')
    a.add_argument('--epochs', type=int, default=30)
    a.add_argument('--patience', type=int, default=5)
    a.add_argument('--scratch-epochs', type=int, default=100, help='random weights need far more epochs')
    a.add_argument('--scratch-patience', type=int, default=10)
    a.add_argument('--batch', type=int, default=4)
    a.add_argument('--rank', type=int, default=8)
    a.add_argument('--lrs', type=float, nargs='+', help='override the learning rates tried')
    a.add_argument('--seed', type=int, default=0)
    args = a.parse_args()
    args.run_folds = args.run_folds if args.run_folds is not None else list(range(args.folds))
    suffix = ''
    if args.backend == 'chronos':
        args.out, suffix = args.out / 'chronos', '_chronos'
        args.methods = [m for m in args.methods if m != 'scratch']    # it has no backend
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_records(args.data)
    if len(data) < args.folds:
        raise SystemExit(f'need at least {args.folds} records with targets in {args.data}, found {len(data)}')
    for fold in args.run_folds:
        train_names, val_names, test_names = split(data, fold, args.folds, args.seed)
        for method in ['frozen'] + args.methods:
            target = args.out / f'fold{fold}_{method}{suffix}.csv'
            if target.exists():
                print('skip (already done)', target)
                continue
            print(f'{args.backend} fold {fold}, {method}: {len(train_names)} train / {len(val_names)} val / '
                  f'{len(test_names)} test records', flush=True)
            torch.manual_seed(args.seed)
            if method == 'frozen':
                model, predict = load(args)
            else:
                model, predict = best_of_rates(method, data, train_names, val_names, args,
                                               args.out / f'fold{fold}_{method}_history{suffix}.csv')
            rows = []
            for name in test_names:
                items = data[name]
                for k in q.CONTEXT_BEATS:
                    contexts = [t['past'][t['starts'][k]:].astype('float32') for t in items]
                    preds = {f'{method}_k{k}': predict(model, contexts)}
                    if method == 'frozen':
                        preds[f'template_k{k}'] = [q.template(t['past'], t['peaks'], k, t['rr']) for t in items]
                    for label, values in preds.items():
                        rows += [dict(record=name, origin=t['origin'], method=label, fold=fold,
                                      skipped=t['skipped'], **q.score(p, t)) for t, p in zip(items, values)]
            pd.DataFrame(rows).to_csv(target, index=False)
            del model, predict

    # Combine whatever folds are finished, using only methods present in all of them.
    done = {m: {f for f in range(args.folds) if (args.out / f'fold{f}_{m}{suffix}.csv').exists()}
            for m in ['frozen'] + METHODS}
    methods = [m for m in done if done[m] >= set(args.run_folds)]
    folds = sorted(set.intersection(*(done[m] for m in methods)))
    df = pd.concat(pd.read_csv(args.out / f'fold{f}_{m}{suffix}.csv') for f in folds for m in methods)
    df.to_csv(args.out / f'per_target{suffix}.csv', index=False)
    references = ['frozen', 'template'] + (['scratch'] if 'scratch' in methods else [])
    pairs = [(f'{m}_k{k}', f'{ref}_k{k}') for ref in references
             for m in methods if m != ref and not (ref == 'scratch' and m == 'scratch') for k in q.CONTEXT_BEATS]
    print('folds combined:', folds, 'test records:', df.record.nunique())
    q.analyse(df, args.out, suffix=suffix, pairs=pairs)
    q.analyse(df, args.out, suffix='_aligned' + suffix, metrics=q.ALIGNED, pairs=pairs)


if __name__ == '__main__':
    main()
